"""
把價格資料接到最新收盤：下載證交所原始檔，產生全系統用的價格檔 adj_close_latest.csv。

為什麼要兩步：
    adj_close_verified.csv（2018-12-06 ～ 2026-09-30）是作業二的 yfinance 調整後收盤價，2026-12-07～08 逐日和證交所核對、
    修正過（見 研究模組/資料/清理價格資料.py），原樣保留不動。之後的每一天直接用證交所的官方資料接上去：
        含息日報酬 =（當天收盤 + 當天除息）÷ 前一天收盤 − 1
    這和核對 verified 檔時用的是同一個定義、同一個來源（帳本也用同一批原始檔），所以接起來的報酬口徑一致。

步驟：
    ① 下載（需要網路）：證交所 STOCK_DAY（各月每日收盤，每檔每月一個檔）和 TWT49U（當年除權除息），
       存進 研究模組/資料/證交所原始/，格式和既有的檔案相同；
    ② 產生（不需要網路，可重現）：verified 檔 ＋ 原始檔算出的含息報酬 → adj_close_latest.csv。
檢查（任何一項不過就不寫檔）：
    a. 重疊期間（verified 檔最後一個月）：verified 的日報酬 ＝ 原始檔算出的含息報酬（誤差 < 0.1%），兩個來源一致；
    b. 接上去的每一天：含息日報酬絕對值 < 15%（擋掉分割、抓錯資料；0050 2025 年一拆四就是這種情況）；
    c. 日期遞增、不重複，收盤價都是正數；5 檔同一天都有收盤才算一個交易日。
    除權（股票股利、分割）會直接報錯，要人工處理。

執行（在 02_我的程式碼 底下）：
    /usr/bin/python3 更新價格.py              # 下載 ＋ 產生
    /usr/bin/python3 更新價格.py --offline    # 只用已存的原始檔重新產生
之後重跑整套結果（順序）：
    /usr/bin/python3 run_backtest.py && /usr/bin/python3 產生說明書結果章.py && /usr/bin/python3 export_site.py
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robo_core import config, ledger  # noqa: E402

TW = timezone(timedelta(hours=8))
MAX_ABS_RETURN = 0.15
OVERLAP_TOL = 0.001
UA = {"User-Agent": "Mozilla/5.0 (robo-advisor-etf-tw price update)"}


def get_json(url, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            raw = urllib.request.urlopen(req, timeout=30).read()
            json.loads(raw)                                   # 確認是 JSON 才回傳
            time.sleep(3)                                     # 證交所有限流，每次請求間隔 3 秒
            return raw
        except Exception as e:                               # 限流（502）或暫時斷線：退避重試
            print(f"  重試 {k + 1}：{type(e).__name__}", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}")


def download(raw=ledger.RAW_DIR, today=None):
    """從 verified 檔最後一個月下載到這個月；STOCK_DAY 每檔每月一個檔，TWT49U 每年一個檔"""
    today = today or datetime.now(TW).date()
    base = pd.read_csv(config.VERIFIED_FILE, index_col=0, parse_dates=True).index[-1]
    months = pd.period_range(base.to_period("M"), pd.Timestamp(today).to_period("M"), freq="M")
    print(f"下載 {months[0]}～{months[-1]} 的收盤價（{', '.join(config.SHORT)}）", flush=True)
    for p in months:
        for s in config.SHORT:
            b = get_json(f"https://www.twse.com.tw/exchangeReport/STOCK_DAY?response=json&date={p.strftime('%Y%m')}01&stockNo={s}")
            if json.loads(b).get("stat") != "OK":             # 這個月還沒有資料（例如月初的假日）
                continue
            (Path(raw) / f"{s}_{p.strftime('%Y%m')}.json").write_bytes(b)
    for y in range(base.year, today.year + 1):
        b = get_json(f"https://www.twse.com.tw/exchangeReport/TWT49U?response=json&startDate={y}0101&endDate={y}1231")
        assert json.loads(b).get("stat") == "OK", f"{y} 年除權息查詢失敗"
        (Path(raw) / f"twt49u_{y}.json").write_bytes(b)


def official_returns(closes, divs):
    """原始檔的含息日報酬：(收盤 + 當天除息) ÷ 前一天收盤 − 1；欄位 = 5 檔簡稱"""
    div = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for (d, s), cash in divs.items():
        if d in div.index and s in div.columns:
            div.loc[d, s] = cash
    prev = closes.shift(1)
    for (d, s), k in ledger.SPLITS.items():                   # 分割日：前一天收盤要除以分割比
        if d in prev.index and s in prev.columns:
            prev.loc[d, s] /= k
    return ((closes + div) / prev - 1).iloc[1:]


def build(verified, closes, divs):
    """verified：9/30 版價格檔（欄位 = 代號.TW）；closes／divs：原始檔。回傳 (接到最新一天的價格表, 重疊期間最大差)"""
    tick = list(config.TICKERS)
    short = [t.replace(".TW", "") for t in tick]
    base = verified.index[-1]
    closes = closes[short]
    closes = closes.loc[closes.notna().all(axis=1)]          # c. 5 檔都有收盤才算交易日
    assert closes.index.is_monotonic_increasing and not closes.index.duplicated().any(), "日期不是遞增"
    assert (closes > 0).all().all(), "收盤價有非正數"
    r = official_returns(closes, divs)

    month0 = base.to_period("M").start_time                   # a. 重疊期間兩個來源要一致
    ver_r = verified[tick].pct_change().loc[month0:base]
    ver_r.columns = short
    ov = r.loc[ver_r.index[0]:base]
    assert list(ov.index) == list(ver_r.index), f"重疊期間交易日不同：{sorted(set(ov.index) ^ set(ver_r.index))}"
    gap = float((ov - ver_r).abs().max().max())
    assert gap < OVERLAP_TOL, f"重疊期間日報酬差 {gap:.4%}（上限 {OVERLAP_TOL:.1%}）"

    new = r.loc[r.index > base]                               # b. 接上去的每一天
    bad = new.abs() > MAX_ABS_RETURN
    assert not bad.any().any(), f"日報酬超過 ±{MAX_ABS_RETURN:.0%}（可能是分割或資料錯誤）：{new[bad].stack().to_dict()}"
    px = verified[tick].iloc[-1].values * (1 + new.values).cumprod(axis=0)
    out = pd.concat([verified[tick], pd.DataFrame(px, index=new.index, columns=tick)])
    out.index.name = verified.index.name
    return out, gap


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="不下載，只用已存的原始檔重新產生")
    a = ap.parse_args(argv)
    if not a.offline:
        download()
    verified = pd.read_csv(config.VERIFIED_FILE, index_col=0, parse_dates=True)
    out, gap = build(verified, ledger.official_closes(), ledger.dividends())
    out.to_csv(config.DATA_FILE, lineterminator="\n")
    n = int((out.index > verified.index[-1]).sum())
    print(f"已輸出 {config.DATA_FILE.name}：{out.index[0].date()} ～ {out.index[-1].date()}，"
          f"{verified.index[-1].date()} 之後接上 {n} 個交易日（重疊期間最大差 {gap:.5%}）")


if __name__ == "__main__":
    main()
