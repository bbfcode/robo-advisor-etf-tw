"""
抓證交所最新收盤價與除息，更新網頁的「最新價格」（site/data/live.json）。

回測、帳本、說明書的數字都不動：它們停在已驗證價格檔的最後一天（BASE，2026-09-30），可以一鍵重現。
這支程式只往後接「之後的每天」，讓網頁顯示今天的帳戶市值、目前偏離、每月投入要買幾股、最新的波動估計。
假設 BASE 之後不再交易（帳本最後一天的股數與定存原封不動），股利照除息日入帳。

來源：證交所 STOCK_DAY（各日收盤價，未調整）、TWT49U（除權除息計算結果表）。和帳本用的是同一個來源。
檢查（任何一項不過就不寫檔，網頁沿用上一次的 live.json）：
    ① BASE 當天的收盤價 ＝ 帳本用的證交所原始檔（同一天、同一檔）；
    ② 含息日報酬 = (收盤 + 當天除息) ÷ 前一天收盤 − 1，絕對值都 < 15%（擋掉分割、抓錯資料；0050 2025 年一拆四就是這種情況）；
    ③ 日期遞增、不重複，收盤價都是正數。
波動：接在已驗證報酬後面，用同一個 EWMA（λ = 0.94，vol_forecast.ewma_vol）往後算。

執行（在 02_我的程式碼 底下，需要網路）：/usr/bin/python3 更新價格.py
GitHub Actions（.github/workflows/pages.yml）每週六自動跑一次再發布網頁；抓不到就沿用 repo 裡的 live.json。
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
from robo_core import config, ledger, market, vol_forecast  # noqa: E402

TW = timezone(timedelta(hours=8))
OUT = Path(__file__).resolve().parent / "site" / "data" / "live.json"
MAX_ABS_RETURN = 0.15
UA = {"User-Agent": "Mozilla/5.0 (robo-advisor-etf-tw price update)"}


def get_json(url, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            d = json.loads(urllib.request.urlopen(req, timeout=30).read())
            time.sleep(3)                                     # 證交所有限流，每次請求間隔 3 秒
            return d
        except Exception as e:                               # 限流（502）或暫時斷線：退避重試
            print(f"  重試 {k + 1}：{type(e).__name__}", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}")


def fetch_closes(code, months):
    px = {}
    for ym in months:
        d = get_json(f"https://www.twse.com.tw/exchangeReport/STOCK_DAY?response=json&date={ym}01&stockNo={code}")
        if d.get("stat") != "OK":                             # 這個月還沒有資料（例如月初的假日）
            continue
        for row in d["data"]:
            try:
                px[ledger._roc(row[0])] = float(row[6].replace(",", ""))
            except ValueError:                                # 「--」：當天沒有成交
                pass
    return pd.Series(px, dtype=float).sort_index()


def fetch_dividends(start, end):
    d = get_json("https://www.twse.com.tw/exchangeReport/TWT49U?response=json"
                 f"&startDate={start:%Y%m%d}&endDate={end:%Y%m%d}")
    assert d.get("stat") == "OK", f"除權息查詢失敗：{d.get('stat')}"
    col = {k: i for i, k in enumerate(d["fields"])}
    out = {}
    for row in d.get("data", []):
        s = str(row[col["股票代號"]]).strip()
        if s in config.SHORT:
            assert str(row[col["權/息"]]).strip() == "息", f"{s} 有除權（股票股利或分割），要人工處理"
            out[(ledger._roc(row[col["資料日期"]]), s)] = float(str(row[col["權值+息值"]]).replace(",", ""))
    return out


def build(closes, divs, base, base_official, verified_returns):
    """closes：BASE 當天起的收盤價（欄位 = 5 檔簡稱）；回傳 live.json 的內容，檢查不過就丟出 AssertionError"""
    codes = config.SHORT
    assert closes.index.is_monotonic_increasing and not closes.index.duplicated().any(), "日期不是遞增"
    assert closes.index[0] == base, f"第一天應該是 BASE {base.date()}"
    for c in codes:
        assert abs(closes.loc[base, c] - base_official[c]) < 1e-9, f"{c} 在 {base.date()} 的收盤價和帳本的證交所原始檔不同"
    closes = closes.ffill()                                   # 某檔某天沒有成交：沿用前一天（報酬 0）
    assert (closes > 0).all().all()
    div = pd.DataFrame(0.0, index=closes.index, columns=codes)
    for (d, c), cash in divs.items():
        if d in div.index and d > base:
            div.loc[d, c] = cash
    r = ((closes + div) / closes.shift(1) - 1).iloc[1:]
    bad = r.abs() > MAX_ABS_RETURN
    assert not bad.any().any(), f"日報酬超過 ±{MAX_ABS_RETURN:.0%}（可能是分割或資料錯誤）：{r[bad].stack().to_dict()}"
    full = pd.concat([verified_returns[codes], r])
    ew = {c: vol_forecast.ewma_vol(full[c]).loc[r.index] for c in codes}
    dates = [d.strftime("%Y-%m-%d") for d in r.index]
    return {
        "base": base.strftime("%Y-%m-%d"), "asof": dates[-1] if dates else base.strftime("%Y-%m-%d"),
        "updated": datetime.now(TW).strftime("%Y-%m-%d %H:%M"),
        "base_close": {c: float(base_official[c]) for c in codes},
        "dates": dates,
        "closes": {c: [round(float(x), 4) for x in closes[c].iloc[1:]] for c in codes},
        "divs": [[d.strftime("%Y-%m-%d"), c, cash] for (d, c), cash in sorted(divs.items()) if d > base],
        "ewma": {c: [round(float(x), 4) for x in ew[c]] for c in codes},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    md = market.load_market()
    rets = md.returns.rename(columns=lambda c: c.replace(".TW", ""))
    base = rets.index[-1]
    official = ledger.official_closes()
    base_official = official.loc[base]
    today = datetime.now(TW).date()
    months = [p.strftime("%Y%m") for p in pd.period_range(base.to_period("M"), pd.Timestamp(today).to_period("M"), freq="M")]
    print(f"抓 {months[0]}～{months[-1]} 的收盤價（{', '.join(config.SHORT)}）", flush=True)
    closes = pd.DataFrame({c: fetch_closes(c, months) for c in config.SHORT})
    closes = closes.loc[closes.index >= base]
    divs = fetch_dividends(base + pd.Timedelta(days=1), pd.Timestamp(today)) if len(closes) > 1 else {}
    live = build(closes, divs, base, base_official, rets)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(live, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"已更新 {a.out.name}：{live['base']} 之後 {len(live['dates'])} 個交易日，到 {live['asof']}；除息 {len(live['divs'])} 筆")


if __name__ == "__main__":
    main()
