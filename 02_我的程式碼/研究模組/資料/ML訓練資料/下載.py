"""下載 ML 訓練教材（只執行一次；需要網路）。之後的建檔與回測都只讀 原始/ 裡的檔案。

來源（全部免費、公開）：
- 證交所 STOCK_DAY：0050、0056 在 2010-01～2018-12 的每日收盤價（這個 API 只提供 2010 年以後）
- 證交所 MI_INDEX（每日收盤行情，ETF 類）：2004-02-11～2009-12-31 每個平日查一次，只保留 0050、0056 兩列
  （整張表太大；保留的欄位與原表相同）
- 證交所 TWT49U：2004–2018 年除權除息計算結果表（股利，用來算調整後報酬）
- Yahoo 財經（yfinance，調整後收盤）：SPY、GLD、QQQ；另下載 0050.TW、0056.TW 只做交叉比對，不用於訓練
  （Yahoo 的 VIX、殖利率、匯率也一併下載但不使用：TWD=X 有明顯錯價，例如 2011-10-25 報 1.80）
- FRED（聖路易聯準銀行）：DEXTAUS 美元兌台幣（Fed H.10）、DGS10 美國 10 年期公債殖利率、VIXCLS VIX（Cboe）
- 中央銀行：五大銀行存放款利率歷史月資料（a13rate.ods）

執行：/usr/bin/python3 下載.py      （第一次約 2 小時；證交所查太快會 502，每次間隔 4 秒）
已下載的檔案不會重抓，可中斷後重跑。
"""
import json
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "原始"
TWSE = RAW / "twse"
START, END = "2004-01-01", "2026-10-01"          # END 不含；已驗證價格檔最後一天是 2026-09-30
TW_EARLY = {"0050": "2010-01", "0056": "2010-01"}  # STOCK_DAY：2010-01～2018-12（已驗證檔從 2018-12-06 開始）
YAHOO = {"SPY": "SPY", "GLD": "GLD", "QQQ": "QQQ", "VIX": "^VIX", "USDTWD": "TWD=X", "US10Y": "^TNX",
         "0050_yahoo": "0050.TW", "0056_yahoo": "0056.TW"}
CBC_URL = "https://www.cbc.gov.tw/tw/public/data/a13rate.ods"
FRED = ("DEXTAUS", "DGS10", "VIXCLS")
MI_RANGE = ("2004-02-11", "2009-12-31")   # MI_INDEX 歷史資料從 2004-02-11 開始


def fetch(url, path):
    if path.exists():
        return
    for k in range(6):
        try:
            txt = urllib.request.urlopen(url, timeout=30).read()
            if path.suffix == ".json":
                json.loads(txt)
            path.write_bytes(txt)
            time.sleep(4)
            return
        except Exception as e:  # 證交所限流（502）或暫時斷線：退避重試
            print("  重試", k + 1, url, type(e).__name__, flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}")


def main():
    TWSE.mkdir(parents=True, exist_ok=True)
    fetch(CBC_URL, RAW / "a13rate.ods")
    for y in range(2004, 2019):
        fetch(f"https://www.twse.com.tw/exchangeReport/TWT49U?response=json&startDate={y}0101&endDate={y}1231",
              TWSE / f"twt49u_{y}.json")
    print("除權息表完成", flush=True)
    for s in FRED:
        fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2003-12-01&coed=2026-09-30", RAW / f"fred_{s}.csv")
    print("FRED 完成", flush=True)
    mi = RAW / "twse_mi_index"
    mi.mkdir(exist_ok=True)
    for d in pd.bdate_range(*MI_RANGE):
        f = mi / f"{d:%Y%m%d}.json"
        if f.exists():
            continue
        url = f"https://www.twse.com.tw/exchangeReport/MI_INDEX?response=json&date={d:%Y%m%d}&type=0099P"
        tmp = Path(tempfile.gettempdir()) / "robo_mi_tmp.json"   # 暫存放 iCloud 外，避免同步產生「_tmp 2.json」副本
        fetch(url, tmp)
        full = json.loads(tmp.read_text())
        keep = {"stat": full.get("stat"), "date": full.get("date"), "tables": []}
        for t in full.get("tables", []):
            rows = [r for r in t.get("data", []) if str(r[0]).strip() in ("0050", "0056")]
            if rows:
                keep["tables"].append({"title": t.get("title"), "fields": t.get("fields"), "data": rows})
        f.write_text(json.dumps(keep, ensure_ascii=False))
        last_full = tmp.read_text()
    if "last_full" in locals():
        (mi / "_last_full.json").write_text(last_full)   # 只留最後一份完整原表當格式樣本
    print("MI_INDEX 完成", flush=True)
    for stock, first in TW_EARLY.items():
        for p in pd.period_range(first, "2018-12", freq="M"):
            ym = p.strftime("%Y%m")
            fetch(f"https://www.twse.com.tw/exchangeReport/STOCK_DAY?response=json&date={ym}01&stockNo={stock}",
                  TWSE / f"{stock}_{ym}.json")
        print("完成", stock, flush=True)
    out = RAW / "yahoo_日收盤.csv"
    if not out.exists():
        import yfinance as yf
        d = yf.download(list(YAHOO.values()), start=START, end=END, auto_adjust=True, progress=False)["Close"]
        d = d.rename(columns={v: k for k, v in YAHOO.items()})[list(YAHOO)]
        d.index.name = "Date"
        d.to_csv(out)
    print("Yahoo 完成", flush=True)
    (RAW / "下載日.txt").write_text(time.strftime("%Y-%m-%d") + "\n")


if __name__ == "__main__":
    main()
