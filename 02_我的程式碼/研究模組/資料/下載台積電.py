"""
下載台積電（2330）證交所官方每日收盤價，2018-12 到這個月（和 ETF 價格檔同一段期間；這個月與上個月每次重抓，才拿得到最新幾天）。

用途：驗證「0050 的波動在 2023 年後變大，是因為台積電權重變高」（說明書第 6 章、網頁「跟 0050 比」）。
只下載、不改任何既有資料：存到「台積電原始/」，不放進「證交所原始/」（那個資料夾的指紋寫在 manifest，
放進去會讓已發表的結果比對不過）。除息用「證交所原始/」已有的 twt49u_*.json（證交所 TWT49U，已含 2330）。

用法：/usr/bin/python3 下載台積電.py
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent / "台積電原始"
STOCK = "2330"


def fetch(url, path, force=False):
    if path.exists() and not force:
        return
    for k in range(6):
        try:
            txt = urllib.request.urlopen(url, timeout=30).read()
            d = json.loads(txt)
            assert d.get("stat") == "OK", d.get("stat")
            path.write_bytes(txt)
            time.sleep(4)
            return
        except Exception as e:  # 證交所限流（502）或暫時斷線：退避重試
            print("  重試", k + 1, url, type(e).__name__, flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}")


def main():
    now = pd.Timestamp.today().to_period("M")
    for p in pd.period_range("2018-12", now, freq="M"):
        ym = p.strftime("%Y%m")
        fetch(f"https://www.twse.com.tw/exchangeReport/STOCK_DAY?response=json&date={ym}01&stockNo={STOCK}",
              RAW / f"{STOCK}_{ym}.json", force=p >= now - 1)
    print("完成", STOCK, flush=True)


if __name__ == "__main__":
    main()
