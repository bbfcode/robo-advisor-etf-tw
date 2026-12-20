"""
下載 ETF 持股快照（MoneyDJ「全部持股」頁），更新 etf_holdings_snapshot.csv。

用途：穿透到個股（單一股票集中度燈號、ETF 之間的重疊）。00635U 是黃金期貨，沒有股票，不抓。
抓法和 2026-11 第一次建檔時相同：
    0050、0056：全部持股（只留股票，代碼是 4 位數字的台股）；
    00757：全部 10 檔；
    00646：S&P 500 有 500 多檔，只留和 00757 重疊的成分股（含 Alphabet 的 A、C 兩種股），算 ETF 之間的重疊用。
名稱：代碼在舊快照裡出現過就沿用舊名稱（網頁顯示不會變來變去），新代碼用 MoneyDJ 的名稱。
資料日期用各頁標示的「資料日期」：台股 ETF 每天公布，海外 ETF（00757）每月公布一次。

執行（在 02_我的程式碼 底下，需要網路）：/usr/bin/python3 研究模組/資料/下載ETF持股.py
"""
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robo_core import config  # noqa: E402

PAGES = {
    "0050": "https://www.moneydj.com/ETF/X/Basic/Basic0007B.xdjhtm?etfid=0050.TW",
    "0056": "https://www.moneydj.com/ETF/X/Basic/Basic0007B.xdjhtm?etfid=0056.TW",
    "00757": "https://www.moneydj.com/etf/x/basic/basic0007.xdjhtm?etfid=00757.tw",
    "00646": "https://www.moneydj.com/ETF/X/Basic/Basic0007B.xdjhtm?etfid=00646.TW",
}
ROW = re.compile(r"etfid=([^&']+)&back=[^']*'>([^<]+)</a></td><td class=\"col06\">([\d.]+)</td>")


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (robo-advisor-etf-tw holdings update)"})
    h = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    date = re.search(r"資料日期：(\d{4})/(\d{2})/(\d{2})", h)
    assert date, f"找不到資料日期：{url}"
    rows = [(c.split(".")[0], re.sub(r"\(.*\)$", "", n).strip(), float(w)) for c, n, w in ROW.findall(h)]
    assert rows, f"沒有解析到任何持股：{url}"
    return "-".join(date.groups()), rows


def main():
    old = pd.read_csv(config.HOLDINGS_FILE, encoding="utf-8-sig", dtype={"ETF": str, "代碼": str})
    old_name = old.drop_duplicates("代碼").set_index("代碼")["名稱"].to_dict()
    got = {e: fetch(u) for e, u in PAGES.items()}
    fang = {c for c, _, _ in got["00757"][1]}
    if "GOOGL" in fang:
        fang.add("GOOG")                                           # Alphabet 的 C 股，和 A 股是同一家公司
    out = []
    for e in ("0050", "0056", "00757", "00646"):
        date, rows = got[e]
        for c, n, w in rows:
            if e in ("0050", "0056") and not re.fullmatch(r"\d{4}", c):
                continue                                           # 只留台股股票（排除現金、期貨等）
            if e == "00646" and c not in fang:
                continue
            src = PAGES[e] + ("（只取與 00757 成分股相同的檔）" if e == "00646" else "")
            out.append([e, old_name.get(c, n), c, w, date, src])
    df = pd.DataFrame(out, columns=["ETF", "名稱", "代碼", "權重%", "資料日期", "來源"])
    df.to_csv(config.HOLDINGS_FILE, index=False, encoding="utf-8-sig", lineterminator="\r\n")   # 和第一次建檔相同用 CRLF
    print(df.groupby("ETF", sort=False).agg(檔數=("代碼", "size"), 權重合計=("權重%", "sum"), 資料日期=("資料日期", "first")))


if __name__ == "__main__":
    main()
