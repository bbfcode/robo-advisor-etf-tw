"""
ML 訓練教材：把 5 檔 ETF 的歷史往前延伸到 2004 年（只用來訓練模型，回測與投資只用已驗證價格檔）。

延伸方式（預先登記 §2 與變更紀錄）
    0050、0056：證交所官方每日收盤價（2004-02-11～2009：MI_INDEX 每日收盤行情；2010 起：STOCK_DAY）
                ＋除權除息表（TWT49U）自己算調整後報酬，
                除息日 r = (1 + r_原始) × P_前 ÷ (P_前 − 股利) − 1（和驗證已驗證檔用的公式相同）。
    00646 ← SPY、00635U ← GLD、00757 ← QQQ：Yahoo 調整後收盤 × 美元兌台幣，換成台幣報酬。
    接合點：已驗證檔第一天 2018-12-06。之前用延伸資料，之後完全用已驗證檔。

市場線索來源：FRED 官方序列（DEXTAUS 匯率、DGS10 殖利率、VIXCLS）。Yahoo 的 TWD=X 有錯價（2011-10-25 報 1.80、
    246 天單日變動超過 2% 且多數隔天反轉），所以不用。

時間對齊（不偷看）
    臺股 13:30 收盤時，美股當天還沒開盤；所以臺股第 d 天只能用到美國「d 之前」最後一個收盤。
    代理資料與市場線索（VIX、美債殖利率、匯率）一律用嚴格早於 d 的值。00646 等 ETF 本身也是在臺北時間
    交易、反映前一晚的美股收盤，所以這樣對齊和真實 ETF 一致。

交易日曆：2018-12-06 以前用證交所 0050 有成交的日子，之後用已驗證檔的交易日（已逐日對過證交所）。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

ML_DIR = config.CODE_DIR / "研究模組/資料/ML訓練資料"
RAW = ML_DIR / "原始"
OUT_RETURNS = ML_DIR / "日報酬_延伸.csv"
OUT_MACRO = ML_DIR / "市場線索_日.csv"
OUT_RATE = ML_DIR / "定存利率_月.csv"
OUT_INFO = ML_DIR / "延伸資料說明.json"

SPLICE = pd.Timestamp("2018-12-06")
TW_EARLY = ("0050", "0056")
PROXY = {"00646.TW": "SPY", "00635U.TW": "GLD", "00757.TW": "QQQ"}
MACRO = ("VIX", "US10Y", "USDTWD")
FRED_ID = {"VIX": "VIXCLS", "US10Y": "DGS10", "USDTWD": "DEXTAUS"}


# ---------------------------------------------------------------- 證交所原始檔
def _roc_date(s):
    """'93/01/02'、'107/07/23'、'93年07月23日'、'107年07月23日' → Timestamp"""
    y, m, d = map(int, re.findall(r"\d+", s)[:3])
    return pd.Timestamp(y + 1911, m, d)


def twse_closes(stock, raw=RAW):
    """證交所每日收盤價：2009 年以前 MI_INDEX（每日收盤行情）、2010 起 STOCK_DAY（沒有成交、收盤顯示 -- 的日子略過）"""
    px = {}
    for f in sorted((raw / "twse_mi_index").glob("2*.json")):
        for t in json.loads(f.read_text()).get("tables", []):
            col = t["fields"].index("收盤價")
            for r in t["data"]:
                if str(r[0]).strip() == stock:
                    try:
                        px[pd.Timestamp(f.stem)] = float(str(r[col]).replace(",", ""))
                    except ValueError:
                        pass
    for f in sorted((raw / "twse").glob(f"{stock}_*.json")):
        for r in json.loads(f.read_text()).get("data", []):
            try:
                px[_roc_date(r[0])] = float(r[6].replace(",", ""))
            except ValueError:
                pass
    return pd.Series(px).sort_index()


def twse_dividends(stock, raw=RAW):
    """證交所 TWT49U：{除息日: (除息前收盤, 股利)}，只取「息」（ETF 沒有配股）"""
    out = {}
    for f in sorted((raw / "twse").glob("twt49u_*.json")):
        d = json.loads(f.read_text())
        col = {k: i for i, k in enumerate(d.get("fields", []))}      # 欄位順序各年不同（2005 年多了「權值」「息值」），用名稱取
        for r in d.get("data", []):
            if str(r[col["股票代號"]]).strip() == stock:
                kind = str(r[col["權/息"]]).strip()
                assert kind == "息", f"{stock} {r[0]} 不是除息：{kind}"
                out[_roc_date(r[col["資料日期"]])] = (float(str(r[col["除權息前收盤價"]]).replace(",", "")),
                                                    float(str(r[col["權值+息值"]]).replace(",", "")))
    return out


def adjusted_returns(closes, dividends):
    """原始收盤 → 調整後日報酬；除息日加回股利。檢查：除息前收盤要等於前一天的收盤。"""
    r = closes.pct_change()
    for d, (prev, div) in dividends.items():
        if d not in r.index or d <= closes.index[0]:
            continue
        i = closes.index.get_loc(d)
        p0 = closes.iloc[i - 1]
        assert abs(p0 - prev) < 1e-6, f"{d.date()} 除息前收盤 {prev} ≠ 前一日收盤 {p0}"
        r.loc[d] = (1 + r.loc[d]) * prev / (prev - div) - 1
    return r.iloc[1:]


# ---------------------------------------------------------------- Yahoo 與央行
def yahoo(raw=RAW):
    return pd.read_csv(raw / "yahoo_日收盤.csv", index_col=0, parse_dates=True)


def fred(name, raw=RAW):
    """FRED 下載的 CSV（假日為空值）→ Series"""
    d = pd.read_csv(raw / f"fred_{FRED_ID[name]}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(d, errors="coerce").dropna()


def asof_before(series, days):
    """每個 d 取「嚴格早於 d」的最後一個值（美國收盤比臺股收盤晚，當天的還不能用）"""
    s = series.dropna()
    pos = s.index.searchsorted(days, side="left") - 1
    vals = np.where(pos >= 0, s.values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=days)


def deposit_rate(raw=RAW):
    """中央銀行 a13rate.ods → 臺灣銀行一年期定期存款「固定」利率（年利率，小數），index = 月"""
    import zipfile
    import xml.etree.ElementTree as ET
    T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    O = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
    x = ET.fromstring(zipfile.ZipFile(raw / "a13rate.ods").read("content.xml"))
    sheet = next(x.iter(T + "table"))
    assert sheet.get(T + "name") == "台銀"
    rows = []
    for r in sheet.iter(T + "table-row"):
        cells = []
        for c in list(r):
            rep = int(c.get(T + "number-columns-repeated", "1"))
            cells += [c.get(O + "value") or "".join(c.itertext()).strip()] * min(rep, 30)
        rows.append(cells)
    # 表頭：第 3 列是期別（一年期在第 13 欄），第 4 列是固定／機動
    head = next(i for i, r in enumerate(rows) if "一年期" in r)
    assert rows[head][13] == "一年期" and rows[head + 1][13] == "固定" and "定存利率" in rows[head - 1]
    out = {}
    for r in rows:
        if r and re.fullmatch(r"\d{5}", r[0] or ""):
            y, m = int(r[0][:3]) + 1911, int(r[0][3:])
            out[pd.Period(f"{y}-{m:02d}", "M")] = float(r[13]) / 100
    return pd.Series(out).sort_index()


def yahoo_check(early, yh):
    """資料品質紀錄：證交所算出的 0050／0056 日報酬和 Yahoo 調整後收盤的差距（只記錄，不用 Yahoo）"""
    out = {}
    for s in TW_EARLY:
        ours = early[f"{s}.TW"].dropna()
        y = yh[f"{s}_yahoo"].pct_change(fill_method=None).reindex(ours.index)
        d = (ours - y).abs()
        out[s] = {"比對天數": int(y.notna().sum()), "Yahoo缺": int(y.isna().sum()),
                  "差距>0.5%天數": int((d > 0.005).sum()), "差距>2%天數": int((d > 0.02).sum())}
    return out


# ---------------------------------------------------------------- 組合
def build(raw=RAW, verified=None):
    """回傳 (日報酬_延伸, 市場線索_日, 定存利率_月, 說明 dict)。不連網、結果只由原始檔決定。"""
    ver = pd.read_csv(config.VERIFIED_FILE if verified is None else verified, index_col=0, parse_dates=True)
    assert ver.index[0] == SPLICE
    tw = {s: twse_closes(s, raw) for s in TW_EARLY}
    cal_early = tw["0050"].index[(tw["0050"].index <= SPLICE)]
    gap = cal_early.to_series().diff().max()
    assert gap <= pd.Timedelta(days=15), f"證交所資料有 {gap.days} 天的空洞（下載不完整？春節休市最多約 9 天）"
    early = pd.DataFrame(index=cal_early[1:])
    for s in TW_EARLY:
        r = adjusted_returns(tw[s].loc[:SPLICE], twse_dividends(s, raw))
        early[f"{s}.TW"] = r.reindex(early.index)       # 0056 上市前為 NaN
    yh = yahoo(raw)
    usd = asof_before(fred("USDTWD", raw), cal_early)
    for etf, px in PROXY.items():
        twd = asof_before(yh[px], cal_early) * usd
        early[etf] = (twd / twd.shift(1) - 1).reindex(early.index)
    early = early[ver.columns]
    late = ver.pct_change().iloc[1:]
    rets = pd.concat([early, late])
    assert rets.index.is_monotonic_increasing and not rets.index.duplicated().any()
    # 已驗證區間必須和已驗證檔完全相同（接合不能動到已驗證資料）
    assert np.array_equal(rets.loc[late.index].values, late.values)

    days = rets.index
    macro = pd.DataFrame({m: asof_before(fred(m, raw), days) for m in MACRO})
    rate = deposit_rate(raw)
    info = dict(
        接合日=str(SPLICE.date()),
        交易日曆="2018-12-06 以前：證交所 0050 有成交的日子；之後：已驗證價格檔",
        延伸來源={"0050.TW": "證交所 STOCK_DAY＋TWT49U", "0056.TW": "證交所 STOCK_DAY＋TWT49U（2007-12 上市）",
               **{k: f"Yahoo {v} 調整後收盤 × 美元兌台幣（嚴格早於當日）" for k, v in PROXY.items()}},
        市場線索={"VIX": "FRED VIXCLS（Cboe）", "US10Y": "FRED DGS10（美國 10 年期公債殖利率，%）",
              "USDTWD": "FRED DEXTAUS（Fed H.10，1 美元兌台幣）", "定存": "中央銀行 a13rate.ods 臺灣銀行一年期定存固定利率"},
        Yahoo交叉比對=yahoo_check(early, yh),
        起日={c: str(rets[c].first_valid_index().date()) for c in rets.columns},
        日數=int(len(rets)),
    )
    return rets, macro, rate, info


def save(raw=RAW):
    rets, macro, rate, info = build(raw)
    rets.to_csv(OUT_RETURNS)
    macro.to_csv(OUT_MACRO)
    rate.rename("一年期定存").to_frame().rename_axis("月").to_csv(OUT_RATE)
    OUT_INFO.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    return rets, macro, rate, info


def load():
    """讀建好的延伸資料（回測時用；不連網）。回傳 (日報酬, 市場線索, 定存月利率 Series[Period])"""
    rets = pd.read_csv(OUT_RETURNS, index_col=0, parse_dates=True)
    macro = pd.read_csv(OUT_MACRO, index_col=0, parse_dates=True)
    rate = pd.read_csv(OUT_RATE, index_col=0)["一年期定存"]
    rate.index = pd.PeriodIndex(rate.index, freq="M")
    return rets, macro, rate
