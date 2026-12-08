"""
把 robo_core 的結果匯出成獨立網頁（site/）用的 JSON。網頁本身不做任何金融計算，只查表與畫圖。

    /usr/bin/python3 export_site.py

為什麼可以全部預先算好：A 只由「風險類型（3 種）」和「行為容忍度總分（6～30 的整數）」決定
（profiling.risk_aversion），所以所有可能的客戶只有 3 × 25 = 75 種。每一種都用和儀表板相同的
service.build_from_profile、rebalance.simulate、ledger.run、tco.summarize 算一次：

    site/data/meta.json          ETF 名稱與代表色、費用率與出處、問卷題目、示範客戶、紅綠燈門檻、資料期間、比較基準
    site/data/p/<類型>-<總分>.json  每一種輪廓的配置、紅綠燈（和配置有關的 3 項）、樣本外績效、真實帳本交易與淨值、TCO
    site/data/ml.json            ML 風險線的「天氣預報」（只有 ml_lines_report.py 的輸出存在時才產生；網頁沒有這個檔就不顯示天氣區）

問卷計分在瀏覽器做（site/js/scoring.js 是作業一的同一份檔案），tests/test_site_parity.py 用 Node 比對瀏覽器與 Python。
輸出不含執行時間，同樣的程式與資料重跑，檔案逐位元相同。
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robo_core import config, ledger, market, profiling, rebalance, service, tco  # noqa: E402

SITE = Path(__file__).resolve().parent / "site"
TODAY = "2026-10-01"                                  # 和 run_backtest 相同：資料截止日的隔天，結果不隨執行日期改變
NAMES = {"0050": "台灣 50", "0056": "高股息", "00646": "美國 S&P 500", "00635U": "黃金期貨", "00757": "美國科技 FANG+", "定存": "定存"}
COLORS = config.ASSET_COLORS
POLICY, BAND, COST, NAV0 = "band", 0.05, 0.001, 1_000_000.0


def r(x, n=6):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def profile_for(final, tol):
    p = {"final": final, "type": config.TYPE_NAME[final], "tol_total": tol,
         "red_flag": False, "low_tol_warning": False, "overconfidence": 0.0}       # 問卷一致性那一燈由瀏覽器依實際作答判斷
    p["A"] = profiling.risk_aversion(final, tol)
    return p


ML_OUT = config.FINAL_OUT / "ML兩條線"


def ml_forecast(md):
    """讀 ML 風險線的輸出；沒有就回傳 None（網頁不顯示天氣區）"""
    f = ML_OUT / "風險線_預測波動.csv"
    if not (f.exists() and (ML_OUT / "轉正判定.json").exists()):
        return None
    fc = pd.read_csv(f, encoding="utf-8-sig", index_col=0)
    last = fc.index[-1]
    assert fc.filter(like="實際_").loc[last].isna().all(), "最後一列應該是還沒發生的下個月"
    assert pd.Timestamp(last) == md.returns.index[-1], f"預測月底 {last} ≠ 價格資料最後一天"
    return {"asof": last, "fc": fc, "D": fc.filter(like="預測_").loc[last].values,
            "R": md.returns.iloc[-config.TRADING_DAYS:].corr().values}


def weather_k(rec, wx, md):
    """網頁上這個輪廓「今天的配置」下個月的風險線比例 k（和 ml_lines.risk_targets 同一個公式）：
    σ* 用算出這組配置的同一個 Σ（全部資料），σ̂ 用預測波動與近 252 日相關係數"""
    from robo_core import ml_lines
    wr = np.asarray(rec["alloc"]["w6"][:-1], float)
    return ml_lines.risk_scale(wr, md.Sigma, wx["D"], wx["R"])


def ml_meta(wx):
    v = json.loads((ML_OUT / "轉正判定.json").read_text())
    vq = pd.read_csv(ML_OUT / "風險線_預測品質.csv", encoding="utf-8-sig").set_index("模型")
    rv = pd.read_csv(ML_OUT / "風險線_各模型客戶表現.csv", encoding="utf-8-sig").set_index("風險預測")
    fc, last = wx["fc"], wx["asof"]
    nxt = (pd.Timestamp(last) + pd.offsets.MonthBegin(1)).strftime("%Y-%m")
    codes = config.SHORT
    return {
        "asof": last, "month": nxt,
        "forecast": {c: r(fc.loc[last, f"預測_{c}"], 4) for c in codes},
        "last_actual": {c: r(fc[f"實際_{c}"].dropna().iloc[-1], 4) for c in codes},
        "last_actual_month": (pd.Timestamp(fc[f"實際_{codes[0]}"].dropna().index[-1]) + pd.offsets.MonthBegin(1)).strftime("%Y-%m"),
        "median_actual": {c: r(fc[f"實際_{c}"].median(), 4) for c in codes},
        "track_0050": [[d, r(a, 4), r(b, 4)] for d, a, b in zip(fc.index, fc["預測_0050"], fc["實際_0050"])],
        "adopted": bool(v["風險線"]["轉正"]),
        "sharpe_ml": r(v["風險線"]["真實版平均Sharpe"], 4), "sharpe_d": r(v["風險線"]["方案D平均Sharpe"], 4),
        "perm_p": r(v["風險線"]["條件3_置換檢定p值"], 4),
        "r2_vs_naive": r(vq.loc["合併版（正式）", "相對naive的R2"], 4),
        "corr": r(vq.loc["合併版（正式）", "相關係數"], 4),
        "sharpe_naive": r(rv.loc["下個月＝本月（naive 對照）", "4位客戶平均Sharpe"], 4),
    }


def one(md, final, tol, closes, divs, wx=None):
    rec = service.build_from_profile(profile_for(final, tol), config.DEFAULT_METHOD, md=md,
                                     today=pd.Timestamp(TODAY).date(), with_rebalance=False)
    sim = rebalance.simulate(md.returns, rec["targets"], POLICY, band=BAND, cost=COST)
    book = ledger.run(sim, list(rec["targets"].columns), closes, divs, nav0=NAV0)
    oos = rec["oos"].set_index("方案")
    nav = book["daily"]["淨值"]
    tr = book["trades"]
    return {
        "type": final, "tol": tol, "A": r(rec["profile"]["A"], 4),
        "weights": [r(w) for w in rec["alloc"]["w6"]],
        "expected_return": r(rec["alloc"]["er"]), "expected_vol": r(rec["alloc"]["vol"]),
        "risk_share": [r(x) for x in rec["risk"]["rw"]],
        "lookthrough": [[n, r(v)] for n, v in rec["lookthrough"][:5]],
        "lights": [x for x in rec["lights"] if x["項目"] in ("單一股票集中度", "ETF 風險集中度", "壓力承受度")],
        "oos": {m: {k: r(oos.loc[m, k]) for k in ("年化報酬", "年化波動", "Sharpe", "最大回撤", "累積報酬")} for m in oos.index},
        "targets": {str(d.year if hasattr(d, "year") else d): [r(w) for w in row] for d, row in rec["targets"].iterrows()},
        "trades": [[t.日期, t.標的, t.買賣, r(t.成交價, 4), int(t.股數), r(t.金額, 2), r(t.手續費, 0), r(t.交易稅, 0), t.原因]
                   for t in tr.itertuples()],
        "nav": [[d.strftime("%Y-%m-%d"), r(v, 0)] for d, v in nav.items()],
        "reconcile": {k: r(v) if isinstance(v, float) else v for k, v in ledger.reconcile(book, sim, NAV0).items()},
        "tco": {k: r(v, 2) for k, v in tco.summarize(book).items()},
        **({"weather_k": r(weather_k(rec, wx, md), 4)} if wx else {}),
    }


def meta(md, closes):
    ratios, table = tco.expense_ratios()
    nav0050 = NAV0 * (1 + md.returns["0050.TW"].loc["2021-01-01":]).cumprod()
    first = closes.index[closes.index.get_loc(nav0050.index[0]) - 1]
    nav0050 = pd.concat([pd.Series([NAV0], index=[first]), nav0050])
    return {
        "today": TODAY, "price_asof": str(md.returns.index[-1].date()),
        "holdings_asof": [str(d) for d in service.analytics.holdings_dates()],
        "oos_period": [str(nav0050.index[0].date()), str(md.returns.index[-1].date())],   # 起日＝建倉日（第一個報酬日的前一個交易日）
        "oos_first_return": str(nav0050.index[1].date()),
        "assets": [{"code": c, "name": NAMES[c], "color": COLORS[c],
                    "expense": r(ratios.get(c, 0.0)),
                    "expense_kind": (table.set_index("簡稱").loc[c, "資料性質"] if c in ratios else "無費用"),
                    "expense_source": (table.set_index("簡稱").loc[c, "來源"] if c in ratios else "")}
                   for c in config.SHORT + ["定存"]],
        "rf": config.RF, "policy": {"rule": POLICY, "band": BAND, "cost_backtest": COST, "nav0": NAV0,
                                     "fee_rate": ledger.FEE_RATE, "fee_min": ledger.FEE_MIN, "tax_etf": ledger.TAX_ETF},
        "a_bands": {str(k): v for k, v in config.A_BANDS.items()},
        "lights": {"資料新鮮度（天）": config.LIGHTS["資料新鮮度（天）"]},
        "questions": [{"key": k, "text": t, "options": None if o is None else [[lab, v] for lab, v in o]}
                      for k, t, o in profiling.QUESTIONS],
        "demo": {name: ans for name, ans in profiling.SIM_INVESTORS.items()},
        "benchmark_0050": [[d.strftime("%Y-%m-%d"), r(v, 0)] for d, v in nav0050.items()],
    }


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    md = market.load_market()
    closes, divs = ledger.official_closes(), ledger.dividends()
    dump(meta(md, closes), SITE / "data" / "meta.json")
    wx = ml_forecast(md)
    if wx:
        dump(ml_meta(wx), SITE / "data" / "ml.json")
    for final in (1, 2, 3):
        for tol in range(6, 31):
            dump(one(md, final, tol, closes, divs, wx), SITE / "data" / "p" / f"{final}-{tol}.json")   # 75 個檔名固定，每次全部覆寫
    shutil.copyfile(Path(__file__).resolve().parent / "作業一_投資人風險輪廓問卷" / "scoring.js", SITE / "js" / "scoring.js")
    print("已輸出到", SITE / "data")


if __name__ == "__main__":
    main()
