"""
把 robo_core 的結果匯出成獨立網頁（site/）用的 JSON。網頁只查表與畫圖；瀏覽器裡的公式只有兩個，都有測試和 Python 比對：
「配置」分頁的股票比例滑桿（風險平價，profile.js 的 rpAllocation ＝ 這裡匯出的 75 組配置），
「每月投入」分頁的下單股數（現金流式再平衡，profile.js 的 monthlyOrders ＝ rebalance.cashflow_orders）。
所有數字都算到價格資料的最後一天（config.DATA_FILE，更新價格.py 產生）。

    /usr/bin/python3 export_site.py

為什麼可以全部預先算好：A 只由「風險類型（3 種）」和「行為容忍度總分（6～30 的整數）」決定
（profiling.risk_aversion），所以所有可能的客戶只有 3 × 25 = 75 種。每一種都用和儀表板相同的
service.build_from_profile、rebalance.simulate、ledger.run、tco.summarize 算一次：

    site/data/meta.json          ETF 名稱與代表色、費用率與出處、問卷題目、示範客戶、紅綠燈門檻、資料期間、比較基準
    site/data/p/<類型>-<總分>.json  每一種輪廓的配置、紅綠燈（和配置有關的 3 項）、樣本外績效、真實帳本交易與淨值、TCO
    meta.json 的 rp              風險平價：股票內比例、股票部位波動、上線時預期 Sharpe（網頁的「風險程度」滑桿用同一個公式即時算配置）
    meta.json 的 prices          每檔最新官方收盤價（網頁依投入金額算要買幾股）
    meta.json 的 volmon          每檔 ETF 每日的 EWMA 波動（λ=0.94）與當下實際波動、2021 年以來的中位數（風險分頁的波動監測）
    meta.json 的 advisor         四位示範客戶的顧問總表與再平衡門檻比較（3／5／8／10 個百分點）
    meta.json 的 vs0050          全部買 0050 的同期間績效、台積電占 0050 的權重
    meta.json 的 ml、method_check  機器學習兩條線的特徵、選擇結果與判定；2010–2020 方法驗證（績效分頁「試過的方法」）
    p/*.json 的 hold              帳本最後一天的股數與定存（網頁用它算現在的市值與偏離）
    p/*.json 的 vs0050、rebal     同樣波動的 0050＋定存、逐年報酬；每週實際權重與再平衡事件；vol_years 每年實際波動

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
from robo_core import analytics, benchmark, config, ledger, market, optimize, profiling, rebalance, service, tco  # noqa: E402

SITE = Path(__file__).resolve().parent / "site"
# 資料新鮮度燈號的「今天」＝價格資料最後一天的隔天：結果只由資料決定，不隨執行日期改變
TODAY = str((pd.read_csv(config.DATA_FILE, usecols=[0], parse_dates=[0]).iloc[-1, 0] + pd.Timedelta(days=1)).date())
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
REPORT = config.FINAL_OUT / "0050對照與波動預測"          # 對照報告.py 的輸出


def ml_card():
    """績效分頁「試過的方法」的機器學習兩條線：預測什麼、用哪些特徵、模型選了哪些、照預先登記的規則判定的結果（ml_lines_report.py 的輸出）"""
    if not (ML_OUT / "轉正判定.json").exists():
        return None
    verdict = json.loads((ML_OUT / "轉正判定.json").read_text())
    feats = pd.read_csv(ML_OUT / "特徵說明.csv", encoding="utf-8-sig")
    out = {}
    for line, f_imp in (("報酬線", "報酬線_特徵重要度.csv"), ("風險線", "風險線_特徵重要度.csv")):
        imp = pd.read_csv(ML_OUT / f_imp, encoding="utf-8-sig").set_index("特徵")
        desc = (feats[feats["哪條線"] == line].set_index("特徵")["財經理由"].str.split("：").str[0]
                .str.replace(r"（[^）]*）", "", regex=True).str.strip())
        rank = ((imp["XGBoost_平均名次"] + imp["LightGBM_平均名次"]) / 2).sort_values()
        weight = (imp["XGBoost_平均重要度"] + imp["LightGBM_平均重要度"]) / 2          # 每個模型的重要度加總為 1
        v = verdict[line]
        out[line] = {
            "n_features": int(len(desc)),
            "top": [[f, desc.get(f, f), r(imp.loc[f, "Lasso_選中比例"], 3), r(weight[f], 4)] for f in rank.index[:6]],
            "lasso_any": bool((imp["Lasso_選中比例"] > 0).any()),
            "sharpe_ml": r(v["真實版平均Sharpe"], 4), "sharpe_d": r(v["方案D平均Sharpe"], 4),
            "cond": [bool(v["條件1_四位客戶Sharpe都不輸方案D"]), bool(v["條件2_四位客戶最大回撤都較小"]), bool(v["條件3_通過"])],
            "perm_p": r(v["條件3_置換檢定p值"], 4), "adopted": bool(v["轉正"]),
        }
    sig = pd.read_csv(ML_OUT / "報酬線_訊號品質.csv", encoding="utf-8-sig").set_index("模型")
    vq = pd.read_csv(ML_OUT / "風險線_預測品質.csv", encoding="utf-8-sig").set_index("模型")
    s = json.loads((ML_OUT / "摘要.json").read_text())["報酬線合併版"]
    out["報酬線"]["quality"] = {"rank_ic": r(s["平均每月Rank_IC"], 4), "t": r(s["Rank_IC的NW_t"], 3), "pos": r(s["Rank_IC為正的月份比例"], 3)}
    out["風險線"]["quality"] = {"r2_vs_naive": r(vq.loc["合併版（正式）", "相對naive的R2"], 4), "corr": r(vq.loc["合併版（正式）", "相關係數"], 4),
                              "corr_naive": r(vq.loc["下個月＝本月（naive 對照）", "相關係數"], 4)}
    etfs = [c for c in NAMES if c != "定存"]
    pv = pd.read_csv(ML_OUT / "風險線_預測波動.csv", encoding="utf-8-sig").dropna()          # 最後一個月還沒有實際值，不畫
    out["風險線"]["track"] = [[x["月底"][:7], r(np.mean([x[f"預測_{c}"] for c in etfs]), 4), r(np.mean([x[f"實際_{c}"] for c in etfs]), 4)]
                             for _, x in pv.iterrows()]                                  # 5 檔平均：月底時預測的下個月波動、後來實際的波動
    ic = pd.read_csv(ML_OUT / "報酬線_每月RankIC.csv", encoding="utf-8-sig")
    ic = ic["合併版（正式）"].groupby(ic["月底"].str[:4]).mean()
    out["報酬線"]["ic_years"] = [[y, r(v, 4)] for y, v in ic.items()]                      # 每年平均的每月排名相關（1＝全猜對、0＝亂猜、−1＝全猜反）
    out["models"] = [m for m in sig.index if "合併" not in m]
    f = ML_OUT / "和現在的方法比.csv"                                       # ml_vs_now.py：同一個機器人，只差有沒有加機器學習
    if f.exists():
        t = pd.read_csv(f, encoding="utf-8-sig")
        out["now"] = {"period": [t["起"].iloc[0], t["迄"].iloc[0]], "months": int(t["總月數"].iloc[0]),
                      "brake_months": int(t["減碼月數"].max()),
                      "rows": [[c, {k: [int(g.loc[n, "100萬變成"]), r(g.loc[n, "Sharpe"], 4), r(g.loc[n, "最大回撤"], 4)]
                                    for k, n in (("now", "現在的方法"), ("brake", "加上踩煞車"), ("tilt", "加上挑強弱"),
                                                 ("monthly", "對照：每月調整、不用機器學習"))}]
                               for c, g in ((c, g.set_index("做法")) for c, g in t.groupby("客戶", sort=False))]}
        b = pd.read_csv(ML_OUT / "踩煞車逐月.csv", encoding="utf-8-sig")
        b = b[b["客戶"] == "林同學"].reset_index(drop=True)
        i = int((b["加上踩煞車"] - b["現在的方法"]).idxmin())                   # 少賺最多的那個月，和它的前一個月
        out["now"]["example"] = [[b.loc[j, "月份"], r(b.loc[j, "現在的方法"], 4), r(b.loc[j, "加上踩煞車"], 4)] for j in (i - 1, i)]
    return out


def method_check_meta():
    """2010–2020 方法驗證（對照報告.py；選方法時沒用到的資料）：股票部位各方法的年化報酬、波動、Sharpe、最大回撤"""
    f = REPORT / "方法驗證_股票部位.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f, encoding="utf-8-sig")
    return [[x["期間"].split("（")[0], x["方法"], r(x["年化報酬"], 4), r(x["年化波動"], 4), r(x["Sharpe"], 4), r(x["最大回撤"], 4)]
            for _, x in t.iterrows()]


def one(md, final, tol, closes, divs):
    rec = service.build_from_profile(profile_for(final, tol), config.DEFAULT_METHOD, md=md,
                                     today=pd.Timestamp(TODAY).date(), with_rebalance=False)
    sim = rebalance.simulate(md.returns, rec["targets"], POLICY, band=BAND, cost=COST)
    book = ledger.run(sim, list(rec["targets"].columns), closes, divs, nav0=NAV0)
    oos = rec["oos"].set_index("方案")
    nav = book["daily"]["淨值"]
    tr = book["trades"]
    dD = rec["oos_daily"][config.DEFAULT_METHOD]
    r0050 = md.returns["0050.TW"].loc[dD.index]
    cmp = benchmark.compare(dD, r0050).set_index("做法")
    mix = cmp.loc["同樣波動的 0050＋定存"]
    mix_d = benchmark.same_risk_mix(r0050, cmp.loc["機器人", "年化波動"])[0]
    mix_nav = pd.concat([pd.Series([NAV0], index=[nav.index[0]]), NAV0 * (1 + mix_d).cumprod()])
    wk = pd.Series(mix_nav.index, index=mix_nav.index).groupby(mix_nav.index.to_period("W")).max()
    mix_nav = mix_nav.loc[sorted(set(wk) | {mix_nav.index[0]})]
    yr = benchmark.yearly({"you": dD, "0050": r0050})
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
        "vs0050": {"mix_w": r(mix["0050比例"], 4), "mix": {k: r(mix[k]) for k in ("年化報酬", "年化波動", "Sharpe", "最大回撤")},
                   "years": [[int(y), r(a), r(b)] for y, a, b in zip(yr.index, yr["you"], yr["0050"])],
                   "nav": [[d.strftime("%Y-%m-%d"), r(v, 0)] for d, v in mix_nav.items()]},
        "rebal": rebal_view(book, tr, rec["targets"], sim),
        "vol_years": [[int(y), r(v, 4)] for y, v in (dD.groupby(dD.index.year).std() * np.sqrt(config.TRADING_DAYS)).items()],
        "hold": hold_view(book),
    }


def hold_view(book):
    """帳本最後一天的持股與定存（網頁用最新收盤價算「今天的市值」與偏離；假設之後不再交易）"""
    last = book["daily"].iloc[-1]
    return {"date": book["daily"].index[-1].strftime("%Y-%m-%d"), "shares": [int(last[f"{c}_股數"]) for c in config.SHORT],
            "cash": r(last["現金與定存"], 2), "nav": r(last["淨值"], 2)}


def rebal_view(book, tr, targets, sim):
    """再平衡畫面：每週最後一個交易日的實際權重（再加上每個交易日與它的前一天，讓調整前後看得到），以及每次調整的原因"""
    daily = book["daily"]
    codes = config.SHORT
    w = daily[[f"{c}_市值" for c in codes]].div(daily["淨值"], axis=0)
    w.columns = codes
    days = pd.DatetimeIndex(daily.index)
    trade_days = pd.DatetimeIndex(sorted(set(pd.to_datetime(tr.loc[tr["買賣"] != "股利", "日期"]))))
    weekly = pd.Series(days, index=days).groupby(days.to_period("W")).max()
    before = [days[days.get_loc(d) - 1] for d in trade_days if days.get_loc(d) > 0]
    keep = days[days.isin(set(weekly) | set(trade_days) | set(before))]
    ev = []
    for d, g in tr[tr["買賣"] != "股利"].groupby("日期"):
        why = g["原因"].iloc[0]
        kind = "init" if why == "初始建倉" else "annual" if "年度" in why else "band"
        ev.append([str(d)[:10], kind, why])
    return {"dates": [d.strftime("%Y-%m-%d") for d in keep],
            "w": [[r(x, 4) for x in row] for row in w.loc[keep].values],
            "events": ev, "band": BAND,
            "n_band": sum(e[1] == "band" for e in ev), "n_annual": sum(e[1] == "annual" for e in ev),
            "turnover": r(rebalance.turnover_summary(sim, COST)["單邊週轉率（年）"], 4)}


def meta(md, closes):
    ratios, table = tco.expense_ratios()
    nav0050 = NAV0 * (1 + md.returns["0050.TW"].loc["2021-01-01":]).cumprod()
    first = closes.index[closes.index.get_loc(nav0050.index[0]) - 1]
    nav0050 = pd.concat([pd.Series([NAV0], index=[first]), nav0050])
    return {
        "today": TODAY, "price_asof": str(md.returns.index[-1].date()),
        "history_from": str(md.returns.index[0].date()),
        "default_method": config.DEFAULT_METHOD, "model_version": config.MODEL_VERSION,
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
        "rp": rp_meta(md),
        "prices": {c: [closes.index[-1].strftime("%Y-%m-%d"), r(closes[c].iloc[-1], 2)] for c in config.SHORT},
        "volmon": volmon_meta(),
        "advisor": advisor_meta(md, closes),
        "vs0050": vs0050_meta(md),
        "ml": ml_card(),
        "method_check": method_check_meta(),
    }


def rp_meta(md):
    """風險平價的即時公式：股票比例 s = min(1, SR ÷ (A·σp))，股票內比例 = w；網頁滑桿用它，test_site_parity 檢查和 p/*.json 一致。corr 是同一個 Σ 換成的相關係數（配置分頁「為什麼是這 5 檔」）"""
    w = optimize.risk_parity(market.bayes_stein(md)[0])
    return {"w": [r(x, 8) for x in w], "sigma": r(float(np.sqrt(w @ md.Sigma @ w)), 8),
            "vols": [r(x, 6) for x in np.sqrt(np.diag(md.Sigma))],
            "corr": [[r(x, 3) for x in row] for row in (md.Sigma / np.outer(np.sqrt(np.diag(md.Sigma)), np.sqrt(np.diag(md.Sigma))))],
            "sr0": r(optimize.launch_sharpe(md.returns), 8), "launch_year": config.LAUNCH_YEAR, "rf": config.RF}


def volmon_meta():
    """風險分頁的波動監測：只用目前的方法（EWMA λ=0.94，每天更新），和當下實際波動（前後各 10 個交易日）比"""
    f = REPORT / "每日波動預測.csv"
    if not f.exists():
        return None
    dv = pd.read_csv(f, encoding="utf-8-sig", index_col=0).dropna(how="all")
    out = {"dates": list(dv.index), "series": {}, "now": {}, "typical": {}}
    for c in config.SHORT:
        e = dv[f"{c}_EWMA每日更新"]
        out["series"][c] = {"ewma": [r(x, 3) for x in e], "real": [r(x, 3) for x in dv[f"{c}_當下實際"]]}
        out["now"][c] = r(e.dropna().iloc[-1], 4)
        out["typical"][c] = r(e.median(), 4)
    return out


ADVISOR_BANDS = (0.03, 0.05, 0.08, 0.10)


def advisor_meta(md, closes):
    """顧問分頁：四位示範客戶各自的現況，以及再平衡門檻改成 3／5／8／10 個百分點時的結果（權重回測、單邊成本 10 bps）"""
    rows = []
    for full, ans in profiling.SIM_INVESTORS.items():
        prof = profiling.profile_with_A(ans)
        rec = service.build_from_profile(prof, config.DEFAULT_METHOD, md=md, today=pd.Timestamp(TODAY).date(), with_rebalance=False)
        bands = []
        for b in ADVISOR_BANDS:
            sim = rebalance.simulate(md.returns, rec["targets"], POLICY, band=b, cost=COST)
            m = analytics.metrics(sim["daily"], config.RF)
            ts = rebalance.turnover_summary(sim, COST)
            bands.append({"band": b, "n": int(sim["n_trades"]), "turnover": r(ts["單邊週轉率（年）"], 4),
                          "ret": r(m["年化報酬"]), "vol": r(m["年化波動"]), "sharpe": r(m["Sharpe"], 4), "mdd": r(m["最大回撤"]),
                          "max_drift": r(sim["max_drift"], 4)})
        rows.append({"name": full, "type": prof["type"], "A": r(prof["A"], 4), "key": f"{prof['final']}-{prof['tol_total']}",
                     "overall": rec["overall"], "lights": rec["lights"], "bands": bands})
    return rows


def vs0050_meta(md):
    """全部買 0050 的同期間績效、台積電連動與目前權重、0050 長期紀錄（後兩項來自對照報告.py）"""
    r0050 = md.returns["0050.TW"].loc[str(service.FIRST_TEST_YEAR):]
    snap = pd.read_csv(analytics.HOLDINGS_FILE, encoding="utf-8-sig", dtype={"ETF": str, "代碼": str})
    tsmc = snap[(snap["ETF"] == "0050") & (snap["代碼"] == "2330")].iloc[0]
    out = {"buyhold": {k: r(v) for k, v in analytics.metrics(r0050, config.RF).items()},
           "tsmc_weight": r(tsmc["權重%"] / 100, 4), "tsmc_weight_date": str(tsmc["資料日期"])}
    if (REPORT / "台積電連動.csv").exists():
        link = pd.read_csv(REPORT / "台積電連動.csv", encoding="utf-8-sig")
        out["tsmc"] = [[int(x["年"]), r(x["斜率β"], 3), r(x["R2"], 3), r(x["0050年化波動"], 3), r(x["台積電年化波動"], 3)]
                       for _, x in link.iterrows()]
        s = json.loads((REPORT / "摘要.json").read_text(encoding="utf-8"))["0050長期"]
        out["long"] = {"from": s["起日"], "mdd": r(s["最大回撤"], 4), "peak": s["高點日"], "trough": s["低點日"],
                       "y2008": r(s["每年報酬"]["2008"], 4)}
    return out


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    md = market.load_market()
    closes, divs = ledger.official_closes(), ledger.dividends()
    dump(meta(md, closes), SITE / "data" / "meta.json")
    for final in (1, 2, 3):
        for tol in range(6, 31):
            dump(one(md, final, tol, closes, divs), SITE / "data" / "p" / f"{final}-{tol}.json")   # 75 個檔名固定，每次全部覆寫
    shutil.copyfile(Path(__file__).resolve().parent / "作業一_投資人風險輪廓問卷" / "scoring.js", SITE / "js" / "scoring.js")
    print("已輸出到", SITE / "data")


if __name__ == "__main__":
    main()
