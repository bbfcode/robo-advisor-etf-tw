"""
ML 兩條線的完整報告（設計與轉正規則：docs/預先登記_ML兩條線.md）。

執行：/usr/bin/python3 ml_lines_report.py [--perm 100] [--workers 8] [--out 資料夾]
輸出（預設 03_我的產出結果/期末作品_輸出/ML兩條線/）：
    特徵說明.csv
    報酬線_訊號品質.csv、報酬線_絕對報酬變體_訊號品質.csv、報酬線_特徵重要度.csv、報酬線_每月RankIC.csv、報酬線_Q1減Q5_每月.csv
    風險線_預測品質.csv、風險線_特徵重要度.csv、風險線_減碼比例_逐月.csv、風險線_各模型客戶表現.csv
    論文式組合比較.csv（訊號本身的價值；含 Holm 校正）
    客戶_報酬線.csv、客戶_風險線.csv（和方案 D 比，轉正條件 1、2）
    置換檢定.csv（轉正條件 3）、轉正判定.json、摘要.json、圖_*.png
"""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from robo_core import config, ml_lines as ml, ml_views as v1
from robo_core.analytics import metrics

FLOAT = "%.10g"
_CTX = None


def _init(ctx):
    global _CTX
    _CTX = ctx


def _perm(seed):
    return ml.permutation_once(_CTX, seed, workers=1)


def write(df, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, float_format=FLOAT, encoding="utf-8-sig")


def feature_table():
    rows = [("報酬線", k, v) for k, v in {**v1.FEATURES, **ml.MACRO_FEATURES, **ml.REGIME_FEATURE}.items()]
    rows += [("報酬線", f"regime×{k}", f"市場狀態 × {k}：同一個線索在平靜與動盪時可能作用不同（論文的 regime 想法）") for k in v1.FEATURES]
    rows += [("風險線", k, v) for k, v in ml.RISK_FEATURES.items()]
    return pd.DataFrame(rows, columns=["哪條線", "特徵", "財經理由"])


def per_month_ic(sig):
    out = {}
    for k in ml.MODELS + ("ensemble",):
        out[ml.MODEL_NAME[k]] = v1.rank_ic(sig.pred[k], sig.y)
    return pd.DataFrame(out, index=sig.dates.date).rename_axis("月底")


def q1q5(sig):
    out = {}
    for k in ml.MODELS + ("ensemble",):
        p, y = sig.pred[k], sig.y
        out[ml.MODEL_NAME[k]] = [y[i][np.argmax(p[i])] - y[i][np.argmin(p[i])] if v1.has_signal(p[i]) and not np.isnan(y[i]).any()
                                 else np.nan for i in range(len(p))]
    return pd.DataFrame(out, index=sig.dates.date).rename_axis("月底")


def paper_comparison(ctx, sigs, rf):
    """論文式組合：基準等權、γ=2.5、全額投資、每月（同第一版），比較各模型的訊號本身"""
    R = ctx.returns
    n = R.shape[1]
    rebal = ml.rebal_dates(sigs["rel"], R)
    targets = {"等權（基準）": {t: np.ones(n) / n for t in rebal}}
    for k in ml.MODELS + ("ensemble",):
        targets[f"BL＋{ml.MODEL_NAME[k]}"] = ml.paper_targets(sigs["rel"], k, R)
    targets["BL＋絕對報酬變體（合併版）"] = ml.paper_targets(sigs["abs"], "ensemble", R)
    targets["BL＋打亂標籤（合併版，對照）"] = ml.paper_targets(sigs["shuffled"], "ensemble", R)
    mo = ctx.mo
    idx = [mo.dates.get_loc(d) for d in sigs["rel"].dates]
    mom = ml.Signals(target="rel", dates=sigs["rel"].dates, pred={"m": mo.mom12[idx]}, y=sigs["rel"].y, diag={})
    targets["BL＋12 個月動能（不經 ML，對照）"] = ml.paper_targets(mom, "m", R)
    daily, rows = {}, []
    for s, tg in targets.items():
        d, turn = v1._simulate_monthly(R, tg, ml.COST)
        daily[s] = d
        years = len(d) / config.TRADING_DAYS
        rows.append({"策略": s, **metrics(d, rf), "單邊年換手": float(turn.iloc[1:].sum() / years / 2)})
    tab = pd.DataFrame(rows)
    base = daily["等權（基準）"]
    boot = {s: v1.block_bootstrap_sharpe_diff(daily[s].values, base.values, rf) for s in targets if s != "等權（基準）"}
    tab["Sharpe差（對等權）"] = tab["策略"].map(lambda s: boot[s]["Sharpe差"] if s in boot else np.nan)
    tab["95%下界"] = tab["策略"].map(lambda s: boot[s]["95%下界"] if s in boot else np.nan)
    tab["95%上界"] = tab["策略"].map(lambda s: boot[s]["95%上界"] if s in boot else np.nan)
    tab["p值(差≤0)"] = tab["策略"].map(lambda s: boot[s]["p值(差≤0)"] if s in boot else np.nan)
    return tab, daily


def avg_client(dailies):
    return pd.concat(dailies.values(), axis=1).mean(axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=config.FINAL_OUT / "ML兩條線")
    a = ap.parse_args(argv)
    out = a.out
    ctx = ml.context()
    rf = ctx.rf_mean
    print("資料就緒；樣本外月數", len(ml.oos_index(ctx.mo)), flush=True)

    sigs = {t: ml.walk_forward(ctx.mo, t, workers=a.workers) for t in ("rel", "abs", "vol")}
    sigs["shuffled"] = ml.walk_forward(ctx.mo, "rel", shuffle_seed=0, workers=a.workers)
    print("walk-forward 完成", flush=True)

    write(feature_table(), out / "特徵說明.csv")
    write(ml.quality_table(sigs["rel"]), out / "報酬線_訊號品質.csv")
    write(ml.quality_table(sigs["abs"]), out / "報酬線_絕對報酬變體_訊號品質.csv")
    write(ml.importance_table(sigs["rel"], ctx.mo.names["rel"]), out / "報酬線_特徵重要度.csv", index=True)
    write(per_month_ic(sigs["rel"]), out / "報酬線_每月RankIC.csv", index=True)
    write(q1q5(sigs["rel"]), out / "報酬線_Q1減Q5_每月.csv", index=True)
    vq = ml.vol_quality_table(sigs["vol"], ctx.mo)
    write(vq, out / "風險線_預測品質.csv")
    write(ml.importance_table(sigs["vol"], ctx.mo.names["vol"]), out / "風險線_特徵重要度.csv", index=True)

    paper, paper_daily = paper_comparison(ctx, sigs, rf)

    # 客戶層級：報酬線（合併版）、風險線（合併版）對方案 D
    ret_cl = ml.return_line_clients(ctx, sigs["rel"])
    vol_cl, ks = ml.risk_line_clients(ctx, sigs["vol"].pred["ensemble"], sigs["vol"].dates)
    ad_ret = ml.adoption(ret_cl, ctx.plan_daily, rf)
    ad_vol = ml.adoption(vol_cl, ctx.plan_daily, rf)
    write(ad_ret, out / "客戶_報酬線.csv")
    write(ad_vol, out / "客戶_風險線.csv")
    write(pd.DataFrame(ks).rename_axis("月底"), out / "風險線_減碼比例_逐月.csv", index=True)

    # 報酬線拆解（只報告）：同一條流程完全不給觀點（BL 先驗＝等權隱含報酬、每月調整），分辨進步來自結構還是 ML
    nv = ml.Signals(target="rel", dates=sigs["rel"].dates, pred={"none": np.zeros_like(sigs["rel"].pred["ensemble"])},
                    y=sigs["rel"].y, diag={})
    nv_cl = ml.return_line_clients(ctx, nv, model="none")
    write(pd.DataFrame([{"客戶": c, "方案D_Sharpe": metrics(ctx.plan_daily[c], rf)["Sharpe"],
                         "同流程不給觀點_Sharpe": metrics(nv_cl[c], rf)["Sharpe"],
                         "報酬線合併版_Sharpe": metrics(ret_cl[c], rf)["Sharpe"],
                         "方案D_最大回撤": metrics(ctx.plan_daily[c], rf)["最大回撤"],
                         "同流程不給觀點_最大回撤": metrics(nv_cl[c], rf)["最大回撤"],
                         "報酬線合併版_最大回撤": metrics(ret_cl[c], rf)["最大回撤"]} for c in ctx.clients]),
          out / "報酬線_結構拆解.csv")

    # 風險線每月預測（網頁天氣區用）：上個月底預測的下個月年化波動 vs 實際
    sv = sigs["vol"]
    names = [c.replace(".TW", "") for c in ctx.returns.columns]
    fc = pd.DataFrame(np.exp(sv.pred["ensemble"]) * np.sqrt(12), index=sv.dates.date, columns=[f"預測_{n}" for n in names])
    act = pd.DataFrame(np.exp(sv.y) * np.sqrt(12), index=sv.dates.date, columns=[f"實際_{n}" for n in names])
    write(pd.concat([fc, act], axis=1).rename_axis("月底"), out / "風險線_預測波動.csv", index=True)

    # 風險線各模型與 naive 對照（只報告，不參與轉正）
    idx = [ctx.mo.dates.get_loc(d) for d in sigs["vol"].dates]
    variants = {ml.MODEL_NAME[k]: sigs["vol"].pred[k] for k in ml.MODELS + ("ensemble",)}
    variants["下個月＝本月（naive 對照）"] = ctx.mo.lvol_now[idx]
    rows, var_daily = [], {}
    plan_avg = avg_client(ctx.plan_daily)
    for nm, pred in variants.items():
        dl = ml.risk_line_clients(ctx, pred, sigs["vol"].dates)[0]
        var_daily[nm] = avg_client(dl)
        rows.append({"風險預測": nm, "4位客戶平均Sharpe": ml.mean_sharpe(dl, rf),
                     "4位客戶平均最大回撤": float(np.mean([metrics(d, rf)["最大回撤"] for d in dl.values()]))})
    rows.append({"風險預測": "方案 D（不調整）", "4位客戶平均Sharpe": ml.mean_sharpe(ctx.plan_daily, rf),
                 "4位客戶平均最大回撤": float(np.mean([metrics(d, rf)["最大回撤"] for d in ctx.plan_daily.values()]))})
    risk_var = pd.DataFrame(rows)

    # 多重檢定：其他模型與變體（正式版不在內，正式版由事先登記的單一檢定決定）
    pv = {f"論文式｜{s}": p for s, p in zip(paper["策略"], paper["p值(差≤0)"])
          if s.startswith("BL＋") and "合併版（正式）" not in s and "對照" not in s}
    for nm, d in var_daily.items():
        if nm != ml.MODEL_NAME["ensemble"]:
            pv[f"風險線｜{nm}"] = v1.block_bootstrap_sharpe_diff(d.values, plan_avg.values, rf)["p值(差≤0)"]
    adj = ml.holm(pv)
    paper["Holm校正p值"] = paper["策略"].map(lambda s: adj.get(f"論文式｜{s}", np.nan))
    risk_var["自助法p值(對方案D)"] = risk_var["風險預測"].map(lambda s: pv.get(f"風險線｜{s}", np.nan))
    risk_var["Holm校正p值"] = risk_var["風險預測"].map(lambda s: adj.get(f"風險線｜{s}", np.nan))
    write(paper, out / "論文式組合比較.csv")
    write(risk_var, out / "風險線_各模型客戶表現.csv")

    real = {"報酬線平均Sharpe": ml.mean_sharpe(ret_cl, rf), "風險線平均Sharpe": ml.mean_sharpe(vol_cl, rf)}
    perm = None
    if a.perm > 0:
        print(f"置換檢定 {a.perm} 次（{a.workers} 個行程）…", flush=True)
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(ctx,), mp_context=multiprocessing.get_context("spawn")) as ex:
            perm = pd.DataFrame(list(ex.map(_perm, range(1, a.perm + 1))))
        write(perm, out / "置換檢定.csv")

    verdict = {}
    for line, ad, col in (("報酬線", ad_ret, "報酬線平均Sharpe"), ("風險線", ad_vol, "風險線平均Sharpe")):
        c1, c2 = bool(ad["條件1_Sharpe不輸"].all()), bool(ad["條件2_回撤較小"].all())
        p = None if perm is None else float((perm[col] >= real[col]).mean())
        verdict[line] = {"條件1_四位客戶Sharpe都不輸方案D": c1, "條件2_四位客戶最大回撤都較小": c2,
                         "條件3_置換檢定p值": p, "條件3_通過": None if p is None else p < 0.05,
                         "真實版平均Sharpe": real[col], "方案D平均Sharpe": ml.mean_sharpe(ctx.plan_daily, rf),
                         "轉正": bool(c1 and c2 and p is not None and p < 0.05)}
    (out / "轉正判定.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n")

    q = ml.quality_table(sigs["rel"]).set_index("模型")
    summ = {
        "樣本外期間": [str(sigs["rel"].dates[0].date()), str(sigs["rel"].dates[-1].date())],
        "回測期間": [str(ctx.returns.loc[ml.TEST_START:].index[0].date()), str(ctx.returns.index[-1].date())],
        "回測定存平均年利率": rf,
        "報酬線合併版": q.loc[ml.MODEL_NAME["ensemble"]].to_dict(),
        "風險線": vq.set_index("模型")["相對naive的R2"].to_dict(),
        "轉正判定": verdict,
        "參數": {"XGBoost": ml.XGB_PARAMS, "LightGBM": ml.LGBM_PARAMS, "OOS_START": ml.OOS_START,
               "TEST_START": ml.TEST_START, "單邊成本": ml.COST, "置換次數": a.perm},
    }
    (out / "摘要.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2, default=float) + "\n")
    charts(out, ctx, sigs, ks, ret_cl, vol_cl, perm, real)
    print(json.dumps(verdict, ensure_ascii=False, indent=2))


def charts(out, ctx, sigs, ks, ret_cl, vol_cl, perm, real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Heiti TC", "Arial Unicode MS", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    imp = ml.importance_table(sigs["vol"], ctx.mo.names["vol"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    imp[["XGBoost_平均重要度", "LightGBM_平均重要度"]].sort_values("XGBoost_平均重要度").plot.barh(ax=ax)
    ax.set_title("風險線：哪些線索最能預測下個月的波動（樹模型 gain 重要度）")
    fig.tight_layout(); fig.savefig(out / "圖_風險線特徵重要度.png", dpi=150); plt.close(fig)

    imp = ml.importance_table(sigs["rel"], ctx.mo.names["rel"]).sort_values("XGBoost_平均重要度").tail(15)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    imp["XGBoost_平均重要度"].plot.barh(ax=axes[0], color="#4C6EF5"); axes[0].set_title("報酬線：XGBoost 重要度（前 15）")
    imp["Lasso_選中比例"].plot.barh(ax=axes[1], color="#E8590C"); axes[1].set_title("報酬線：Lasso 每月選中比例")
    fig.tight_layout(); fig.savefig(out / "圖_報酬線特徵選擇.png", dpi=150); plt.close(fig)

    sv = sigs["vol"]
    known = ~np.isnan(sv.y).any(axis=1)
    fig, ax = plt.subplots(figsize=(10, 4))
    j = 0
    ax.plot(sv.dates[known], np.exp(sv.y[known, j]) * np.sqrt(12), label="實際（0050）", color="#212529")
    ax.plot(sv.dates[known], np.exp(sv.pred["ensemble"][known, j]) * np.sqrt(12), label="上個月底的預測（合併版）", color="#E8590C")
    ax.axvline(pd.Timestamp(ml.TEST_START), color="gray", ls="--"); ax.set_ylabel("年化波動")
    ax.set_title("風險線：0050 下個月波動，預測 vs 實際（全部是樣本外）"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "圖_風險線預測vs實際.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for c, k in ks.items():
        axes[0].step(k.index, k.values, where="post", label=c)
    axes[0].set_ylabel("放在投資組合的比例 k"); axes[0].legend(ncol=4); axes[0].set_title("風險線：機器人什麼時候減碼（其餘放定存）")
    px = (1 + ctx.returns["0050.TW"].loc[ml.TEST_START:]).cumprod()
    axes[1].fill_between(px.index, (px / px.cummax() - 1).values, color="#C92A2A", alpha=.4)
    axes[1].set_ylabel("0050 回撤")
    fig.tight_layout(); fig.savefig(out / "圖_風險線減碼時點.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(ctx.clients), figsize=(16, 4), sharey=False)
    for ax, c in zip(axes, ctx.clients):
        for nm, d, col in (("方案 D", ctx.plan_daily[c], "#495057"), ("報酬線", ret_cl[c], "#4C6EF5"), ("風險線", vol_cl[c], "#E8590C")):
            ax.plot((1 + d).cumprod(), label=nm, color=col)
        ax.set_title(c); ax.tick_params(axis="x", rotation=45)
    axes[0].legend(); fig.suptitle("樣本外淨值（2022 起，扣 15 bps 成本）")
    fig.tight_layout(); fig.savefig(out / "圖_客戶淨值.png", dpi=150); plt.close(fig)

    if perm is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, col in zip(axes, ("報酬線平均Sharpe", "風險線平均Sharpe")):
            ax.hist(perm[col], bins=20, color="#ADB5BD"); ax.axvline(real[col], color="#C92A2A", lw=2, label="真實版")
            ax.set_title(f"{col.replace('平均Sharpe', '')}：打亂標籤 {len(perm)} 次的平均 Sharpe"); ax.legend()
        fig.tight_layout(); fig.savefig(out / "圖_置換檢定.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
