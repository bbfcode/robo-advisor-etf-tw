"""
第一版 ML 觀點報告（ml_views.py：5 檔、價格特徵、Lasso）：產生全部表與圖（固定種子，可重現）。
已由兩條線（ml_lines_report.py）取代；說明書 8.1 引用這一版的診斷，保留做紀錄。

    /usr/bin/python3 ml_report.py                 # 置換檢定 100 次（約 15 分鐘）
    /usr/bin/python3 ml_report.py --perm 20       # 快速版

輸出到 <FINAL_OUT>/ML觀點/：
    特徵說明.csv           特徵名稱與財經理由
    特徵選擇頻率.csv       每個特徵在逐月重訓中被 Lasso 選中的比例（Ridge 不做選擇，全部保留）
    係數_逐月.csv          每次重訓的 Lasso 係數（月 × 特徵）
    訊號品質.csv           Lasso／Ridge／12 個月動能／打亂標籤的平均 Rank IC、Newey–West t、IC>0 比例、沒有訊號的月份比例
    策略比較.csv           逐月回測（2022-01 起，15 bps）各策略績效與換手
    Sharpe差_自助法.csv    各策略 − 等權的 Sharpe 差與 95% 信賴區間
    置換檢定.csv           每次打亂的平均 IC 與 Sharpe；真模型的 p 值寫在 摘要.json
    摘要.json              關鍵數字（說明書與網頁引用這裡，不手抄）
    圖_*.png               特徵選擇熱圖、IC、淨值、置換分布
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robo_core import config, market  # noqa: E402
from robo_core import ml_views as mv  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False
FLOAT = "%.10g"


def write(df, path, index=False):
    df.to_csv(path, index=index, float_format=FLOAT, encoding="utf-8-sig", lineterminator="\n")


def signal_quality(name, pred, y):
    ic = mv.rank_ic(pred, y)
    flat = np.array([not mv.has_signal(p) for p in pred])
    return {"訊號": name, "平均RankIC": float(np.nanmean(ic)), "NW_t": mv.newey_west_t(ic), "IC>0比例": float(np.nanmean(ic[~np.isnan(ic)] > 0)),
            "沒有訊號的月份比例": float(flat.mean()), "月數": int((~np.isnan(ic)).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--out", type=Path, default=config.FINAL_OUT / "ML觀點")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rf = config.RF

    md = market.load_market()
    panel = mv.build_panel(md.returns)
    las = mv.walk_forward_signals(panel, "lasso")
    rid = mv.walk_forward_signals(panel, "ridge")
    sh = mv.walk_forward_signals(panel, "lasso", shuffle_seed=0)
    k0 = mv.MIN_TRAIN_MONTHS
    mom = panel.raw["mom_12m"].values[k0:]

    write(pd.DataFrame({"特徵": list(mv.FEATURES), "財經理由": list(mv.FEATURES.values())}), out / "特徵說明.csv")
    sel = (las.coefs.abs() > 1e-12).mean().rename("Lasso選中比例")
    write(sel.reset_index().rename(columns={"index": "特徵"}), out / "特徵選擇頻率.csv")
    write(las.coefs.rename_axis("月底"), out / "係數_逐月.csv", index=True)
    sq = pd.DataFrame([signal_quality("Lasso（主模型）", las.pred, las.y), signal_quality("Ridge", rid.pred, rid.y),
                       signal_quality("12 個月動能（不經 ML）", mom, las.y), signal_quality("Lasso 打亂標籤（對照）", sh.pred, sh.y)])
    write(sq, out / "訊號品質.csv")

    bt = mv.backtest(md.returns, panel, las, sh, rf)
    summ = mv.summary(bt, rf)
    write(summ, out / "策略比較.csv")
    boots = [{"策略": s, **mv.block_bootstrap_sharpe_diff(bt["daily"][s], bt["daily"]["等權（基準）"], rf)}
             for s in mv.STRATEGIES if s != "等權（基準）"]
    write(pd.DataFrame(boots), out / "Sharpe差_自助法.csv")

    perm = mv.permutation_test(md.returns, panel, rf, n=args.perm)
    write(perm, out / "置換檢定.csv")
    ic_real = float(np.nanmean(mv.rank_ic(las.pred, las.y)))
    sr_real = mv.sharpe(bt["daily"]["BL＋ML 觀點"], rf)
    ml_row = summ.set_index("策略").loc["BL＋ML 觀點"]
    ew_row = summ.set_index("策略").loc["等權（基準）"]
    boot_ml = next(b for b in boots if b["策略"] == "BL＋ML 觀點")
    summary = {
        "資料": {"面板月份": [str(panel.dates[0].date()), str(panel.dates[-1].date())], "資產數": len(panel.assets),
                 "特徵數": len(mv.FEATURES), "樣本外訊號起": str(las.dates[0].date()), "回測起": mv.TEST_START},
        "訊號": {"Lasso平均IC": ic_real, "Lasso_NW_t": float(sq.loc[0, "NW_t"]), "Lasso沒有訊號月份比例": float(sq.loc[0, "沒有訊號的月份比例"]),
                 "最常被選中的特徵": sel.sort_values(ascending=False).head(3).round(3).to_dict()},
        "組合": {"BL_ML_Sharpe": float(ml_row["Sharpe"]), "等權_Sharpe": float(ew_row["Sharpe"]),
                 "BL_ML_單邊年換手": float(ml_row["單邊年換手"]), "等權_單邊年換手": float(ew_row["單邊年換手"]),
                 "Sharpe差95%區間": [boot_ml["95%下界"], boot_ml["95%上界"]], "Sharpe差p值": boot_ml["p值(差≤0)"]},
        "置換檢定": {"次數": int(len(perm)), "IC的p值": float((perm["平均IC"] >= ic_real).mean()),
                     "Sharpe的p值": float((perm["Sharpe"] >= sr_real).mean()),
                     "置換Sharpe中位數": float(perm["Sharpe"].median())},
        "參數": {"MIN_TRAIN_MONTHS": mv.MIN_TRAIN_MONTHS, "MIN_CALIB_MONTHS": mv.MIN_CALIB_MONTHS, "CV_FOLDS": mv.CV_FOLDS,
                 "GAMMA": mv.GAMMA, "δ": config.BL_MARKET_DELTA, "τ": config.BL_TAU, "單邊成本": mv.COST, "單檔上限": config.WEIGHT_CAP},
    }
    (out / "摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- 圖
    fig, ax = plt.subplots(figsize=(10, 3.6))
    sel_m = (las.coefs.abs() > 1e-12).astype(float).T
    ax.imshow(sel_m.values, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(sel_m.index)), sel_m.index)
    ticks = [i for i, d in enumerate(sel_m.columns) if d.month == 1]
    ax.set_xticks(ticks, [str(sel_m.columns[i].year) for i in ticks])
    ax.set_title("Lasso 每月重訓時選中的特徵（深色 = 選中；整欄空白 = 那個月一個都沒選）")
    fig.tight_layout(); fig.savefig(out / "圖_特徵選擇.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ic = pd.Series(mv.rank_ic(las.pred, las.y), index=las.dates)
    ax.bar(ic.index, ic.fillna(0).values, width=20, color=np.where(ic.fillna(0) >= 0, "#2f8f83", "#c0504d"))
    ax.axhline(np.nanmean(ic), color="k", lw=1, ls="--", label=f"平均 {np.nanmean(ic):.3f}")
    ax.set_title("Lasso 樣本外 Rank IC（每月 5 檔的排名相關；沒有訊號的月份為 0）"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "圖_IC.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for s in mv.STRATEGIES:
        ax.plot((1 + bt["daily"][s]).cumprod(), label=s, lw=1.4 if "ML" in s or "等權" in s else 0.9)
    ax.set_title("逐月再平衡的淨值（2022-01 起，扣 15 bps 單邊成本）"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "圖_淨值.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].hist(perm["平均IC"], bins=20, color="#b0b0b0"); ax[0].axvline(ic_real, color="#c0504d", lw=2, label="真模型")
    ax[0].set_title(f"打亂標籤 {len(perm)} 次的平均 IC"); ax[0].legend()
    ax[1].hist(perm["Sharpe"], bins=20, color="#b0b0b0"); ax[1].axvline(sr_real, color="#c0504d", lw=2, label="真模型")
    ax[1].set_title(f"打亂標籤 {len(perm)} 次的 BL 組合 Sharpe"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "圖_置換檢定.png", dpi=150); plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
