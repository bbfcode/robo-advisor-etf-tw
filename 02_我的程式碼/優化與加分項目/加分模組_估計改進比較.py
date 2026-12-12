"""
優化與加分項目 5：改進預期報酬估計 —— 收縮 + 換手上限（優化清單第 2 項的後續）

樣本外回測（模組 4）發現兩個問題：
  1. 每年底的預期報酬不準（2021、2022 高估，2023 後低估）
  2. 權重每年大幅跳動（最佳化放大了估計誤差）
改進（兩個，方法與參數都在看結果「之前」固定，避免挑對自己有利的數字）：
  收縮         Bayes-Stein（Jorion 1986）：把各資產預期報酬往共同值拉近，強度由訓練資料算出，沒有要調的參數
  換手上限     每年權重變動的絕對值總和 ≤ 30%（τ = 0.30）；這個數字是事先決定的，不是調出來的
  只看風險     對照：所有資產預期報酬相同（= 完全收縮），不相信任何歷史報酬差距

預先決定的方案是「收縮 + 換手上限 30%」。另外跑一整張敏感度表（各種 τ，配收縮開關），全部公開。
評分用同一個計分板：walk-forward 樣本外（測試期 2021 到 2026-09）。

執行：python3 加分模組_估計改進比較.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import analytics, config, market, profiling, walkforward

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.BONUS_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIRST_TEST_YEAR, CAP, RF = 2021, config.WEIGHT_CAP, config.RF
PREREGISTERED_TAU = 0.30                                          # 事先決定，不是調出來的

VARIANTS = {                                                      # 名稱: walk_forward 的參數
    "A 基準（樣本平均）": dict(method="sample", turnover=None),
    "B 只收縮": dict(method="bayes_stein", turnover=None),
    "C 只限換手 30%": dict(method="sample", turnover=PREREGISTERED_TAU),
    "D 收縮＋限換手 30%（預先決定）": dict(method="bayes_stein", turnover=PREREGISTERED_TAU),
    "E 只看風險（完全收縮）": dict(method="equal_mu", turnover=None),
}

md = market.load_market()
R = md.returns
people = {fn.split("（")[0]: profiling.profile_with_A(a) for fn, a in profiling.SIM_INVESTORS.items()}


def run(A, **kw):
    """回傳這個設定的績效、年平均換手、預期報酬的平均絕對誤差、權重表"""
    wts, daily, fc = walkforward.walk_forward(R, A, CAP, RF, FIRST_TEST_YEAR, **kw)
    real = [(1 + daily[daily.index.year == y]).prod() ** (252 / (daily.index.year == y).sum()) - 1 for y in wts.index]
    mae = float(np.mean(np.abs(np.array(real) - fc["預期報酬"].values)))
    return {**analytics.metrics(daily, RF), "年平均換手": float(fc["實際換手"].mean()), "預期報酬誤差": mae}, wts, fc


rows, store = [], {}
for nm, p in people.items():
    for vn, kw in VARIANTS.items():
        m, wts, fc = run(p["A"], **kw)
        rows.append({"投資人": nm, "風險類型": p["type"], "方案": vn, **m})
        store[(nm, vn)] = (wts, fc)
res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "est_compare_metrics.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
fmt = res.copy()
for c in ["累積報酬", "年化報酬", "年化波動", "最大回撤", "年平均換手", "預期報酬誤差"]:
    fmt[c] = (fmt[c] * 100).round(1)
fmt["Sharpe"] = fmt["Sharpe"].round(2)
print("=== 五個方案的樣本外表現（測試期 2021 到 2026-09）===")
print(fmt.drop(columns="累積報酬").to_string(index=False))

avg = res.groupby("方案")[["Sharpe", "年化報酬", "年化波動", "最大回撤", "年平均換手", "預期報酬誤差"]].mean()
avg = avg.loc[list(VARIANTS)]
print("\n=== 四位投資人平均（注意：四人用同一批資產，不是四個獨立樣本）===")
show = avg.copy()
for c in ["年化報酬", "年化波動", "最大回撤", "年平均換手", "預期報酬誤差"]:
    show[c] = (show[c] * 100).round(1)
show["Sharpe"] = show["Sharpe"].round(2)
print(show.to_string())
avg.to_csv(OUT_DIR / "est_compare_average.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 敏感度表：各種 τ × 收縮開關，全部公開
grid = []
for method in ("sample", "bayes_stein"):
    for tau in (0.10, 0.20, 0.30, 0.50, None):
        for nm, p in people.items():
            m, _, _ = run(p["A"], method=method, turnover=tau)
            grid.append({"投資人": nm, "收縮": "是" if method == "bayes_stein" else "否",
                         "換手上限": "不限" if tau is None else tau, **m})
g = pd.DataFrame(grid)
g.to_csv(OUT_DIR / "est_sensitivity_grid.csv", index=False, encoding="utf-8-sig")
gs = g.groupby(["收縮", "換手上限"], sort=False)[["Sharpe", "年化報酬", "最大回撤", "年平均換手", "預期報酬誤差"]].mean()
print("\n=== 敏感度表：四人平均（全部公開，不只報最好的）===")
sh = gs.copy()
for c in ["年化報酬", "最大回撤", "年平均換手", "預期報酬誤差"]:
    sh[c] = (sh[c] * 100).round(1)
sh["Sharpe"] = sh["Sharpe"].round(2)
print(sh.to_string())

# ---------------------------------------------------------------- 圖 1：Sharpe 與換手，各方案 × 各投資人
names = list(people)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
x = np.arange(len(names))
wd = 0.16
cols = ["#999999", "#7fb0dc", "#d4a72c", "#1f4e79", "#2f8f83"]
for k, vn in enumerate(VARIANTS):
    sub = res[res["方案"] == vn].set_index("投資人").loc[names]
    axes[0].bar(x + (k - 2) * wd, sub["Sharpe"], wd, label=vn, color=cols[k])
    axes[1].bar(x + (k - 2) * wd, sub["年平均換手"] * 100, wd, color=cols[k])
for ax, ttl, yl in zip(axes, ["樣本外 Sharpe（越高越好）", "每年平均換手（越低越穩）"], ["Sharpe", "%（權重變動絕對值總和）"]):
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{people[n]['type']}" for n in names])
    ax.set_title(ttl, fontsize=11)
    ax.set_ylabel(yl)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("改進預期報酬估計：五個方案的樣本外比較（方案與參數事先固定）", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT_DIR / "fig_est_compare.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 圖 2：林同學的權重，基準 vs 預先決定方案
labels6 = config.SHORT + ["定存"]
colors6 = ["#3b6fb6", "#7fb0dc", "#2f8f83", "#d4a72c", "#9b59b6", "#b0b0b0"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for ax, vn in zip(axes, ["A 基準（樣本平均）", "D 收縮＋限換手 30%（預先決定）"]):
    wts, fc = store[("林同學", vn)]
    bottom = np.zeros(len(wts))
    for j, lab in enumerate(labels6):
        v = wts[lab].values * 100
        ax.bar(wts.index.astype(str), v, bottom=bottom, color=colors6[j], label=lab, edgecolor="white")
        bottom += v
    ax.set_title(vn, fontsize=10)
    ax.set_xlabel("測試年")
axes[0].set_ylabel("配置比例（%）")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=9, frameon=False)
fig.suptitle("林同學的每年權重：改進前 vs 改進後", fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(OUT_DIR / "fig_est_weights_lin.png", dpi=150)
plt.close(fig)
print(f"\n輸出位置：{OUT_DIR}")
