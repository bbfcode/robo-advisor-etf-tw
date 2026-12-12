"""
優化與加分項目 6：再平衡（老師：再平衡是維持配置紀律，不是預測市場；方式有日曆式、區間式、現金流式）

用預設方案 D（Bayes-Stein 收縮 + 換手上限 30%）每年重新求目標權重（walk-forward，不偷看未來），
然後比較四種再平衡策略在測試期（2021 到 2026-09）的表現：
  daily      每天再平衡（前面回測隱含的簡化假設，現實中做不到）
  annual     每年第一個交易日再平衡
  quarterly  每季第一個交易日再平衡
  band       年初換新目標；年中任一資產偏離目標超過 5 個百分點就整個拉回（區間式）
交易成本是「假設值」（單邊 0%、0.1%、0.3%），不是查證過的費率；TCO 分析還沒做，所以看敏感度。

執行：python3 加分模組_再平衡.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import analytics, config, market, profiling, rebalance, walkforward

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.BONUS_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIRST_TEST_YEAR, CAP, RF = 2021, config.WEIGHT_CAP, config.RF
COSTS = (0.0, 0.001, 0.003)                                        # 單邊交易成本（假設值）
BAND = 0.05
POLICY_NAME = {"daily": "每天", "annual": "每年", "quarterly": "每季", "band": f"區間（偏離>{BAND:.0%}）"}

md = market.load_market()
R = md.returns
people = {fn.split("（")[0]: profiling.profile_with_A(a) for fn, a in profiling.SIM_INVESTORS.items()}
rows, store = [], {}
for nm, p in people.items():
    targets, _, _ = walkforward.walk_forward(R, p["A"], CAP, RF, FIRST_TEST_YEAR, method="bayes_stein", turnover=0.30)
    store[nm] = targets
    cmp_ = rebalance.compare(R, targets, rebalance.POLICIES, COSTS, BAND, RF)       # 計算在 robo_core.rebalance.compare
    cmp_["策略"] = cmp_["策略"].map(POLICY_NAME)
    rows.append(cmp_.assign(投資人=nm, 風險類型=p["type"]))
res = pd.concat(rows, ignore_index=True)
res = res[["投資人", "風險類型", "策略", "單邊成本"] + [c for c in res.columns if c not in ("投資人", "風險類型", "策略", "單邊成本")]]
res.to_csv(OUT_DIR / "rebalance_compare.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
show = res[res["單邊成本"] == 0.003].copy()
for c in ["年化報酬", "最大回撤", "年均換手", "成本拖累", "年中最大漂移"]:
    show[c] = (show[c] * 100).round(2)
show["Sharpe"] = show["Sharpe"].round(3)
print("=== 四種再平衡策略（單邊成本 0.3% 假設；目標權重 = 方案 D 每年重新估計）===")
print(show[["投資人", "策略", "Sharpe", "年化報酬", "最大回撤", "交易天數", "年均換手", "成本拖累", "年中最大漂移"]].to_string(index=False))

avg = res.groupby(["單邊成本", "策略"], sort=False)[["Sharpe", "年化報酬", "最大回撤", "交易天數", "年均換手", "成本拖累"]].mean()
sh = avg.copy()
for c in ["年化報酬", "最大回撤", "年均換手", "成本拖累"]:
    sh[c] = (sh[c] * 100).round(2)
sh["Sharpe"] = sh["Sharpe"].round(3)
sh["交易天數"] = sh["交易天數"].round(1)
print("\n=== 四人平均（各成本假設）===")
print(sh.to_string())

# ---------------------------------------------------------------- 圖 1：成本 0.3% 下各策略 Sharpe 與年均換手
names = list(people)
pols = list(POLICY_NAME.values())
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(names))
wd = 0.2
cols = ["#999999", "#1f4e79", "#7fb0dc", "#d4a72c"]
sub = res[res["單邊成本"] == 0.003]
for k, pol in enumerate(pols):
    s = sub[sub["策略"] == pol].set_index("投資人").loc[names]
    axes[0].bar(x + (k - 1.5) * wd, s["Sharpe"], wd, label=pol, color=cols[k])
    axes[1].bar(x + (k - 1.5) * wd, s["年均換手"] * 100, wd, color=cols[k])
for ax, ttl, yl in zip(axes, ["Sharpe（扣單邊 0.3% 成本）", "每年平均買賣金額（占淨值 %）"], ["Sharpe", "%"]):
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{people[n]['type']}" for n in names])
    ax.set_title(ttl, fontsize=11)
    ax.set_ylabel(yl)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylim(0, sub["Sharpe"].max() * 1.15)      # 長條圖的縱軸從 0 開始，不截斷，避免放大差距
axes[0].legend(fontsize=8)
fig.suptitle("再平衡策略比較（目標權重 = 方案 D；成本為假設值）", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT_DIR / "fig_rebalance_compare.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 圖 2：只在年初再平衡時，權重漂移多遠（林同學）
nm = "林同學"
t = store[nm]
sub_r = R[R.index.year >= FIRST_TEST_YEAR]
w = None
drift, dates = [], []
r_all = sub_r.values
for i in range(len(sub_r)):
    tgt = t.loc[sub_r.index[i].year].values
    if w is None or sub_r.index[i].year != sub_r.index[i - 1].year:
        w = tgt.copy()
    drift.append(np.abs(w - tgt).max())
    rr = np.append(r_all[i], RF / 252)
    g = float(w @ rr)
    w = w * (1 + rr) / (1 + g)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(sub_r.index, np.array(drift) * 100, color="#1f4e79", lw=1.4, label="任一資產偏離目標的最大值（只在年初再平衡）")
ax.axhline(BAND * 100, color="red", ls="--", lw=1.2, label=f"區間式門檻 {BAND:.0%}")
ax.set_ylabel("偏離目標（百分點）")
ax.set_title(f"{nm}：不在年中再平衡，權重會漂移多遠？", fontsize=11)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_rebalance_drift.png", dpi=150)
plt.close(fig)
share = float((np.array(drift) > BAND).mean())
print(f"\n{nm}：只在年初再平衡時，有 {share:.0%} 的交易日偏離目標超過 {BAND:.0%}；最大偏離 {max(drift):.1%}")
print(f"\n輸出位置：{OUT_DIR}")
