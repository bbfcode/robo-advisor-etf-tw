"""
優化與加分項目 1 + 2：風險預算、A 的敏感度權重圖

接在作業三後面。資料與參數和作業三完全一樣（5 檔 ETF、Rf 1.70%、單檔上限 40%）。
計算全部來自共用套件 robo_core（問卷 → A → 最適配置、風險預算、A 的掃描），這支程式只負責串起來與畫圖。
  1. 風險預算：每檔 ETF 貢獻了多少組合風險（老師：資本權重不等於風險權重）
  2. A 的敏感度權重圖：A 從 2 掃到 40，每檔 ETF 的權重怎麼變

執行：python3 加分模組_風險預算與A敏感度.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import analytics, config, market, optimize, profiling

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.BONUS_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
SHORT, CAP = config.SHORT, config.WEIGHT_CAP
colors = dict(zip(SHORT, ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728"]))

md = market.load_market()

# ---------------------------------------------------------------- 4 位模擬投資人：問卷 → A → 最適配置（和作業三相同）
people = {}
for full_name, ans in profiling.SIM_INVESTORS.items():
    p = profiling.profile_with_A(ans)
    w, cash, er, vol = optimize.optimal_portfolio(md, p["A"], CAP)
    people[full_name.split("（")[0]] = dict(type=p["type"], w=w, cash=cash, vol=vol)

# ---------------------------------------------------------------- 1. 風險預算
rows = []
for nm, d in people.items():
    vol, rc, rw = analytics.risk_budget(d["w"], md.Sigma)
    assert abs(vol - d["vol"]) < 1e-9, "算出的波動度要和最佳化結果一致"
    for i, s in enumerate(SHORT):
        rows.append({"投資人": nm, "風險類型": d["type"], "資產": s,
                     "資本權重": d["w"][i], "風險貢獻": rc[i], "風險權重": rw[i]})
rb = pd.DataFrame(rows)
rb.to_csv(OUT_DIR / "risk_budget.csv", index=False, encoding="utf-8-sig")

# 圖：每位投資人一組並排橫條（資本權重 vs 風險權重）。定存也畫進去（有資本權重、風險權重 = 0），
# 這樣兩邊都加總 100%，基準才一致。00646 四個人都是 0%，圖上省略；列的順序固定，避免沒買的資產造成列錯位。
names = list(people)
shown = [s for s in SHORT if rb.loc[rb["資產"] == s, "資本權重"].max() > 1e-4] + ["定存"]
y = np.arange(len(shown))
fig, axes = plt.subplots(1, len(names), figsize=(15, 4.8))
for ax, nm in zip(axes, names):
    d = rb[rb["投資人"] == nm].set_index("資產")
    cap_w = np.array([d.loc[a, "資本權重"] if a != "定存" else people[nm]["cash"] for a in shown]) * 100
    risk_w = np.array([d.loc[a, "風險權重"] if a != "定存" else 0.0 for a in shown]) * 100
    assert abs(cap_w.sum() - 100) < 1e-6 and abs(risk_w.sum() - 100) < 1e-6   # 兩邊都加總 100%
    ax.barh(y - 0.2, cap_w, 0.4, color="#bbbbbb", label="資本權重（錢放多少）")
    ax.barh(y + 0.2, risk_w, 0.4, color=[colors.get(a, "#888888") for a in shown], label="風險權重（風險占多少）")
    for yi, a, b in zip(y, cap_w, risk_w):
        ax.text(a + 0.8, yi - 0.2, f"{a:.0f}%", va="center", fontsize=8, color="#555")
        ax.text(b + 0.8, yi + 0.2, f"{b:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(shown if ax is axes[0] else [""] * len(shown))
    ax.set_xlim(0, 80)
    ax.invert_yaxis()
    ax.set_title(f"{nm}（{people[nm]['type']}）", fontsize=10)
    ax.set_xlabel("占整個組合的比例（%），兩種都加總 100%")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[:2], l[:2], loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.suptitle("風險預算：資本權重（灰）不等於風險權重（彩色）", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(OUT_DIR / "fig_risk_budget.png", dpi=150)
plt.close(fig)

print("=== 風險預算（上限 40%）===")
print(rb.assign(資本權重=(rb["資本權重"] * 100).round(1), 風險權重=(rb["風險權重"] * 100).round(1))
      .pivot(index="資產", columns="投資人", values=["資本權重", "風險權重"]).to_string())

# ---------------------------------------------------------------- 2. A 的敏感度權重圖
A_grid = np.round(np.arange(2.0, 40.0 + 1e-9, 0.5), 1)
sweep = optimize.a_sweep(md, A_grid, CAP)
sens = sweep[["A"] + SHORT + ["定存"]]
sens.to_csv(OUT_DIR / "A_sensitivity_weights.csv", index=False, encoding="utf-8-sig")

# 檢查：A = 11.5（作業三的陳先生）要和他的最適配置一致
chk = optimize.optimal_portfolio(md, 11.5, CAP)[0]
assert np.abs(chk - people["陳先生"]["w"]).max() < 2e-3, "A = 11.5 的權重要和作業三陳先生一致"

# 圖：堆疊面積圖，背景標出三種類型的 A 區間
cash = sens["定存"].values
fig, ax = plt.subplots(figsize=(11, 5.2))
stack = [sens[s].values * 100 for s in SHORT] + [cash * 100]
cols = [colors[s] for s in SHORT] + ["#cccccc"]
ax.stackplot(A_grid, stack, labels=SHORT + ["定存"], colors=cols, alpha=0.9)
for lo, hi, nm in [(3, 8, "積極型"), (8, 15, "穩健型"), (15, 30, "保守型")]:
    ax.axvline(lo, color="k", lw=0.8, ls="--")
    ax.text((lo + hi) / 2, 103, nm, ha="center", fontsize=10)
ax.axvline(30, color="k", lw=0.8, ls="--")
ax.axvline(8.6, color="red", lw=1.2)
ax.text(8.8, 6, "A≈8.6\n開始放定存", color="red", fontsize=9)
ax.set_xlim(2, 40)
ax.set_ylim(0, 108)
ax.set_xlabel("風險趨避係數 A（越大越保守）")
ax.set_ylabel("資產配置（%）")
ax.set_title("A 的敏感度：A 變大時，每檔 ETF 與定存的權重怎麼變（單檔上限 40%）")
ax.legend(loc="center right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_A_weights.png", dpi=150)
plt.close(fig)

print("\n=== A 的敏感度權重（節選，單位 %）===")
pick = sens[sens["A"].isin([2, 3, 5, 8, 8.5, 9, 11.5, 15, 20, 27.5, 30, 40])].copy()
pick[SHORT + ["定存"]] = (pick[SHORT + ["定存"]] * 100).round(1)
print(pick.to_string(index=False))
print(f"\n輸出位置：{OUT_DIR}")
