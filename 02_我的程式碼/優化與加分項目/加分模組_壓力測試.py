"""
優化與加分項目 7：壓力測試（老師：相關性突然升高、波動變大、流動性變差時，組合撐不撐得住？）

對「目前建議配置」（預設方案 D：Bayes-Stein 收縮；用全部資料到 2026-09-30，單檔上限 40%）做三類測試：
  1. 歷史最糟窗口：最糟的 1 日、20 日、60 日、250 日報酬，最大回撤與日期
  2. 情境下的風險：用歷史「壓力期」量到的波動與相關係數，重算組合波動與 95% 一年期損失
        壓力期 = 股票類 ETF 等權報酬最糟的 20 日窗口、最糟的 60 日窗口、2022 年；
        另一個只動相關係數的情境 = 只用「0050 跌最兇的 10% 日子」量到的相關係數
  3. 股市衝擊敏感度：股票類 ETF 一起跌 X% 時組合損失多少（黃金與定存假設不變，這是假設值）

限制：歷史窗口用的是「目前配置的固定權重」套進歷史（資料內），是壓力測試不是績效宣稱；
      95% 損失 = 1.645 × 波動（常態、平均報酬 0），實際市場尾端更厚，是下限；
      流動性變差沒有資料可量，沒有測。

執行：python3 加分模組_壓力測試.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import config, market, optimize, profiling, stress

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.BONUS_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
CAP, RF = config.WEIGHT_CAP, config.RF
SHORT = config.SHORT

md = market.load_market()
R = md.returns
md_bs, shrink_w, _ = market.bayes_stein(md)                          # 預設方案 D 的預期報酬（全部資料）
print(f"Bayes-Stein 收縮強度（全部資料）= {shrink_w:.2f}\n")

# ---------------------------------------------------------------- 目前建議配置（4 位模擬投資人）
people, W6 = {}, {}
for fn, ans in profiling.SIM_INVESTORS.items():
    nm = fn.split("（")[0]
    p = profiling.profile_with_A(ans)
    w, cash, _, _ = optimize.optimal_portfolio(md_bs, p["A"], CAP, RF)
    people[nm] = p
    W6[nm] = np.append(w, cash)
print("=== 目前建議配置（方案 D，%）===")
print(pd.DataFrame({nm: w * 100 for nm, w in W6.items()}, index=SHORT + ["定存"]).round(1).T.to_string())

# ---------------------------------------------------------------- 三類壓力測試（計算在 robo_core.stress.report）
reports = {nm: stress.report(R, md.Sigma, w6, SHORT, RF) for nm, w6 in W6.items()}
tag = lambda key: pd.concat([r[key].assign(投資人=nm) for nm, r in reports.items()], ignore_index=True)
cols_first = lambda df: df[["投資人"] + [c for c in df.columns if c != "投資人"]]

hist, sc, sh = cols_first(tag("hist")), cols_first(tag("scen")), cols_first(tag("shock"))
hist.to_csv(OUT_DIR / "stress_historical.csv", index=False, encoding="utf-8-sig")
sc.to_csv(OUT_DIR / "stress_scenarios.csv", index=False, encoding="utf-8-sig")
sh.to_csv(OUT_DIR / "stress_equity_shock.csv", index=False, encoding="utf-8-sig")

print("\n=== 1. 歷史最糟窗口（目前配置套進 2018-12 到 2026-09）===")
h = hist.copy()
h["報酬"] = (h["報酬"] * 100).round(1)
print(h.pivot(index="投資人", columns="窗口", values="報酬")[["最糟 1 日", "最糟 20 日", "最糟 60 日", "最糟 250 日", "最大回撤"]].reindex(list(W6)).to_string())
print("\n最大回撤的發生期間：")
for nm in W6:
    r = hist[(hist["投資人"] == nm) & (hist["窗口"] == "最大回撤")].iloc[0]
    print(f"  {nm}：{r['起']} 到 {r['迄']}（{r['報酬'] * 100:.1f}%）")

regimes = next(iter(reports.values()))["regimes"]                    # 各情境的 (Σ, 波動, 相關係數)，與投資人無關
print("\n=== 2. 情境下的組合年化波動（%）與 95% 一年期損失（%，常態、平均報酬 0）===")
t = sc.copy()
t["組合年化波動"] = (t["組合年化波動"] * 100).round(1)
t["95%一年期損失"] = (t["95%一年期損失"] * 100).round(1)
t["相對基準"] = t["相對基準"].round(2)
print(t.pivot(index="情境", columns="投資人", values="組合年化波動").reindex(list(regimes))[list(W6)].to_string())
print("\n95% 一年期損失（%）：")
print(t.pivot(index="情境", columns="投資人", values="95%一年期損失").reindex(list(regimes))[list(W6)].to_string())
print("\n股票類 ETF 之間的平均相關係數（相關性真的在壓力期升高嗎？）：")
for rn, v in next(iter(reports.values()))["corr"].items():
    print(f"  {rn}：{v:.2f}")

print("\n=== 3. 股票類 ETF 一起跌 X% 時的組合損失（%；黃金與定存假設不變）===")
tt = sh.copy()
tt["組合損益"] = (tt["組合損益"] * 100).round(1)
piv = tt.pivot(index="投資人", columns="股市衝擊", values="組合損益").reindex(list(W6))
piv.insert(0, "股票類占比%", [round(reports[n]["exposure"] * 100, 1) for n in piv.index])
print(piv.to_string())

# ---------------------------------------------------------------- 圖 1：回撤曲線
fig, ax = plt.subplots(figsize=(12, 4.8))
for nm, w6 in W6.items():
    d = stress.portfolio_daily(R, w6, RF)
    nav = (1 + d).cumprod()
    ax.plot((nav / nav.cummax() - 1) * 100, label=f"{nm}（{people[nm]['type']}）", lw=1.3)
ax.set_ylabel("從歷史高點下跌（%）")
ax.set_title("壓力測試：目前建議配置套進歷史的回撤（2018-12 到 2026-09）", fontsize=11)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_stress_drawdown.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 圖 2：相關係數 基準 vs 壓力日
labels = [c.replace(".TW", "") for c in R.columns]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
worst20 = [k for k in regimes if k.startswith("最糟 20 日")][0]
for ax, C, ttl in zip(axes, [R.corr().values, regimes[worst20][2]], ["全部資料", worst20]):
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(labels, fontsize=8); ax.set_yticklabels(labels, fontsize=8)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"相關係數：{ttl}", fontsize=10)
fig.colorbar(im, ax=axes, shrink=0.8)
fig.suptitle("相關性在壓力期會升高嗎？（右：股票類最糟 20 日窗口）", fontsize=12)
fig.savefig(OUT_DIR / "fig_stress_corr.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 圖 3：情境下的組合波動
fig, ax = plt.subplots(figsize=(12, 4.6))
names = list(W6)
rns = list(regimes)
x = np.arange(len(names))
wd = 0.16
for k, rn in enumerate(rns):
    s = sc[sc["情境"] == rn].set_index("投資人").loc[names]
    ax.bar(x + (k - 2) * wd, s["組合年化波動"] * 100, wd, label=rn)
ax.set_xticks(x)
ax.set_xticklabels([f"{n}\n{people[n]['type']}" for n in names])
ax.set_ylabel("組合年化波動（%）")
ax.set_title("同一個配置，在不同壓力情境下的風險", fontsize=11)
ax.legend(fontsize=7.5, loc="upper left")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_stress_scenarios.png", dpi=150)
plt.close(fig)
print(f"\n輸出位置：{OUT_DIR}")
