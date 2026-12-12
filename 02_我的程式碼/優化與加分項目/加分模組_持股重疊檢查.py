"""
優化與加分項目 3：持股重疊檢查（穿透式持股，look-through）

老師第 7 週：「0050 加科技 ETF，兩檔都持有台積電，台積電曝險超過原本目標還不知道。
分散要看整體持倉，不是 ETF 數量。」

計算來自共用套件 robo_core.analytics，這支程式負責串起來與畫圖：
  1. ETF 兩兩重疊度：兩檔 ETF 共同持有的股票，各自取較小的權重加總（Σ min）。
     0% = 完全不重疊，100% = 持股完全一樣。
  2. 每位投資人的「單一股票總曝險」：把他買的每檔 ETF 拆開來看，台積電實際占他全部資金多少？
     單一股票曝險 = Σ（ETF 的資金權重 × 該股票在 ETF 內的權重）

資料：資料/etf_holdings_snapshot.csv（MoneyDJ，2026-11-04～05 的持股快照，來源寫在檔案裡）。

限制（報告要誠實寫）：
  - 00646（約 500 檔）只取與 00757 成分股相同的 11 檔。00757 只有 10 檔，這 10 檔在 00646 都找得到，
    所以 00646 與 00757 的重疊度是精確值；但 00646 的其他持股沒進資料，不影響本模組的兩項結果。
  - 00635U 是黃金期貨 ETF，沒有股票，重疊度一律 0。
  - 持股是 2026-11 的快照，不是 2018～2026 回測期間的持股。

執行：python3 加分模組_持股重疊檢查.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import analytics, config, market, optimize, profiling

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.BONUS_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_ETFS = config.SHORT                                           # 0050、0056、00646、00635U、00757

holdings, names = analytics.load_holdings()

# ---------------------------------------------------------------- 1. 兩兩重疊度
ov = analytics.overlap_matrix(holdings, ALL_ETFS)
ov.round(4).to_csv(OUT_DIR / "overlap_matrix.csv", encoding="utf-8-sig")

common_tw = holdings["0050"].index.intersection(holdings["0056"].index)
print("=== ETF 兩兩重疊度（Σ min，%）===")
print((ov * 100).round(1).to_string())
print(f"\n0050 與 0056 共同持有 {len(common_tw)} 檔股票")
top_common = pd.DataFrame({"0050": holdings["0050"][common_tw], "0056": holdings["0056"][common_tw]})
top_common["較小者"] = top_common.min(axis=1)
top_common.index = [names[i] for i in top_common.index]
print((top_common.sort_values("較小者", ascending=False).head(6) * 100).round(2).to_string())

# 圖 1：重疊矩陣熱圖
fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(ov.values * 100, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(len(ALL_ETFS)))
ax.set_yticks(range(len(ALL_ETFS)))
ax.set_xticklabels(ALL_ETFS)
ax.set_yticklabels(ALL_ETFS)
for i in range(len(ALL_ETFS)):
    for j in range(len(ALL_ETFS)):
        v = ov.values[i, j] * 100
        ax.text(j, i, f"{v:.0f}%" if v >= 0.5 else "0%", ha="center", va="center",
                color="white" if v > 55 else "black", fontsize=10)
ax.set_title("ETF 兩兩持股重疊度（共同持股取較小權重加總）", fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.text(0.5, 0.01, "00646 只取 00757 的 10 檔成分股對應的權重；00635U 為黃金期貨，無股票", ha="center", fontsize=7.5)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT_DIR / "fig_overlap_matrix.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 2. 穿透式單一股票曝險
md = market.load_market()
rows, groups = [], {}
for full_name, ans in profiling.SIM_INVESTORS.items():
    person = full_name.split("（")[0]
    p = profiling.profile_with_A(ans)
    w, cash, _, _ = optimize.optimal_portfolio(md, p["A"], config.WEIGHT_CAP)
    expo = analytics.lookthrough(holdings, dict(zip(md.short, w)))
    groups[person] = (p["type"], expo)
    for code, v in expo.items():
        rows.append({"投資人": person, "風險類型": p["type"], "股票": names[code], "代碼": code, "占全部資金": v})
lt = pd.DataFrame(rows)
lt.to_csv(OUT_DIR / "lookthrough_exposure.csv", index=False, encoding="utf-8-sig")

print("\n=== 穿透式單一股票曝險：每位投資人前 5 名（占全部資金 %）===")
for person, (_, expo) in groups.items():
    print(f"{person}：" + "、".join(f"{names[c]} {v * 100:.1f}%" for c, v in expo.head(5).items()))

# 圖 2：每位投資人前 8 大單一股票曝險
fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharex=True)
for _ax in axes:
    _ax.set_xlim(0, 30)
for ax, (person, (type_, expo)) in zip(axes, groups.items()):
    top = expo.head(8).iloc[::-1]
    labels = [names[c] for c in top.index]
    ax.barh(labels, top.values * 100, color="#4c78a8")
    for y, v in enumerate(top.values * 100):
        ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_title(f"{person}（{type_}）", fontsize=10)
    ax.set_xlabel("占全部資金（%）")
fig.suptitle("穿透式持股：買了 ETF 之後，單一股票實際占你多少錢？", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT_DIR / "fig_lookthrough_top.png", dpi=150)
plt.close(fig)
print(f"\n輸出位置：{OUT_DIR}")
