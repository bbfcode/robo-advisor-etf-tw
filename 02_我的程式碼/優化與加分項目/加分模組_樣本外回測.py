"""
優化與加分項目 4：樣本外回測（walk-forward）

回答一個問題：作業三的績效好看，是因為方法好，還是因為「用同一段資料挑權重又拿來算績效」？
做法：每年底只用「截至當時」的資料重新求最適配置，隔年才檢驗（測試期 2021 到 2026-09）。
三條線對照：
  樣本外（walk-forward）  每年只用過去資料重新配置，沒偷看未來，這是機器人上線後真的會遇到的情況
  樣本內（作業三）        用 2018～2026 全部資料挑出的權重，拿來算 2021～2026 的績效（先看過答案）
  0050 買進持有          最簡單的基準：什麼都不做，全買 0050

另外比較「當時預期」與「事後實現」：每年底算出的預期報酬與波動，跟隔年實際發生的差多少。

執行：python3 加分模組_樣本外回測.py
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import analytics, config, market, optimize, profiling, walkforward

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.BONUS_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIRST_TEST_YEAR = 2021
CAP, RF = config.WEIGHT_CAP, config.RF
ASSET_COLORS = ["#3b6fb6", "#7fb0dc", "#2f8f83", "#d4a72c", "#9b59b6", "#b0b0b0"]   # 5 檔 + 定存

md = market.load_market()
R = md.returns
bench = R["0050.TW"][R.index.year >= FIRST_TEST_YEAR]                  # 0050 買進持有

results, metric_rows, weight_rows, fc_rows = {}, [], [], []
for full_name, ans in profiling.SIM_INVESTORS.items():
    nm = full_name.split("（")[0]
    p = profiling.profile_with_A(ans)
    wts, wf_daily, forecast = walkforward.walk_forward(R, p["A"], CAP, RF, FIRST_TEST_YEAR)
    w_full, cash_full, _, _ = optimize.optimal_portfolio(md, p["A"], CAP, RF)          # 作業三：用全部資料挑權重
    is_daily = walkforward.static_daily(R, np.append(w_full, cash_full), RF, FIRST_TEST_YEAR)
    results[nm] = dict(type=p["type"], wf=wf_daily, ins=is_daily, wts=wts, forecast=forecast)

    for label, d in [("樣本外 walk-forward", wf_daily), ("樣本內（作業三權重）", is_daily), ("0050 買進持有", bench)]:
        metric_rows.append({"投資人": nm, "風險類型": p["type"], "方法": label, **analytics.metrics(d, RF)})
    for y, row in wts.iterrows():
        weight_rows.append({"投資人": nm, "測試年": y, **row.to_dict()})
    for y in wts.index:
        real = wf_daily[wf_daily.index.year == y]
        n_days = len(real)
        fc_rows.append({"投資人": nm, "測試年": y, "當時預期報酬": forecast.loc[y, "預期報酬"],
                        "當時預期波動": forecast.loc[y, "預期波動"],
                        "事後實現報酬": float((1 + real).prod() ** (252 / n_days) - 1),   # 年化，部分年度也可比
                        "事後實現波動": float(real.std() * np.sqrt(252)), "交易日數": n_days})

met = pd.DataFrame(metric_rows)
met.to_csv(OUT_DIR / "oos_metrics.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(weight_rows).to_csv(OUT_DIR / "oos_weights.csv", index=False, encoding="utf-8-sig")
fc = pd.DataFrame(fc_rows)
fc.to_csv(OUT_DIR / "oos_forecast_vs_realized.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print(f"測試期 {FIRST_TEST_YEAR}-01 到 {R.index[-1].date()}（{len(bench)} 個交易日）；每年用過去資料重新配置\n")
show = met.copy()
for c in ["累積報酬", "年化報酬", "年化波動", "最大回撤"]:
    show[c] = (show[c] * 100).round(1)
show["Sharpe"] = show["Sharpe"].round(2)
print(show.to_string(index=False))

# ---------------------------------------------------------------- 圖 1：累積淨值
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for ax, (nm, d) in zip(axes.ravel(), results.items()):
    for series, lab, col, ls in [(d["wf"], "樣本外 walk-forward", "#1f4e79", "-"),
                                 (d["ins"], "樣本內（作業三權重）", "#d62728", "--"),
                                 (bench, "0050 買進持有", "#999999", ":")]:
        ax.plot((1 + series).cumprod() * 100, label=lab, color=col, ls=ls, lw=1.8)
    ax.set_title(f"{nm}（{d['type']}）", fontsize=11)
    ax.set_ylabel("淨值（測試期起點 = 100）")
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8.5)
fig.suptitle(f"樣本外回測：誠實的績效 vs 看過答案的績效（測試期 {FIRST_TEST_YEAR} 年起）", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT_DIR / "fig_oos_cumulative.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 圖 2：每年的權重怎麼變
labels6 = config.SHORT + ["定存"]
fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
for ax, (nm, d) in zip(axes, results.items()):
    bottom = np.zeros(len(d["wts"]))
    for j, lab in enumerate(labels6):
        v = d["wts"][lab].values * 100
        ax.bar(d["wts"].index.astype(str), v, bottom=bottom, color=ASSET_COLORS[j], label=lab, edgecolor="white")
        bottom += v
    ax.set_title(f"{nm}（{d['type']}）", fontsize=10)
    ax.set_xlabel("測試年（權重只用前一年底以前的資料算）")
    ax.tick_params(axis="x", labelsize=8)
axes[0].set_ylabel("配置比例（%）")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=9, frameon=False)
fig.suptitle("walk-forward 每年重新配置的權重：同一個人，權重會隨資料變動", fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(OUT_DIR / "fig_oos_weights.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 圖 3：當時預期 vs 事後實現（年化報酬）
fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
for ax, nm in zip(axes, results):
    g = fc[fc["投資人"] == nm]
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["當時預期報酬"] * 100, 0.4, color="#aab8c8", label="當時預期（用過去資料估）")
    ax.bar(x + 0.2, g["事後實現報酬"] * 100, 0.4, color="#1f4e79", label="事後實現（隔年實際）")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(g["測試年"].astype(str), fontsize=8)
    ax.set_title(f"{nm}（{results[nm]['type']}）", fontsize=10)
axes[0].set_ylabel("年化報酬（%）")
axes[0].legend(fontsize=8)
fig.suptitle("預期 vs 實現：每年底的預期報酬，隔年真的達到了嗎？（2026 年只有 9 個月，已年化）", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT_DIR / "fig_oos_forecast_vs_realized.png", dpi=150)
plt.close(fig)

print("\n=== 當時預期 vs 事後實現（年化報酬，%）===")
t = fc.copy()
for c in ["當時預期報酬", "事後實現報酬", "當時預期波動", "事後實現波動"]:
    t[c] = (t[c] * 100).round(1)
print(t.drop(columns="交易日數").to_string(index=False))
gap = (fc["事後實現報酬"] - fc["當時預期報酬"]).groupby(fc["投資人"]).mean() * 100
print("\n平均落差（實現 − 預期，百分點）：", {k: round(v, 1) for k, v in gap.items()})
print(f"\n輸出位置：{OUT_DIR}")
