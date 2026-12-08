"""
作業四：Black-Litterman 模型（市場先驗 + 投資人觀點 + 信心 → 後驗報酬 → 最適配置，並和 Markowitz MVO 比較）

流程（對應講義的 5 步）：
  1. 資料：5 檔 ETF 日報酬（2018-12 到 2026-09）→ 共變異數 Σ（年化）
  2. 市場先驗：用 5 檔 ETF 的基金規模比例當市場權重 w_mkt，反推隱含超額報酬 Π = δ Σ w_mkt
  3. 投資人觀點：P（觀點地圖）、Q（觀點數值）、信心 → Ω（觀點不確定性）
  4. 貝氏更新：μ_BL = Π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(Q − PΠ)
  5. 最適配置：用 μ_BL 求權重，並和「歷史平均報酬的 MVO」比較（無限制理論解、不放空、不放空且單檔 ≤ 40%）
  6. 績效分析：把各組配置放回歷史，看累積報酬、年化報酬、波動、Sharpe、最大回撤；
     並做一次「樣本外」檢查（訓練期 2018-12 到 2023-12 估計，測試期 2024-01 到 2026-09 檢驗；切點事先固定，沒有調整）

誠實限制（報告中也要寫）：
  - w_mkt 是 5 檔 ETF 的規模比例，只是「近似的市場組合」，0050 占 74%，Π 幾乎由它決定
  - δ、τ、信心→Ω 的換算都是假設（有做敏感度），不是估計出來的事實
  - 三個觀點是示範用的主觀看法，不是預測；市場權重與觀點都是「現在」的資訊，放進歷史測試帶有後見之明（對 BL 有利）
  - 績效分析只有一段測試期（台股大多頭），沒有交易成本與顯著性檢定，不能推論 BL 一定比 MVO 好

執行：python3 作業四_BL模型.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import black_litterman as bl
from robo_core import config, market

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Microsoft JhengHei", "Noto Sans CJK TC", "Arial Unicode MS"]   # Mac、Windows、Linux 的中文字型依序嘗試
matplotlib.rcParams["axes.unicode_minus"] = False

OUT_DIR = config.PROJECT_DIR / "03_我的產出結果/作業四_輸出"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AUM_FILE = Path(__file__).resolve().parent / "資料" / "etf_aum_snapshot.csv"
RF, CAP = config.RF, config.WEIGHT_CAP
DELTA, TAU = 2.5, 0.05                         # 主結果的假設值（講義例 δ=1.5；δ=2.5 使市場超額報酬約 8%），下面有敏感度

# ---------------------------------------------------------------- 1. 資料
md = market.load_market()
S, names = md.Sigma, md.short
print(f"資料：{md.returns.index[0].date()} 到 {md.returns.index[-1].date()}，{len(md.returns)} 個交易日，資產 {names}")

# ---------------------------------------------------------------- 2. 市場先驗
aum = pd.read_csv(AUM_FILE, encoding="utf-8-sig", dtype={"ETF": str}).set_index("ETF").loc[names]
w_mkt = (aum["資產規模_億元_Yahoo"] / aum["資產規模_億元_Yahoo"].sum()).values
Pi = bl.implied_returns(S, w_mkt, DELTA)
mkt_prem, mkt_vol = float(w_mkt @ Pi), float(np.sqrt(w_mkt @ S @ w_mkt))
print(f"\n=== 2. 市場先驗（δ = {DELTA}）===")
print(pd.DataFrame({"市場權重%": w_mkt * 100, "Π 隱含超額報酬%": Pi * 100, "歷史平均超額報酬%": (md.mu - RF) * 100},
                   index=names).round(2).to_string())
print(f"市場組合：隱含超額報酬 {mkt_prem:.1%}、波動 {mkt_vol:.1%}（= δσ² 的結果；歷史平均超額報酬是多頭樣本，偏高所以不拿來估 δ）")

# ---------------------------------------------------------------- 3. 投資人觀點（超額報酬，年化）
#   每列一個觀點：P 的 +1／−1 表示「誰比誰高」，單一個 1 表示絕對觀點
VIEWS = [
    # (名稱, {資產: 係數}, Q, 信心, 理由)
    ("0050 超額報酬只有 6%", {"0050": 1}, 0.06, 0.50,
     "0050 的台積電占比很高；若 AI 投資放緩，0050 的報酬可能低於市場隱含的 10.7%（老師課堂例）"),
    ("00757 比 0050 高 2%", {"00757": 1, "0050": -1}, 0.02, 0.50,
     "FANG+ 集中在美國大型科技，示範一個『相對』觀點；市場先驗反而隱含 00757 比 0050 低（見上表）"),
    ("00635U 黃金超額報酬 5%", {"00635U": 1}, 0.05, 0.40,
     "避險需求與央行購金的假想理由；市場先驗只給 1.8%。信心較低，故 0.40"),
]
P = np.zeros((len(VIEWS), md.n))
for k, (_, coef, _, _, _) in enumerate(VIEWS):
    for a, c in coef.items():
        P[k, names.index(a)] = c
Q = np.array([v[2] for v in VIEWS])
CONF = np.array([v[3] for v in VIEWS])
Omega = bl.omega_from_confidence(P, S, TAU, CONF)
print(f"\n=== 3. 觀點（τ = {TAU}）===")
print(pd.DataFrame({"觀點": [v[0] for v in VIEWS], "Q%": Q * 100, "市場先驗對同一件事的看法%": (P @ Pi) * 100,
                    "差距 Q−PΠ（百分點）": (Q - P @ Pi) * 100, "信心": CONF, "Ω": np.diag(Omega)}).round(4).to_string(index=False))
print("理由：")
for v in VIEWS:
    print(f"  {v[0]}：{v[4]}")

# ---------------------------------------------------------------- 4. 貝氏更新
mu_bl, M = bl.posterior(S, Pi, P, Q, Omega, TAU)
mu_chk, _ = bl.posterior_precision_form(S, Pi, P, Q, Omega, TAU)
assert np.allclose(mu_bl, mu_chk, atol=1e-10), "兩種公式寫法應該得到同一個後驗"
print("\n=== 4. 後驗報酬（超額報酬，%）===")
post = pd.DataFrame({"歷史平均": (md.mu - RF) * 100, "先驗 Π": Pi * 100, "後驗 μ_BL": mu_bl * 100,
                     "調整量 μ_BL−Π": (mu_bl - Pi) * 100}, index=names).round(2)
print(post.to_string())

# ---------------------------------------------------------------- 5. 最適配置：MVO vs BL
mu_mvo = md.mu - RF                                   # MVO：歷史平均超額報酬
def table(mu):
    w_free = bl.unconstrained_weights(S, mu, DELTA)
    out = {"無限制（理論解）": np.append(w_free, 1 - w_free.sum())}      # 定存 = 1 − 權重和，負數代表借錢（槓桿）
    for label, cap in (("不放空", 1.0), (f"不放空且單檔≤{CAP:.0%}", CAP)):
        w, cash, er, vol = bl.long_only_weights(md, mu, DELTA, cap)
        out[label] = np.append(w, cash)
    return out
res = {"市場權重": {"—": np.append(w_mkt, 0.0)}, "MVO（歷史平均）": table(mu_mvo), "BL（先驗+觀點）": table(mu_bl)}
rows = []
for model, d in res.items():
    for cons, w in d.items():
        w5 = w[:5]
        rows.append({"模型": model, "限制": cons, **{n: w5[i] for i, n in enumerate(names)}, "定存": w[5],
                     "最大單檔": w5.max(), "最小單檔": w5.min(), "放空/槓桿總量": np.abs(w5[w5 < 0]).sum() + max(0.0, w5.sum() - 1),
                     "與市場權重的距離": np.abs(w5 - w_mkt).sum()})
wt = pd.DataFrame(rows)
wt.to_csv(OUT_DIR / "BL_vs_MVO_weights.csv", index=False, encoding="utf-8-sig")
show = wt.copy()
for c in names + ["定存", "最大單檔", "最小單檔", "放空/槓桿總量", "與市場權重的距離"]:
    show[c] = (show[c] * 100).round(1)
print("\n=== 5. 最適權重（%）===")
print(show.to_string(index=False))
post.to_csv(OUT_DIR / "BL_returns.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 敏感度
# (a) 把全部觀點的信心一起從 0 調到 1：BL（不放空、單檔≤40%）的權重怎麼移動
grid = np.linspace(0.0, 1.0, 21)
conf_rows = []
for g in grid:
    c = np.clip(CONF * 0 + g, 1e-6, 1 - 1e-6)
    mu_g, _ = bl.posterior(S, Pi, P, Q, bl.omega_from_confidence(P, S, TAU, c), TAU)
    w, cash, _, _ = bl.long_only_weights(md, mu_g, DELTA, CAP)
    conf_rows.append({"信心": g, **{n: w[i] for i, n in enumerate(names)}, "定存": cash})
conf_df = pd.DataFrame(conf_rows)
conf_df.to_csv(OUT_DIR / "BL_sensitivity_confidence.csv", index=False, encoding="utf-8-sig")

# (b) τ、δ、市場權重（規模比例 vs 等權）
sens = []
w_eq = np.ones(md.n) / md.n
# 注意：Ω 由信心用 τ 換算（Ω ∝ τ）時，τ 在公式裡會互相抵銷，μ_BL 不會變；所以另外「固定 Ω」再改 τ，才看得到 τ 的作用
for label, wm, d, t, fixed in [("主結果", w_mkt, DELTA, TAU, False),
                               ("τ = 0.01（Ω 隨 τ 換算）", w_mkt, DELTA, 0.01, False), ("τ = 0.01（Ω 固定）", w_mkt, DELTA, 0.01, True),
                               ("τ = 0.10（Ω 固定）", w_mkt, DELTA, 0.10, True),
                               ("δ = 1.5", w_mkt, 1.5, TAU, False), ("δ = 3.5", w_mkt, 3.5, TAU, False),
                               ("市場權重改等權", w_eq, DELTA, TAU, False)]:
    pi_s = bl.implied_returns(S, wm, d)
    om_s = Omega if fixed else bl.omega_from_confidence(P, S, t, CONF)
    mu_s, _ = bl.posterior(S, pi_s, P, Q, om_s, t)
    w, cash, er, vol = bl.long_only_weights(md, mu_s, d, CAP)
    sens.append({"設定": label, **{n: w[i] * 100 for i, n in enumerate(names)}, "定存": cash * 100})
sens = pd.DataFrame(sens).round(1)
sens.to_csv(OUT_DIR / "BL_sensitivity_params.csv", index=False, encoding="utf-8-sig")
print(f"\n=== 敏感度：BL（不放空、單檔≤{CAP:.0%}）權重 % ===")
print(sens.to_string(index=False))

# ---------------------------------------------------------------- 圖
colors = ["#1f4e79", "#7fb0dc", "#2e8b57", "#d4a72c", "#c0504d", "#aaaaaa"]
fig, ax = plt.subplots(figsize=(10, 4.6))
x, wd = np.arange(md.n), 0.27
ax.bar(x - wd, (md.mu - RF) * 100, wd, label="歷史平均（MVO 用）", color="#999999")
ax.bar(x, Pi * 100, wd, label="先驗 Π（市場隱含）", color="#7fb0dc")
ax.bar(x + wd, mu_bl * 100, wd, label="後驗 μ_BL", color="#1f4e79")
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel("年化超額報酬（%）")
ax.set_title(f"三種預期報酬輸入（δ={DELTA}、τ={TAU}）：歷史平均偏高又散亂，BL 在先驗附近依觀點調整", fontsize=10.5)
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT_DIR / "fig_BL_returns.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=False)
for ax, cons in zip(axes, ["無限制（理論解）", "不放空", f"不放空且單檔≤{CAP:.0%}"]):
    labs = ["市場", "MVO", "BL"]
    mat = np.array([np.append(w_mkt, 0.0), res["MVO（歷史平均）"][cons], res["BL（先驗+觀點）"][cons]])
    pos_bottom, neg_bottom = np.zeros(3), np.zeros(3)
    for j in range(6):
        v = mat[:, j] * 100
        bottom = np.where(v >= 0, pos_bottom, neg_bottom)
        ax.bar(labs, v, bottom=bottom, color=colors[j], label=(names + ["定存"])[j])
        pos_bottom += np.where(v >= 0, v, 0); neg_bottom += np.where(v < 0, v, 0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(cons, fontsize=10.5); ax.set_ylabel("權重（%）"); ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("MVO（歷史平均報酬）vs BL（市場先驗 + 觀點）：同一組 Σ、同一個 δ，差別只在預期報酬的輸入", fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT_DIR / "fig_BL_vs_MVO_weights.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.stackplot(conf_df["信心"], *[conf_df[c] * 100 for c in names + ["定存"]], labels=names + ["定存"], colors=colors)
ax.set_xlabel("所有觀點的信心（0 = 完全不信自己的觀點，1 = 完全確信）")
ax.set_ylabel(f"權重（%；不放空、單檔≤{CAP:.0%}）")
ax.set_title("信心如何控制『偏離市場多少』：左邊 = 先驗配置，右邊 = 觀點主導", fontsize=10.5)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax.set_xlim(0, 1)
fig.tight_layout(); fig.savefig(OUT_DIR / "fig_BL_confidence.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 6. 績效分析
# 做法：把「固定權重」每天再平衡地放回歷史（和作業三的回測同一個近似）。權重怎麼來：
#   MVO         歷史平均報酬 → 不放空、單檔 ≤ 40%
#   BL（有觀點）市場先驗 + 三個觀點 → 同樣的限制
#   BL（無觀點）只有市場先驗（沒有我的觀點，避開觀點的後見之明）
#   市場權重    5 檔 ETF 的規模比例（對照基準）
#   等權重      各 20%（對照基準）
# 兩個檢查：(A) 全樣本回放（權重用全部資料估計，所以是樣本內，偏樂觀）；
#           (B) 樣本外：只用 2018-12 到 2023-12 的資料估計 Σ、μ，權重固定後拿去跑 2024-01 到 2026-09
from robo_core import analytics

def _weights_from(md_x):
    """用一段資料估計 Σ、（歷史）μ，回傳四組 (5 檔權重, 定存比例)"""
    Sx = md_x.Sigma
    out = {}
    w, c, _, _ = bl.long_only_weights(md_x, md_x.mu - RF, DELTA, CAP)
    out["MVO（歷史平均）"] = (w, c)
    Pi_x = bl.implied_returns(Sx, w_mkt, DELTA)
    mu_v, _ = bl.posterior(Sx, Pi_x, P, Q, bl.omega_from_confidence(P, Sx, TAU, CONF), TAU)
    for label, mu_ in (("BL（有觀點）", mu_v), ("BL（無觀點，只有市場先驗）", Pi_x)):
        w, c, _, _ = bl.long_only_weights(md_x, mu_, DELTA, CAP)
        out[label] = (w, c)
    out["市場權重（規模比例）"] = (w_mkt.copy(), 0.0)
    out["等權重"] = (np.ones(md.n) / md.n, 0.0)
    return out

def _perf_table(weight_sets, rets):
    rows = []
    for label, (w5, cash) in weight_sets.items():
        daily = pd.Series(rets.values @ w5 + cash * RF / config.TRADING_DAYS, index=rets.index)
        m = analytics.metrics(daily, RF)
        yearly = daily.groupby(daily.index.year).apply(lambda x: np.prod(1 + x) - 1)
        rows.append({"組合": label, **{n: w5[i] for i, n in enumerate(names)}, "定存": cash, **m,
                     "最差日曆年": yearly.min()})
    return pd.DataFrame(rows)

R = md.returns
SPLIT = "2023-12-31"                                   # 事先固定的切點，沒有因為結果而調整
train, test = R[:SPLIT], R[R.index > SPLIT]
perf_full = _perf_table(_weights_from(md), R)
perf_test = _perf_table(_weights_from(market.MarketData.from_returns(train)), test)
perf_full.insert(0, "檢驗", "全樣本回放（樣本內）")
perf_test.insert(0, "檢驗", f"樣本外（訓練 {train.index[0].date()}～{train.index[-1].date()}；測試 {test.index[0].date()}～{test.index[-1].date()}）")
perf = pd.concat([perf_full, perf_test], ignore_index=True)
perf.to_csv(OUT_DIR / "BL_performance.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
for title, df in (("全樣本回放（樣本內，偏樂觀）", perf_full), ("樣本外（只用 2018-12～2023-12 估計，測試 2024-01～2026-09）", perf_test)):
    show = df.drop(columns=["檢驗"]).copy()
    for c in names + ["定存", "累積報酬", "年化報酬", "年化波動", "最大回撤", "最差日曆年"]:
        show[c] = (show[c] * 100).round(1)
    show["Sharpe"] = show["Sharpe"].round(2)
    print(f"\n=== 6. 績效分析：{title} ===")
    print(show.to_string(index=False))
print("\n解讀注意：這是一段多頭、一個切點、沒有交易成本；市場權重與觀點都是現在的資訊，放進歷史有後見之明；"
      "所以只能說『BL 的配置比 MVO 溫和、風險較低』，不能說 BL 的報酬一定更高。")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, (ttl, ws, rets) in zip(axes, [("全樣本回放（樣本內，偏樂觀）", _weights_from(md), R),
                                       ("樣本外：2018-12～2023-12 估計，2024-01～2026-09 檢驗", _weights_from(market.MarketData.from_returns(train)), test)]):
    for label, (w5, cash) in ws.items():
        d = pd.Series(rets.values @ w5 + cash * RF / config.TRADING_DAYS, index=rets.index)
        ax.plot((1 + d).cumprod() * 100, label=label, lw=2 if "BL（有觀點）" in label else 1.2)
    ax.set_title(ttl, fontsize=10.5); ax.set_ylabel("淨值（起點 = 100）"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.suptitle("績效分析：同樣的 Σ、δ、限制，只有預期報酬的來源不同（固定權重、每日再平衡的近似；不含成本）", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT_DIR / "fig_BL_performance.png", dpi=150); plt.close(fig)

print(f"\n輸出位置：{OUT_DIR}")
