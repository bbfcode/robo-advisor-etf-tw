# %% [markdown]
# # 作業二：Modern Portfolio Theory — Opportunity Set & Minimum Variance Portfolio
# Part I：資產選擇與資料蒐集
#
# 流程：下載價格 → 整理日期 → 檢查缺值 → 計算報酬 → 建立報酬矩陣

# %%
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")   # 隱藏 LibreSSL 版本警告（不影響計算）

# 所有設定集中在這裡，方便檢查與修改
TICKERS = {
    "0050.TW":   "元大台灣50（台股大盤）",
    "0056.TW":   "元大高股息（台股高股息）",
    "00646.TW":  "元大S&P500（美股大盤，台幣計價）",
    "00635U.TW": "元大S&P黃金（黃金，台幣計價）",
    "00757.TW":  "統一FANG+（美股大型科技，台幣計價）",
}
START = "2018-12-06"               # 00757 的第一個真實交易日（證交所官方資料；Yahoo 在此之前有成交量為 0 的參考價）
END_INCLUSIVE = "2026-09-30"      # yfinance 的 end 不含當天，下載時會加一天
OUT_DIR = Path("../../03_我的產出結果/作業二_輸出").resolve() if "__file__" not in globals() \
    else (Path(__file__).resolve().parent / "../../03_我的產出結果/作業二_輸出").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE = OUT_DIR / "price_cache_raw_and_adj.csv"

# %% [markdown]
# ## 1. 讀取價格資料
# 同時下載「原始收盤價 Close」與「調整後收盤價 Adj Close」。
# 規則要求使用 Adjusted Close；保留兩者是為了比較配息還原的差異。

# %%
end_exclusive = (pd.Timestamp(END_INCLUSIVE) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

if CACHE.exists():
    raw = pd.read_csv(CACHE, header=[0, 1], index_col=0, parse_dates=True)
    print("讀取本機快取：", CACHE.name)
else:
    raw = yf.download(list(TICKERS), start=START, end=end_exclusive,
                      auto_adjust=False, progress=False, group_by="column")
    raw.to_csv(CACHE)
    print("已從 yfinance 下載並存成快取：", CACHE.name)

adj = raw["Adj Close"].copy()     # 調整後收盤價（作業使用）
close = raw["Close"].copy()       # 原始收盤價（只用來比較）
print("原始資料形狀（列 × 欄）：", raw.shape)

# 每檔資產「第一個有成交量的日期」：成交量為 0 的列是上市前的參考價，不是真實成交
vol = raw["Volume"][list(TICKERS)]
first_traded = vol.apply(lambda s: s[s > 0].index.min())
print("每檔第一個有成交量的日期：")
print(first_traded.dt.date.to_string())
assert first_traded.max() <= pd.Timestamp(START), \
    f"START 不可早於最晚上市日 {first_traded.max().date()}，否則會包含上市前的參考價"

# %% [markdown]
# ## 2. 整理日期與基本檢查

# %%
adj.index = pd.to_datetime(adj.index)
adj = adj.sort_index()
close = close.sort_index()
adj = adj[list(TICKERS)]          # 欄位依自訂順序排列
close = close[list(TICKERS)]

print("重複日期筆數：", int(adj.index.duplicated().sum()))
print("日期是否遞增：", adj.index.is_monotonic_increasing)
print("資料期間：", adj.index.min().date(), "到", adj.index.max().date(), "，共", len(adj), "列")

summary = pd.DataFrame({
    "名稱": pd.Series(TICKERS),
    "第一筆有效日期": adj.apply(lambda s: s.first_valid_index().date()),
    "最後一筆有效日期": adj.apply(lambda s: s.last_valid_index().date()),
    "有效筆數": adj.notna().sum(),
    "缺值筆數": adj.isna().sum(),
})
print(summary.to_string())

# %% [markdown]
# ## 3. 檢查缺值（先檢查、不自動處理）
# 缺值是否出現在所有資產「同一天」？若是，通常是休市或資料未更新；若只有某檔缺，才可能是資料問題。

# %%
na_rows = adj[adj.isna().any(axis=1)]
print("至少一檔缺值的日期數：", len(na_rows))
if len(na_rows):
    print(na_rows.assign(缺值檔數=na_rows.isna().sum(axis=1)).to_string())

# %% [markdown]
# ## 4. 檢查調整後價格與原始價格的差異（配息還原）

# %%
ratio = (adj / close)
print("調整後價格 ÷ 原始價格（第一天，越小代表歷史配息還原越多）：")
print(ratio.apply(lambda s: s.dropna().iloc[0]).round(4).to_string())
print("最後一天：")
print(ratio.apply(lambda s: s.dropna().iloc[-1]).round(4).to_string())

# %% [markdown]
# ## 5. 暫時計算日報酬，只用來檢查異常值（尚未做最終缺值處理）

# %%
tmp_ret = adj.pct_change(fill_method=None)       # 今天 ÷ 昨天 - 1；遇到缺值不自動填補
extreme = tmp_ret.stack()[tmp_ret.stack().abs() > 0.07].sort_values()
print("單日報酬絕對值超過 7% 的筆數：", len(extreme))
print(extreme.round(4).to_string() if len(extreme) else "（無）")

# %% [markdown]
# ## 6. 與證交所官方資料交叉核對
# 極端單日報酬可能是資料錯誤，也可能是真實行情。
# 用台灣證券交易所（TWSE）官方「各日成交資訊」核對原始收盤價，確認 Yahoo 資料是否與官方一致。

# %%
import json
import time
import urllib.request


def twse_daily_close(stock_no, yyyymm):
    """向證交所查詢某月份的每日收盤價，回傳 Series（索引為西元日期）。"""
    url = ("https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY"
           f"?date={yyyymm}01&stockNo={stock_no}&response=json")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    rows = {}
    for r in data.get("data", []):
        roc_y, m, d = r[0].split("/")
        date = pd.Timestamp(int(roc_y) + 1911, int(m), int(d))
        rows[date] = float(r[6].replace(",", ""))
    return pd.Series(rows, dtype=float)


CHECK_MONTHS = ["202003", "202504"]     # 新冠疫情崩盤月份、美國關稅衝擊月份
check_rows = []
for t in TICKERS:
    code = t.replace(".TW", "")
    for ym in CHECK_MONTHS:
        official = twse_daily_close(code, ym)
        mine = close[t].dropna()
        mine = mine[(mine.index.strftime("%Y%m") == ym)]
        joined = pd.concat([official.rename("證交所"), mine.rename("Yahoo")], axis=1).dropna()
        diff = (joined["證交所"] - joined["Yahoo"]).abs()
        ratio_of = joined["證交所"] / joined["Yahoo"]          # 若有股票分割，整個月會是固定倍數
        same_price = bool(len(joined) > 0 and diff.max() < 0.011)
        const_ratio = bool(len(joined) > 0 and ratio_of.std() < 0.002)
        check_rows.append({"代號": t, "月份": ym, "比對天數": len(joined),
                           "最大價差": round(float(diff.max()), 4) if len(joined) else None,
                           "價格比(證交所÷Yahoo)": round(float(ratio_of.median()), 3),
                           "判定": "價格一致" if same_price else ("固定倍數（分割調整）" if const_ratio else "需檢查")})
        time.sleep(1.5)                  # 避免請求太快被證交所限流
print(pd.DataFrame(check_rows).to_string(index=False))

# %% [markdown]
# **核對結論**
# - 0056、00646、00635U、00757：Yahoo 原始收盤價與證交所逐日完全一致（2020-03、2025-04 兩個月最大價差 0.000），
#   極端單日報酬是真實行情。
# - 0050：價格比固定為 4.0。證交所官方價格在 2025-06-10 為 188.65、2025-06-18 為 47.57（約四分之一），
#   判斷為 1 拆 4 的股票分割；Yahoo 已把歷史價格往回調整，價格是連續的（47.16 → 47.57）。
#   因此本作業一律使用 Yahoo 的調整後收盤價；若直接用證交所原始價格，分割當天會出現假的 -75% 報酬。
# - 00757 的起點：證交所官方資料顯示第一個交易日為 2018-12-06；Yahoo 在 2018-11-27 到 2018-12-04 有成交量為 0 的
#   上市前參考價，不是真實成交，因此資料起點設為 2018-12-06（程式第 1 節有「第一個有成交量日期」的檢查）。


# %% [markdown]
# ## 7. 計算日報酬並建立報酬矩陣（Return Matrix）
# 日報酬 = 今日調整後收盤價 ÷ 昨日調整後收盤價 - 1。
# 缺值檢查結果為 0，且 5 檔都是台股（同一個交易日曆），日期天然對齊，不需要刪列或填補。
# 極端值是真實行情（證交所已核對），不刪除。

# %%
assert adj.isna().sum().sum() == 0, "仍有缺值，需要先處理"
returns = adj.pct_change().dropna()          # 第一天沒有「昨天」，所以少 1 列
returns.index.name = "Date"

print("報酬矩陣形狀（交易日 × 資產）：", returns.shape)
print("報酬矩陣期間：", returns.index.min().date(), "到", returns.index.max().date())
print("是否有 NaN：", bool(returns.isna().any().any()))
print(returns.head().round(5).to_string())

# %%
returns.to_csv(OUT_DIR / "return_matrix_daily.csv")
adj.to_csv(OUT_DIR / "adj_close_clean.csv")
summary.to_csv(OUT_DIR / "part1_asset_summary.csv", encoding="utf-8-sig")
print("已輸出：return_matrix_daily.csv、adj_close_clean.csv、part1_asset_summary.csv ->", OUT_DIR)

# %% [markdown]
# # Part II：報酬與風險分析
# 對每項資產計算：Average Return、Annualized Return、Standard Deviation、Annualized Volatility；
# 並建立 Correlation Matrix 與 Covariance Matrix，回答 Q1 到 Q3。

# %%
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

TRADING_DAYS = 252                                    # 一年約 252 個交易日（第三、四週講義）
n_ret = len(returns)
years = (returns.index[-1] - adj.index[0]).days / 365.25   # 資料涵蓋的年數（日曆年）
print(f"報酬天數 {n_ret}，涵蓋 {years:.2f} 年")

# %% [markdown]
# ## 1. 報酬與風險統計表
# - Average Return：日平均報酬
# - Annualized Return（算術）：日平均 × 252
# - Annualized Return（幾何）：(1 + 累積報酬)^(1/年數) - 1，對應講義 AR = (1+R)^(1/y) - 1，考慮複利
# - Standard Deviation：日報酬樣本標準差（n-1）
# - Annualized Volatility：日標準差 × √252

# %%
cum_return = adj.iloc[-1] / adj.iloc[0] - 1           # 期間累積報酬（調整後價格）
stats_tbl = pd.DataFrame({
    "Average Return (日)":            returns.mean(),
    "Annualized Return (算術)":       returns.mean() * TRADING_DAYS,
    "Annualized Return (幾何)":       (1 + cum_return) ** (1 / years) - 1,
    "Standard Deviation (日)":        returns.std(ddof=1),
    "Annualized Volatility":          returns.std(ddof=1) * np.sqrt(TRADING_DAYS),
})
stats_tbl.insert(0, "名稱", pd.Series(TICKERS))
stats_tbl.to_csv(OUT_DIR / "part2_return_risk_stats.csv", encoding="utf-8-sig")

show = stats_tbl.copy()
for c in show.columns[1:]:
    show[c] = (show[c] * 100).round(3).astype(str) + "%"
print(show.to_string())

# %% [markdown]
# ## 2. 相關矩陣與共變異數矩陣

# %%
corr = returns.corr()                                  # 相關係數矩陣（日報酬）
cov_daily = returns.cov()                              # 共變異數矩陣（日）
cov_annual = cov_daily * TRADING_DAYS                  # 年化共變異數矩陣（× 252）
corr.to_csv(OUT_DIR / "part2_correlation_matrix.csv")
cov_daily.to_csv(OUT_DIR / "part2_covariance_matrix_daily.csv")
cov_annual.to_csv(OUT_DIR / "part2_covariance_matrix_annualized.csv")
print("Correlation Matrix"); print(corr.round(3).to_string())
print("\nCovariance Matrix（日）"); print(cov_daily.round(8).to_string())
print("\nCovariance Matrix（年化 × 252）"); print(cov_annual.round(5).to_string())

# %% [markdown]
# ## 3. 驗證：不用 pandas，用純 Python 重算一次，確認結果一致

# %%
# (a) 矩陣基本性質
assert np.allclose(corr, corr.T), "相關矩陣必須對稱"
assert np.allclose(np.diag(corr), 1.0), "相關矩陣對角線必須為 1"
assert np.allclose(np.diag(cov_daily), returns.var(ddof=1)), "共變異數對角線 = 變異數"
assert np.allclose(np.sqrt(np.diag(cov_annual)), stats_tbl["Annualized Volatility"]), "年化波動 = √年化變異數"

# (b) 用純 Python 迴圈（不依賴 pandas/numpy 的統計函式）重算兩檔資產
def manual_stats(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, var ** 0.5

for t in ["0056.TW", "00757.TW"]:
    vals = returns[t].tolist()
    m, s = manual_stats(vals)
    assert abs(m - stats_tbl.loc[t, "Average Return (日)"]) < 1e-12
    assert abs(s - stats_tbl.loc[t, "Standard Deviation (日)"]) < 1e-12
    assert abs(s * (TRADING_DAYS ** 0.5) - stats_tbl.loc[t, "Annualized Volatility"]) < 1e-12
    print(f"{t}: 手算平均 {m:.6f}、標準差 {s:.6f}，與表格一致")

# (c) 手算相關係數：Cov(A, B) / (σA × σB)
a, b = returns["0050.TW"].tolist(), returns["00646.TW"].tolist()
ma, mb = sum(a) / len(a), sum(b) / len(b)
cov_ab = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) - 1)
rho_manual = cov_ab / (manual_stats(a)[1] * manual_stats(b)[1])
assert abs(rho_manual - corr.loc["0050.TW", "00646.TW"]) < 1e-12
print(f"手算 0050 與 00646 相關係數 = {rho_manual:.6f}，與矩陣一致")

# (d) 恆等式：把每日報酬連乘，應該等於調整後價格的期末 ÷ 期初
for t in TICKERS:
    assert abs((1 + returns[t]).prod() - adj[t].iloc[-1] / adj[t].iloc[0]) < 1e-9
print("所有資產：日報酬連乘 = 期末價 ÷ 期初價，全部通過")

# %% [markdown]
# ## 4. 相關矩陣熱圖

# %%
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(corr.values, cmap="RdYlBu_r", vmin=-1, vmax=1)
labels = [t.replace(".TW", "") for t in corr.columns]
ax.set_xticks(range(len(labels)), labels=labels)
ax.set_yticks(range(len(labels)), labels=labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=11)
ax.set_title(f"日報酬相關矩陣（{returns.index.min():%Y-%m} 至 {returns.index.max():%Y-%m}）")
fig.colorbar(im, ax=ax, label="相關係數 ρ")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_correlation_heatmap.png", dpi=160)
plt.close(fig)
print("已存：fig_correlation_heatmap.png")

# %% [markdown]
# ## 5. Q1 到 Q3：由程式找出答案
# Q1 哪些資產彼此相關性最高？ Q2 哪些資產具有較低或負相關性？ Q3 哪些資產可能有較好的分散效果？

# %%
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(ascending=False)
pairs.index = [f"{a.replace('.TW','')} - {b.replace('.TW','')}" for a, b in pairs.index]
print("所有資產配對的相關係數（由高到低）：")
print(pairs.round(3).to_string())
print(f"\n最高：{pairs.index[0]}，ρ = {pairs.iloc[0]:.3f}")
print(f"最低：{pairs.index[-1]}，ρ = {pairs.iloc[-1]:.3f}")
print("負相關的配對數：", int((pairs < 0).sum()))

avg_corr = (corr.sum() - 1) / (len(corr) - 1)           # 每檔資產與其他 4 檔的平均相關係數
print("\n每檔資產與其他資產的平均相關係數（越低，分散貢獻越大）：")
print(avg_corr.sort_values().round(3).to_string())
pairs.to_csv(OUT_DIR / "part2_pairwise_correlation.csv", header=["rho"], encoding="utf-8-sig")

# %% [markdown]
# ## 6. 補充驗證：週報酬相關係數（檢驗「時差」是否讓日相關性被低估）
# 美股在台灣收盤後才交易，所以 00646、00635U 在台灣當天的價格反映的是前一晚的行情，
# 日報酬相關係數可能被低估。改用週報酬（週五收盤）可降低時差影響，做為對照。

# %%
weekly_px = adj.resample("W-FRI").last().dropna()
weekly_ret = weekly_px.pct_change().dropna()
corr_w = weekly_ret.corr()
corr_w.to_csv(OUT_DIR / "part2_correlation_matrix_weekly.csv")
cmp = pd.DataFrame({"日報酬 ρ": pairs})
pairs_w = corr_w.where(np.triu(np.ones(corr_w.shape, dtype=bool), k=1)).stack()
pairs_w.index = [f"{a.replace('.TW','')} - {b.replace('.TW','')}" for a, b in pairs_w.index]
cmp["週報酬 ρ"] = pairs_w
cmp["週 - 日"] = cmp["週報酬 ρ"] - cmp["日報酬 ρ"]
print(f"週報酬筆數：{len(weekly_ret)}")
print(cmp.round(3).to_string())

# %% [markdown]
# ## 7. 敏感度說明：保留 vs 刪除極端日
# 極端日 = 任一檔單日報酬絕對值超過 7%。主分析保留所有資料（證交所已核對為真實行情）；
# 這裡只是展示若刪除，結果會如何改變，供讀者判斷。

# %%
ext_days = (returns.abs() > 0.07).any(axis=1)
robust = returns[~ext_days]
sens = pd.DataFrame({
    "年化波動 保留": returns.std() * np.sqrt(TRADING_DAYS),
    "年化波動 刪極端日": robust.std() * np.sqrt(TRADING_DAYS),
    "年化報酬(算術) 保留": returns.mean() * TRADING_DAYS,
    "年化報酬(算術) 刪極端日": robust.mean() * TRADING_DAYS,
})
sens.to_csv(OUT_DIR / "part2_sensitivity_extreme_days.csv", encoding="utf-8-sig")
print(f"極端日天數：{int(ext_days.sum())} / {len(returns)}（{ext_days.mean():.1%}）")
print((sens * 100).round(2).to_string())

# %% [markdown]
# # Part III：投資機會集合（Opportunity Set）與 Global Minimum Variance Portfolio
# 輸入：Part II 的年化預期報酬向量 μ（算術年化 = 日平均 × 252）與年化共變異數矩陣 Σ。
# 組合報酬 Rp = Σ wi·μi；組合風險 σp = √(wᵀ Σ w)（第四週講義的 n 資產組合公式）。
# 限制：不可放空（w >= 0）、權重總和為 1（主結果，使用者決定）。

# %%
from scipy.optimize import minimize

names = list(returns.columns)
short = [n.replace(".TW", "") for n in names]
mu = (returns.mean() * TRADING_DAYS).values              # 年化預期報酬（算術）
Sigma = cov_annual.values                               # 年化共變異數矩陣
n_assets = len(mu)


def port_ret(w):
    return float(w @ mu)


def port_vol(w):
    return float(np.sqrt(w @ Sigma @ w))


# %% [markdown]
# ## 1. 模擬投資機會集合：50,000 組隨機權重
# 用 Dirichlet 分布產生「非負且總和為 1」的權重。Dirichlet(1,…,1) 會讓權重平均分散在各資產，
# 比較少出現集中在單一資產的組合；因此再加一批 Dirichlet(0.3) 的偏集中權重，補足機會集合的邊緣。
# 固定亂數種子（42），結果可重現。

# %%
N_SIM = 50_000
rng = np.random.default_rng(42)
W = np.vstack([
    rng.dirichlet(np.ones(n_assets), N_SIM // 2),
    rng.dirichlet(np.full(n_assets, 0.3), N_SIM - N_SIM // 2),
])
sim_ret = W @ mu
sim_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, Sigma, W))      # 每組 wᵀΣw 的平方根
assert np.allclose(W.sum(axis=1), 1.0) and (W >= 0).all()
print(f"模擬組合數：{len(W):,}；波動範圍 {sim_vol.min():.2%} 到 {sim_vol.max():.2%}；"
      f"報酬範圍 {sim_ret.min():.2%} 到 {sim_ret.max():.2%}")

# %% [markdown]
# ## 2. Global MVP（不可放空）：scipy SLSQP 求解
# 目標：minimize wᵀΣw，限制 Σw = 1、0 <= w <= 1。

# %%
cons_sum = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
bnds = [(0.0, 1.0)] * n_assets


def solve_min_var(extra_cons=None, x0=None):
    cons = [cons_sum] + (extra_cons or [])
    x0 = np.ones(n_assets) / n_assets if x0 is None else x0
    # 目標函數放大 100 倍：變異數約 0.03，數值太小會讓求解器的收斂判斷失準（不改變最佳解）。
    # 實測：放大 1 倍（原始）與 100 倍，20 組隨機起點都成功；放大 10,000 倍反而有 3 組失敗，所以採用 100 倍。
    res = minimize(lambda w: 1e2 * (w @ Sigma @ w), x0, method="SLSQP", bounds=bnds,
                   constraints=cons, options={"ftol": 1e-12, "maxiter": 2000})
    return res


res_mvp = solve_min_var()
assert res_mvp.success, res_mvp.message
w_mvp = np.clip(res_mvp.x, 0, None)
w_mvp = w_mvp / w_mvp.sum()
mvp_vol, mvp_ret = port_vol(w_mvp), port_ret(w_mvp)

# 不限放空的解析解（對照用）：w = Σ⁻¹1 ÷ (1ᵀΣ⁻¹1)
w_free = np.linalg.solve(Sigma, np.ones(n_assets))
w_free = w_free / w_free.sum()

# 隨機模擬中波動最小的組合（對照用）
i_min = int(sim_vol.argmin())

mvp_tbl = pd.DataFrame({
    "不可放空 MVP（主結果）": w_mvp,
    "不限放空解析解（對照）": w_free,
    "模擬中最小波動組合": W[i_min],
}, index=short)
summary_rows = pd.DataFrame({
    "不可放空 MVP（主結果）": [mvp_vol, mvp_ret],
    "不限放空解析解（對照）": [port_vol(w_free), port_ret(w_free)],
    "模擬中最小波動組合": [sim_vol[i_min], sim_ret[i_min]],
}, index=["年化波動", "年化預期報酬"])
print((mvp_tbl * 100).round(2).to_string())
print((summary_rows * 100).round(2).to_string())
print("單一資產年化波動：", {s: f"{v:.2%}" for s, v in zip(short, np.sqrt(np.diag(Sigma)))})

# %% [markdown]
# ## 3. 驗證 Global MVP

# %%
# (a) 權重總和為 1、無負值
assert abs(w_mvp.sum() - 1) < 1e-9 and (w_mvp >= -1e-12).all()
# (b) MVP 波動不高於任何單一資產，也不高於 50,000 組隨機組合的最小波動
assert mvp_vol <= np.sqrt(np.diag(Sigma)).min() + 1e-12
assert mvp_vol <= sim_vol.min() + 1e-9
# (c) 多組隨機起點都收斂到同一個解（避免只找到局部解）
vols_ms = []
for seed in range(20):
    x0 = np.random.default_rng(seed).dirichlet(np.ones(n_assets))
    r_ = solve_min_var(x0=x0)
    assert r_.success
    vols_ms.append(port_vol(np.clip(r_.x, 0, None) / np.clip(r_.x, 0, None).sum()))
assert max(vols_ms) - min(vols_ms) < 1e-7, "不同起點得到不同結果"
# (d) 不限放空的解析解波動必不高於不可放空解（限制越少，最小值越低或相等）
assert port_vol(w_free) <= mvp_vol + 1e-12
# (e) KKT 條件（最佳性）：被選中資產（w>0）的邊際風險 Σw 彼此相等，且不高於權重為 0 的資產
marg = Sigma @ w_mvp
active = w_mvp > 1e-6
assert np.ptp(marg[active]) < 1e-6, "被選中資產的邊際風險應相等"
assert (marg[~active] >= marg[active].max() - 1e-9).all(), "權重為 0 的資產邊際風險不應更低"
print("MVP 驗證全部通過；20 組不同起點的最小波動範圍："
      f"{min(vols_ms):.6%} 到 {max(vols_ms):.6%}")

# %% [markdown]
# ## 4. 最小變異數邊界（Minimum-Variance Frontier，不可放空）
# 對一排目標報酬，各自求「波動最小」的組合，連起來就是機會集合的左側邊界（老師圖中的紫色線）。
# Global MVP 以上的部分是效率前緣（附加內容，老師說下週才教）。

# %%
targets = np.linspace(mu.min(), mu.max(), 300)
front_vol, front_w = [], []
x_prev = np.ones(n_assets) / n_assets
for t in targets:
    cons_t = [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}]
    # 先用上一個目標的解當起點；若失敗，改用等權重與多組隨機起點重試（任何一組成功且通過檢查才採用）
    starts = [x_prev, np.ones(n_assets) / n_assets] + \
             [np.random.default_rng(k).dirichlet(np.ones(n_assets)) for k in range(10)]
    best = None
    for x0_ in starts:
        r_ = solve_min_var(extra_cons=cons_t, x0=x0_)
        if not r_.success:
            continue
        w_ = np.clip(r_.x, 0, None)
        w_ = w_ / w_.sum()
        # 求解後逐點檢查：權重非負、總和為 1、報酬確實等於目標
        if abs(w_ @ mu - t) < 1e-7 and (r_.x >= -1e-9).all():
            if best is None or port_vol(w_) < best[0]:
                best = (port_vol(w_), w_)
            break
    assert best is not None, f"目標報酬 {t:.2%} 所有起點都求解失敗"
    x_prev = best[1]
    front_vol.append(best[0])
    front_w.append(best[1])
front_vol = np.array(front_vol)
front = pd.DataFrame({"目標年化報酬": targets, "最小年化波動": front_vol,
                      "屬於效率前緣": targets >= mvp_ret - 1e-9})
for j, s_ in enumerate(short):
    front[f"權重_{s_}"] = [w[j] for w in front_w]
assert abs(front_vol.min() - mvp_vol) < 5e-5, "邊界最小波動應等於 Global MVP 的波動"

# 獨立驗證：每個隨機組合都必須落在邊界右側（同樣報酬下，波動不可能比邊界更小）
# 邊界只算 300 個點、用直線內插；真實邊界是彎曲的（凸函數），直線會比曲線略高，
# 所以內插值會讓極少數貼近邊界的點「看起來」跑到左邊。做法：先用內插找出疑似點，
# 再對這些點「以它們各自的報酬精確重新求解」邊界做最終判定；只要有一點確實在真實邊界左側就報錯。
def exact_min_vol(t):
    best = None
    for k in range(15):
        r_ = solve_min_var(extra_cons=[{"type": "eq", "fun": lambda w, t=t: w @ mu - t}],
                           x0=np.random.default_rng(k).dirichlet(np.ones(n_assets)))
        if r_.success:
            w_ = np.clip(r_.x, 0, None)
            w_ = w_ / w_.sum()
            if abs(w_ @ mu - t) < 1e-7 and (best is None or port_vol(w_) < best):
                best = port_vol(w_)
    assert best is not None, "精確求解失敗"
    return best


boundary_at = np.interp(sim_ret, targets, front_vol)
suspects = np.where(sim_vol < boundary_at - 1e-6)[0]
true_violations = [i for i in suspects if sim_vol[i] < exact_min_vol(sim_ret[i]) - 1e-9]
assert not true_violations, f"有 {len(true_violations)} 個隨機組合確實跑到真實邊界左側，代表有計算錯誤"
print(f"邊界驗證通過：內插檢查疑似 {len(suspects)} 個點，精確重新求解後 0 個真正違反；"
      f"50,000 個隨機組合全部位於邊界右側；邊界端點（單一資產）：",
      f"最低報酬端 {targets[0]:.2%}（{short[int(mu.argmin())]}），最高報酬端 {targets[-1]:.2%}（{short[int(mu.argmax())]}）")

# %% [markdown]
# ## 5. 圖：投資機會集合與 Global MVP

# %%
asset_vol = np.sqrt(np.diag(Sigma))


def base_plot(ax):
    ax.scatter(sim_vol * 100, sim_ret * 100, s=2, alpha=0.25, color="#8aa9d6",
               rasterized=True, label=f"隨機組合（{N_SIM:,} 組，不可放空）")
    ax.scatter(asset_vol * 100, mu * 100, s=70, color="#222222", zorder=5, label="單一資產")
    for s_, v_, m_ in zip(short, asset_vol, mu):
        ax.annotate(s_, (v_ * 100, m_ * 100), textcoords="offset points", xytext=(6, 5), fontsize=10)
    ax.scatter([mvp_vol * 100], [mvp_ret * 100], marker="*", s=320, color="#d62728",
               edgecolor="black", zorder=6, label="Global MVP（G）")
    ax.annotate("Global MVP（G）\n波動 %.2f%%，報酬 %.2f%%" % (mvp_vol * 100, mvp_ret * 100),
                (mvp_vol * 100, mvp_ret * 100), textcoords="offset points", xytext=(18, -42),
                fontsize=10, color="#d62728", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#d62728"))
    ax.set_xlabel("年化波動（風險）%")
    ax.set_ylabel("年化預期報酬（算術）%")
    ax.grid(alpha=0.3)


# 圖 1：作業要求的核心圖（機會集合 + Global MVP）
fig, ax = plt.subplots(figsize=(9, 6.5))
base_plot(ax)
ax.set_title(f"投資機會集合與 Global MVP（不可放空，{returns.index.min():%Y-%m} 至 {returns.index.max():%Y-%m}）")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_opportunity_set_mvp.png", dpi=170)
plt.close(fig)

# 圖 2：附加圖（加上最小變異數邊界與效率前緣；效率前緣為老師下週才教的內容）
fig, ax = plt.subplots(figsize=(9, 6.5))
base_plot(ax)
inef = ~front["屬於效率前緣"].values
ax.plot(front_vol[inef] * 100, targets[inef] * 100, color="#7b3fa0", lw=2,
        ls="--", label="最小變異數邊界（Global MVP 以下）")
ax.plot(front_vol[~inef] * 100, targets[~inef] * 100, color="#7b3fa0", lw=3,
        label="效率前緣（附加內容）")
ax.scatter([port_vol(w_free) * 100], [port_ret(w_free) * 100], marker="D", s=70,
           facecolor="none", edgecolor="#2ca02c", lw=2, zorder=6, label="不限放空 MVP（對照）")
ax.set_title("附加圖：最小變異數邊界與效率前緣")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_efficient_frontier_extra.png", dpi=170)
plt.close(fig)

mvp_tbl.to_csv(OUT_DIR / "part3_mvp_weights.csv", encoding="utf-8-sig")
summary_rows.to_csv(OUT_DIR / "part3_mvp_risk_return.csv", encoding="utf-8-sig")
front.to_csv(OUT_DIR / "part3_frontier_points.csv", index=False, encoding="utf-8-sig")
print("已輸出：fig_opportunity_set_mvp.png、fig_efficient_frontier_extra.png、"
      "part3_mvp_weights.csv、part3_mvp_risk_return.csv、part3_frontier_points.csv")
