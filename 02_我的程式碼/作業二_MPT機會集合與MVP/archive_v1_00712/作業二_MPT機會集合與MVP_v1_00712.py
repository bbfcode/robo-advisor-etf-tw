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
    "00712.TW":  "復華富時不動產（不動產）",
}
START = "2017-09-01"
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
# 極端單日報酬（例如 00712 在 2020-03-19 單日 -31%）可能是資料錯誤，也可能是真實行情。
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


CHECK_MONTHS = ["202003", "202504"]     # 00712 的暴跌月份、00646 的關稅衝擊月份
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
# - 0056、00646、00635U、00712：Yahoo 原始收盤價與證交所逐日完全一致，極端單日報酬是真實行情
#   （例：00712 在 2020-03-19 單日 -31%，證交所同樣是 11.65 → 7.99）。
# - 0050：價格比固定為 4.0。證交所官方價格在 2025-06-10 為 188.65、2025-06-18 為 47.57（約四分之一），
#   判斷為 1 拆 4 的股票分割；Yahoo 已把歷史價格往回調整，價格是連續的（47.16 → 47.57）。
#   因此本作業一律使用 Yahoo 的調整後收盤價；若直接用證交所原始價格，分割當天會出現假的 -75% 報酬。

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

for t in ["0056.TW", "00712.TW"]:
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
ax.set_title("日報酬相關矩陣（2017-09 至 2026-09）")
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
