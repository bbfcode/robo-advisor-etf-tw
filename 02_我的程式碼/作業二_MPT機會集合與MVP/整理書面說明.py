"""從最終資料夾的 CSV 產生「作業二_書面說明.md」，所有數字都由程式讀取，避免手動輸入錯誤。"""
from pathlib import Path
import numpy as np
import pandas as pd

FINAL = Path(__file__).resolve().parents[2] / "04_最終成品" / "作業二_MPT機會集合與MVP"
OUT = FINAL / "輸出"
rd = lambda n, **k: pd.read_csv(OUT / n, encoding="utf-8-sig", **k)

stats = rd("part2_return_risk_stats.csv", index_col=0)
corr = rd("part2_correlation_matrix.csv", index_col=0)
pairs = rd("part2_pairwise_correlation.csv", index_col=0)["rho"]
mvp_w = rd("part3_mvp_weights.csv", index_col=0)
mvp_rr = rd("part3_mvp_risk_return.csv", index_col=0)
boot = rd("part3_verification_bootstrap.csv", index_col=0)
halves = rd("part3_verification_split_halves.csv", index_col=0)
sens = rd("part2_sensitivity_extreme_days.csv", index_col=0)
front = rd("part3_frontier_points.csv")
summ = rd("part1_asset_summary.csv", index_col=0)
ret = rd("return_matrix_daily.csv", index_col=0)

tick = [t.replace(".TW", "") for t in stats.index]
pct = lambda x, d=2: f"{x*100:.{d}f}%"
n_price, n_ret = int(summ["有效筆數"].iloc[0]), len(ret)
d0, d1 = summ["第一筆有效日期"].iloc[0], summ["最後一筆有效日期"].iloc[0]
years = (pd.Timestamp(d1) - pd.Timestamp(d0)).days / 365.25
miss = int(summ["缺值筆數"].sum())
ext_days = int((ret.abs() > 0.07).any(axis=1).sum())

# ---- 表格（純文字空格對齊，不使用管線符號） ----
import unicodedata


def dw(text):
    """字串在等寬字型中的顯示寬度（全形字佔 2 格）。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text))


def pad(text, width, right=False):
    gap = max(width - dw(text), 0)
    return (" " * gap + str(text)) if right else (str(text) + " " * gap)


def tbl(rows, header, widths):
    """第一欄靠左，其餘靠右；以顯示寬度對齊；不使用管線符號。"""
    def line(cells):
        return "".join(pad(c, w, right=(i > 0)) for i, (c, w) in enumerate(zip(cells, widths))).rstrip()
    return "\n".join([line(header)] + [line(r) for r in rows])


names = ["元大台灣50（台股大盤）", "元大高股息（台股高股息）", "元大S&P500（美股大盤，台幣計價）",
         "元大S&P黃金（黃金，台幣計價）", "統一FANG+（美股大型科技，台幣計價）"]
t_assets = "代號      名稱\n" + "\n".join(f"{t:<10}{nm}" for t, nm in zip(tick, names))

rows = []
for t, (idx, r) in zip(tick, stats.iterrows()):
    rows.append([t, pct(r["Average Return (日)"], 3), pct(r["Annualized Return (算術)"]), pct(r["Annualized Return (幾何)"]),
                 pct(r["Standard Deviation (日)"], 3), pct(r["Annualized Volatility"])])
t_stats = tbl(rows, ["代號", "日平均報酬", "年化報酬(算術)", "年化報酬(幾何)", "日標準差", "年化波動"], [9, 14, 18, 18, 12, 12])

cs = [c.replace(".TW", "") for c in corr.columns]
t_corr = tbl([[a] + [f"{corr.iloc[i, j]:.3f}" for j in range(len(cs))] for i, a in enumerate(cs)], [""] + cs, [9] + [9] * len(cs))

wcol = mvp_w.columns[0]
t_mvp = tbl([[t, pct(mvp_w.loc[t, wcol]), pct(mvp_w.loc[t, mvp_w.columns[1]])] for t in tick] +
            [["年化波動", pct(mvp_rr.loc["年化波動", wcol]), pct(mvp_rr.loc["年化波動", mvp_rr.columns[1]])],
             ["年化預期報酬", pct(mvp_rr.loc["年化預期報酬", wcol]), pct(mvp_rr.loc["年化預期報酬", mvp_rr.columns[1]])]],
            ["", "不可放空（主結果）", "不限放空（對照）"], [14, 24, 22])

t_boot = tbl([[t, f"{boot.loc[t, '平均權重%']:.1f}%", f"{boot.loc[t, '5分位%']:.1f}% 到 {boot.loc[t, '95分位%']:.1f}%",
               f"{halves.loc[t].iloc[0]:.1f}%", f"{halves.loc[t].iloc[1]:.1f}%"] for t in tick],
             ["代號", "重抽樣平均", "重抽樣5-95分位", "前半期", "後半期"], [9, 14, 20, 10, 10])

mv_ret = mvp_rr.loc["年化預期報酬", wcol]
fr_rows = []
for tgt in (mv_ret, 0.20, 0.25, 0.29):
    r = front.iloc[(front["目標年化報酬"] - tgt).abs().argmin()]
    fr_rows.append([pct(r["目標年化報酬"]), pct(r["最小年化波動"])] + [f"{max(r['權重_' + t], 0)*100:.1f}%" for t in tick])
t_front = tbl(fr_rows, ["目標報酬", "最小波動"] + tick, [10, 10] + [9] * len(tick))

# ---- 計算用於文字的數值 ----
top = pairs.index[0]; low = pairs.index[-1]
avgc = ((corr.values.sum(axis=1) - 1) / (len(corr) - 1)); avgc = pd.Series(avgc, index=cs).sort_values()
gold = "00635U"
gold_pairs = [f"{p} {v:.3f}" for p, v in pairs.items() if gold in p]
neg = int((pairs < 0).sum())
single_min_vol = stats["Annualized Volatility"].min(); single_min_name = stats["Annualized Volatility"].idxmin().replace(".TW", "")
mvp_vol = mvp_rr.loc["年化波動", wcol]
zero_assets = [t for t in tick if mvp_w.loc[t, wcol] < 1e-6]
held = [t for t in tick if mvp_w.loc[t, wcol] >= 1e-6]
s0050 = sens.loc["0050.TW"] if "0050.TW" in sens.index else None

md = f"""# 作業二書面說明：Modern Portfolio Theory — 投資機會集合與 Global MVP

## 1. 目的與流程
以 Python 從真實市場資料出發，完成「市場資料、報酬與風險估計、投資組合模擬、最佳化、資產配置建議」的可重複流程：下載價格、計算報酬矩陣、建立相關與共變異數矩陣、模擬投資機會集合，並求出 Global Minimum Variance Portfolio（MVP，不可放空）。所有答案皆由程式產生，沒有在 Excel 手算。

## 2. 資產與資料（Part I）
選擇 5 檔台灣上市 ETF，涵蓋不同風險特性：
```
{t_assets}
```
- 資料：日資料、調整後收盤價（Adjusted Close，來源 yfinance）。期間 {d0} 到 {d1}，共 {n_price} 筆價格、{n_ret} 筆日報酬（約 {years:.1f} 年）；缺值 {miss} 筆、重複日期 0 筆，5 檔共用同一個交易日曆。
- 官方核對：以證交所資料核對 2020-03 與 2025-04 兩個月的原始收盤價，0056、00646、00635U、00757 逐日一致；0050 因 2025 年 6 月前後的股票分割（價格比固定為 4.0，依價格推論）而使用調整後價格，避免出現假的 -75% 報酬。00757 的第一個交易日為 2018-12-06，起點據此設定。
- 極端值：單日報酬超過 ±7% 的有 {ext_days} 天（佔 {ext_days / n_ret:.1%}），經核對為真實行情，因此保留；若刪除，00757 的年化波動由 {pct(sens.loc['00757.TW', '年化波動 保留'])} 降到 {pct(sens.loc['00757.TW', '年化波動 刪極端日'])}。

## 3. 報酬與風險（Part II）
年化報酬（算術）= 日平均 × 252；年化報酬（幾何）= (1 + 累積報酬)^(1/年數) - 1，有考慮複利；年化波動 = 日標準差 × √252。
```
{t_stats}
```
相關矩陣（日報酬）：
```
{t_corr}
```
**Q1 哪些資產彼此相關性最高？**
最高是 {top}，相關係數 {pairs.iloc[0]:.3f}；其次為 {pairs.index[1]}（{pairs.iloc[1]:.3f}）、{pairs.index[2]}（{pairs.iloc[2]:.3f}）。00646 與 00757 都以美股大型股為主；0050 與 0056 同為台股股票型 ETF。

**Q2 哪些資產具有較低或負相關性？**
{neg} 個配對為負相關（10 個配對全為正）。最低是 {low}（{pairs.iloc[-1]:.3f}）；黃金 00635U 與其他資產的相關係數都很低：{"、".join(gold_pairs)}。

**Q3 哪些資產可能有較好的分散效果？**
每檔資產與其他 4 檔的平均相關係數：{"、".join(f"{k} {v:.3f}" for k, v in avgc.items())}。黃金 00635U 最低，與股票型資產搭配的分散效益最好；其餘 4 檔彼此相關偏高，分散效果有限。因為沒有負相關資產，風險無法降到零（對應第四週 ρ 介於 0 與 1 之間的情境）。

## 4. 投資機會集合與 Global MVP（Part III）
- 方法：模擬 50,000 組隨機權重（非負、加總為 1，固定亂數種子），以 Rp = Σ wi·μi、σp = √(wᵀΣw) 計算每組的報酬與風險並畫在風險報酬平面（圖：輸出/fig_opportunity_set_mvp.png）；Global MVP 以 scipy SLSQP 求解 min wᵀΣw（Σw = 1，w >= 0）。
```
{t_mvp}
```
- 結果：MVP 年化波動 {pct(mvp_vol)}，低於任何單一資產（最低的 {single_min_name} 為 {pct(single_min_vol)}），顯示分散投資的效果。
- 權重為 0% 的資產（{"、".join(zero_assets)}）：5 檔都納入分析與最佳化，MVP 的目標只有「風險最小」，並不考慮報酬。這兩檔波動高、且與已持有資產高度相關（00757 與 00646 的相關係數 {corr.loc['00757.TW','00646.TW']:.3f}；0050 與 0056 為 {corr.loc['0050.TW','0056.TW']:.3f}），多買一點只會讓組合風險變大，所以最佳權重是 0，不是被排除在分析之外。當目標報酬提高時，它們就會進入組合（最小變異數邊界）：
```
{t_front}
```
- 穩定度（驗證）：重抽樣 2,000 次與前後半期各自求 MVP。
```
{t_boot}
```
  {"、".join(zero_assets)} 為 0% 的結果很穩定；但其餘三檔的具體權重隨期間變動很大，所以只能說 MVP 傾向持有 {"、".join(held)}，不能把個別權重視為穩定的最佳配置。
- 驗證：以五種獨立方法交叉檢查（從價格重算、公式解加有效集合法與最佳性條件、31.6 萬組網格搜尋、擾動實驗、重抽樣），結果一致；隨機組合全部落在最小變異數邊界右側。
- 附加：輸出/fig_efficient_frontier_extra.png 繪出最小變異數邊界與效率前緣（效率前緣為課程後續內容，屬附加）。

## 5. 限制
- 樣本內歷史估計：MVP 權重與預期報酬由 {d0[:7]} 到 {d1[:7]} 的資料算出，不是預測；換一段期間，權重會明顯改變。
- 預期報酬採算術平均 × 252；共變異數是估計值，最佳化會放大估計誤差。
- 未計入交易成本、稅與匯率；00646、00635U、00757 為台幣計價，價格含匯率影響。
- 00757 上市較晚，使整體期間僅約 {years:.1f} 年。
- Yahoo 的配息還原由資料來源計算，只有原始價格與證交所核對過。

## 6. 檔案
```
作業二_MPT機會集合與MVP.ipynb   已執行的 notebook（含輸出與圖）
作業二_MPT機會集合與MVP.py      同邏輯的程式（可直接執行）
驗證_MVP獨立檢查.py             MVP 的獨立驗證
requirements.txt                套件版本
輸出/                           圖、CSV 與價格快取
README.md                       執行說明
```
"""
(FINAL / "作業二_書面說明.md").write_text(md, encoding="utf-8")
print("已產生書面說明，字數約", len(md))
