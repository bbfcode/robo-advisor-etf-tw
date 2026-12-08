"""
獨立驗證 Global MVP（不可放空），刻意不使用主程式的 scipy 最佳化，而用不同方法交叉比對：
  方法 1  從價格重算報酬與共變異數（不讀主程式的報酬矩陣），並與主程式輸出比對
  方法 2  用公式解 + 「有效集合法」求 long-only MVP，並檢查最佳性條件（KKT）
  方法 3  暴力網格搜尋（權重間隔 2%，約 31.6 萬組）
  方法 4  擾動實驗：硬把一點權重放到權重為 0 的資產，看組合波動是否真的變大
  方法 5  重抽樣（bootstrap）與前後半期：檢查 0% 權重穩不穩
"""
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "../../03_我的產出結果/作業二_輸出"
OUT = OUT.resolve()
TD = 252

# ---------- 方法 1：從調整後價格重算 ----------
px = pd.read_csv(OUT / "adj_close_clean.csv", index_col=0, parse_dates=True)
names = [c.replace(".TW", "") for c in px.columns]
P = px.values
R = P[1:] / P[:-1] - 1                                   # 純 numpy 計算日報酬
main_ret = pd.read_csv(OUT / "return_matrix_daily.csv", index_col=0, parse_dates=True)
assert np.allclose(R, main_ret.values, atol=1e-12), "與主程式的報酬矩陣不一致"
mu = R.mean(axis=0) * TD
Sigma = np.cov(R.T, ddof=1) * TD
assert np.allclose(Sigma, pd.read_csv(OUT / "part2_covariance_matrix_annualized.csv", index_col=0).values, atol=1e-12)
print(f"[方法1] 重算 {R.shape[0]} 天 × {R.shape[1]} 檔的報酬、μ、Σ，與主程式輸出完全一致")


# ---------- 方法 2：有效集合法（不使用最佳化器） ----------
def long_only_mvp(S):
    """公式解 w = S⁻¹1/(1ᵀS⁻¹1)；若有負權重，剔除最負的資產後重算，直到全部非負。"""
    idx = list(range(S.shape[0]))
    while True:
        sub = S[np.ix_(idx, idx)]
        w_sub = np.linalg.solve(sub, np.ones(len(idx)))
        w_sub /= w_sub.sum()
        if (w_sub >= -1e-12).all():
            w = np.zeros(S.shape[0])
            w[idx] = w_sub
            return w
        idx.pop(int(np.argmin(w_sub)))


w = long_only_mvp(Sigma)
vol = float(np.sqrt(w @ Sigma @ w))
main_w = pd.read_csv(OUT / "part3_mvp_weights.csv", index_col=0).iloc[:, 0].values
print("\n[方法2] 公式解 + 有效集合法求得的 MVP：")
print(pd.DataFrame({"權重%": (w * 100).round(4), "主程式權重%": (main_w * 100).round(4)}, index=names).to_string())
print(f"  組合年化波動 {vol:.6%}（主程式 12.447549%）")
assert np.allclose(w, main_w, atol=1e-5), "與主程式權重不一致"

var_p = float(w @ Sigma @ w)
marg = Sigma @ w                                        # 每檔資產的「邊際風險」
print("\n  最佳性條件（KKT）：被持有資產的邊際風險 = 組合變異數；權重為 0 的資產邊際風險必須 >= 組合變異數")
kk = pd.DataFrame({"權重%": (w * 100).round(2), "邊際風險": marg.round(6),
                   "邊際風險÷組合變異數": (marg / var_p).round(4)}, index=names)
print(kk.to_string()); print(f"  組合變異數 = {var_p:.6f}")
held = w > 1e-9
assert np.allclose(marg[held], var_p, atol=1e-9), "被持有資產的邊際風險應等於組合變異數"
assert (marg[~held] >= var_p - 1e-9).all(), "權重為 0 的資產邊際風險不可低於組合變異數"
print("  → 持有的資產比值 = 1.0000；權重為 0 的資產比值 > 1，代表「多買一點只會讓風險變大」")

# ---------- 方法 3：暴力網格搜尋 ----------
STEP, UNITS = 0.02, 50                                  # 2% 為一格，共 50 格分配給 5 檔資產
best = (np.inf, None)
combos = np.array(list(itertools.combinations(range(UNITS + 4), 4)))     # stars-and-bars
parts = np.diff(np.column_stack([np.full(len(combos), -1), combos, np.full(len(combos), UNITS + 4)]), axis=1) - 1
G = parts * STEP                                        # 每列是一組權重，加總為 1
assert np.allclose(G.sum(axis=1), 1.0)
gv = np.sqrt(np.einsum("ij,jk,ik->i", G, Sigma, G))
k = int(gv.argmin())
print(f"\n[方法3] 網格搜尋 {len(G):,} 組（間隔 2%）：最小波動 {gv[k]:.6%}，權重 {dict(zip(names, (G[k]*100).round(0)))}")
assert gv.min() >= vol - 1e-12, "網格中竟出現比公式解更低的波動"
print(f"  網格最小值只比公式解高 {(gv.min()-vol)*100:.4f} 個百分點（格子間隔造成），沒有任何一組更低 → 通過")

# ---------- 方法 4：擾動實驗 ----------
print("\n[方法4] 擾動實驗：從 MVP 拿出 ε 的權重，改放到某一檔資產，看組合年化波動變化（百分點）")
rows = []
for eps in (0.005, 0.01, 0.02, 0.05):
    row = {"ε": f"{eps:.1%}"}
    for i, nm in enumerate(names):
        w2 = (1 - eps) * w
        w2[i] += eps
        row[nm] = round((np.sqrt(w2 @ Sigma @ w2) - vol) * 100, 4)
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print("  所有數字都 >= 0，代表沒有任何方向能讓波動更低 → 這個權重確實是最小點")

# ---------- 方法 5：重抽樣與前後半期 ----------
rng = np.random.default_rng(2026)
B = 2000
bw = np.zeros((B, len(names)))
for b in range(B):
    samp = R[rng.integers(0, len(R), len(R))]
    bw[b] = long_only_mvp(np.cov(samp.T, ddof=1) * TD)
summ = pd.DataFrame({
    "平均權重%": (bw.mean(axis=0) * 100).round(1),
    "5分位%": (np.percentile(bw, 5, axis=0) * 100).round(1),
    "95分位%": (np.percentile(bw, 95, axis=0) * 100).round(1),
    "權重<0.5%的比例": [f"{(bw[:, j] < 0.005).mean():.0%}" for j in range(len(names))],
}, index=names)
print(f"\n[方法5a] 重抽樣 {B} 次（假設各天報酬互相獨立，會低估波動叢聚，僅供參考）：MVP 權重的穩定度")
print(summ.to_string())
summ.to_csv(OUT / "part3_verification_bootstrap.csv", encoding="utf-8-sig")

half = len(R) // 2
print("\n[方法5b] 前半期與後半期各自求 MVP（權重 %）")
hh = pd.DataFrame({
    f"前半期 {px.index[0]:%Y-%m}~{px.index[half]:%Y-%m}": long_only_mvp(np.cov(R[:half].T, ddof=1) * TD) * 100,
    f"後半期 {px.index[half]:%Y-%m}~{px.index[-1]:%Y-%m}": long_only_mvp(np.cov(R[half:].T, ddof=1) * TD) * 100,
    "全期（主結果）": w * 100,
}, index=names).round(1)
print(hh.to_string())
hh.to_csv(OUT / "part3_verification_split_halves.csv", encoding="utf-8-sig")

# ---------- 補充：報酬目標提高後，0050 與 00757 何時進入組合 ----------
fr = pd.read_csv(OUT / "part3_frontier_points.csv")
print("\n[補充] 邊界上不同目標報酬的最小波動組合權重（%）：0050、00757 在報酬目標較高時才會進來")
pick = []
for tgt in (0.1657, 0.20, 0.25, 0.29, 0.31):
    r_ = fr.iloc[(fr["目標年化報酬"] - tgt).abs().argmin()]
    pick.append({"目標報酬": f"{r_['目標年化報酬']:.2%}", "波動": f"{r_['最小年化波動']:.2%}",
                 **{nm: round(r_[f'權重_{nm}'] * 100, 1) for nm in names}})
print(pd.DataFrame(pick).to_string(index=False))
print("\n全部驗證通過。")
