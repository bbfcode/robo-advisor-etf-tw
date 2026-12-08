"""市場資料：讀價格 → 日報酬 → 年化預期報酬 μ 與共變異數 Σ（和作業二、作業三同一套算法）。"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import warnings

from .config import (AUM_FILE, DATA_FILE, HW3_DATA_FILE, HW3_KNOWN_PRICE_ISSUES, KNOWN_PRICE_ISSUES, SHORT, TICKERS,
                     TRADING_DAYS)


@dataclass
class MarketData:
    short: list            # 資產簡稱
    returns: pd.DataFrame  # 日報酬
    mu: np.ndarray         # 年化預期報酬（日平均 × 252）
    Sigma: np.ndarray      # 年化共變異數（日共變異數 × 252）

    @classmethod
    def from_returns(cls, returns):
        """從一段日報酬直接估計 μ、Σ（walk-forward 每年用「過去的資料」重新估計時用）"""
        return cls(short=[c.replace(".TW", "") for c in returns.columns], returns=returns,
                   mu=(returns.mean() * TRADING_DAYS).values, Sigma=(returns.cov() * TRADING_DAYS).values)

    @property
    def n(self):
        return len(self.short)

    def ret(self, w):
        """組合年化預期報酬 = Σ wᵢ μᵢ（只含股票 ETF 部分，不含定存）"""
        return float(w @ self.mu)

    def vol(self, w):
        """組合年化波動度 = √(wᵀ Σ w)"""
        return float(np.sqrt(w @ self.Sigma @ w))


def price_issues(adj):
    """價格表的資料檢查，回傳 {問題: [日期或欄位]}（空 dict = 沒問題）。
    零報酬日：所有資產報酬同時剛好為 0，幾乎一定是休市日被補了一列（價格複製前一天）；真實交易日 5 檔同時不動的機率趨近於 0。"""
    out = {}
    if not adj.index.is_monotonic_increasing:
        out["日期未遞增"] = [str(d.date()) for d in adj.index[1:][adj.index[1:] <= adj.index[:-1]]]
    if adj.index.duplicated().any():
        out["日期重複"] = [str(d.date()) for d in adj.index[adj.index.duplicated()]]
    if adj.isna().any().any():
        out["缺值"] = [c for c in adj.columns if adj[c].isna().any()]
    if (adj <= 0).any().any():
        out["價格不為正"] = [c for c in adj.columns if (adj[c] <= 0).any()]
    flat = (adj.pct_change(fill_method=None).iloc[1:] == 0)
    zero = flat.all(axis=1)
    if zero.any():
        out["零報酬日"] = [str(d.date()) for d in zero.index[zero]]
    # 疑似舊報價日：除了一檔以外全部不動（至少 2 檔）。低價 ETF 單檔不動很常見（跳動單位），
    # 但多檔同時不動、另一檔卻有動，通常是資料源沒更新到當天的報價（2024-01-15 就是這樣，已和證交所核對）
    stale = (flat.sum(axis=1) >= max(2, adj.shape[1] - 1)) & ~zero
    if stale.any():
        out["疑似舊報價日"] = [str(d.date()) for d in stale.index[stale]]
    return out


def known_issues(path):
    """這個價格檔「已知且已揭露」的問題（原始的作業三版有兩處；期末作品用的已驗證版沒有）"""
    return HW3_KNOWN_PRICE_ISSUES if Path(path).resolve() == HW3_DATA_FILE.resolve() else KNOWN_PRICE_ISSUES


def load_market(path=DATA_FILE, tickers=None):
    tickers = list(tickers or TICKERS)
    adj = pd.read_csv(path, index_col=0, parse_dates=True)[tickers]
    known = known_issues(path)
    new = {k: v for k, v in price_issues(adj).items() if v != known.get(k)}
    if new:
        warnings.warn(f"價格資料有未揭露的問題：{new}", stacklevel=2)
    returns = adj.pct_change().dropna()
    return MarketData(
        short=[t.replace(".TW", "") for t in tickers],
        returns=returns,
        mu=(returns.mean() * TRADING_DAYS).values,
        Sigma=(returns.cov() * TRADING_DAYS).values,
    )


def bayes_stein(md):
    """
    預期報酬的 Bayes-Stein 收縮（Jorion, 1986）：把各資產「樣本平均報酬」往一個共同值拉近，
    因為樣本平均報酬的估計誤差很大，最佳化又會放大它（挑到過去漲最多的，往往只是運氣）。

        μ0 = (1ᵀΣ⁻¹μ̂) ÷ (1ᵀΣ⁻¹1)                       共同值（最小變異組合的預期報酬）
        w  = (N+2) ÷ [(N+2) + T·(μ̂−μ0·1)ᵀ Σ⁻¹ (μ̂−μ0·1)]  收縮強度（0 = 不收縮，1 = 全部收縮到 μ0）
        μ_BS = (1−w)·μ̂ + w·μ0·1

    N 是資產數，T 是資料年數（μ、Σ 都已年化，所以 T 用年）。收縮強度完全由訓練資料算出，沒有要調的參數：
    資料越短、各資產報酬差距越不顯著，收縮越多。回傳 (收縮後的 MarketData, 收縮強度 w, 共同值 μ0)。
    """
    N = md.n
    T = len(md.returns) / 252
    ones = np.ones(N)
    sinv_mu = np.linalg.solve(md.Sigma, md.mu)
    sinv_1 = np.linalg.solve(md.Sigma, ones)
    mu0 = (ones @ sinv_mu) / (ones @ sinv_1)
    d = md.mu - mu0 * ones
    w = (N + 2) / ((N + 2) + T * (d @ np.linalg.solve(md.Sigma, d)))
    return replace(md, mu=(1 - w) * md.mu + w * mu0 * ones), float(w), float(mu0)


def equal_mu(md):
    """「只看風險」：所有資產預期報酬設成同一個值（最小變異組合的報酬），不相信任何歷史報酬差距。就是完全收縮（w = 1）。"""
    ones = np.ones(md.n)
    mu0 = (ones @ np.linalg.solve(md.Sigma, md.mu)) / (ones @ np.linalg.solve(md.Sigma, ones))
    return replace(md, mu=mu0 * ones)


def load_market_weights(short, path=AUM_FILE):
    """市場權重 w_mkt = 各 ETF 基金規模占 5 檔合計的比例（近似的市場組合，Yahoo 股市快照）。依 short 的順序回傳"""
    aum = pd.read_csv(path, encoding="utf-8-sig", dtype={"ETF": str}).set_index("ETF")["資產規模_億元_Yahoo"]
    missing = [x for x in short if x not in aum.index]
    assert not missing, f"規模快照缺少：{missing}"
    w = aum.loc[short].astype(float)
    return (w / w.sum()).values
