"""分析工具：風險預算、歷史回測、ETF 持股重疊與穿透式持股。"""
import numpy as np
import pandas as pd

from .config import HOLDINGS_FILE, RF, TRADING_DAYS


# ---------------------------------------------------------------- 風險預算
def risk_budget(w, Sigma):
    """
    w：股票 ETF 的資本權重（定存風險為 0，不放進來）
    組合波動 σp = √(wᵀΣw)；第 i 檔風險貢獻 RC_i = w_i × (Σw)_i ÷ σp；風險權重 = RC_i ÷ σp。
    加總恆等於 σp（Euler 分解：σp² = Σ w_i (Σw)_i，兩邊除以 σp）。回傳 (σp, 風險貢獻, 風險權重)。
    """
    sigma_w = Sigma @ w
    vol = np.sqrt(w @ sigma_w)
    rc = w * sigma_w / vol
    assert abs(rc.sum() - vol) < 1e-12, "風險貢獻加總必須等於組合波動度"
    return vol, rc, rc / vol


# ---------------------------------------------------------------- 歷史回測
def backtest(md, w6, rf=RF):
    """
    歷史回測（每日再平衡到目標權重的近似）。w6 = 5 檔 ETF + 定存。
    回傳 (期間累積報酬, 最大回撤, 最差日曆年報酬, 最差年份)；最大回撤 = 從最高點跌到最低點的最大跌幅。
    """
    n = md.n
    # 這台電腦的 numpy 2.0.2 做矩陣乘法會跳出 divide by zero / overflow 的警告，但結果是正常的有限數
    # （已驗證）。只在這一行局部靜音警告，並用 assert 確保結果真的都是有限數，不是全域關掉警告。
    with np.errstate(all="ignore"):
        daily = md.returns.values @ w6[:n] + w6[n] * rf / TRADING_DAYS
    assert np.isfinite(daily).all(), "每日報酬出現非有限數，回測結果不可信"
    nav = np.cumprod(1 + daily)
    mdd = (nav / np.maximum.accumulate(nav) - 1).min()
    yearly = pd.Series(daily, index=md.returns.index).groupby(md.returns.index.year).apply(lambda x: np.prod(1 + x) - 1)
    return nav[-1] - 1, mdd, yearly.min(), yearly.idxmin()


def metrics(daily, rf=RF):
    """一條每日報酬序列的績效：累積報酬、年化報酬、年化波動、Sharpe、最大回撤"""
    d = pd.Series(daily)
    nav = (1 + d).cumprod()
    years = len(d) / TRADING_DAYS
    ann = nav.iloc[-1] ** (1 / years) - 1
    vol = d.std() * np.sqrt(TRADING_DAYS)
    return {"累積報酬": nav.iloc[-1] - 1, "年化報酬": ann, "年化波動": vol,
            "Sharpe": (ann - rf) / vol, "最大回撤": (nav / nav.cummax() - 1).min()}


# ---------------------------------------------------------------- 持股重疊與穿透式持股
def load_holdings(path=HOLDINGS_FILE):
    """讀 ETF 持股快照。回傳 ({ETF: 以股票代碼為索引、權重為小數的 Series}, 代碼→名稱)"""
    # ETF 代號與股票代碼都要當文字讀，否則 "0050" 會被讀成數字 50
    h = pd.read_csv(path, encoding="utf-8-sig", dtype={"ETF": str, "代碼": str})
    w = {e: g.set_index("代碼")["權重%"] / 100 for e, g in h.groupby("ETF", sort=False)}
    assert all(len(s) > 0 for s in w.values()), "每檔 ETF 都要讀到持股"
    return w, h.drop_duplicates("代碼").set_index("代碼")["名稱"]


def overlap(w_a, w_b):
    """兩檔 ETF 的重疊度：共同持有的股票各取較小權重加總（0% = 不重疊，100% = 持股完全一樣）"""
    common = w_a.index.intersection(w_b.index)
    return float(np.minimum(w_a[common], w_b[common]).sum()) if len(common) else 0.0


def overlap_matrix(holdings, etfs):
    """ETF 兩兩重疊度矩陣；不在 holdings 內的 ETF（如黃金期貨 00635U，沒有股票）與別人一律 0"""
    ov = pd.DataFrame(0.0, index=etfs, columns=etfs)
    for a in etfs:
        for b in etfs:
            if a == b:
                ov.loc[a, b] = 1.0
            elif a in holdings and b in holdings:
                ov.loc[a, b] = overlap(holdings[a], holdings[b])
    return ov


def lookthrough(holdings, capital_weights):
    """
    穿透式單一股票曝險 = Σ（ETF 的資金權重 × 該股票在 ETF 內的權重），占全部資金。
    capital_weights：{ETF 代號: 資金權重}；沒有持股資料的 ETF（黃金期貨）自動略過。
    """
    expo = pd.Series(dtype=float)
    for e, cw in capital_weights.items():
        if e in holdings and cw > 0:
            expo = expo.add(holdings[e] * cw, fill_value=0.0)
    assert expo.sum() <= sum(capital_weights.values()) + 1e-9
    return expo.sort_values(ascending=False)


def holdings_dates(path=HOLDINGS_FILE):
    """持股快照的資料日期範圍 (最早, 最晚)；各 ETF 的快照日期不一定相同"""
    h = pd.read_csv(path, encoding="utf-8-sig", dtype={"ETF": str})
    d = pd.to_datetime(h["資料日期"]).dt.date
    return d.min(), d.max()
