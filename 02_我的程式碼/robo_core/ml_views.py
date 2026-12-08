"""
機器學習形成 Black-Litterman 觀點（BL_ML）。

依據
    第十二週講義〈Machine Learning Study Framework〉：特徵工程（萃取 → 挑選 → 標準化）、監督式迴歸、
        訓練／測試切分與模型評估（MSE、過度配適）。
    第十一週論文〈From AI Signals to Portfolio Value〉第 4.1、4.4、4.5 節：模型預測 → 橫斷面排名分數 S →
        Z = 2S − 1 → 只用過去資料的合併迴歸校準 r = α + βZ → 觀點 Q = βZ、不確定性 Ω = σ²(1 + x′(X′X)⁻¹x) →
        相對基準的 P = I − 1w_B′ → BL 後驗 → 不放空的最適權重；每期換手以「漂移後的權重」計算、扣單邊成本。

流程（每個月底 t，只用 t 以前的資料）
    1. 特徵：每檔 ETF 的動能、反轉、波動、下行波動、β、回撤、52 週高點距離、均線偏離；每個月做橫斷面 Z-score
    2. 標籤：下個月報酬減 5 檔平均（相對報酬；我們要的是「誰比較好」，不是預測大盤漲跌）
    3. 模型：Lasso（座標下降，會把沒用的特徵係數壓成 0 = 特徵選擇）或 Ridge；λ 用時間序列交叉驗證選
       （擴展視窗，依時間切，嚴禁打亂）；每個月用到當時為止的資料重新訓練
    4. 預測 → 排名 → Z → 用「過去的樣本外預測與後來實現的報酬」校準成 Q 與 Ω → BL → 權重

沒有用 scikit-learn：模型就是一條封閉解（Ridge）和一段座標下降（Lasso），自己寫才看得懂每一步。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import black_litterman as bl
from . import optimize
from .config import BL_MARKET_DELTA, BL_TAU, TRADING_DAYS, WEIGHT_CAP

# 特徵與財經理由（說明書第 8 章引用這張表；新增特徵只要在這裡加一列並在 features() 算出來）
FEATURES = {
    "rev_1m":   "近 1 個月報酬：短期反轉（Jegadeesh 1990；論文 Table 1 的 1 個月報酬）",
    "mom_3m":   "3 個月動能（跳過最近 1 個月）",
    "mom_6m":   "6 個月動能（跳過最近 1 個月）",
    "mom_12m":  "12 個月動能（跳過最近 1 個月；Jegadeesh & Titman 1993）",
    "vol_3m":   "近 3 個月年化波動：低波動異常",
    "dvol_3m":  "近 3 個月下行波動：投資人更在意下跌（論文 Table 1 的 downside volatility）",
    "beta_6m":  "對 5 檔等權組合的 β（近 6 個月）：低 β 異常（Frazzini & Pedersen 2014）",
    "mdd_6m":   "近 6 個月最大回撤：近期受傷程度",
    "high_52w": "距 52 週高點的距離（George & Hwang 2004；論文 Table 1 的 52-week-high proximity）",
    "ma_gap":   "價格相對 200 日均線的偏離：趨勢",
}
MIN_TRAIN_MONTHS = 12      # 最少 12 個月（60 筆）才開始訓練
MIN_CALIB_MONTHS = 12      # 最少 12 個月的樣本外預測才開始校準成觀點（論文：至少 8 季）
CV_FOLDS = 4               # 時間序列交叉驗證的折數
GAMMA = 2.5                # 最適化的風險趨避（論文 γ = 2.5，和 δ 相同，沒有觀點時就持有基準）
COST = 0.0015              # 單邊交易成本 15 bps（論文的設定）


# ---------------------------------------------------------------- 1. 特徵與標籤
def month_ends(index):
    """每個月最後一個交易日"""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).last().values)


def _rolling_mdd(px, window):
    return px.rolling(window).apply(lambda a: (a / np.maximum.accumulate(a) - 1).min(), raw=True)


def features(returns):
    """
    回傳 dict：{特徵名: 每日 × 資產的 DataFrame}，第 t 天的值只用到第 t 天（含）以前的報酬。
    """
    px = (1 + returns).cumprod()
    mkt = returns.mean(axis=1)
    f = {
        "rev_1m": px / px.shift(21) - 1,
        "mom_3m": px.shift(21) / px.shift(63) - 1,
        "mom_6m": px.shift(21) / px.shift(126) - 1,
        "mom_12m": px.shift(21) / px.shift(252) - 1,
        "vol_3m": returns.rolling(63).std() * np.sqrt(TRADING_DAYS),
        "dvol_3m": returns.clip(upper=0).pow(2).rolling(63).mean().pow(0.5) * np.sqrt(TRADING_DAYS),
        "beta_6m": returns.rolling(126).cov(mkt).div(mkt.rolling(126).var(), axis=0),
        "mdd_6m": _rolling_mdd(px, 126),
        "high_52w": px / px.rolling(252).max() - 1,
        "ma_gap": px / px.rolling(200).mean() - 1,
    }
    assert list(f) == list(FEATURES)
    return f


@dataclass
class Panel:
    dates: pd.DatetimeIndex     # 有完整特徵的月底
    assets: list
    X: np.ndarray               # 月 × 資產 × 特徵（每個月橫斷面 Z-score 後）
    y: np.ndarray               # 月 × 資產：下個月的相對報酬（最後一個月沒有標籤 = NaN）
    raw: dict = field(default_factory=dict)   # 標準化前的特徵（說明與圖表用）


def build_panel(returns):
    """把每日資料整理成月資料的面板。特徵在月底 t 只用 ≤ t 的資料；標籤是 t → t+1 月的報酬減 5 檔平均。"""
    f = features(returns)
    me = month_ends(returns.index)
    raw = np.stack([f[k].loc[me].values for k in FEATURES], axis=2)            # 月 × 資產 × 特徵
    ok = ~np.isnan(raw).any(axis=(1, 2))
    px = (1 + returns).cumprod().loc[me]
    nxt = (px.shift(-1) / px - 1).values                                          # 下個月報酬（t 月底 → t+1 月底）
    rel = nxt - nxt.mean(axis=1, keepdims=True)
    raw, rel, dates = raw[ok], rel[ok], me[ok]
    mu = raw.mean(axis=1, keepdims=True)
    sd = raw.std(axis=1, keepdims=True)
    X = np.divide(raw - mu, sd, out=np.zeros_like(raw), where=sd > 1e-12)        # 橫斷面 Z-score（講義：標準化）
    return Panel(dates=dates, assets=[c.replace(".TW", "") for c in returns.columns], X=X, y=rel,
                 raw={k: pd.DataFrame(raw[:, :, j], index=dates, columns=returns.columns) for j, k in enumerate(FEATURES)})


# ---------------------------------------------------------------- 2. 模型（Ridge、Lasso）與時間序列交叉驗證
# 這台電腦的 numpy 2.0.2 做矩陣乘法會誤報 divide by zero / overflow（結果其實是有限數；見 analytics.backtest）。
# 只在模型計算時局部靜音，並在 _finite() 確認結果真的都是有限數。
_quiet = lambda: np.errstate(all="ignore")


def _finite(*arrs):
    for a in arrs:
        assert np.all(np.isfinite(a)), "模型計算出現非有限數"
    return arrs if len(arrs) > 1 else arrs[0]


def _center(X, y):
    mx, my = X.mean(axis=0), y.mean()
    sx = X.std(axis=0)
    sx[sx < 1e-12] = 1.0
    return (X - mx) / sx, y - my, mx, my, sx


def fit_ridge(X, y, lam):
    """Ridge：min (1/2n)‖y − Xb‖² + (λ/2)‖b‖²，封閉解 b = (X′X + nλI)⁻¹X′y（X 先標準化）。回傳 (截距, 係數)"""
    Xs, yc, mx, my, sx = _center(X, y)
    n, k = Xs.shape
    with _quiet():
        b = np.linalg.solve(Xs.T @ Xs + n * lam * np.eye(k), Xs.T @ yc) / sx
        c = my - mx @ b
    return _finite(c, b)


def fit_lasso(X, y, lam, iters=500, tol=1e-10):
    """
    Lasso：min (1/2n)‖y − Xb‖² + λ‖b‖₁，座標下降：一次更新一個係數，
        b_j ← S(x_j′r_j / n, λ) ÷ (x_j′x_j / n)，S(z, λ) = sign(z)·max(|z| − λ, 0)（軟門檻）
    λ 夠大時係數剛好變 0，所以 Lasso 同時在做「特徵選擇」（講義：演算法內建的特徵挑選）。回傳 (截距, 係數)
    """
    Xs, yc, mx, my, sx = _center(X, y)
    n, k = Xs.shape
    b = np.zeros(k)
    r = yc.copy()
    col_ss = (Xs ** 2).sum(axis=0) / n
    for _ in range(iters):
        delta = 0.0
        for j in range(k):
            old = b[j]
            z = Xs[:, j] @ r / n + col_ss[j] * old
            excess = abs(z) - lam
            # 容許誤差：λ 剛好等於 λ_max 時 |z| − λ 在數學上是 0，浮點運算卻可能留下 1e-19 的殘渣，
            # 殘渣係數會讓 5 檔預測差 1e-18，排名照排 → 雜訊變成完整的觀點（2026-12-08 抓到的 bug）
            b[j] = np.sign(z) * excess / col_ss[j] if excess > 1e-12 * max(lam, 1e-12) else 0.0
            if b[j] != old:
                r -= Xs[:, j] * (b[j] - old)
                delta = max(delta, abs(b[j] - old))
        if delta < tol:
            break
    b = b / sx
    with _quiet():
        c = my - mx @ b
    return _finite(c, b)


MODELS = {"lasso": fit_lasso, "ridge": fit_ridge}


def lambda_grid(X, y, model, n=10):
    """λ 候選：Lasso 從「全部係數為 0」的 λ_max 往下 100 倍；Ridge 用固定的對數格點"""
    if model == "lasso":
        Xs, yc, *_ = _center(X, y)
        with _quiet():
            lam_max = _finite(np.abs(Xs.T @ yc).max() / len(yc))
        return lam_max * np.logspace(0, -2, n)
    return np.logspace(1, -3, n)


def ts_cv_lambda(Xm, ym, model, folds=CV_FOLDS):
    """
    時間序列交叉驗證選 λ（講義：切訓練／測試，避免過度配適）。Xm：月 × 資產 × 特徵，ym：月 × 資產。
    擴展視窗：把最後一半的月份切成 folds 段，第 j 段用「它之前的全部月份」訓練、用它自己驗證，MSE 取平均。
    永遠只用過去預測未來，絕不打亂時間順序。回傳 (選到的 λ, {λ: 平均 MSE})
    """
    T, N, K = Xm.shape
    flat = lambda a, b: (a.reshape(-1, K), b.reshape(-1))
    lams = lambda_grid(*flat(Xm, ym), model)
    start = max(T // 2, 6)
    cuts = np.linspace(start, T, folds + 1).astype(int)
    scores = {}
    for lam in lams:
        errs = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b <= a:
                continue
            c, w = MODELS[model](*flat(Xm[:a], ym[:a]), lam)
            Xv, yv = flat(Xm[a:b], ym[a:b])
            with _quiet():
                errs.append(_finite(np.mean((yv - c - Xv @ w) ** 2)))
        scores[lam] = float(np.mean(errs))
    best = min(scores, key=lambda l: (scores[l], -l))       # 同分時選較大的 λ（較簡單的模型）
    return best, scores


# ---------------------------------------------------------------- 3. 逐月 walk-forward 產生樣本外訊號
@dataclass
class Signals:
    dates: pd.DatetimeIndex     # 有樣本外預測的月底
    pred: np.ndarray            # 月 × 資產：預測的下個月相對報酬
    y: np.ndarray               # 月 × 資產：實際的下個月相對報酬（最後一個月 NaN）
    coefs: pd.DataFrame         # 每次訓練的係數（月 × 特徵）
    lams: pd.Series             # 每次選到的 λ
    assets: list


def walk_forward_signals(panel, model="lasso", shuffle_seed=None):
    """
    每個月底 t：用「標籤在 t 以前已經實現」的資料（特徵月份 s < t）訓練，λ 用時間序列交叉驗證，
    再對 t 月的特徵做預測。shuffle_seed 不是 None 時，訓練用的標籤月份會被隨機打亂
    （對照組：特徵和報酬的對應被破壞，如果模型還「有效」，就代表結果是運氣或洩漏）。
    """
    X, y = panel.X, panel.y
    T, N, K = X.shape
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    out_d, preds, coefs, lams = [], [], [], []
    for t in range(MIN_TRAIN_MONTHS, T):
        Xm, ym = X[:t], y[:t]                               # 特徵月份 0..t−1，標籤最晚是 t 月的報酬（t 月底已知）
        if rng is not None:
            ym = ym[rng.permutation(t)]                     # 只在當時的訓練窗內打亂月份，對照組也不碰未來資料
        lam, _ = ts_cv_lambda(Xm, ym, model)
        c, w = MODELS[model](Xm.reshape(-1, K), ym.reshape(-1), lam)
        with _quiet():
            preds.append(_finite(c + X[t] @ w))
        out_d.append(panel.dates[t]); coefs.append(w); lams.append(lam)
    idx = pd.DatetimeIndex(out_d)
    return Signals(dates=idx, pred=np.array(preds), y=y[MIN_TRAIN_MONTHS:],
                   coefs=pd.DataFrame(coefs, index=idx, columns=list(FEATURES)),
                   lams=pd.Series(lams, index=idx), assets=panel.assets)


def rank_ic(pred, y):
    """每個月的橫斷面 Spearman 排名相關（論文式 7）；預測全相同的月份為 NaN"""
    out = []
    for p, r in zip(pred, y):
        if np.isnan(r).any() or not has_signal(p):
            out.append(np.nan)
            continue
        rp, rr = pd.Series(p).rank().values, pd.Series(r).rank().values
        out.append(float(np.corrcoef(rp, rr)[0, 1]))
    return np.array(out)


def newey_west_t(x, lags=3):
    """平均數的 t 值，標準誤用 Newey–West（考慮自我相關；論文用同一種方法）"""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n, m = len(x), x.mean()
    e = x - m
    s = e @ e / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return float(m / np.sqrt(s / n))


# ---------------------------------------------------------------- 4. 校準成 BL 觀點
NO_SIGNAL_TOL = 1e-10      # 預測的橫斷面差距小於這個（相對於 1% 報酬是 1e-8 倍）就視為「沒有訊號」


def has_signal(pred):
    """預測在 5 檔之間有沒有實質差異（相對門檻；不能用 > 0 判斷，浮點殘渣會被當成訊號）"""
    return np.ptp(pred) > NO_SIGNAL_TOL


def score_z(pred):
    """預測 → 橫斷面百分位 S（同分取平均名次）→ Z = 2S − 1，S = (名次 − 0.5) / N，所以 Z 對稱、平均為 0（論文式 21）。
    沒有訊號（has_signal 為否）時 Z 全為 0。"""
    if not has_signal(pred):
        return np.zeros(len(pred))
    r = pd.Series(pred).rank().values
    return 2 * (r - 0.5) / len(pred) - 1


@dataclass
class View:
    Q: np.ndarray       # 年化的相對超額報酬觀點（已扣基準加權平均）
    Omega: np.ndarray   # 年化觀點不確定性（對角）
    P: np.ndarray       # I − 1 w_B′
    beta: float         # 歷史校準的斜率（Z 每 +1，下個月相對報酬平均多多少）
    sigma2: float       # 校準迴歸的殘差變異數（月）
    n_obs: int


def calibrate(z_hist, y_hist, z_now, w_b):
    """
    歷史校準（論文式 22–24、27–28）：用過去的 (Z, 後來實現的相對報酬) 合併做迴歸 r = α + βZ + ε，
        Q_i = βZ_i（不含共同截距），Ω_i = σ̂²(1 + x_i′(X′X)⁻¹x_i)，x_i = [1, Z_i]，
        |Q| 截在歷史 |βZ| 的第 99 百分位；P = I − 1w_B′、Q 扣掉基準加權平均 → 只表達「相對基準」的看法。
    月資料 → 年化：Q × 12、Ω × 12（12 個獨立月份的和）。
    """
    z, r = np.ravel(z_hist), np.ravel(y_hist)
    Xd = np.column_stack([np.ones_like(z), z])
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    a, b = XtX_inv @ Xd.T @ r
    resid = r - a - b * z
    s2 = float(resid @ resid / (len(r) - 2))
    q = b * z_now
    cap = np.percentile(np.abs(b * z), 99)
    q = np.clip(q, -cap, cap)
    xn = np.column_stack([np.ones_like(z_now), z_now])
    om = s2 * (1 + np.einsum("ij,jk,ik->i", xn, XtX_inv, xn))
    w_b = np.asarray(w_b, float)
    n = len(z_now)
    P = np.eye(n) - np.outer(np.ones(n), w_b)
    qn = q - w_b @ q
    return View(Q=12 * qn, Omega=np.diag(12 * om), P=P, beta=float(b), sigma2=s2, n_obs=len(r))


def bl_weights(Sigma, w_b, view, cap=WEIGHT_CAP, delta=BL_MARKET_DELTA, tau=BL_TAU, gamma=GAMMA):
    """Π = δΣw_B → BL 後驗 → 不放空、全額投資、單檔 ≤ cap 的效用最大化（γ）。view 為 None 時只用先驗。回傳 (權重, μ_BL)"""
    Pi = bl.implied_returns(Sigma, w_b, delta)
    mu = Pi if view is None else bl.posterior(Sigma, Pi, view.P, view.Q, view.Omega, tau)[0]
    return utility_weights(mu, Sigma, gamma, cap), mu


def utility_weights(mu, Sigma, gamma, cap=WEIGHT_CAP):
    """maximize μ′w − (γ/2)w′Σw，0 ≤ w ≤ cap、Σw = 1（全額投資，比較「訊號」本身的價值，不混入定存的選擇）"""
    n = len(mu)
    return optimize._solve(n, lambda w: -(mu @ w - 0.5 * gamma * w @ Sigma @ w) * 1e2, cap, [optimize.SUM1],
                           optimize._starts(n, cap), jac=lambda w: -(mu - gamma * Sigma @ w) * 1e2)


# ---------------------------------------------------------------- 5. 逐月回測（樣本外）
STRATEGIES = ("等權（基準）", "MVO（歷史平均）", "BL＋ML 觀點", "BL＋12 個月動能觀點（對照）", "BL＋打亂標籤（對照）")
TEST_START = "2022-01-01"   # 事先決定：ML 需要 12 個月訓練＋12 個月樣本外預測才能校準，第一個可用的月底是 2021-12-31


def _calib_view(sig_dates, z_all, y_all, t_date, z_now, w_b):
    """t 月底的觀點：只用「預測日 < t」的訊號（它們的標籤在 t 月底以前已實現）"""
    past = sig_dates < t_date
    assert past.sum() >= MIN_CALIB_MONTHS, f"{t_date.date()} 校準資料不足"
    if np.ptp(z_now) < 1e-12:
        return None                                     # 模型這個月沒有訊號（例如 Lasso 一個特徵都沒選）→ 不表態，持有基準
    return calibrate(z_all[past], y_all[past], z_now, w_b)


def rebalance_dates(panel, returns, start=TEST_START):
    """回測的再平衡月底：start 的前一個月底起，到資料最後一天之前"""
    return [d for d in panel.dates if d >= pd.Timestamp(start) - pd.offsets.MonthEnd(1) and d < returns.index[-1]]


def _sigma(returns, t):
    return returns.loc[:t].iloc[-TRADING_DAYS:].cov().values * TRADING_DAYS


def bl_signal_targets(returns, rebal, sig_dates, z_all, y_all, cap=WEIGHT_CAP):
    """一條訊號 → 每個再平衡月底的 BL 目標權重（基準 = 等權）。回傳 ({t: 權重}, {t: View 或 None})"""
    n = returns.shape[1]
    w_b = np.ones(n) / n
    targets, views = {}, {}
    for t in rebal:
        v = _calib_view(sig_dates, z_all, y_all, t, z_all[sig_dates.get_loc(t)], w_b)
        targets[t], _ = bl_weights(_sigma(returns, t), w_b, v, cap)
        views[t] = v
    return targets, views


def backtest(returns, panel, signals, shuffled, rf, cost=COST, cap=WEIGHT_CAP, start=TEST_START):
    """
    每個月底 t 決定下個月的目標權重（只用 t 以前的資料），持有一個月讓權重隨價格漂移，
    下個月底再平衡：換手 = Σ|目標 − 漂移後權重|，扣單邊成本 cost × 換手。
    Σ_t 用最近 252 個交易日（論文設定）；基準 w_B = 5 檔等權（歷史上沒有當時的基金規模可用，用等權才沒有偷看）。
    回傳 dict：daily（策略 → 每日淨報酬）、weights（策略 → 每月目標權重）、turnover（策略 → 每月換手）、views（ML 觀點，沒訊號的月份為 None）
    """
    n = returns.shape[1]
    w_b = np.ones(n) / n
    rebal = rebalance_dates(panel, returns, start)
    z_ml = np.array([score_z(p) for p in signals.pred])
    z_sh = np.array([score_z(p) for p in shuffled.pred])
    z_mom = np.array([score_z(m) for m in panel.raw["mom_12m"].values])     # 對照：只用 12 個月動能當訊號（不經過 ML）
    targets = {
        "等權（基準）": {t: w_b for t in rebal},
        "MVO（歷史平均）": {t: utility_weights(returns.loc[:t].mean().values * TRADING_DAYS - rf, _sigma(returns, t), GAMMA, cap)
                         for t in rebal},
    }
    targets["BL＋ML 觀點"], views = bl_signal_targets(returns, rebal, signals.dates, z_ml, signals.y, cap)
    targets["BL＋12 個月動能觀點（對照）"], _ = bl_signal_targets(returns, rebal, panel.dates, z_mom, panel.y, cap)
    targets["BL＋打亂標籤（對照）"], _ = bl_signal_targets(returns, rebal, shuffled.dates, z_sh, shuffled.y, cap)
    daily, turnover = {}, {}
    for s in STRATEGIES:
        daily[s], turnover[s] = _simulate_monthly(returns, targets[s], cost)
    cols = [c.replace(".TW", "") for c in returns.columns]
    return dict(daily=daily, turnover=turnover, views=views,
                weights={s: pd.DataFrame(targets[s], index=cols).T for s in STRATEGIES})


def _simulate_monthly(returns, targets, cost):
    """targets：{月底 t: 下個月目標權重}。回傳 (每日淨報酬, 每月換手)"""
    dates = sorted(targets)
    out, turns = [], {}
    w = None
    for i, t in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else returns.index[-1]
        days = returns.loc[(returns.index > t) & (returns.index <= end)]
        tgt = np.asarray(targets[t], float)
        trade = 0.0 if w is None else float(np.abs(tgt - w).sum())     # 第一次建倉不計成本
        turns[t] = trade
        w = tgt.copy()
        first = True
        for d, r in zip(days.index, days.values):
            g = float(w @ r)
            net = (1 - cost * trade) * (1 + g) - 1 if first else g
            first = False
            out.append((d, net))
            w = w * (1 + r) / (1 + g)                                  # 價格漂移
    s = pd.Series(dict(out))
    return s, pd.Series(turns)


def summary(bt, rf):
    """各策略的樣本外績效＋年化換手（單邊 = 雙邊 ÷ 2）"""
    from .analytics import metrics
    rows = []
    for s in STRATEGIES:
        d, t = bt["daily"][s], bt["turnover"][s]
        years = len(d) / TRADING_DAYS
        rows.append({"策略": s, **metrics(d, rf), "單邊年換手": float(t.iloc[1:].sum() / years / 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. 統計檢定：結果是不是運氣
def sharpe(daily, rf):
    from .analytics import metrics
    return metrics(daily, rf)["Sharpe"]


def permutation_test(returns, panel, rf, n=100, model="lasso", cost=COST, cap=WEIGHT_CAP, start=TEST_START, seeds=None):
    """
    置換檢定：重複 n 次「訓練標籤在訓練窗內打亂 → 重跑整條流程（選 λ、訓練、預測、校準、BL、回測）」，
    得到「特徵和報酬其實無關」時，平均 IC 與 BL 組合 Sharpe 的分布。真模型若只排在中間，就是運氣。
    回傳 DataFrame（每次的種子、平均 IC、Sharpe）。種子固定，可重現。
    """
    rebal = rebalance_dates(panel, returns, start)
    rows = []
    for seed in (seeds if seeds is not None else range(1, n + 1)):
        sh = walk_forward_signals(panel, model, shuffle_seed=seed)
        z = np.array([score_z(p) for p in sh.pred])
        tg, _ = bl_signal_targets(returns, rebal, sh.dates, z, sh.y, cap)
        d, _ = _simulate_monthly(returns, tg, cost)
        rows.append({"種子": seed, "平均IC": float(np.nanmean(rank_ic(sh.pred, sh.y))), "Sharpe": sharpe(d, rf)})
    return pd.DataFrame(rows)


def block_bootstrap_sharpe_diff(d1, d2, rf, n=5000, block=63, seed=0):
    """
    兩條每日報酬的 Sharpe 差（d1 − d2）的循環區塊自助法（論文用 4 季區塊；這裡用 63 個交易日 ≈ 1 季）：
    每次抽連續的區塊拼成一樣長的序列（保留短期自我相關），兩條序列用同一組區塊（保留兩者的相關）。
    回傳 dict：差、95% 信賴區間、差 ≤ 0 的比例（單尾 p 值）。
    """
    a, b = np.asarray(d1, float), np.asarray(d2, float)
    assert len(a) == len(b)
    T = len(a)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(T / block))
    diffs = np.empty(n)
    ann = np.sqrt(TRADING_DAYS)

    def sr(x):
        nav = np.prod(1 + x)
        r = nav ** (TRADING_DAYS / len(x)) - 1
        return (r - rf) / (x.std(ddof=1) * ann)
    for i in range(n):
        idx = (rng.integers(0, T, k)[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        diffs[i] = sr(a[idx]) - sr(b[idx])
    obs = sr(a) - sr(b)
    return {"Sharpe差": float(obs), "95%下界": float(np.percentile(diffs, 2.5)), "95%上界": float(np.percentile(diffs, 97.5)),
            "p值(差≤0)": float((diffs <= 0).mean())}


# ---------------------------------------------------------------- 7. 註冊表介面：今天的 BL_ML 預期報酬
_CACHE = {}


def latest_signals(returns, model="lasso"):
    """整段資料的 walk-forward 訊號（最後一期 = 用到今天為止的全部資料訓練）。依資料內容快取，ML 只算一次"""
    import hashlib
    key = (model, hashlib.sha256(np.ascontiguousarray(returns.values).tobytes()).hexdigest(), tuple(returns.columns))
    if key not in _CACHE:
        panel = build_panel(returns)
        _CACHE[key] = (panel, walk_forward_signals(panel, model))
    return _CACHE[key]


def prepare_bl_ml(md, delta=None, tau=None, **_):
    """
    註冊表用（來源 BL_ML）：最新一期的 ML 預測 → 用全部歷史樣本外預測校準成 Q、Ω → BL 後驗。
    基準 = 現在的基金規模權重（和作業四的 BL 相同；這是「今天」的資訊，沒有偷看的問題）。
    模型這期沒有訊號時不表態，後驗 = 市場先驗。回傳 (換成後驗的 MarketData, 0, 細節)。
    """
    from dataclasses import replace
    from . import config, market
    delta = config.BL_MARKET_DELTA if delta is None else delta
    tau = config.BL_TAU if tau is None else tau
    panel, sig = latest_signals(md.returns)
    w_mkt = market.load_market_weights(md.short)
    Pi = bl.implied_returns(md.Sigma, w_mkt, delta)
    z = np.array([score_z(p) for p in sig.pred])
    known = ~np.isnan(sig.y).any(axis=1)                       # 標籤已實現的歷史預測
    view = None if np.ptp(z[-1]) < 1e-12 else calibrate(z[known], sig.y[known], z[-1], w_mkt)
    mu_bl = Pi if view is None else bl.posterior(md.Sigma, Pi, view.P, view.Q, view.Omega, tau)[0]
    coef = sig.coefs.iloc[-1]
    detail = dict(Pi=Pi, mu_bl=mu_bl, w_mkt=w_mkt, view=view, z=z[-1], pred=sig.pred[-1], asof=sig.dates[-1],
                  selected=[k for k, v in coef.items() if abs(v) > 1e-12], coef=coef, lam=float(sig.lams.iloc[-1]))
    return replace(md, mu=mu_bl + config.RF), 0.0, detail
