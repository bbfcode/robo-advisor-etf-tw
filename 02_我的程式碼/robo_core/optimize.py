"""
最佳化：Global MVP、最大 Sharpe（切點）、效率前緣、效用函數最大化（含定存）。
全部用 scipy 的 SLSQP；每個問題用「多個起點」各跑一次，取成功且目標值最好的解，避免卡在局部解。
每個函式都明確傳入 md（市場資料）、rf、cap，不靠全域變數，所以可以安全地被別的程式重複呼叫。
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import RF, WEIGHT_CAP

SUM1 = {"type": "eq", "fun": lambda w: w.sum() - 1.0}            # 權重加總 = 1
NO_LEVERAGE = {"type": "ineq", "fun": lambda w: 1.0 - w.sum()}   # Σw ≤ 1：不借錢，剩下放定存


def _solve(n, obj, cap, cons, x0_list, jac=None):
    best = None
    for x0 in x0_list:
        r = minimize(obj, x0, jac=jac, method="SLSQP", bounds=[(0.0, cap)] * n, constraints=cons,
                     options={"ftol": 1e-12, "maxiter": 3000})
        if r.success and (best is None or r.fun < best.fun - 1e-12):
            best = r
    assert best is not None, "所有起點都求解失敗"
    return np.clip(best.x, 0, None)


def _starts(n, cap, k=8):
    """起點：等權重 + 幾組隨機權重（都先縮到符合上限）"""
    pts = [np.ones(n) / n] + [np.random.default_rng(s).dirichlet(np.ones(n)) for s in range(k)]
    return [np.minimum(p, cap) / np.minimum(p, cap).sum() for p in pts]


def min_variance(md, cap=1.0):
    """Global MVP：minimize wᵀΣw（放大 100 倍，和作業二相同的數值處理）"""
    return _solve(md.n, lambda w: 1e2 * (w @ md.Sigma @ w), cap, [SUM1], _starts(md.n, cap))


def max_sharpe(md, cap=1.0, rf=RF):
    """最大 Sharpe（切點組合）：maximize (μᵀw − Rf) ÷ σ"""
    return _solve(md.n, lambda w: -(md.ret(w) - rf) / md.vol(w), cap, [SUM1], _starts(md.n, cap))


def efficient_frontier(md, cap=1.0, rf=RF, points=120):
    """效率前緣：從 MVP 報酬到「上限內能達到的最高報酬」，每個目標報酬求最小波動"""
    n = md.n
    w_mvp = min_variance(md, cap)
    w_tan = max_sharpe(md, cap, rf)
    w_max = _solve(n, lambda w: -md.ret(w), cap, [SUM1], _starts(n, cap))
    targets = np.linspace(md.ret(w_mvp), md.ret(w_max), points)
    f_vol, f_w = [], []
    for t in targets:
        cons_t = [SUM1, {"type": "eq", "fun": lambda w, t=t: w @ md.mu - t}]
        w_t = _solve(n, lambda w: 1e2 * (w @ md.Sigma @ w), cap, cons_t, [w_mvp, w_max] + _starts(n, cap, 3))
        f_vol.append(md.vol(w_t))
        f_w.append(w_t)
    return dict(cap=cap, w_mvp=w_mvp, w_tan=w_tan, f_ret=targets, f_vol=np.array(f_vol), f_w=np.array(f_w))


def optimal_portfolio(md, A, cap=WEIGHT_CAP, rf=RF):
    """
    效用函數最大化：maximize U = E[Rp] − 0.5 × A × σp²
        E[Rp] = Σ wᵢμᵢ + (1 − Σ wᵢ) × Rf，  σp² = wᵀΣw，  限制 0 ≤ wᵢ ≤ cap，Σ wᵢ ≤ 1
    回傳 (股票 ETF 權重, 定存比例, 組合預期報酬, 組合波動)
    目標函數取負號（minimize = 最大化效用）並放大 100 倍；提供解析梯度 −(μ − Rf − AΣw)，求解更穩定。
    """
    n = md.n
    x0_cash = [np.ones(n) * 0.1] + [0.9 * w for w in _starts(n, 1.0, 4)]
    w = _solve(n, lambda w: -(md.ret(w) + (1 - w.sum()) * rf - 0.5 * A * (w @ md.Sigma @ w)) * 1e2,
               cap, [NO_LEVERAGE], [np.minimum(x, cap) for x in x0_cash],
               jac=lambda w: -(md.mu - rf - A * (md.Sigma @ w)) * 1e2)
    cash = max(0.0, 1 - w.sum())
    return w, cash, md.ret(w) + cash * rf, md.vol(w)


def a_sweep(md, A_grid, cap=WEIGHT_CAP, rf=RF):
    """A 的敏感度：對每個 A 重新求解，回傳每檔權重、定存、報酬、波動的表"""
    rows = []
    for A in A_grid:
        w, cash, er, vol = optimal_portfolio(md, A, cap, rf)
        rows.append({"A": A, **{s: w[i] for i, s in enumerate(md.short)}, "定存": cash,
                     "預期年報酬": er, "年化波動": vol})
    return pd.DataFrame(rows)


def optimal_portfolio_turnover(md, A, w_prev6, tau, cap=WEIGHT_CAP, rf=RF):
    """
    和 optimal_portfolio 同一個效用最大化問題，但多一條「換手上限」：
        Σ|wᵢ − wᵢ_prev| + |定存 − 定存_prev| ≤ τ        （w_prev6 = 上一期 5 檔 ETF + 定存的權重）
    買 X 賣 X 各算一次，所以 τ = 0.30 表示最多約 15% 的資金換手。目的：避免最佳化因為估計誤差而每年大幅換股。

    絕對值不平滑，SLSQP 不能直接處理，所以加「額外變數」uᵢ、v 代表各檔與定存的變動量：
    uᵢ ≥ wᵢ − wᵢ_prev 且 uᵢ ≥ −(wᵢ − wᵢ_prev)，再限制 Σuᵢ + v ≤ τ。（效用函數是凹函數、限制是凸集合，所以有唯一最佳解。）
    回傳 (股票 ETF 權重, 定存比例, 組合預期報酬, 組合波動)。
    """
    n = md.n
    wp, cp = np.asarray(w_prev6[:n], float), float(w_prev6[n])

    def f(x):
        w = x[:n]
        return -(md.ret(w) + (1 - w.sum()) * rf - 0.5 * A * (w @ md.Sigma @ w)) * 1e2

    def g(x):
        grad = np.zeros(2 * n + 1)
        grad[:n] = -(md.mu - rf - A * (md.Sigma @ x[:n])) * 1e2
        return grad

    def cons(x):
        w, u, v = x[:n], x[n:2 * n], x[2 * n]
        c = 1 - w.sum()
        return np.concatenate([[1 - w.sum()], u - (w - wp), u + (w - wp),
                               [v - (c - cp), v + (c - cp), tau - u.sum() - v]])

    # 起點：全都落在換手限制內。從上一期權重出發，再朝「沒有換手限制的最佳解」走 0%、50%、100% 的可行步長
    free_w = optimal_portfolio(md, A, cap, rf)[0]
    free6 = np.append(free_w, max(0.0, 1 - free_w.sum()))
    dist = np.abs(free6 - np.asarray(w_prev6, float)).sum()
    full_step = 1.0 if dist <= tau else 0.999 * tau / dist
    starts = []
    for lam in (0.0, 0.5 * full_step, full_step):
        w0 = wp + lam * (free_w - wp)
        starts.append(np.concatenate([w0, np.abs(w0 - wp), [abs((1 - w0.sum()) - cp)]]))
    best = None
    for x0 in starts:
        r = minimize(f, x0, jac=g, method="SLSQP", bounds=[(0, cap)] * n + [(0, None)] * (n + 1),
                     constraints=[{"type": "ineq", "fun": cons}], options={"ftol": 1e-12, "maxiter": 3000})
        # 狀態 8（Positive directional derivative）= 線搜尋找不到更好的方向，常見於解已在邊界上；
        # 不直接當失敗，但必須「滿足所有限制」且「目標值不比起點差」才接受（測試另用獨立求解器驗證最佳性）
        ok = (r.success or r.status == 8) and cons(r.x).min() > -1e-7 and r.fun <= f(x0) + 1e-9
        if ok and (best is None or r.fun < best.fun - 1e-12):
            best = r
    assert best is not None, "換手限制下所有起點都求解失敗"
    w = np.clip(best.x[:n], 0, None)
    cash = max(0.0, 1 - w.sum())
    return w, cash, md.ret(w) + cash * rf, md.vol(w)
