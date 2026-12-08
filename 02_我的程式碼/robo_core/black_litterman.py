"""
Black-Litterman 模型（市場先驗 + 投資人觀點 + 信心 → 後驗報酬 → 最適配置）。

全部用「超額報酬」（報酬 − 無風險利率 Rf）計算，與講義、補充教材 bl.pdf 一致。
符號：Σ 共變異數，w_mkt 市場權重，δ 風險趨避係數（和 HW3 的 A 同一類，U = w'μ − δ/2·w'Σw），
      Π 市場隱含超額報酬，τ 先驗不確定性尺度，P 觀點矩陣（K×N），Q 觀點報酬（K），Ω 觀點誤差共變異數（K×K）。
"""
from dataclasses import replace

import numpy as np

from .config import RF, WEIGHT_CAP
from .optimize import optimal_portfolio


def implied_returns(Sigma, w_mkt, delta):
    """反向最佳化：Π = δ Σ w_mkt（假設市場組合處於均衡，倒推它隱含的超額報酬）"""
    return delta * Sigma @ np.asarray(w_mkt, float)


def omega_from_confidence(P, Sigma, tau, conf):
    """
    信心 → Ω。conf 介於 0~1（每個觀點一個）：
        Ω_kk = (P τΣ Pᵀ)_kk × (1/conf − 1)
    意義：conf = 0.5 時，觀點的不確定性 = 先驗對該觀點的不確定性（各占一半權重）；conf → 1 時 Ω → 0（完全確信）；
    conf → 0 時 Ω → ∞（觀點沒有作用）。這是 He-Litterman 常見的慣例，不是唯一做法，報告中要標明是假設。
    """
    P = np.atleast_2d(P)
    conf = np.asarray(conf, float)
    if np.any(conf < 0) or np.any(conf > 1):
        raise ValueError("信心必須介於 0 到 1")
    base = np.diag(P @ (tau * Sigma) @ P.T)
    with np.errstate(divide="ignore"):
        omega = base * (1 / conf - 1)
    return np.diag(omega)


def posterior(Sigma, Pi, P, Q, Omega, tau):
    """
    後驗超額報酬（觀點調整式）：μ_BL = Π + τΣPᵀ (P τΣ Pᵀ + Ω)⁻¹ (Q − P Π)
    同時回傳後驗不確定性 M = τΣ − τΣPᵀ (PτΣPᵀ + Ω)⁻¹ PτΣ。
    Q − PΠ 是「觀點和市場看法差多少」，差多少、信心多高，決定把 Π 往觀點方向拉多遠。
    """
    P, Q = np.atleast_2d(P), np.atleast_1d(np.asarray(Q, float))
    tS = tau * Sigma
    S = P @ tS @ P.T + Omega
    gain = tS @ P.T @ np.linalg.inv(S)
    mu_bl = Pi + gain @ (Q - P @ Pi)
    M = tS - gain @ P @ tS
    return mu_bl, M


def posterior_precision_form(Sigma, Pi, P, Q, Omega, tau):
    """同一個後驗的「精確度加權」寫法（貝氏推導的直接結果），用來和 posterior() 互相驗證。
    μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹Π + PᵀΩ⁻¹Q]"""
    P, Q = np.atleast_2d(P), np.atleast_1d(np.asarray(Q, float))
    inv_prior = np.linalg.inv(tau * Sigma)
    inv_om = np.linalg.inv(Omega)
    M = np.linalg.inv(inv_prior + P.T @ inv_om @ P)
    return M @ (inv_prior @ Pi + P.T @ inv_om @ Q), M


def unconstrained_weights(Sigma, mu_excess, delta):
    """無限制（允許放空與槓桿）的最適權重：w* = (1/δ) Σ⁻¹ μ。MVO 與 BL 的「理論解」，用來看輸入有多敏感"""
    return np.linalg.solve(Sigma, mu_excess) / delta


def long_only_weights(md, mu_excess, delta, cap=WEIGHT_CAP, rf=RF):
    """實務解：不放空、單檔 ≤ cap、含定存（沿用 HW3 的 optimal_portfolio）。回傳 (權重, 定存, 預期報酬, 波動)"""
    return optimal_portfolio(replace(md, mu=np.asarray(mu_excess, float) + rf), delta, cap, rf)


def views_to_matrices(short, views):
    """把觀點清單（config.DEFAULT_VIEWS 的格式）轉成 P（K×N）、Q（K）、信心（K）。只取 on=True 的觀點；沒有觀點回傳 K=0 的矩陣"""
    act = [v for v in views if v.get("on", True)]
    P = np.zeros((len(act), len(short)))
    for k, v in enumerate(act):
        for asset, c in v["coef"].items():
            if asset not in short:
                raise KeyError(f"觀點「{v['name']}」提到的資產 {asset!r} 不在 {short} 裡")
            P[k, short.index(asset)] = c
    return P, np.array([v["Q"] for v in act], float), np.array([v["conf"] for v in act], float)


def bl_expected_returns(md, w_mkt, views, delta=None, tau=None):
    """
    市場權重 + 觀點 → 後驗超額報酬 μ_BL。回傳 dict：Pi（先驗）、mu_bl（後驗）、P、Q、conf、Omega、views_gap（Q − PΠ）、w_mkt。
    delta 是「市場」的風險趨避係數（假設），不是客戶的 A；沒有任何啟用的觀點時，後驗 = 先驗。
    """
    from . import config
    delta = config.BL_MARKET_DELTA if delta is None else delta
    tau = config.BL_TAU if tau is None else tau
    Pi = implied_returns(md.Sigma, w_mkt, delta)
    P, Q, conf = views_to_matrices(md.short, views)
    if len(Q) == 0:
        return dict(Pi=Pi, mu_bl=Pi.copy(), P=P, Q=Q, conf=conf, Omega=np.zeros((0, 0)), views_gap=np.zeros(0), w_mkt=np.asarray(w_mkt, float))
    Omega = omega_from_confidence(P, md.Sigma, tau, conf)
    mu_bl, _ = posterior(md.Sigma, Pi, P, Q, Omega, tau)
    return dict(Pi=Pi, mu_bl=mu_bl, P=P, Q=Q, conf=conf, Omega=Omega, views_gap=Q - P @ Pi, w_mkt=np.asarray(w_mkt, float))


def prepare_bl(md, views=None, delta=None, tau=None, **_):
    """註冊表用：回傳（預期報酬換成 BL 後驗的 MarketData, 收縮強度 0, 細節）。最後求配置時用的是客戶自己的 A（在 service.allocate）"""
    from . import config, market
    views = config.DEFAULT_VIEWS if views is None else views
    d = bl_expected_returns(md, market.load_market_weights(md.short), views, delta, tau)
    return replace(md, mu=d["mu_bl"] + config.RF), 0.0, d
