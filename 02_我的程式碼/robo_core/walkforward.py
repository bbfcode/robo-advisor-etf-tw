"""
樣本外回測（walk-forward，滾動前進）。

作業三的回測是「樣本內」：用 2018～2026 全部資料決定權重，又用同一段資料算績效，等於先看過答案。
這裡改成機器人真正上線時會遇到的情況：
    每年底，只用「截至當時」的資料重新估計 μ、Σ → 重新求最適配置 → 隔年才拿這組權重去面對沒看過的報酬。
老師第 3 週：「用 2000 到 2010 年訓練，就不能同時讓模型看到 2011 到 2013 年，否則有 data leakage。」

擴展視窗（expanding window）：訓練資料從頭累積到去年底，越來越長。

預期報酬的估計方式（method）：
    sample       樣本平均（作業三的做法）
    bayes_stein  Bayes-Stein 收縮（Jorion 1986），強度由訓練資料算出，沒有要調的參數
    equal_mu     只看風險：所有資產預期報酬相同
    risk_parity  風險平價（2026-12-16 起預設）：股票內反波動加權，股票占多少由 A 和收縮後的預期報酬決定
換手上限（turnover）：None = 不限；數字 τ = 每年權重變動的絕對值總和不超過 τ（第一個測試年沒有上一期，不受限）。
"""
import numpy as np
import pandas as pd

from .config import RF, TRADING_DAYS, WEIGHT_CAP
from .market import MarketData, bayes_stein, equal_mu
from .optimize import optimal_portfolio, optimal_portfolio_turnover, risk_parity_portfolio

METHODS = ("sample", "bayes_stein", "equal_mu", "risk_parity")


def walk_forward(returns, A, cap=WEIGHT_CAP, rf=RF, first_test_year=2021, method="sample", turnover=None):
    """
    returns：全部日報酬；A：投資人的風險趨避係數。
    回傳 (每個測試年的權重 DataFrame（5 檔 + 定存）, 測試期的每日組合報酬 Series,
          每個測試年當時的預期報酬、預期波動、收縮強度、實際換手)。
    測試年 Y 的權重只用「Y 年之前」的報酬估計；每日以該年權重（含定存日報酬）近似再平衡。
    """
    assert method in METHODS
    years = sorted(set(returns.index.year))
    weights, daily, forecast = {}, [], {}
    prev = None
    for y in [y for y in years if y >= first_test_year]:
        train = returns[returns.index.year < y]                    # 只用過去
        test = returns[returns.index.year == y]                    # 才看未來這一年
        md = MarketData.from_returns(train)
        shrink_w = 0.0
        if method in ("bayes_stein", "risk_parity"):
            md, shrink_w, _ = bayes_stein(md)
        elif method == "equal_mu":
            md, shrink_w = equal_mu(md), 1.0
        if method == "risk_parity":
            w, cash, er, vol = risk_parity_portfolio(md, A, cap, rf)
        elif turnover is None or prev is None:
            w, cash, er, vol = optimal_portfolio(md, A, cap, rf)
        else:
            w, cash, er, vol = optimal_portfolio_turnover(md, A, prev, turnover, cap, rf)
        w6 = np.append(w, cash)
        forecast[y] = (er, vol, shrink_w, np.nan if prev is None else float(np.abs(w6 - prev).sum()))
        weights[y] = prev = w6
        with np.errstate(all="ignore"):                            # 見 analytics.backtest 的說明
            r = test.values @ w6[:-1] + w6[-1] * rf / TRADING_DAYS
        assert np.isfinite(r).all()
        daily.append(pd.Series(r, index=test.index))
    short = [c.replace(".TW", "") for c in returns.columns] + ["定存"]
    return (pd.DataFrame(weights, index=short).T, pd.concat(daily),
            pd.DataFrame(forecast, index=["預期報酬", "預期波動", "收縮強度", "實際換手"]).T)


def static_daily(returns, w6, rf=RF, start_year=2021):
    """固定權重 w6（5 檔 + 定存）在測試期的每日報酬，用來對照（例如作業三「看過答案」的權重）"""
    sub = returns[returns.index.year >= start_year]
    with np.errstate(all="ignore"):
        r = sub.values @ w6[:-1] + w6[-1] * rf / TRADING_DAYS
    assert np.isfinite(r).all()
    return pd.Series(r, index=sub.index)
