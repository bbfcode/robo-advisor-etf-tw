"""
配置方法的跨期間檢查（2026-12-16 預設方法由方案 D 改為風險平價時加做）。

為什麼要有這份：改成風險平價，是看過 2021–2026 的結果（輸給 0050）之後決定的。只用同一段期間證明「新方法比較好」，
等於拿考卷答案來挑方法。所以另外用一段「選方法時沒用到」的期間檢查：2010–2020（機器學習的延伸資料，
2004 年起；00646、00757、00635U 上市前用它們追蹤的指數代理，所以這段只當檢查，不當正式回測）。

兩張表：
  1. stock_sleeve：股票部位（不含定存）各方法的樣本外績效。每年初只用過去資料決定比例，該年照比例持有。
     客戶再依 A 把股票和定存混合，混定存不會改變 Sharpe，所以比股票部位的 Sharpe 就是比方法本身。
  2. stock_share：風險平價「股票放多少」的兩種算法（每年用收縮後的報酬重估 vs 上線時估一次預期 Sharpe）× 四位客戶的 A。
"""
import numpy as np
import pandas as pd

from . import analytics, config, market, optimize

PERIODS = (("2010–2020（延伸資料，選方法時沒用到）", "ext", 2010, 2020),
           ("2021–2026（正式回測期間）", "main", 2021, 2026))
SLEEVES = ("全部買 0050", "D 收縮後的切點組合", "E 最小變異", "平均分 1/N", "風險平價")


def _sleeve_weights(hist, how, cap=config.WEIGHT_CAP):
    md = market.MarketData.from_returns(hist)
    if how == "D 收縮後的切點組合":
        return np.asarray(optimize.max_sharpe(market.bayes_stein(md)[0], cap=cap)).ravel()
    if how == "E 最小變異":
        return np.asarray(optimize.min_variance(md, cap=cap)).ravel()
    if how == "平均分 1/N":
        return np.ones(md.n) / md.n
    if how == "風險平價":
        return optimize.risk_parity(md, cap)
    raise KeyError(how)


def _yearly(R, start, end, weights_fn):
    """每年初用「去年底以前」的資料算權重，該年照權重持有（近似每日再平衡）"""
    out = []
    for y in range(start, end + 1):
        hist, fut = R[R.index.year < y], R[R.index.year == y]
        if len(fut):
            w, cash = weights_fn(hist)
            out.append(pd.Series(fut.values @ w + cash * config.RF / config.TRADING_DAYS, index=fut.index))
    return pd.concat(out)


def stock_sleeve(R, start, end):
    rows = []
    for how in SLEEVES:
        if how == "全部買 0050":
            d = R.loc[str(start):f"{end}-12-31", "0050.TW"]
        else:
            d = _yearly(R, start, end, lambda h, how=how: (_sleeve_weights(h, how), 0.0))
        rows.append({"方法": how, **analytics.metrics(d, config.RF)})
    return pd.DataFrame(rows)


def stock_share(R, start, end, A):
    """風險平價：股票比例 s 每年重估（s=(μp−Rf)/(Aσp²)，μ 用 Bayes-Stein）vs 上線時估一次 Sharpe（s=SR/(Aσp)）"""
    sr0 = optimize.launch_sharpe(R, launch_year=start)

    def yearly_mu(h):
        md = market.bayes_stein(market.MarketData.from_returns(h))[0]
        w = optimize.risk_parity(md)
        s = float(np.clip((md.mu @ w - config.RF) / (A * (w @ md.Sigma @ w)), 0, 1))
        return s * w, 1 - s

    def fixed_sr(h):
        md = market.bayes_stein(market.MarketData.from_returns(h))[0]
        w, cash, _, _ = optimize.risk_parity_portfolio(md, A, sharpe=sr0)
        return w, cash

    return {"每年重估": analytics.metrics(_yearly(R, start, end, yearly_mu), config.RF),
            "上線時估一次": analytics.metrics(_yearly(R, start, end, fixed_sr), config.RF), "上線時預期Sharpe": sr0}


def report(main_returns, ext_returns, clients):
    """clients：{名字: A}。回傳 (股票部位表, 股票比例表)，兩段期間都有"""
    sl, sh = [], []
    for label, src, s, e in PERIODS:
        R = ext_returns if src == "ext" else main_returns
        t = stock_sleeve(R, s, e)
        t.insert(0, "期間", label)
        sl.append(t)
        for name, A in clients.items():
            r = stock_share(R, s, e, A)
            for k in ("每年重估", "上線時估一次"):
                sh.append({"期間": label, "客戶": name, "A": A, "股票比例算法": k, "上線時預期Sharpe": r["上線時預期Sharpe"],
                           **{m: r[k][m] for m in ("年化報酬", "年化波動", "Sharpe", "最大回撤")}})
    return pd.concat(sl, ignore_index=True), pd.DataFrame(sh)
