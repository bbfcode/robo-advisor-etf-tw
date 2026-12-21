"""
機器學習 vs 現在的機器人（風險平價）：同一個機器人、同一段期間、同樣的成本，只差「有沒有加機器學習」。

    /usr/bin/python3 ml_vs_now.py

為什麼有這支：docs/預先登記_ML兩條線.md 的比較對象是當時的預設（方案 D），2026-12-16 預設改成風險平價後，
網頁拿 D 來比沒有人看得懂。這支在 2026-12-22 補做，是事後檢查：不取代、也不更改原本的登記與判定（ML兩條線/轉正判定.json）。

比法（跑之前先定，只跑這一種）
    期間   2022-01 起到 2026-09-30（和登記的測試期相同；模型的資料只到這天）
    成本   單邊 15 bps；定存用臺灣銀行一年期定存利率（和 ml_lines 相同）
    現在   風險平價，每年換目標、偏離 5 個百分點調回
    踩煞車 同樣的年度目標；模型預測的組合波動高於配置時的波動，就按比例移到定存（ml_lines.risk_targets）
    挑強弱 股票和定存的比例不變；股票內以風險平價當 Black-Litterman 的先驗，加上模型的觀點（沒有觀點時就等於風險平價）
    對照   每月調回風險平價、不用機器學習（分辨差別來自「每月調整」還是「機器學習」）
輸出：03_我的產出結果/期末作品_輸出/ML兩條線/和現在的方法比.csv、踩煞車逐月.csv（每位客戶每個月的股票保留比例，和有沒有踩煞車的月報酬）
"""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from robo_core import config, market, ml_data, ml_lines as ml, ml_views as v1, service, walkforward  # noqa: F401
from robo_core.analytics import metrics
from robo_core.market import MarketData

END = "2026-09-30"
OUT = config.FINAL_OUT / "ML兩條線"


def rp_plan(returns, A):
    """現在的方法：每年的風險平價目標，和決定該年配置時用的 Σ（只用該年之前的資料）"""
    wts, _, _ = walkforward.walk_forward(returns, A, first_test_year=service.FIRST_TEST_YEAR, method="risk_parity")
    return wts, {y: MarketData.from_returns(returns[returns.index.year < y]).Sigma for y in wts.index}


def tilt_targets(returns, wts, sig=None, model="ensemble", dates=None):
    """股票占多少照年度目標；股票內＝以風險平價為先驗的 BL（sig=None：不給觀點，權重就是風險平價）"""
    rows = {}
    for t in ml.rebal_dates(sig if sig is not None else ml._Dates(dates), returns):
        key = ml._next_key(t)
        w6 = wts.loc[key // 100].values
        s = w6[:-1].sum()
        w_b = w6[:-1] / s
        if sig is None:
            w = w_b
        else:
            S = v1._sigma(returns, t)
            view = ml.views_for(sig, model, t, w_b)
            w = w_b if view is None else v1.utility_weights(ml.posterior_mu(S, w_b, view), S, v1.GAMMA, config.WEIGHT_CAP)
        rows[key] = np.append(s * w, 1 - s)
    return pd.DataFrame(rows, index=wts.columns).T


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    returns = market.load_market().returns.loc[:END]
    rets_long, macro, rate = ml_data.load()
    mo = ml.build_monthly(rets_long, macro, rate)
    cash = ml.cash_daily(returns, rate)
    rf = float(cash.loc[ml.TEST_START:].mean() * config.TRADING_DAYS)
    vol, rel = (ml.walk_forward(mo, t, workers=a.workers) for t in ("vol", "rel"))
    rows, months = [], []
    for c, A in ml.clients().items():
        wts, Sig = rp_plan(returns, A)
        brake, k = ml.risk_targets(vol.pred["ensemble"], vol.dates, returns, wts, Sig)
        daily = {"現在的方法": ml.simulate_plan_d(returns, wts, cash),
                 "加上踩煞車": ml.simulate_monthly(returns, brake, cash),
                 "加上挑強弱": ml.simulate_monthly(returns, tilt_targets(returns, wts, rel), cash),
                 "對照：每月調整、不用機器學習": ml.simulate_monthly(returns, tilt_targets(returns, wts, dates=vol.dates), cash)}
        base = daily["現在的方法"].index
        for name, d in daily.items():
            assert d.index.equals(base), f"{c} {name}：回測期間不同，不能比較"
            m = metrics(d, rf)
            rows.append({"客戶": c, "做法": name, "起": str(base[0].date()), "迄": str(base[-1].date()),
                         "100萬變成": round(1e6 * float((1 + d).prod())), **{x: m[x] for x in ("年化報酬", "年化波動", "Sharpe", "最大回撤")},
                         "減碼月數": int((k < 0.999).sum()) if name == "加上踩煞車" else np.nan, "總月數": len(k)})
        mret = {n: (1 + daily[n]).groupby(daily[n].index.to_period("M")).prod() - 1 for n in ("現在的方法", "加上踩煞車")}
        kk = pd.Series(k.values, index=[d.to_period("M") + 1 for d in k.index])          # 月底決定、下個月生效
        months += [{"客戶": c, "月份": str(p), "股票保留比例": kk[p], **{n: s[p] for n, s in mret.items()}} for p in kk.index]
    t = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "和現在的方法比.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    pd.DataFrame(months).to_csv(a.out / "踩煞車逐月.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
