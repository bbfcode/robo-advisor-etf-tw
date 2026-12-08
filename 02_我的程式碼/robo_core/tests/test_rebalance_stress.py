"""再平衡模擬與壓力測試的測試。"""
import unittest

import numpy as np
import pandas as pd

from robo_core import market, rebalance, stress, walkforward


def _toy(n_days=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n_days)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (n_days, 5)), index=idx, columns=["0050.TW", "0056.TW", "00646.TW", "00635U.TW", "00757.TW"])


def _targets(R, w6):
    return pd.DataFrame([w6] * len(sorted(set(R.index.year))), index=sorted(set(R.index.year)), columns=list(range(6)))


W6 = np.array([0.25, 0.15, 0.0, 0.10, 0.10, 0.40])


class Rebalance(unittest.TestCase):
    def test_daily_zero_cost_equals_constant_weight_daily_returns(self):
        R = _toy()
        got = rebalance.simulate(R, _targets(R, W6), "daily", cost=0.0)["daily"]
        want = walkforward.static_daily(R, W6, start_year=2021)
        np.testing.assert_allclose(got.values, want.values, atol=1e-12)     # 與前面回測的「每日再平衡」假設完全一致

    def test_no_drift_no_trade_when_returns_are_zero(self):
        R = _toy() * 0.0
        r = rebalance.simulate(R, _targets(R, W6 * 0 + np.array([0.2] * 5 + [0.0])), "band", rf=0.0)
        self.assertEqual(r["n_trades"], 0)

    def test_trade_counts_ordered(self):
        R = _toy(n_days=800)
        n = {p: rebalance.simulate(R, _targets(R, W6), p)["n_trades"] for p in rebalance.POLICIES}
        n_years = len(set(R.index.year))
        self.assertEqual(n["annual"], n_years - 1)                           # 只在每年年初換
        n_quarters = len(set(R.index.year * 10 + R.index.quarter))
        self.assertEqual(n["quarterly"], n_quarters - 1)                     # 每季第一天換一次（第一季是建倉）
        self.assertLess(n["annual"], n["quarterly"])
        self.assertLess(n["quarterly"], n["daily"])

    def test_huge_band_equals_annual(self):
        R = _toy()
        a = rebalance.simulate(R, _targets(R, W6), "annual")["daily"]
        b = rebalance.simulate(R, _targets(R, W6), "band", band=1.0)["daily"]
        np.testing.assert_allclose(a.values, b.values, atol=1e-14)

    def test_cost_lowers_return_monotonically(self):
        R = _toy()
        t = _targets(R, W6)
        navs = [(1 + rebalance.simulate(R, t, "daily", cost=c)["daily"]).prod() for c in (0.0, 0.001, 0.003)]
        self.assertGreater(navs[0], navs[1])
        self.assertGreater(navs[1], navs[2])

    def test_turnover_accounting(self):
        R = _toy()
        r = rebalance.simulate(R, _targets(R, W6), "daily", cost=0.0)
        self.assertTrue((r["turnover"] >= 0).all())
        self.assertEqual(r["turnover"].iloc[0], 0.0)                         # 第一天建倉不算交易


class Stress(unittest.TestCase):
    def test_worst_window_matches_bruteforce(self):
        d = pd.Series([0.01, -0.02, -0.03, 0.01, -0.01, 0.02], index=pd.bdate_range("2022-01-03", periods=6))
        worst, s, e = stress.worst_window(d, 2)
        brute = min((1 + d.iloc[i]) * (1 + d.iloc[i + 1]) - 1 for i in range(5))
        self.assertAlmostEqual(worst, brute, places=12)
        self.assertEqual((s, e), (d.index[1], d.index[2]))

    def test_max_drawdown_matches_bruteforce(self):
        d = pd.Series([0.1, -0.2, 0.05, -0.1, 0.3], index=pd.bdate_range("2022-01-03", periods=5))
        nav = (1 + d).cumprod()
        brute = min(nav.iloc[j] / nav.iloc[:j + 1].max() - 1 for j in range(5))
        self.assertAlmostEqual(stress.max_drawdown(d)[0], brute, places=12)

    def test_sigma_from_reproduces_sample_covariance(self):
        R = _toy()
        s = stress.sigma_from(R.std().values * np.sqrt(252), R.corr().values)
        np.testing.assert_allclose(s, R.cov().values * 252, rtol=1e-10)

    def test_higher_correlation_raises_long_only_vol(self):
        R = _toy()
        vols = R.std().values * np.sqrt(252)
        w = np.array([0.25, 0.15, 0.0, 0.10, 0.10])
        base = stress.vol_of(w, stress.sigma_from(vols, R.corr().values))
        all_one = stress.vol_of(w, stress.sigma_from(vols, np.ones((5, 5))))
        self.assertGreater(all_one, base)
        self.assertAlmostEqual(all_one, float(w @ vols), places=12)         # 相關係數全為 1 時，組合波動 = 加權平均波動

    def test_loss95_and_exposure(self):
        self.assertAlmostEqual(stress.loss95(0.10), 0.1645)
        short = ["0050", "0056", "00646", "00635U", "00757"]
        self.assertAlmostEqual(stress.equity_exposure(np.array([0.2, 0.1, 0.0, 0.3, 0.1, 0.3]), short), 0.4)   # 黃金不算股票

    def test_real_data_worst_day_is_negative(self):
        md = market.load_market()
        d = stress.portfolio_daily(md.returns, np.array([0.3, 0.2, 0.0, 0.1, 0.1, 0.3]))
        self.assertLess(stress.worst_window(d, 1)[0], 0)


if __name__ == "__main__":
    unittest.main()
