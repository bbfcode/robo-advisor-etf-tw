"""波動預測延遲（vol_forecast）與 0050 對照（benchmark）的檢查：定義正確、不偷看未來"""
import unittest

import numpy as np
import pandas as pd

from robo_core import benchmark, vol_forecast as vf
from robo_core.config import RF, TRADING_DAYS


def fake_returns(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    vol = np.where(np.arange(n) % 200 < 100, 0.01, 0.03)          # 平靜、動盪交替
    return pd.Series(rng.normal(0, vol), index=idx)


class TestVolForecast(unittest.TestCase):
    def test_forward_vol_uses_next_21_days(self):
        r = fake_returns()
        t = 100
        expect = r.iloc[t + 1:t + 1 + vf.H].std() * np.sqrt(TRADING_DAYS)
        self.assertAlmostEqual(vf.forward_vol(r).iloc[t], expect, places=12)
        self.assertTrue(np.isnan(vf.forward_vol(r).iloc[-1]))

    def test_forecasts_do_not_peek(self):
        """改掉 t 日之後的報酬，t 日（含）以前的預測不能變"""
        r = fake_returns()
        r2 = r.copy()
        r2.iloc[300:] *= 5
        for f in (vf.ewma_vol, vf.trailing_vol):
            a, b = f(r).iloc[:300], f(r2).iloc[:300]
            pd.testing.assert_series_equal(a, b)
        track = vf.calendar_month_vol(r)
        step = vf.monthly_step(track, r.index)
        cut = r.index[300]
        track2 = vf.calendar_month_vol(r2)
        step2 = vf.monthly_step(track2, r.index)
        pd.testing.assert_series_equal(step.loc[:cut - pd.Timedelta(days=40)], step2.loc[:cut - pd.Timedelta(days=40)])

    def test_monthly_step_holds_until_next_month_end(self):
        idx = pd.bdate_range("2021-01-01", "2021-03-31")
        ends = pd.Series([0.1, 0.2], index=pd.to_datetime(["2021-01-29", "2021-02-26"]))
        s = vf.monthly_step(ends, idx)
        self.assertTrue(np.isnan(s.loc["2021-01-28"]))
        self.assertEqual(s.loc["2021-01-29"], 0.1)                   # 月底當天收盤後就有
        self.assertEqual(s.loc["2021-02-25"], 0.1)
        self.assertEqual(s.loc["2021-03-31"], 0.2)

    def test_lag_recovers_known_shift(self):
        r = fake_returns()
        now = vf.centered_vol(r)
        self.assertEqual(vf.lag_days(now.shift(7), now), 7)
        self.assertEqual(vf.lag_days(now, now), 0)

    def test_evaluate_shape(self):
        r = pd.DataFrame({"A": fake_returns(seed=1), "B": fake_returns(seed=2)})
        t = vf.evaluate(r, start="2020-06-01")
        self.assertEqual(len(t), 2 * (2 + len(vf.LAMBDAS)))
        self.assertTrue((t["延遲（交易日）"] >= 0).all())
        a = vf.annual_check(r, first_year=2021)
        self.assertEqual(set(a["年"]), {2021, 2022})


class TestBenchmark(unittest.TestCase):
    def test_same_risk_mix_matches_vol(self):
        r = fake_returns()
        mix, w = benchmark.same_risk_mix(r, 0.1)
        self.assertAlmostEqual(mix.std() * np.sqrt(TRADING_DAYS), 0.1, places=10)
        self.assertTrue(0 < w < 1)

    def test_compare_rows(self):
        r = fake_returns() + 0.0004
        client = 0.5 * r + 0.5 * RF / TRADING_DAYS
        t = benchmark.compare(client, r)
        self.assertEqual(list(t["做法"]), ["機器人（方案 D）", "全部買 0050", "同樣波動的 0050＋定存"])
        self.assertAlmostEqual(t.loc[2, "年化波動"], t.loc[0, "年化波動"], places=10)
        self.assertAlmostEqual(t.loc[2, "0050比例"], 0.5, places=10)   # 客戶本來就是一半 0050 一半定存

    def test_adjusted_returns_adds_dividend(self):
        idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        c = pd.Series([100.0, 98.0, 99.0], index=idx)
        r = benchmark.adjusted_returns(c, {idx[1]: 2.0})
        self.assertAlmostEqual(r.loc[idx[1]], 0.0)                    # 除息 2 元、收盤跌 2 元 → 沒有賺賠
        self.assertAlmostEqual(r.loc[idx[2]], 99 / 98 - 1)

    def test_tsmc_link_beta(self):
        x = fake_returns()
        t = benchmark.tsmc_link(0.6 * x, x, first_year=2020)
        self.assertTrue(np.allclose(t["斜率β"], 0.6))
        self.assertTrue(np.allclose(t["R2"], 1.0))

    def test_yearly(self):
        r = fake_returns()
        y = benchmark.yearly({"a": r})
        self.assertAlmostEqual(y.loc[2020, "a"], (1 + r[r.index.year == 2020]).prod() - 1)


if __name__ == "__main__":
    unittest.main()
