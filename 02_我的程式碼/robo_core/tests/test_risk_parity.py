"""風險平價（2026-12-16 起的預設配置方法）的測試。"""
import unittest

import numpy as np
import pandas as pd

from robo_core import config, market, optimize, service, walkforward


def _md(vols, corr=0.3, mu=None):
    n = len(vols)
    C = np.full((n, n), corr) + (1 - corr) * np.eye(n)
    S = np.outer(vols, vols) * C
    idx = pd.bdate_range("2019-01-01", periods=10)
    r = pd.DataFrame(np.zeros((10, n)), index=idx, columns=[f"X{i}" for i in range(n)])
    return market.MarketData(short=list(r.columns), returns=r, mu=np.full(n, 0.08) if mu is None else np.asarray(mu), Sigma=S)


class RiskParity(unittest.TestCase):
    def test_inverse_volatility_weights(self):
        w = optimize.risk_parity(_md([0.1, 0.2, 0.4]), cap=1.0)
        iv = np.array([10, 5, 2.5])
        np.testing.assert_allclose(w, iv / iv.sum())

    def test_cap_redistributes_to_others(self):
        w = optimize.risk_parity(_md([0.02, 0.2, 0.2, 0.2]), cap=0.4)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertAlmostEqual(w[0], 0.4)
        np.testing.assert_allclose(w[1:], 0.2)

    def test_stock_share_follows_A(self):
        """s = SR ÷ (A·σp)：A 加倍，股票部位減半；不會超過 100%、不會借錢"""
        md = _md([0.15, 0.2, 0.25])
        w1, c1, _, v1 = optimize.risk_parity_portfolio(md, 20.0, cap=1.0, sharpe=1.0)
        w2, c2, _, v2 = optimize.risk_parity_portfolio(md, 40.0, cap=1.0, sharpe=1.0)
        self.assertAlmostEqual(w1.sum(), 2 * w2.sum())
        self.assertAlmostEqual(v1, 1.0 / 20.0)                     # 目標波動 = SR ÷ A
        w3, c3, _, _ = optimize.risk_parity_portfolio(md, 0.5, cap=1.0, sharpe=1.0)
        self.assertAlmostEqual(w3.sum(), 1.0)
        self.assertAlmostEqual(c3, 0.0)

    def test_launch_sharpe_ignores_data_after_launch(self):
        """上線時的 Sharpe 只看 2021 年以前；把之後的報酬亂改，數字不能變"""
        r = market.load_market().returns
        sr = optimize.launch_sharpe(r)
        noisy = r.copy()
        after = noisy.index.year >= config.LAUNCH_YEAR
        noisy.loc[after] = np.random.default_rng(0).normal(0, 0.05, (after.sum(), r.shape[1]))
        self.assertEqual(optimize.launch_sharpe(noisy), sr)
        self.assertAlmostEqual(sr, 1.109, places=3)

    def test_walk_forward_has_no_lookahead(self):
        """2024 年以後的報酬亂改，2021～2024 的目標權重必須完全不變"""
        r = market.load_market().returns
        w0 = walkforward.walk_forward(r, 10.0, method="risk_parity")[0]
        noisy = r.copy()
        late = noisy.index >= "2024-01-01"
        noisy.loc[late] = noisy.loc[late] * -3
        w1 = walkforward.walk_forward(noisy, 10.0, method="risk_parity")[0]
        pd.testing.assert_frame_equal(w0.loc[2021:2024], w1.loc[2021:2024])

    def test_service_default_is_risk_parity(self):
        self.assertEqual(config.DEFAULT_METHOD, "RP")
        md = market.load_market()
        a = service.allocate(md, 10.0)
        w = a["w6"]
        self.assertAlmostEqual(w.sum(), 1.0)
        rp = optimize.risk_parity(market.bayes_stein(md)[0])
        np.testing.assert_allclose(w[:-1] / w[:-1].sum(), rp)    # 股票部位內就是反波動比例


    def test_method_check_sleeve_table(self):
        from robo_core import method_check
        r = market.load_market().returns
        t = method_check.stock_sleeve(r, 2021, 2022)
        self.assertEqual(list(t["方法"]), list(method_check.SLEEVES))
        self.assertTrue(np.isfinite(t["Sharpe"]).all())


if __name__ == "__main__":
    unittest.main()
