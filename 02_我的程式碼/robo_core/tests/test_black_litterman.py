"""
Black-Litterman 測試。預期值都是由理論性質推出來的（不是從程式輸出複製），例如：
  沒有觀點 → 後驗 = 先驗；信心 0 → 觀點沒作用；信心 1 → 後驗滿足觀點；兩種公式寫法結果相同；反推再最佳化 = 原市場權重。
"""
import unittest

import numpy as np

from robo_core import black_litterman as bl
from robo_core import market

MD = market.load_market()
S = MD.Sigma
W_MKT = np.array([0.7389, 0.2318, 0.0146, 0.0041, 0.0105])
W_MKT = W_MKT / W_MKT.sum()
DELTA, TAU = 2.5, 0.05
PI = bl.implied_returns(S, W_MKT, DELTA)
# 觀點 1：00757 比 0050 高 2%（相對）；觀點 2：00635U 超額報酬 3%（絕對）
P = np.array([[-1, 0, 0, 0, 1], [0, 0, 0, 1, 0]], float)
Q = np.array([0.02, 0.03])


class ReverseOptimization(unittest.TestCase):
    def test_roundtrip_recovers_market_weights(self):
        w = bl.unconstrained_weights(S, PI, DELTA)
        np.testing.assert_allclose(w, W_MKT, atol=1e-10)

    def test_prior_is_delta_sigma_w(self):
        np.testing.assert_allclose(PI, DELTA * S @ W_MKT, atol=1e-14)

    def test_larger_delta_scales_pi_linearly(self):
        np.testing.assert_allclose(bl.implied_returns(S, W_MKT, 2 * DELTA), 2 * PI, atol=1e-14)


class Posterior(unittest.TestCase):
    def test_conf_in_range(self):
        with self.assertRaises(ValueError):
            bl.omega_from_confidence(P, S, TAU, [1.2, 0.5])

    def test_zero_confidence_returns_prior(self):
        om = bl.omega_from_confidence(P, S, TAU, [1e-9, 1e-9])
        mu, _ = bl.posterior(S, PI, P, Q, om, TAU)
        np.testing.assert_allclose(mu, PI, atol=1e-6)

    def test_full_confidence_satisfies_views(self):
        om = bl.omega_from_confidence(P, S, TAU, [1.0, 1.0])
        np.testing.assert_allclose(om, 0.0, atol=1e-18)
        mu, M = bl.posterior(S, PI, P, Q, om, TAU)
        np.testing.assert_allclose(P @ mu, Q, atol=1e-10)

    def test_views_equal_to_prior_change_nothing(self):
        om = bl.omega_from_confidence(P, S, TAU, [0.6, 0.6])
        mu, _ = bl.posterior(S, PI, P, P @ PI, om, TAU)
        np.testing.assert_allclose(mu, PI, atol=1e-12)

    def test_two_formulas_agree(self):
        om = bl.omega_from_confidence(P, S, TAU, [0.4, 0.7])
        a, Ma = bl.posterior(S, PI, P, Q, om, TAU)
        b, Mb = bl.posterior_precision_form(S, PI, P, Q, om, TAU)
        np.testing.assert_allclose(a, b, atol=1e-10)
        np.testing.assert_allclose(Ma, Mb, atol=1e-10)

    def test_posterior_uncertainty_shrinks(self):
        om = bl.omega_from_confidence(P, S, TAU, [0.5, 0.5])
        _, M = bl.posterior(S, PI, P, Q, om, TAU)
        self.assertTrue(np.all(np.linalg.eigvalsh(M) > 0))                       # 正定
        self.assertTrue(np.all(np.linalg.eigvalsh(TAU * S - M) > -1e-12))        # 不確定性只會變小

    def test_more_confidence_moves_closer_to_view(self):
        gaps = []
        for c in (0.1, 0.5, 0.9):
            om = bl.omega_from_confidence(P, S, TAU, [c, c])
            mu, _ = bl.posterior(S, PI, P, Q, om, TAU)
            gaps.append(np.abs(P @ mu - Q).sum())
        self.assertGreater(gaps[0], gaps[1])
        self.assertGreater(gaps[1], gaps[2])

    def test_view_direction(self):
        """觀點說 00757 要比 0050 多 2%（而市場先驗差距遠低於此或更小）→ 這個差距要往 2% 靠近、但不會超過它"""
        om = bl.omega_from_confidence(P, S, TAU, [0.5, 0.5])
        mu, _ = bl.posterior(S, PI, P, Q, om, TAU)
        before, after = (P @ PI)[0], (P @ mu)[0]
        self.assertLess(abs(after - Q[0]), abs(before - Q[0]))


class Weights(unittest.TestCase):
    def test_no_views_bl_weights_equal_market(self):
        mu = PI                                                                   # 沒有觀點 → μ_BL = Π
        np.testing.assert_allclose(bl.unconstrained_weights(S, mu, DELTA), W_MKT, atol=1e-10)

    def test_long_only_respects_constraints(self):
        om = bl.omega_from_confidence(P, S, TAU, [0.5, 0.5])
        mu, _ = bl.posterior(S, PI, P, Q, om, TAU)
        w, cash, er, vol = bl.long_only_weights(MD, mu, DELTA, cap=0.4)
        self.assertTrue(np.all(w >= -1e-9) and np.all(w <= 0.4 + 1e-9))
        self.assertAlmostEqual(w.sum() + cash, 1.0, places=9)

    def test_long_only_equals_unconstrained_when_interior(self):
        """若無限制解本來就不放空、不超過上限、不借錢，兩種解必須一致（用等權市場權重 + 較大 δ 製造內部解）"""
        w_eq = np.ones(5) / 5
        d = 8.0
        pi = bl.implied_returns(S, w_eq, d)
        w_free = bl.unconstrained_weights(S, pi, d)
        w, cash, _, _ = bl.long_only_weights(MD, pi, d, cap=1.0)
        np.testing.assert_allclose(w, w_free, atol=1e-5)

    def test_mvo_historical_is_more_extreme_than_bl(self):
        """作業重點：歷史平均報酬的 MVO 無限制解比 BL（先驗+觀點）極端（部位範數較大）"""
        w_mvo = bl.unconstrained_weights(S, MD.mu - 0.017, DELTA)
        om = bl.omega_from_confidence(P, S, TAU, [0.5, 0.5])
        mu, _ = bl.posterior(S, PI, P, Q, om, TAU)
        w_bl = bl.unconstrained_weights(S, mu, DELTA)
        self.assertGreater(np.abs(w_mvo - W_MKT).sum(), np.abs(w_bl - W_MKT).sum())


if __name__ == "__main__":
    unittest.main()
