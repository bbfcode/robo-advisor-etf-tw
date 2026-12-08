"""
預期報酬收縮與換手上限的測試。
重點：(1) 收縮的數學性質；(2) 換手上限真的有遵守；(3) 新方法一樣不偷看未來。
"""
import unittest

import numpy as np

from robo_core import market, optimize, profiling, walkforward


class Shrinkage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market()

    def test_bayes_stein_properties(self):
        sub = market.MarketData.from_returns(self.md.returns[self.md.returns.index.year < 2021])
        shrunk, w, mu0 = market.bayes_stein(sub)
        self.assertTrue(0 < w < 1)
        self.assertLess(shrunk.mu.std(), sub.mu.std())                            # 各資產報酬差距變小
        lo, hi = np.minimum(sub.mu, mu0), np.maximum(sub.mu, mu0)
        self.assertTrue(((shrunk.mu >= lo - 1e-12) & (shrunk.mu <= hi + 1e-12)).all())   # 落在「原值與共同值」之間
        np.testing.assert_allclose(shrunk.Sigma, sub.Sigma)                       # 只動 μ，不動 Σ

    def test_less_data_shrinks_more(self):
        short = market.MarketData.from_returns(self.md.returns.iloc[:300])
        longer = market.MarketData.from_returns(self.md.returns)
        self.assertGreater(market.bayes_stein(short)[1], market.bayes_stein(longer)[1])   # 資料越少，收縮越多

    def test_equal_mu(self):
        e = market.equal_mu(self.md)
        self.assertTrue(np.allclose(e.mu, e.mu[0]))


class Turnover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market()
        cls.A = profiling.profile_with_A(profiling.SIM_INVESTORS["陳先生（35 歲，上班族）"])["A"]

    def test_turnover_respected_every_year(self):
        wts, _, fc = walkforward.walk_forward(self.md.returns, self.A, turnover=0.30)
        self.assertTrue((fc["實際換手"].dropna() <= 0.30 + 1e-6).all(), fc["實際換手"].tolist())
        self.assertTrue(np.allclose(wts.sum(axis=1), 1.0, atol=1e-9))

    def test_large_tau_equals_unconstrained(self):
        a, _, _ = walkforward.walk_forward(self.md.returns, self.A)
        b, _, _ = walkforward.walk_forward(self.md.returns, self.A, turnover=10.0)
        np.testing.assert_allclose(a.values, b.values, atol=1e-5)

    def test_turnover_reduces_churn(self):
        free = walkforward.walk_forward(self.md.returns, self.A)[2]["實際換手"].dropna().mean()
        tight = walkforward.walk_forward(self.md.returns, self.A, turnover=0.30)[2]["實際換手"].dropna().mean()
        self.assertLess(tight, free)


class NoLookaheadNewMethods(unittest.TestCase):
    def test_variants_do_not_peek(self):
        md = market.load_market()
        A = profiling.profile_with_A(profiling.SIM_INVESTORS["林同學（22 歲，大學生）"])["A"]
        tampered = md.returns.copy()
        mask = tampered.index.year >= 2024
        # 把 2024 年以後的報酬列隨機打亂（分布不變、時間順序被破壞；比極端的數值竄改更接近真實資料）
        tampered.loc[mask] = tampered.loc[mask].sample(frac=1, random_state=0).values
        changed_2025 = []
        for kw in (dict(method="bayes_stein"), dict(turnover=0.30), dict(method="bayes_stein", turnover=0.30),
                   dict(method="equal_mu")):
            a, _, _ = walkforward.walk_forward(md.returns, A, **kw)
            b, _, _ = walkforward.walk_forward(tampered, A, **kw)
            for y in (2021, 2022, 2023, 2024):
                self.assertTrue(np.allclose(a.loc[y], b.loc[y], atol=1e-9), f"{kw} 的 {y} 年權重偷看了未來")
            changed_2025.append(not np.allclose(a.loc[2025], b.loc[2025], atol=1e-4))
        self.assertTrue(any(changed_2025), "打亂應該要改變 2025 年（用到 2024 年資料）的權重，否則測試沒測到東西")


class SolverOptimality(unittest.TestCase):
    """用另一個獨立的求解器（trust-constr）驗證換手限制下的解真的是最佳解，不是只是「滿足限制」。"""

    def test_matches_independent_solver(self):
        from scipy.optimize import LinearConstraint, minimize
        md = market.load_market()
        n = md.n
        for name in ("王阿姨（58 歲，準備退休）", "林同學（22 歲，大學生）"):
            A = profiling.profile_with_A(profiling.SIM_INVESTORS[name])["A"]
            md_t = market.MarketData.from_returns(md.returns[md.returns.index.year < 2024])
            prev = np.array([0.15, 0.25, 0.0, 0.10, 0.10, 0.40])
            tau = 0.30
            w, cash, _, _ = optimize.optimal_portfolio_turnover(md_t, A, prev, tau)
            u_mine = md_t.ret(w) + cash * 0.017 - 0.5 * A * (w @ md_t.Sigma @ w)

            def neg_u(x):
                return -(md_t.ret(x[:n]) + (1 - x[:n].sum()) * 0.017 - 0.5 * A * (x[:n] @ md_t.Sigma @ x[:n]))

            # 變數 x = [w, u, v]，線性限制寫成 A_mat @ x 的上下界
            rows, lo, hi = [], [], []
            I = np.eye(n)
            for i in range(n):                                         # u_i ≥ ±(w_i − wp_i)
                r1 = np.zeros(2 * n + 1); r1[i] = -1; r1[n + i] = 1; rows.append(r1); lo.append(-prev[i]); hi.append(np.inf)
                r2 = np.zeros(2 * n + 1); r2[i] = 1; r2[n + i] = 1; rows.append(r2); lo.append(prev[i]); hi.append(np.inf)
            c1 = np.zeros(2 * n + 1); c1[:n] = 1; c1[2 * n] = 1; rows.append(c1); lo.append(1 - prev[n] - 0); hi.append(np.inf)   # v ≥ c − cp：c = 1 − Σw
            c1 = np.zeros(2 * n + 1); c1[:n] = -1; c1[2 * n] = 1; rows.append(c1); lo.append(-(1 - prev[n]) + 0); hi.append(np.inf)
            t = np.zeros(2 * n + 1); t[n:] = 1; rows.append(t); lo.append(-np.inf); hi.append(tau)
            nl = np.zeros(2 * n + 1); nl[:n] = 1; rows.append(nl); lo.append(0); hi.append(1)                                       # Σw ≤ 1
            x0 = np.concatenate([prev[:n], np.zeros(n), [0.0]])
            r = minimize(neg_u, x0, method="trust-constr", constraints=[LinearConstraint(np.array(rows), lo, hi)],
                         bounds=[(0, 0.40)] * n + [(0, None)] * (n + 1), options={"maxiter": 3000, "gtol": 1e-10, "xtol": 1e-12})
            self.assertGreaterEqual(u_mine, -r.fun - 1e-6, f"{name}：SLSQP 的效用不應比獨立求解器差")


if __name__ == "__main__":
    unittest.main()
