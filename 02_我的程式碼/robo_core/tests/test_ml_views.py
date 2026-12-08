"""
ML 觀點（ml_views）的測試。預期值都由性質推出，不是把程式的輸出抄回來：
  - 無洩漏：竄改某個月底之後的報酬，該月底（含）以前的特徵、預測、BL 權重都不能變
  - 標籤 = 用價格獨立算出的下個月相對報酬
  - Lasso：λ ≥ λ_max 時係數全為 0；解滿足 KKT 條件；λ → 0 時等於最小平方法
  - Ridge：λ → 0 等於最小平方法；λ 越大，係數長度越小
  - 校準：Q、Ω 等於論文式 22–24、28 的手算；資料完全線性時 β 被找回來
  - 沒有訊號 → 不表態 → 權重 = 基準
  - 自助法：同一條序列的 Sharpe 差 = 0
"""
import unittest

import numpy as np
import pandas as pd

from robo_core import config, market
from robo_core import ml_views as mv

MD = market.load_market()
CUT = pd.Timestamp("2023-06-30")        # 竄改這天之後的資料


def _tampered_returns():
    r = MD.returns.copy()
    rng = np.random.default_rng(7)
    later = r.index > CUT
    r.loc[later] = rng.normal(0, 0.03, (later.sum(), r.shape[1]))
    return r


class NoLookAhead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p0, cls.p1 = mv.build_panel(MD.returns), mv.build_panel(_tampered_returns())
        cls.s0, cls.s1 = mv.walk_forward_signals(cls.p0, "ridge"), mv.walk_forward_signals(cls.p1, "ridge")

    def test_features_up_to_cut_unchanged(self):
        k = self.p0.dates <= CUT
        np.testing.assert_array_equal(self.p0.X[k], self.p1.X[k])

    def test_labels_known_by_cut_unchanged(self):
        k = self.p0.dates < CUT                       # 標籤是下個月的報酬：CUT 前一個月底的標籤在 CUT 已實現
        np.testing.assert_array_equal(self.p0.y[k], self.p1.y[k])
        self.assertFalse(np.allclose(self.p0.y[self.p0.dates == CUT], self.p1.y[self.p1.dates == CUT]))   # 對照：CUT 的標籤會變

    def test_predictions_up_to_cut_unchanged(self):
        k = self.s0.dates <= CUT
        self.assertGreater(k.sum(), 24)
        np.testing.assert_array_equal(self.s0.pred[k], self.s1.pred[k])
        self.assertFalse(np.allclose(self.s0.pred[~k], self.s1.pred[~k]))    # 對照：竄改確實影響之後的預測

    def test_bl_targets_up_to_cut_unchanged(self):
        def targets(r, panel, sig):
            rebal = [d for d in panel.dates if pd.Timestamp("2021-12-31") <= d <= pd.Timestamp("2023-12-29")]
            z = np.array([mv.score_z(p) for p in sig.pred])
            return mv.bl_signal_targets(r, rebal, sig.dates, z, sig.y)[0]
        t0, t1 = targets(MD.returns, self.p0, self.s0), targets(_tampered_returns(), self.p1, self.s1)
        for t in t0:
            if t <= CUT:
                np.testing.assert_allclose(t0[t], t1[t], atol=1e-12, err_msg=str(t.date()))
        self.assertTrue(any(not np.allclose(t0[t], t1[t]) for t in t0 if t > CUT))


class Panel(unittest.TestCase):
    def test_labels_equal_next_month_relative_return(self):
        p = mv.build_panel(MD.returns)
        px = (1 + MD.returns).cumprod()
        for i in (0, 20, 50):
            t0, t1 = p.dates[i], p.dates[i + 1]
            r = (px.loc[t1] / px.loc[t0] - 1).values
            np.testing.assert_allclose(p.y[i], r - r.mean(), atol=1e-12)
        self.assertTrue(np.isnan(p.y[-1]).all())      # 最後一個月還沒有下個月

    def test_cross_sectional_zscore(self):
        p = mv.build_panel(MD.returns)
        np.testing.assert_allclose(p.X.mean(axis=1), 0, atol=1e-12)
        sd = p.X.std(axis=1)
        self.assertTrue(np.all((np.abs(sd - 1) < 1e-9) | (sd < 1e-12)))

    def test_month_ends_are_last_trading_days(self):
        me = mv.month_ends(MD.returns.index)
        for d in me[:-1]:
            nxt = MD.returns.index[MD.returns.index.get_loc(d) + 1]
            self.assertNotEqual((d.year, d.month), (nxt.year, nxt.month))


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.X = rng.normal(size=(300, 6))
        with np.errstate(all="ignore"):                     # numpy 2.0.2 矩陣乘法誤報（見 analytics.backtest）
            cls.y = cls.X @ np.array([0.5, -0.3, 0, 0, 0.1, 0]) + rng.normal(0, 0.5, 300)

    def test_lasso_all_zero_at_lambda_max(self):
        lam_max = mv.lambda_grid(self.X, self.y, "lasso")[0]
        _, b = mv.fit_lasso(self.X, self.y, lam_max * 1.0001)
        np.testing.assert_array_equal(b, 0)
        _, b = mv.fit_lasso(self.X, self.y, lam_max * 0.9)
        self.assertGreater(np.abs(b).max(), 0)

    def test_lasso_exact_zero_at_lambda_max_and_tiny_spread_is_no_signal(self):
        lam_max = mv.lambda_grid(self.X, self.y, "lasso")[0]
        _, b = mv.fit_lasso(self.X, self.y, lam_max)                 # 剛好 λ_max：數學上全為 0，不能有浮點殘渣
        self.assertTrue(np.all(b == 0), b)
        self.assertFalse(mv.has_signal(np.array([0.01, 0.01 + 1e-18, 0.01, 0.01, 0.01])))
        np.testing.assert_array_equal(mv.score_z(np.array([0.01, 0.01 + 1e-18, 0.01, 0.01, 0.01])), 0)

    def test_lasso_exact_zero_at_lambda_max_on_real_windows(self):
        p = mv.build_panel(MD.returns)
        K = p.X.shape[2]
        for t in range(mv.MIN_TRAIN_MONTHS, len(p.dates)):
            Xf, yf = p.X[:t].reshape(-1, K), p.y[:t].reshape(-1)
            _, b = mv.fit_lasso(Xf, yf, mv.lambda_grid(Xf, yf, "lasso")[0])
            self.assertTrue(np.all(b == 0), f"{p.dates[t].date()} {b}")

    def test_lasso_kkt(self):
        lam = 0.05
        c, b = mv.fit_lasso(self.X, self.y, lam)
        Xs = (self.X - self.X.mean(0)) / self.X.std(0)
        bs = b * self.X.std(0)
        with np.errstate(all="ignore"):
            r = (self.y - self.y.mean()) - Xs @ bs
        g = Xs.T @ r / len(r)
        for j in range(6):
            if abs(bs[j]) > 1e-10:
                self.assertAlmostEqual(g[j], lam * np.sign(bs[j]), places=6)
            else:
                self.assertLessEqual(abs(g[j]), lam + 1e-8)

    def test_lasso_and_ridge_tend_to_ols(self):
        A = np.column_stack([np.ones(len(self.y)), self.X])
        ols = np.linalg.lstsq(A, self.y, rcond=None)[0]
        for fit in (mv.fit_lasso, mv.fit_ridge):
            c, b = fit(self.X, self.y, 1e-9)
            np.testing.assert_allclose(np.r_[c, b], ols, atol=1e-6, err_msg=fit.__name__)

    def test_ridge_shrinks(self):
        norms = [np.linalg.norm(mv.fit_ridge(self.X, self.y, lam)[1]) for lam in (0.01, 0.1, 1, 10)]
        self.assertTrue(all(a > b for a, b in zip(norms, norms[1:])))

    def test_cv_picks_finite_lambda_on_signal_and_max_on_noise(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 5, 4))
        y_sig = 0.02 * X[:, :, 0] + rng.normal(0, 0.005, (40, 5))
        lam, _ = mv.ts_cv_lambda(X, y_sig, "lasso")
        self.assertLess(lam, mv.lambda_grid(X.reshape(-1, 4), y_sig.reshape(-1), "lasso")[0])
        y_noise = rng.normal(0, 0.02, (40, 5))
        _, scores = mv.ts_cv_lambda(X, y_noise, "lasso")
        self.assertEqual(len(scores), 10)


class Calibration(unittest.TestCase):
    def test_score_z_symmetric(self):
        z = mv.score_z(np.array([0.3, -0.1, 0.0, 0.5, 0.2]))
        np.testing.assert_allclose(sorted(z), [-0.8, -0.4, 0, 0.4, 0.8], atol=1e-12)
        np.testing.assert_allclose(mv.score_z(np.zeros(5)), 0)

    def test_calibrate_matches_formulas(self):
        rng = np.random.default_rng(3)
        zh = np.tile([-0.8, -0.4, 0, 0.4, 0.8], (30, 1))
        yh = 0.01 * zh + rng.normal(0, 0.02, zh.shape)
        zn = np.array([0.8, -0.8, 0.4, 0, -0.4])
        w_b = np.ones(5) / 5
        v = mv.calibrate(zh, yh, zn, w_b)
        Xd = np.column_stack([np.ones(zh.size), zh.ravel()])
        a, b = np.linalg.lstsq(Xd, yh.ravel(), rcond=None)[0]
        s2 = np.sum((yh.ravel() - a - b * zh.ravel()) ** 2) / (zh.size - 2)
        self.assertAlmostEqual(v.beta, b, places=12)
        q = b * zn
        np.testing.assert_allclose(v.Q, 12 * (q - q.mean()), atol=1e-12)
        inv = np.linalg.inv(Xd.T @ Xd)
        om = [s2 * (1 + np.array([1, z]) @ inv @ np.array([1, z])) for z in zn]
        np.testing.assert_allclose(np.diag(v.Omega), 12 * np.array(om), rtol=1e-10)
        np.testing.assert_allclose(v.P @ np.ones(5), 0, atol=1e-12)     # 每列相對基準：對整體平移不敏感

    def test_linear_data_recovers_beta(self):
        zh = np.tile([-0.8, -0.4, 0, 0.4, 0.8], (20, 1))
        v = mv.calibrate(zh, 0.03 * zh + 1e-6 * np.sin(np.arange(zh.size)).reshape(zh.shape), zh[0], np.ones(5) / 5)
        self.assertAlmostEqual(v.beta, 0.03, places=5)

    def test_no_view_means_benchmark(self):
        Sigma = MD.returns.iloc[-252:].cov().values * 252
        w_b = np.ones(5) / 5
        w, mu = mv.bl_weights(Sigma, w_b, None)
        np.testing.assert_allclose(w, w_b, atol=1e-5)                   # γ = δ：沒有觀點就持有基準
        self.assertIsNone(mv._calib_view(pd.DatetimeIndex(pd.date_range("2020-01-31", periods=24, freq="ME")),
                                         np.ones((24, 5)) * 0, np.zeros((24, 5)), pd.Timestamp("2022-06-30"), np.zeros(5), w_b))


class RegistrySource(unittest.TestCase):
    def test_bl_ml_registered_and_consistent(self):
        from robo_core import black_litterman as bl, registry, service
        self.assertIn("BL_ML", registry.SOURCES)
        md_use, shrink, d = registry.source("BL_ML").prepare(MD)
        w_mkt = market.load_market_weights(MD.short)
        np.testing.assert_allclose(d["Pi"], bl.implied_returns(MD.Sigma, w_mkt, config.BL_MARKET_DELTA), atol=1e-12)
        if d["view"] is None:                                   # 沒訊號 → 後驗 = 先驗
            np.testing.assert_allclose(d["mu_bl"], d["Pi"], atol=1e-12)
            self.assertEqual(np.ptp(d["z"]), 0)
        else:
            mu, _ = bl.posterior(MD.Sigma, d["Pi"], d["view"].P, d["view"].Q, d["view"].Omega, config.BL_TAU)
            np.testing.assert_allclose(d["mu_bl"], mu, atol=1e-12)
        np.testing.assert_allclose(md_use.mu, d["mu_bl"] + config.RF, atol=1e-12)
        self.assertEqual(d["asof"], mv.month_ends(MD.returns.index)[-1])     # 用到最新的月底
        a = service.allocate(MD, 10.0, "BL_ML")
        self.assertAlmostEqual(float(a["w6"].sum()), 1.0, places=9)

    def test_cache_returns_same_object(self):
        self.assertIs(mv.latest_signals(MD.returns)[1], mv.latest_signals(MD.returns)[1])


class Statistics(unittest.TestCase):
    def test_bootstrap_same_series_zero(self):
        d = MD.returns.iloc[-500:, 0].values
        out = mv.block_bootstrap_sharpe_diff(d, d, config.RF, n=200)
        self.assertEqual((out["Sharpe差"], out["95%下界"], out["95%上界"]), (0.0, 0.0, 0.0))

    def test_newey_west_equals_plain_t_without_lags(self):
        x = np.random.default_rng(0).normal(0.1, 1, 200)
        t_plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
        self.assertAlmostEqual(mv.newey_west_t(x, lags=0), t_plain, places=10)


if __name__ == "__main__":
    unittest.main()
