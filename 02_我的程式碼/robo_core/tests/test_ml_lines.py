"""ML 兩條線（ml_lines.py、ml_data.py）的測試：模型正確、不偷看、可重現、風險線的配置合理。"""
import unittest

import numpy as np
import pandas as pd

import ml_vs_now
from robo_core import config, ml_data, ml_lines as ml, ml_views as v1, rebalance


def synthetic(seed=0, start="2004-01-01", days=1700, n=5):
    """合成資料：有一點動能與波動聚集的日報酬、隨機漫步的市場線索、階梯狀的定存利率"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=days)
    vol = np.exp(np.cumsum(rng.normal(0, 0.03, (days, 1)), axis=0)) * 0.01
    r = rng.normal(0.0003, 1, (days, n)) * vol
    cols = [f"{c}.TW" for c in ("0050", "0056", "00646", "00635U", "00757")][:n]
    rets = pd.DataFrame(r, index=idx, columns=cols)
    rets.iloc[:150, 1] = np.nan                                       # 一檔晚上市
    macro = pd.DataFrame({"VIX": 20 * np.exp(np.cumsum(rng.normal(0, .05, days))),
                          "US10Y": 3 + np.cumsum(rng.normal(0, .03, days)),
                          "USDTWD": 30 * np.exp(np.cumsum(rng.normal(0, .003, days)))}, index=idx)
    months = pd.period_range(idx[0], idx[-1], freq="M")
    rate = pd.Series(np.repeat([0.02, 0.015, 0.01, 0.012], int(np.ceil(len(months) / 4)))[:len(months)], index=months)
    return rets, macro, rate


class Models(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.X = rng.normal(size=(300, 6))
        self.y = self.X[:, 0] * 0.5 - self.X[:, 2] * 0.2 + rng.normal(size=300)

    def test_lasso_path_matches_first_version(self):
        lams = ml.lambda_grid("lasso", self.X, self.y)
        path = ml._linear_fit("lasso", self.X, self.y, lams=lams)
        for lam, (c, b, _) in zip(lams, path):
            c1, b1 = v1.fit_lasso(self.X, self.y, lam, iters=2000, tol=1e-12)
            np.testing.assert_allclose(b, b1, atol=1e-7)
            self.assertAlmostEqual(c, c1, places=7)

    def test_lasso_exact_zero_at_lambda_max(self):
        lams = ml.lambda_grid("lasso", self.X, self.y)
        _, b, _ = ml._linear_fit("lasso", self.X, self.y, lams=lams[:1])[0]
        self.assertTrue(np.all(b == 0.0))

    def test_ridge_matches_first_version(self):
        for lam in (10.0, 0.1, 1e-3):
            c, b, _ = ml._linear_fit("ridge", self.X, self.y, lams=[lam])[0]
            c1, b1 = v1.fit_ridge(self.X, self.y, lam)
            np.testing.assert_allclose(b, b1, atol=1e-10)

    def test_ts_cv_ridge_matches_first_version_on_balanced_panel(self):
        T, N = 60, 5
        rng = np.random.default_rng(2)
        Xm = rng.normal(size=(T, N, 4)); ym = Xm[:, :, 0] * .3 + rng.normal(size=(T, N))
        lam1, _ = v1.ts_cv_lambda(Xm, ym, "ridge")
        month = np.repeat(np.arange(T)[:, None], N, axis=1).ravel()
        lam2, _ = ml.ts_cv("ridge", Xm.reshape(-1, 4), ym.ravel(), month)
        self.assertEqual(lam1, lam2)

    def test_tree_models_are_reproducible(self):
        a, _ = ml.fit_predict("xgboost", self.X, self.y, None, self.X[:5])
        b, _ = ml.fit_predict("xgboost", self.X, self.y, None, self.X[:5])
        np.testing.assert_array_equal(a, b)
        a, _ = ml.fit_predict("lightgbm", self.X, self.y, None, self.X[:5])
        b, _ = ml.fit_predict("lightgbm", self.X, self.y, None, self.X[:5])
        np.testing.assert_array_equal(a, b)

    def test_teacher_xgboost_parameters(self):
        teacher = dict(objective="reg:squarederror", n_estimators=500, learning_rate=0.03, max_depth=3, min_child_weight=10,
                       gamma=0.0, subsample=0.80, colsample_bytree=0.80, reg_alpha=0.10, reg_lambda=1.00, random_state=42,
                       tree_method="hist", verbosity=0)
        for k, v in teacher.items():
            self.assertEqual(ml.XGB_PARAMS[k], v, k)


class Monthly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rets, cls.macro, cls.rate = synthetic()
        cls.mo = ml.build_monthly(cls.rets, cls.macro, cls.rate)

    def test_shapes_and_names(self):
        for k in ("rel", "abs", "vol"):
            self.assertEqual(self.mo.X[k].shape[2], len(self.mo.names[k]))
            self.assertEqual(self.mo.X[k].shape[:2], self.mo.y[k].shape)

    def test_cross_sectional_zscore(self):
        z = self.mo.X["rel"][:, :, :10]
        ok = ~np.isnan(z).any(axis=(1, 2))
        np.testing.assert_allclose(z[ok].mean(axis=1), 0, atol=1e-10)

    def test_relative_label_sums_to_zero(self):
        y = self.mo.y["rel"]
        ok = ~np.isnan(y).any(axis=1)
        np.testing.assert_allclose(y[ok].sum(axis=1), 0, atol=1e-12)

    def test_features_do_not_look_ahead(self):
        cut = self.mo.dates[40]
        r2, m2 = self.rets.copy(), self.macro.copy()
        r2.loc[r2.index > cut] *= -3
        m2.loc[m2.index > cut] *= 2
        mo2 = ml.build_monthly(r2, m2, self.rate)
        for k in ("rel", "abs", "vol"):
            np.testing.assert_array_equal(self.mo.X[k][:41], mo2.X[k][:41], err_msg=k)

    def test_vol_label_is_next_month_realized(self):
        mv = ml.month_vol(self.rets)
        t = 50
        np.testing.assert_allclose(self.mo.y["vol"][t], np.log(mv.iloc[t + 1].values))


class WalkForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rets, macro, rate = synthetic(days=1500)
        cls.mo = ml.build_monthly(rets, macro, rate)
        cls.start = str(cls.mo.dates[56].date())
        cls.sig = ml.walk_forward(cls.mo, "vol", start=cls.start)
        cls.rets, cls.macro, cls.rate = rets, macro, rate

    def test_parallel_equals_serial(self):
        par = ml.walk_forward(self.mo, "vol", workers=2, start=self.start)
        for k in self.sig.pred:
            np.testing.assert_array_equal(self.sig.pred[k], par.pred[k])

    def test_predictions_do_not_look_ahead(self):
        cut = self.sig.dates[2]
        r2 = self.rets.copy()
        r2.loc[r2.index > cut] *= 2.5
        sig2 = ml.walk_forward(ml.build_monthly(r2, self.macro, self.rate), "vol", start=self.start)
        for k in self.sig.pred:
            np.testing.assert_array_equal(self.sig.pred[k][:3], sig2.pred[k][:3], err_msg=k)
        self.assertFalse(np.array_equal(self.sig.pred["ridge"][5:], sig2.pred["ridge"][5:]))

    def test_rel_ensemble_is_a_score(self):
        sig = ml.walk_forward(self.mo, "rel", start=str(self.mo.dates[-4].date()))
        for z in sig.pred["ensemble"]:
            self.assertAlmostEqual(z.mean(), 0.0, places=12)
            self.assertLessEqual(np.abs(z).max(), 1.0)

    def test_shuffle_changes_training_only_and_is_reproducible(self):
        a = ml.walk_forward(self.mo, "vol", shuffle_seed=7, start=self.start)
        b = ml.walk_forward(self.mo, "vol", shuffle_seed=7, workers=2, start=self.start)
        np.testing.assert_array_equal(a.pred["ensemble"], b.pred["ensemble"])
        self.assertFalse(np.array_equal(a.pred["ensemble"], self.sig.pred["ensemble"]))
        np.testing.assert_array_equal(a.y, self.sig.y)                  # 評估用的真實標籤不變


class RiskLine(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2020-01-01", "2022-12-31")
        self.returns = pd.DataFrame(rng.normal(0, .01, (len(idx), 5)), index=idx,
                                    columns=[f"{c}.TW" for c in config.SHORT])
        self.dates = v1.month_ends(idx)
        self.plan = pd.DataFrame([[.2, .2, .2, .2, .1, .1]] * 3, index=[2020, 2021, 2022],
                                 columns=config.SHORT + ["定存"])
        S = np.cov(self.returns.values.T) * 252
        self.sig = {y: S for y in self.plan.index}

    def targets(self, level):
        pred = np.full((len(self.dates), 5), np.log(level))
        return ml.risk_targets(pred, self.dates, self.returns, self.plan, self.sig)

    def test_calm_forecast_keeps_plan(self):
        tg, k = self.targets(1e-4)
        self.assertTrue((k == 1.0).all())
        np.testing.assert_allclose(tg.values, np.tile(self.plan.loc[2022].values, (len(tg), 1)))

    def test_stormy_forecast_moves_to_cash_without_leverage(self):
        tg, k = self.targets(1.0)
        self.assertTrue((k < 1).all() and (k > 0).all())
        np.testing.assert_allclose(tg.sum(axis=1), 1.0)
        self.assertTrue((tg.values >= -1e-12).all())
        np.testing.assert_allclose(tg.iloc[:, :5].div(tg.iloc[:, :5].sum(axis=1), axis=0).values,
                                   np.tile(self.plan.iloc[0, :5].values / .9, (len(tg), 1)))   # 內部比例不變

    def test_keys_are_next_month(self):
        tg, _ = self.targets(1.0)
        self.assertEqual(tg.index[0], 202201)
        same = ml_vs_now.tilt_targets(self.returns, self.plan, dates=self.dates)      # 沒有機器學習的觀點＝現在的年度目標
        self.assertEqual(list(same.index), list(tg.index))
        np.testing.assert_allclose(same.values, np.tile(self.plan.loc[2022].values, (len(same), 1)))


class RebalanceWindow(unittest.TestCase):
    """測試期從 2022-01 開始：第一次調整在 2021 年最後一個交易日，即使那天不是 12-31（2021-12-31 臺股休市）"""
    def test_last_trading_day_before_start_is_included(self):
        idx = pd.bdate_range("2021-10-01", "2022-04-30").drop(pd.Timestamp("2021-12-31"))
        returns = pd.DataFrame(0.0, index=idx, columns=range(5))
        dates = v1.month_ends(idx)
        got = ml.rebal_dates(ml._Dates(dates), returns)
        self.assertEqual(got[0], pd.Timestamp("2021-12-30"))
        self.assertEqual(len(got), 4)                                   # 12、1、2、3 月底（4 月底是資料最後一天）

    def test_adoption_refuses_different_periods(self):
        a = pd.Series(0.001, index=pd.bdate_range("2022-02-01", "2022-06-30"))
        b = pd.Series(0.001, index=pd.bdate_range("2022-01-03", "2022-06-30"))
        with self.assertRaises(AssertionError):
            ml.adoption({"x": a}, {"x": b}, 0.017)


class SimulatorExtensions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        idx = pd.bdate_range("2022-01-01", "2023-12-31")
        self.r = pd.DataFrame(rng.normal(0, .01, (len(idx), 5)), index=idx)
        self.yt = pd.DataFrame([[.2, .2, .2, .2, .1, .1]] * 2, index=[2022, 2023])

    def test_constant_cash_series_equals_default(self):
        a = rebalance.simulate(self.r, self.yt, cost=.001)["daily"]
        b = rebalance.simulate(self.r, self.yt, cost=.001, cash=pd.Series(config.RF / 252, index=self.r.index))["daily"]
        np.testing.assert_array_equal(a.values, b.values)

    def test_monthly_period_rebalances_each_month(self):
        keys = sorted(set(self.r.index.year * 100 + self.r.index.month))
        mt = pd.DataFrame([self.yt.iloc[0].values] * len(keys), index=keys)
        res = rebalance.simulate(self.r, mt, policy="annual", period="month")
        self.assertEqual(len(res["events"]), len(keys))
        self.assertTrue(res["events"][1]["reason"].startswith("月度"))


class Holm(unittest.TestCase):
    def test_known_example(self):
        adj = ml.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)


class DataHelpers(unittest.TestCase):
    def test_dividend_adjustment(self):
        px = pd.Series([100.0, 101.0, 98.0], index=pd.bdate_range("2010-01-04", periods=3))
        r = ml_data.adjusted_returns(px, {px.index[2]: (101.0, 3.0)})
        self.assertAlmostEqual(r.iloc[1], (98 / 101) * 101 / 98 - 1)    # 除息 3 元、收 98 元＝沒漲沒跌
        with self.assertRaises(AssertionError):
            ml_data.adjusted_returns(px, {px.index[2]: (100.0, 3.0)})   # 除息前收盤對不上前一天 → 拒絕

    def test_asof_strictly_before(self):
        s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]))
        out = ml_data.asof_before(s, pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-05"]))
        self.assertTrue(np.isnan(out.iloc[0]))
        self.assertEqual(list(out.iloc[1:]), [1.0, 3.0])

    def test_roc_dates(self):
        self.assertEqual(ml_data._roc_date("93/01/02"), pd.Timestamp("2004-01-02"))
        self.assertEqual(ml_data._roc_date("107年07月23日"), pd.Timestamp("2018-07-23"))


@unittest.skipUnless(ml_data.OUT_RETURNS.exists() and (ml_data.RAW / "下載日.txt").exists(),
                     "延伸資料尚未下載完成或尚未建立（下載.py 跑完才會寫 原始/下載日.txt）")
class ExtendedData(unittest.TestCase):
    def test_saved_files_equal_build_from_raw(self):
        rets, macro, rate, _ = ml_data.build()
        r2, m2, rt2 = ml_data.load()
        pd.testing.assert_frame_equal(rets, r2, check_freq=False, rtol=0, atol=1e-15)
        pd.testing.assert_frame_equal(macro, m2, check_freq=False, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rate.values, rt2.values)

    def test_verified_segment_untouched(self):
        rets, _, _ = ml_data.load()
        ver = pd.read_csv(config.VERIFIED_FILE, index_col=0, parse_dates=True).pct_change().iloc[1:]
        np.testing.assert_allclose(rets.loc[ver.index].values, ver.values, rtol=0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
