"""
BL 併入核心的測試：預期值來自理論性質，或來自已繳交的作業四輸出（迴歸），不是從本次程式輸出複製。
  - 觀點轉矩陣正確；沒有觀點 → 後驗 = 先驗
  - 與作業四交出去的後驗報酬一致（作業四輸出 BL_returns.csv，δ=2.5、τ=0.05、三個預設觀點）
  - 客戶的 A 越大，BL 配置的定存越多；配置合法（加總 1、不放空）
  - BL 不參與樣本外回測，但 build() 照樣能跑，不會出現再平衡結果
  - 稽核：BL 紀錄含觀點，重現驗證通過；改了觀點後重現驗證不通過
"""
import datetime as dt
import unittest

import numpy as np
import pandas as pd

from robo_core import audit, black_litterman as bl, config, market, profiling, service

MD = market.load_market()
TODAY = dt.date(2026, 11, 13)
ANS = list(profiling.SIM_INVESTORS.values())


class ViewsAndPosterior(unittest.TestCase):
    def test_views_to_matrices(self):
        P, Q, conf = bl.views_to_matrices(MD.short, config.DEFAULT_VIEWS)
        self.assertEqual(P.tolist(), [[1, 0, 0, 0, 0], [-1, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
        self.assertEqual(Q.tolist(), [0.06, 0.02, 0.05])
        self.assertEqual(conf.tolist(), [0.5, 0.5, 0.4])

    def test_switched_off_view_is_ignored(self):
        views = [dict(v) for v in config.DEFAULT_VIEWS]
        views[1]["on"] = False
        P, Q, _ = bl.views_to_matrices(MD.short, views)
        self.assertEqual(P.shape, (2, 5))
        self.assertEqual(Q.tolist(), [0.06, 0.05])

    def test_unknown_asset_rejected(self):
        with self.assertRaises(KeyError):
            bl.views_to_matrices(MD.short, [{"name": "x", "coef": {"9999": 1}, "Q": 0.1, "conf": 0.5}])

    def test_no_views_posterior_equals_prior(self):
        d = bl.bl_expected_returns(MD, market.load_market_weights(MD.short), [])
        np.testing.assert_allclose(d["mu_bl"], d["Pi"], atol=1e-15)

    def test_matches_submitted_homework4_output(self):
        """作業四交出去的後驗超額報酬（%）：0050 8.38、0056 5.67、00646 4.97、00635U 2.82、00757 8.88。
        作業四是用作業三當時的原始價格檔算的，這裡也用同一份（同樣的輸入 → 同樣的輸出）"""
        md = market.load_market(config.HW3_DATA_FILE)
        d = bl.bl_expected_returns(md, market.load_market_weights(md.short), config.DEFAULT_VIEWS)
        out = pd.read_csv(config.PROJECT_DIR / "03_我的產出結果/作業四_輸出/BL_returns.csv", index_col=0, dtype={0: str})
        np.testing.assert_allclose(d["mu_bl"] * 100, out["後驗 μ_BL"].loc[MD.short].values, atol=0.006)


class Allocation(unittest.TestCase):
    def test_valid_and_conservative_with_larger_A(self):
        cash = []
        for A in (4.0, 8.0, 16.0, 28.0):
            w6 = service.allocate(MD, A, "BL")["w6"]
            self.assertAlmostEqual(w6.sum(), 1.0, places=8)
            self.assertTrue(np.all(w6 >= -1e-9))
            cash.append(w6[-1])
        self.assertEqual(cash, sorted(cash))                      # A 越大，定存越多

    def test_detail_has_prior_and_posterior(self):
        a = service.allocate(MD, 10.0, "BL")
        self.assertEqual(set(["Pi", "mu_bl", "P", "Q", "conf"]) <= set(a["detail"]), True)
        self.assertIsNone(service.allocate(MD, 10.0, "D")["detail"])

    def test_no_views_gives_market_like_allocation(self):
        """沒有觀點時，BL 的預期報酬 = 先驗（市場隱含）；配置應該和「直接用先驗報酬」求出來的一樣"""
        a = service.allocate(MD, 10.0, "BL", views=[])
        from dataclasses import replace
        pi = bl.implied_returns(MD.Sigma, market.load_market_weights(MD.short), config.BL_MARKET_DELTA)
        from robo_core import optimize
        w, cash, _, _ = optimize.optimal_portfolio(replace(MD, mu=pi + config.RF), 10.0 * config.BL_A_SCALE)   # BL 內部用縮放後的 A
        np.testing.assert_allclose(a["w6"], np.append(w, cash), atol=1e-9)

    def test_a_scale_keeps_cash_reasonable(self):
        """A 以市場 δ 為中心縮放：A 落在歷史尺度的市場 δ（7.5）時，沒有觀點的 BL 不該把大部分資金放定存；且 A 越大定存仍越多"""
        mid = service.allocate(MD, config.BL_HIST_DELTA, "BL", views=[])["w6"][-1]
        self.assertLess(mid, 0.35)
        hi = service.allocate(MD, 30.0, "BL", views=[])["w6"][-1]
        self.assertGreater(hi, mid)

    def test_a_curve_axis_stays_client_a(self):
        c = service.a_curve(MD, "BL", grid=np.array([3.0, 10.0, 30.0]))
        self.assertEqual(list(c["A"]), [3.0, 10.0, 30.0])

    def test_build_with_bl_skips_walkforward_only_for_selected_method(self):
        r = service.build(ANS[1], "BL", md=MD, today=TODAY)
        self.assertIsNone(r["targets"])
        self.assertNotIn("rebalance", r)
        self.assertEqual(set(r["oos"]["方案"]), {"S", "D", "E"})           # 對照用的三個方案照常有樣本外表
        self.assertEqual(r["views"], config.DEFAULT_VIEWS)
        self.assertIn(r["overall"], ("綠", "黃", "紅"))


class Audit(unittest.TestCase):
    def test_bl_record_reproducible_and_view_change_detected(self):
        rec = service.build(ANS[2], "BL", md=MD, today=TODAY, with_oos=False)
        record = audit.make_record(ANS[2], rec, commit="test")
        self.assertEqual(record["參數"]["BL"]["市場δ"], config.BL_MARKET_DELTA)
        self.assertEqual(len(record["參數"]["BL"]["觀點"]), 3)
        self.assertTrue(audit.verify(record, MD)["結果可重現"])
        record["參數"]["BL"]["觀點"][0]["Q"] = 0.20                          # 偷偷改觀點
        self.assertFalse(audit.verify(record, MD)["結果可重現"])

    def test_non_bl_record_has_no_bl_block(self):
        rec = service.build(ANS[2], "D", md=MD, today=TODAY, with_oos=False)
        self.assertIsNone(audit.make_record(ANS[2], rec, commit="test")["參數"]["BL"])


if __name__ == "__main__":
    unittest.main()
