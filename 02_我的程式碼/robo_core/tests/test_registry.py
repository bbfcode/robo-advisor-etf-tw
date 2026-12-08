"""
註冊表測試：證明「新作業 = 新增一個模組」真的做得到，而且不會弄壞既有的。
- 內建的來源（D/E/S）與分析模組（風險預算、穿透持股、重疊、壓力）都已註冊，順序與重構前相同
- 新註冊一個預期報酬來源，allocate() 馬上能用，不必改 service
- 新註冊一個分析模組，build() 的結果多出同名 key，而且不影響原有結果
- 重複註冊、查不到的 key 都要報清楚的錯
"""
import datetime as dt
import unittest

import numpy as np

from robo_core import config, market, profiling, registry, service

TODAY = dt.date(2026, 11, 13)
ANS = list(profiling.SIM_INVESTORS.values())[1]
MD = market.load_market()


class Builtins(unittest.TestCase):
    def test_sources_registered_in_old_order(self):
        self.assertEqual(list(service.METHODS)[:3], ["D", "E", "S"])
        self.assertEqual([s.key for s in registry.oos_sources()][:3], ["S", "D", "E"])   # 樣本外表的順序：S、D、E

    def test_analyses_registered_in_old_order(self):
        self.assertEqual([a.key for a in registry.analyses_in_order()][:4], ["risk", "lookthrough", "overlap", "stress"])

    def test_unknown_source_error_is_clear(self):
        with self.assertRaises(KeyError) as c:
            service.allocate(MD, 10.0, "ZZZ")
        self.assertIn("ZZZ", str(c.exception))


class Extending(unittest.TestCase):
    def setUp(self):
        self._keys_s, self._keys_a = set(registry.SOURCES), set(registry.ANALYSES)

    def tearDown(self):                                   # 測試用的註冊要清掉，不污染其他測試
        for k in set(registry.SOURCES) - self._keys_s:
            registry.SOURCES.pop(k); registry.LABELS.pop(k, None)
        for k in set(registry.ANALYSES) - self._keys_a:
            registry.ANALYSES.pop(k)

    def test_new_source_usable_without_touching_service(self):
        """新來源：預期報酬全部設成 5%。配置應該只取決於 Σ（所有資產報酬相同）"""
        registry.register_source("T1", "測試來源", lambda md: (market.MarketData(md.short, md.returns, np.full(md.n, 0.05), md.Sigma), 0.0))
        self.assertIn("T1", service.METHODS)
        a = service.allocate(MD, 10.0, "T1")
        self.assertAlmostEqual(a["w6"].sum(), 1.0, places=9)
        self.assertTrue(np.all(a["w6"] >= -1e-9))
        self.assertNotEqual(a["w6"].tolist(), service.allocate(MD, 10.0, "S")["w6"].tolist())

    def test_source_may_declare_only_the_options_it_uses(self):
        """prepare 只寫需要的參數就好（例如只要 A），不用寫 **opts；沒宣告的參數會被略過"""
        seen = {}
        def prep(md, A):
            seen["A"] = A
            return md, 0.0
        registry.register_source("T3", "只要 A 的來源", prep)
        service.allocate(MD, 12.5, "T3", views=[{"x": 1}])
        self.assertEqual(seen["A"], 12.5)

    def test_new_source_without_walkforward_skips_oos(self):
        registry.register_source("T2", "沒有樣本外的來源", lambda md: (md, 0.0))
        self.assertNotIn("T2", [s.key for s in registry.oos_sources()])

    def test_new_analysis_appears_in_build_and_does_not_change_others(self):
        before = service.build(ANS, md=MD, today=TODAY, with_oos=False)
        registry.register_analysis("t_cash", "測試模組", lambda ctx: {"定存比例": float(ctx.w6[-1]), "讀到風險": ctx.extra["risk"]["vol"]}, order=95)
        after = service.build(ANS, md=MD, today=TODAY, with_oos=False)
        self.assertIn("t_cash", after)
        self.assertAlmostEqual(after["t_cash"]["定存比例"], after["alloc"]["w6"][-1])
        self.assertEqual(after["t_cash"]["讀到風險"], after["risk"]["vol"])           # 後面的模組讀得到前面的結果
        np.testing.assert_array_equal(before["alloc"]["w6"], after["alloc"]["w6"])
        self.assertEqual(before["overall"], after["overall"])

    def test_duplicate_registration_rejected(self):
        with self.assertRaises(ValueError):
            registry.register_source("D", "重複", lambda md: (md, 0.0))
        with self.assertRaises(ValueError):
            registry.register_analysis("risk", "重複", lambda ctx: {})


if __name__ == "__main__":
    unittest.main()
