"""再平衡政策（老師第 13 週）：觸發後回到目標／邊界／一半、淨效益、拆單。"""
import unittest

import numpy as np
import pandas as pd

from robo_core import ledger, market, profiling, rebalance, service


class ToEdge(unittest.TestCase):
    def test_inside_band_sums_to_one_and_is_nearest(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            t = rng.dirichlet(np.ones(6)); w = rng.dirichlet(np.ones(6)); b = 0.05
            e = rebalance.to_edge(w, t, b)
            self.assertAlmostEqual(e.sum(), 1.0, places=12)
            self.assertLessEqual(np.abs(e - t).max(), b + 1e-9)
            self.assertGreaterEqual(e.min(), -1e-12)
            for _ in range(20):                                   # 任何其他合法點都不會更近
                d = rng.uniform(-b, b, 6); d -= d.mean()
                if np.abs(d).max() <= b and (t + d).min() >= 0:
                    self.assertLessEqual(np.linalg.norm(e - w), np.linalg.norm(t + d - w) + 1e-9)

    def test_zero_target_never_goes_negative(self):
        t = np.array([0.0, 0.5, 0.5]); w = np.array([0.0, 0.62, 0.38])
        e = rebalance.to_edge(w, t, 0.05)
        self.assertGreaterEqual(e.min(), 0.0)
        self.assertAlmostEqual(e.sum(), 1.0, places=12)
        self.assertLessEqual(np.abs(e - t).max(), 0.05 + 1e-9)

    def test_already_inside_band_means_no_trade(self):
        t = np.array([0.3, 0.3, 0.4]); w = np.array([0.32, 0.29, 0.39])
        np.testing.assert_allclose(rebalance.to_edge(w, t, 0.05), w, atol=1e-12)


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market()
        ans = profiling.SIM_INVESTORS["林同學（22 歲，大學生）"]
        cls.A = profiling.profile_with_A(ans)["A"]
        cls.tg = service.build(ans, "D", md=cls.md, today=pd.Timestamp("2026-10-01").date(), with_rebalance=False)["targets"]

    def test_edge_trades_less_than_target_and_stays_in_band_after_trade(self):
        full = rebalance.simulate(self.md.returns, self.tg, "band", restore="target")
        edge = rebalance.simulate(self.md.returns, self.tg, "band", restore="edge")
        mid = [e for e in edge["events"] if "回到邊界" in e["reason"]]
        self.assertTrue(mid)
        for e in mid:
            self.assertLessEqual(np.abs(e["goal"] - e["target"]).max(), 0.05 + 1e-9)
            self.assertAlmostEqual(e["goal"].sum(), 1.0, places=12)
        first_mid = lambda r: next(e for e in r["events"] if "偏離" in e["reason"])
        a, b = first_mid(full), first_mid(edge)
        self.assertEqual(a["t"], b["t"])                         # 第一次觸發同一天，回到邊界的交易量較小
        self.assertLess(np.abs(b["goal"] - b["w_pre"]).sum(), np.abs(a["goal"] - a["w_pre"]).sum())

    def test_half_moves_halfway(self):
        r = rebalance.simulate(self.md.returns, self.tg, "band", restore="half")
        e = next(e for e in r["events"] if "回復一半" in e["reason"])
        np.testing.assert_allclose(e["goal"], (e["w_pre"] + e["target"]) / 2)

    def test_default_unchanged(self):
        a = rebalance.simulate(self.md.returns, self.tg, "band", cost=0.001)
        b = rebalance.simulate(self.md.returns, self.tg, "band", cost=0.001, restore="target")
        pd.testing.assert_series_equal(a["daily"], b["daily"])

    def test_compare_and_net_benefit_identity(self):
        df = rebalance.compare_restore(self.md.returns, self.tg, costs=(0.0, 0.003))
        self.assertEqual(len(df), 6)
        nb = rebalance.net_benefit(self.md.returns, self.tg, self.A, cost=0.003)
        self.assertAlmostEqual(nb["淨效益"], nb["風險改善價值"] - nb["交易成本"])
        self.assertGreater(nb["交易成本"], 0)

    def test_ledger_follows_edge_goal(self):
        sim = rebalance.simulate(self.md.returns, self.tg, "band", cost=0.001, restore="edge")
        book = ledger.run(sim, list(self.tg.columns))
        rc = ledger.reconcile(book, sim)
        self.assertLess(abs(rc["年化差距"]), 0.005)
        self.assertGreater(rc["日報酬相關係數"], 0.999)


class SplitOrder(unittest.TestCase):
    def test_lots_and_odd_lots_conserve_shares(self):
        self.assertEqual(ledger.split_order(10978), [(10, 978)])
        out = ledger.split_order(10978, slices=3)
        self.assertEqual(sum(z * 1000 + o for z, o in out), 10978)
        self.assertEqual(out, [(3, 660), (3, 659), (3, 659)])


if __name__ == "__main__":
    unittest.main()
