"""
walk-forward 的測試：重點是「不偷看未來」（data leakage 檢查）。
做法：把 2024 年以後的報酬全部竄改，2021～2024 年的權重必須完全不變（因為這些年的權重只該用更早的資料）；
同時 2025 年的權重必須改變（證明竄改確實有影響，不是測試沒測到東西）。
"""
import unittest

import numpy as np

from robo_core import analytics, market, profiling, walkforward


class WalkForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market()
        cls.A = profiling.profile_with_A(profiling.SIM_INVESTORS["陳先生（35 歲，上班族）"])["A"]
        cls.weights, cls.daily, cls.forecast = walkforward.walk_forward(cls.md.returns, cls.A)

    def test_no_lookahead(self):
        tampered = self.md.returns.copy()
        mask = tampered.index.year >= 2024
        tampered.loc[mask] = tampered.loc[mask] * -2.0 + 0.01                 # 把 2024 年以後的報酬徹底改掉
        w2, _, _ = walkforward.walk_forward(tampered, self.A)
        for y in (2021, 2022, 2023, 2024):                                    # 這些年的權重只該用 < y 的資料
            self.assertTrue(np.allclose(self.weights.loc[y], w2.loc[y], atol=1e-9), f"{y} 年權重偷看了未來")
        self.assertFalse(np.allclose(self.weights.loc[2025], w2.loc[2025], atol=1e-3))   # 2025 年用到 2024 年資料，應該改變

    def test_test_period_and_weights_valid(self):
        self.assertEqual(self.weights.index.min(), 2021)
        self.assertTrue(self.daily.index.year.min() == 2021)
        self.assertEqual(len(self.daily), int((self.md.returns.index.year >= 2021).sum()))
        self.assertTrue(np.allclose(self.weights.sum(axis=1), 1.0, atol=1e-9))
        self.assertTrue((self.weights.drop(columns="定存") <= 0.40 + 1e-6).all().all())
        self.assertTrue((self.weights >= -1e-9).all().all())

    def test_metrics_basic(self):
        m = analytics.metrics(self.daily)
        self.assertGreater(m["年化波動"], 0)
        self.assertLessEqual(m["最大回撤"], 0)


if __name__ == "__main__":
    unittest.main()
