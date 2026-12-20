"""
迴歸測試：robo_core 算出的結果，必須和作業三已繳交版本存下來的結果一致。
這是「整理程式但不改結果」的證據：作業三的 CSV 是當時用舊程式算的，現在用新套件重算，逐項比對。
輸入一律用作業三當時的原始價格檔（config.HW3_DATA_FILE）：同樣的輸入才能證明同樣的輸出。
期末作品改用已驗證的價格檔（刪掉颱風假日、修正 2024-01-15 舊報價），數字會有小差異，那是資料修正，不是程式改變。
"""
import unittest

import numpy as np
import pandas as pd

from robo_core import analytics, config, market, optimize, profiling

TOL = 1e-6
HW3 = config.HW3_OUT


class RegressionVsHW3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market(config.HW3_DATA_FILE)
        cls.profiles = {nm: profiling.profile_with_A(a) for nm, a in profiling.SIM_INVESTORS.items()}

    def test_data_shape(self):
        self.assertEqual(len(self.md.returns), 1895)             # 作業三：1,895 筆日報酬
        self.assertEqual(self.md.n, 5)

    def test_profiles_match_part1(self):
        saved = pd.read_csv(HW3 / "part1_investor_profiles.csv", index_col=0, encoding="utf-8-sig")
        for nm, p in self.profiles.items():
            row = saved.loc[nm]
            self.assertEqual(p["need"], row["Risk Need"], nm)
            self.assertEqual(p["ability"], row["Risk-Taking Ability"], nm)
            self.assertEqual(p["tol_total"], row["容忍度分數"], nm)
            self.assertEqual(p["type"], row["風險類型"], nm)
            self.assertEqual(p["red_flag"], bool(row["紅燈"]), nm)
            self.assertAlmostEqual(p["A"], row["風險趨避係數A"], places=9, msg=nm)

    def test_mvp_and_tangency_match_hw2_hw3(self):
        w = optimize.min_variance(self.md, 1.0)
        self.assertAlmostEqual(self.md.ret(w), 0.16570, delta=1e-4)   # 作業二：MVP 報酬 16.57%
        self.assertAlmostEqual(self.md.vol(w), 0.12448, delta=1e-4)   # 作業二：MVP 波動 12.45%
        t = optimize.max_sharpe(self.md, 0.40)
        sharpe = (self.md.ret(t) - config.RF) / self.md.vol(t)
        self.assertAlmostEqual(sharpe, 1.371, delta=5e-4)             # 作業三：最大 Sharpe 1.371

    def test_optimal_allocations_match_part3(self):
        saved = pd.read_csv(HW3 / "part3_optimal_allocations.csv", encoding="utf-8-sig")
        for _, r in saved.iterrows():
            cap = config.CAPS[r["情境"]]
            p = self.profiles[r["投資人"]]
            w, cash, er, vol = optimize.optimal_portfolio(self.md, p["A"], cap)
            for i, s in enumerate(self.md.short):
                self.assertAlmostEqual(w[i], r[s], delta=TOL, msg=f"{r['情境']} {r['投資人']} {s}")
            self.assertAlmostEqual(cash, r["定存"], delta=TOL)
            self.assertAlmostEqual(er, r["預期年報酬"], delta=TOL)
            self.assertAlmostEqual(vol, r["年化波動"], delta=TOL)

    def test_a_sweep_matches_part3(self):
        saved = pd.read_csv(HW3 / "part3_A_sensitivity.csv", encoding="utf-8-sig")
        sub = saved[(saved["情境"] == "上限40%") & saved["A"].isin([3.0, 8.0, 15.0, 30.0])]
        got = optimize.a_sweep(self.md, sub["A"].tolist(), 0.40).set_index("A")
        for _, r in sub.iterrows():
            self.assertAlmostEqual(got.loc[r["A"], "年化波動"], r["年化波動"], delta=TOL)
            self.assertAlmostEqual(got.loc[r["A"], "定存"], r["定存"], delta=TOL)

    def test_backtest_matches_part4(self):
        saved = pd.read_csv(HW3 / "part4_backtest.csv", encoding="utf-8-sig")
        for _, r in saved[saved["情境"] == "上限40%"].iterrows():
            w, cash, _, _ = optimize.optimal_portfolio(self.md, self.profiles[r["投資人"]]["A"], 0.40)
            tot, mdd, worst, worst_y = analytics.backtest(self.md, np.append(w, cash))
            self.assertAlmostEqual(tot, r["期間累積報酬"], delta=TOL)
            self.assertAlmostEqual(mdd, r["最大回撤"], delta=TOL)
            self.assertEqual(int(worst_y), int(r["最差年份"]))


class AnalyticsChecks(unittest.TestCase):
    def test_risk_budget_sums_to_one(self):
        md = market.load_market()
        w = np.array([0.277, 0.190, 0.0, 0.178, 0.103])
        vol, rc, rw = analytics.risk_budget(w, md.Sigma)
        self.assertAlmostEqual(rw.sum(), 1.0, places=12)
        self.assertAlmostEqual(vol, md.vol(w), places=12)

    def test_overlap_numbers_match_bonus_module(self):
        h, _ = analytics.load_holdings()
        ov = analytics.overlap_matrix(h, config.SHORT)
        # 重疊 = 兩檔共同持股的權重取小者加總；直接從快照 CSV 手算（2026-11 快照時是 18.25% 與 33.99%）
        raw = pd.read_csv(config.HOLDINGS_FILE, encoding="utf-8-sig", dtype={"ETF": str, "代碼": str})
        def by_hand(a, b):
            wa, wb = (raw[raw.ETF == e].set_index("代碼")["權重%"] / 100 for e in (a, b))
            return sum(min(wa[c], wb[c]) for c in set(wa.index) & set(wb.index))
        self.assertAlmostEqual(ov.loc["0050", "0056"], by_hand("0050", "0056"), places=10)
        self.assertAlmostEqual(ov.loc["00646", "00757"], by_hand("00646", "00757"), places=10)
        self.assertGreater(ov.loc["0050", "0056"], 0.10)                    # 兩檔台股 ETF 確實有明顯重疊
        self.assertEqual(ov.loc["00635U"].drop("00635U").sum(), 0.0)          # 黃金期貨沒有股票

    def test_lookthrough_tsmc_for_lin(self):
        h, names = analytics.load_holdings()
        expo = analytics.lookthrough(h, {"0050": 0.40, "0056": 0.20, "00757": 0.40})
        self.assertEqual(names[expo.index[0]], "台積電")
        tsmc = h["0050"]["2330"]                                               # 快照裡台積電占 0050 的權重（2026-11 是 58.87%）
        self.assertAlmostEqual(expo.iloc[0], 0.40 * tsmc + 0.20 * h["0056"].get("2330", 0.0), places=6)


if __name__ == "__main__":
    unittest.main()
