"""真實帳本（ledger.py）：整數股、官方收盤價、實際手續費與交易稅、股利、分割、和權重式回測對帳。"""
import unittest

import numpy as np
import pandas as pd

from robo_core import config, ledger, market, profiling, rebalance, service


class Fees(unittest.TestCase):
    def test_fee_floor_and_minimum(self):
        self.assertEqual(ledger.fee(278118.75), 396)          # 278118.75 × 0.1425% = 396.3 → 396
        self.assertEqual(ledger.fee(500), 1)                  # 0.71 → 最低 1 元
        self.assertEqual(ledger.fee(0), 0)

    def test_tax_only_floor(self):
        self.assertEqual(ledger.tax(85554), 85)
        self.assertEqual(ledger.tax(906.3), 0)


class Books(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        md = market.load_market()
        cls.returns = md.returns
        cls.closes = ledger.official_closes()
        cls.divs = ledger.dividends()
        cls.books = {}
        for full, ans in profiling.SIM_INVESTORS.items():
            rec = service.build(ans, "D", md=md, today=pd.Timestamp("2026-10-01").date())
            sim = rebalance.simulate(md.returns, rec["targets"], policy="band", band=0.05, cost=0.001)
            cls.books[full.split("（")[0]] = (sim, ledger.run(sim, list(rec["targets"].columns), cls.closes, cls.divs))

    def test_official_closes_match_trading_calendar(self):
        days = self.closes.dropna(how="all").index
        ver = self.returns.index
        self.assertTrue(set(ver).issubset(set(days) | {pd.Timestamp(d) for d in pd.bdate_range("2025-06-11", "2025-06-17")}))

    def test_integer_shares_official_prices_and_fees(self):
        for c, (_, b) in self.books.items():
            tr = b["trades"][b["trades"]["買賣"] != "股利"]
            self.assertTrue((tr["股數"] == tr["股數"].round()).all() and (tr["股數"] > 0).all(), c)
            for _, r in tr.iterrows():
                self.assertEqual(r["成交價"], self.closes.loc[pd.Timestamp(r["日期"]), r["標的"]])
                self.assertAlmostEqual(r["金額"], r["成交價"] * r["股數"], places=6)
                self.assertEqual(r["手續費"], ledger.fee(r["金額"]))
                self.assertEqual(r["交易稅"], ledger.tax(r["金額"]) if r["買賣"] == "賣出" else 0)

    def test_accounting_identity_and_no_negative_cash(self):
        for c, (_, b) in self.books.items():
            d = b["daily"]
            mv = d[[f"{s}_市值" for s in config.SHORT]].sum(axis=1)
            np.testing.assert_allclose(d["淨值"], d["現金與定存"] + mv, rtol=0, atol=1e-6)
            self.assertTrue((d["現金與定存"] >= -1e-6).all(), c)

    def test_trades_happen_the_day_before_the_event(self):
        sim, b = self.books["陳先生"]
        days = self.returns.index
        expect = {days[days.get_loc(sim["daily"].index[e["t"]]) - 1] if e["t"] > 0 else pd.Timestamp("2020-12-31")
                  for e in sim["events"]}
        got = {pd.Timestamp(d) for d in b["trades"].loc[b["trades"]["買賣"] != "股利", "日期"]}
        self.assertTrue(got.issubset(expect))

    def test_split_keeps_value(self):
        for c, (sim, b) in self.books.items():
            d = b["daily"]
            before, after = d.loc[pd.Timestamp("2025-06-17")], d.loc[pd.Timestamp("2025-06-18")]
            if before["0050_股數"] == 0:
                continue
            self.assertEqual(after["0050_股數"], before["0050_股數"] * 4, c)
            r_led = after["淨值"] / before["淨值"] - 1
            r_sim = sim["gross_daily"].loc["2025-06-18"]
            self.assertLess(abs(r_led - r_sim), 0.005, c)       # 分割日沒有假的大漲大跌

    def test_dividends_credited_on_ex_dates(self):
        _, b = self.books["林同學"]
        dv = b["trades"][b["trades"]["買賣"] == "股利"]
        for _, r in dv.iterrows():
            key = (pd.Timestamp(r["日期"]), r["標的"])
            self.assertIn(key, self.divs)
            self.assertAlmostEqual(r["金額"], r["股數"] * self.divs[key])

    def test_ledger_tracks_weight_backtest(self):
        for c, (sim, b) in self.books.items():
            rc = ledger.reconcile(b, sim)
            self.assertLess(abs(rc["年化差距"]), 0.005, c)
            self.assertGreater(rc["日報酬相關係數"], 0.999, c)


if __name__ == "__main__":
    unittest.main()
