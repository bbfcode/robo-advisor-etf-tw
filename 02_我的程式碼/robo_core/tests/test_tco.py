"""持有總成本（tco.py）：費用表有出處、內扣估算正確、交易成本等於帳本實付。"""
import unittest

import pandas as pd

from robo_core import config, tco


def _book(mv0050, cash, fee=0.0, tax=0.0, days=252):
    idx = pd.bdate_range("2024-01-01", periods=days)
    d = pd.DataFrame({"淨值": mv0050 + cash, "現金與定存": cash}, index=idx)
    for s in config.SHORT:
        d[f"{s}_市值"] = mv0050 if s == "0050" else 0.0
    tr = pd.DataFrame([{"手續費": fee, "交易稅": tax}])
    return {"daily": d, "trades": tr}


class TCO(unittest.TestCase):
    def test_expense_table_has_all_five_with_sources(self):
        r, t = tco.expense_ratios()
        self.assertEqual(set(r), set(config.SHORT))
        self.assertTrue(t["來源"].str.contains("https://").all())
        self.assertAlmostEqual(r["0050"], 0.0022)

    def test_internal_fee_one_year_fully_invested(self):
        out = tco.summarize(_book(1_000_000.0, 0.0), {"0050": 0.01})
        self.assertAlmostEqual(out["內扣費用（元）"], 10_000.0)
        self.assertAlmostEqual(out["內扣費用（bps／年）"], 100.0)

    def test_cash_has_no_fee_and_trading_cost_is_ledger_paid(self):
        out = tco.summarize(_book(500_000.0, 500_000.0, fee=700, tax=300), {"0050": 0.01})
        self.assertAlmostEqual(out["內扣費用（bps／年）"], 50.0)
        self.assertAlmostEqual(out["交易成本（bps／年）"], 10.0)
        self.assertAlmostEqual(out["每年每 100 萬約（元）"], 6000.0)


if __name__ == "__main__":
    unittest.main()
