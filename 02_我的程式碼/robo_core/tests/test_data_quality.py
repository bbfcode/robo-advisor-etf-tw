"""價格資料檢查：能抓到假交易日、舊報價等問題；期末作品用的已驗證價格檔沒有任何問題（出現新問題就紅燈）；
作業三的原始價格檔問題剛好是已揭露的兩處；已驗證檔 = 清理腳本的輸出：交易日 = 原檔 − 刪除 + 補上，
沒列在修正清單的日報酬完全不變，修正與補上的日報酬 = 證交所官方收盤漲跌（官方數字寫在清理腳本裡）。"""
import unittest
import warnings

import numpy as np
import pandas as pd

from robo_core import config, ledger, market


def _prices(n=6):
    idx = pd.bdate_range("2026-01-05", periods=n)
    rng = np.random.default_rng(0)
    return pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (n, 3)), axis=0), index=idx, columns=list("ABC"))


class PriceIssues(unittest.TestCase):
    def test_clean_prices_have_no_issues(self):
        self.assertEqual(market.price_issues(_prices()), {})

    def test_detects_phantom_zero_return_day(self):
        adj = _prices()
        adj.iloc[3] = adj.iloc[2]                           # 第 4 列複製前一天 = 休市日被補列
        self.assertEqual(market.price_issues(adj), {"零報酬日": [str(adj.index[3].date())]})

    def test_detects_stale_quotes_when_all_but_one_flat(self):
        adj = _prices()
        adj.iloc[3, :2] = adj.iloc[2, :2]                   # 3 檔中 2 檔沒動、1 檔有動 = 資料源沒更新到當天
        self.assertEqual(market.price_issues(adj), {"疑似舊報價日": [str(adj.index[3].date())]})

    def test_one_asset_flat_is_not_phantom(self):
        adj = _prices()
        adj.iloc[3, 0] = adj.iloc[2, 0]                     # 只有一檔沒動是正常的
        self.assertEqual(market.price_issues(adj), {})

    def test_detects_nan_duplicate_and_nonpositive(self):
        adj = _prices()
        adj.iloc[2, 1] = np.nan
        adj.iloc[4, 2] = -1
        out = market.price_issues(adj)
        self.assertEqual(out["缺值"], ["B"])
        self.assertEqual(out["價格不為正"], ["C"])
        dup = pd.concat([adj, adj.iloc[[1]]])
        self.assertIn("日期重複", market.price_issues(dup))


class SharedPriceFile(unittest.TestCase):
    def test_issues_equal_the_disclosed_ones(self):
        adj = pd.read_csv(config.DATA_FILE, index_col=0, parse_dates=True)[list(config.TICKERS)]
        self.assertEqual(market.price_issues(adj), config.KNOWN_PRICE_ISSUES)

    def test_load_market_silent_when_only_known_issues(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            market.load_market()

    def test_load_market_warns_on_new_issue(self):
        adj = pd.read_csv(config.DATA_FILE, index_col=0, parse_dates=True)
        adj.iloc[100] = adj.iloc[99]
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "p.csv")
            adj.to_csv(f)
            with self.assertWarnsRegex(UserWarning, "未揭露"):
                market.load_market(f)


class VerifiedPriceFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("clean_prices", config.CODE_DIR / "研究模組/資料/清理價格資料.py")
        cls.cleaner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cleaner)
        cls.raw = pd.read_csv(config.HW3_DATA_FILE, index_col=0, parse_dates=True)
        cls.ver = pd.read_csv(config.VERIFIED_FILE, index_col=0, parse_dates=True)

    def test_hw3_file_issues_are_exactly_the_disclosed_two(self):
        self.assertEqual(market.price_issues(self.raw[list(config.TICKERS)]), config.HW3_KNOWN_PRICE_ISSUES)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            market.load_market(config.HW3_DATA_FILE)           # 已揭露的問題不該再警告

    def test_verified_file_is_the_cleaner_output(self):
        pd.testing.assert_frame_equal(self.cleaner.clean(self.raw), self.ver, check_freq=False)

    def test_trading_days_drop_and_insert_exactly(self):
        expect = self.raw.index.drop(pd.to_datetime(self.cleaner.DROP)).append(pd.to_datetime(list(self.cleaner.INSERT))).sort_values()
        self.assertTrue(self.ver.index.equals(expect))

    def test_last_price_unchanged(self):
        np.testing.assert_array_equal(self.ver.iloc[-1].values, self.raw.iloc[-1].values)

    def test_only_listed_returns_changed(self):
        rv = self.ver.pct_change()
        rr = self.raw.drop(index=pd.to_datetime(self.cleaner.DROP)).pct_change()
        touched = {(pd.Timestamp(d), tk + ".TW") for d, tk in self.cleaner.FIX}
        for d in self.cleaner.INSERT:
            nxt = rv.index[rv.index > pd.Timestamp(d)][0]
            touched |= {(nxt, c) for c in rv.columns}
        common = rr.index.intersection(rv.index)[1:]
        for d in common:
            for c in rv.columns:
                if (d, c) not in touched:
                    self.assertAlmostEqual(rv.loc[d, c], rr.loc[d, c], places=12, msg=f"{d.date()} {c}")

    def test_fixed_and_inserted_returns_equal_official_closes(self):
        rv = self.ver.pct_change()
        for (d, tk), (prev, day) in self.cleaner.FIX.items():
            self.assertAlmostEqual(rv.loc[d, tk + ".TW"], day / prev - 1, places=12)
        for d, row in self.cleaner.INSERT.items():
            nxt = rv.index[rv.index > pd.Timestamp(d)][0]
            for tk, (prev, day, n) in row.items():
                self.assertAlmostEqual(rv.loc[d, tk + ".TW"], day / prev - 1, places=12)
                self.assertAlmostEqual(rv.loc[nxt, tk + ".TW"], n / day - 1, places=12)

if __name__ == "__main__":
    unittest.main()


class LatestPriceFile(unittest.TestCase):
    """全系統用的價格檔 = 已驗證檔（到 2026-09-30，原樣）＋ 證交所原始檔算出的含息報酬（更新價格.py 產生）"""
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("update_prices", config.CODE_DIR / "更新價格.py")
        cls.upd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.upd)
        cls.ver = pd.read_csv(config.VERIFIED_FILE, index_col=0, parse_dates=True)
        cls.lat = pd.read_csv(config.DATA_FILE, index_col=0, parse_dates=True)

    def test_verified_part_is_untouched(self):
        pd.testing.assert_frame_equal(self.lat.loc[: self.ver.index[-1]], self.ver[self.lat.columns], check_freq=False)

    def test_extends_past_verified_data(self):
        self.assertGreater(self.lat.index[-1], self.ver.index[-1])
        self.assertTrue(self.lat.index.is_monotonic_increasing and not self.lat.index.duplicated().any())

    def test_file_is_reproducible_from_raw_files(self):
        out, gap = self.upd.build(self.ver, ledger.official_closes(), ledger.dividends())
        self.assertLess(gap, self.upd.OVERLAP_TOL)
        pd.testing.assert_frame_equal(out, self.lat, check_freq=False, rtol=1e-12)

    def test_appended_returns_equal_official_closes_with_dividends(self):
        closes, divs = ledger.official_closes(), ledger.dividends()
        r = self.lat.pct_change().loc[self.lat.index > self.ver.index[-1]]
        for d in r.index:
            prev = closes.index[closes.index < d][-1]
            for c in r.columns:
                s = c.replace(".TW", "")
                expect = (closes.loc[d, s] + divs.get((d, s), 0.0)) / closes.loc[prev, s] - 1
                self.assertAlmostEqual(r.loc[d, c], expect, places=10, msg=f"{d.date()} {c}")
