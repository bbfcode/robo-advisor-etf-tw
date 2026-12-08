"""交易紀錄測試：不看程式實作，用「照紀錄重新持倉、用價格重新估值」獨立驗證紀錄和模擬一致。"""
import unittest

import numpy as np
import pandas as pd

from robo_core import rebalance
from robo_core.config import RF, TRADING_DAYS

COLS = ["0050", "0056", "00646", "00635U", "00757", "定存"]
W6 = np.array([0.25, 0.15, 0.0, 0.10, 0.10, 0.40])


def _prices(n=700, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-12-01", periods=n)
    r = rng.normal(0.0005, 0.012, (n, 5))
    return pd.DataFrame(50 * np.cumprod(1 + r, axis=0), index=idx, columns=[c + ".TW" for c in COLS[:5]])


def _run(policy, cost=0.0, band=0.05):
    P = _prices()
    R = P.pct_change().dropna()
    years = sorted(set(R.index.year) - {2020})
    T = pd.DataFrame([W6] * len(years), index=years, columns=COLS)
    res = rebalance.simulate(R, T, policy, band=band, cost=cost)
    return P, R, T, res, rebalance.trade_log(P, res, COLS, cost=cost)


class TradeLog(unittest.TestCase):
    def test_replaying_the_log_reproduces_portfolio_value(self):
        """零成本時：每個再平衡日，用紀錄累積的股數 × 當日價格 = 模擬的淨值（獨立估值，不共用 simulate 的權重）"""
        for pol in ("annual", "quarterly", "band"):
            P, R, T, res, log = _run(pol)
            nav = 1_000_000 * np.concatenate([[1.0], np.cumprod(1 + res["daily"].values)])
            px = P.rename(columns=lambda c: c.replace(".TW", ""))
            hold = {c: 0.0 for c in COLS}
            for date, g in log.groupby("日期", sort=True):
                d = pd.Timestamp(date)
                pos = px.index.get_loc(d)
                cash_px = (1 + RF / TRADING_DAYS) ** pos
                if hold["定存"] or any(hold[c] for c in COLS[:5]):                        # 非初始建倉：先估值
                    value = sum(hold[c] * px.loc[d, c] for c in COLS[:5]) + hold["定存"] * cash_px
                    t = res["daily"].index.get_loc(px.index[pos + 1])
                    self.assertAlmostEqual(value, nav[t], delta=1e-6 * nav[t], msg=f"{pol} {date}")
                for _, row in g.iterrows():
                    hold[row["標的"]] += row["股數"] if row["買賣"] == "買進" else -row["股數"]

    def test_buys_equal_sells_after_initial_build(self):
        _, _, _, _, log = _run("band")
        later = log[log["原因"] != "初始建倉"]
        for _, g in later.groupby("日期"):
            self.assertAlmostEqual(g.loc[g["買賣"] == "買進", "金額"].sum(), g.loc[g["買賣"] == "賣出", "金額"].sum(), places=4)

    def test_initial_build_matches_target_weights_and_has_no_fee(self):
        _, _, _, _, log = _run("annual", cost=0.003)
        init = log[log["原因"] == "初始建倉"]
        self.assertAlmostEqual(init["金額"].sum(), 1_000_000, places=4)
        self.assertEqual(init["手續費"].sum(), 0.0)
        for name, w in zip(COLS, W6):
            amt = init.loc[init["標的"] == name, "金額"].sum()
            self.assertAlmostEqual(amt / 1_000_000, w, places=9)

    def test_fees_equal_cost_times_traded_amount(self):
        _, _, _, _, log = _run("quarterly", cost=0.003)
        later = log[log["原因"] != "初始建倉"]
        np.testing.assert_allclose(later["手續費"], 0.003 * later["金額"])

    def test_number_of_trade_dates_matches_simulation(self):
        for pol in ("annual", "quarterly", "band"):
            _, _, _, res, log = _run(pol)
            self.assertEqual(log[log["原因"] != "初始建倉"]["日期"].nunique(), res["n_trades"])

    def test_trade_priced_at_previous_close_no_lookahead(self):
        """成交日的下一個交易日才是模擬的「第 t 天」；紀錄日期必須早於該事件發生的那天"""
        P, R, T, res, log = _run("annual")
        first_days = sorted({res["daily"].index[e["t"]] for e in res["events"]})
        log_days = sorted({pd.Timestamp(d) for d in log["日期"]})
        for fd, ld in zip(first_days, log_days):
            self.assertLess(ld, fd)

    def test_band_reason_mentions_drift(self):
        _, _, _, _, log = _run("band", band=0.02)
        self.assertTrue(log["原因"].str.contains("偏離").any())


if __name__ == "__main__":
    unittest.main()


class DriftAndTurnover(unittest.TestCase):
    def test_daily_policy_keeps_drift_to_one_day(self):
        _, _, _, res, _ = _run("daily")
        diff, _ = rebalance.drift_table(res)
        self.assertLess(diff.max().max(), 0.05)                               # 每天都拉回，再平衡前的偏離只有一天的漂移

    def test_relative_equals_absolute_over_target(self):
        _, _, _, res, _ = _run("band")
        diff, rel = rebalance.drift_table(res)
        np.testing.assert_allclose(rel["0050"], diff["0050"] / 0.25)
        self.assertTrue(rel["00646"].isna().all())                            # 目標 0% 的資產沒有相對偏離

    def test_band_policy_never_lets_drift_exceed_band_before_trading(self):
        """區間式：任何一天再平衡前若偏離 > 門檻就會被拉回，所以「下一天」的偏離不會是由前一天沒處理的超標造成"""
        _, _, _, res, _ = _run("band", band=0.03)
        diff, _ = rebalance.drift_table(res)
        over = diff.max(axis=1) > 0.03
        trade_days = res["turnover"] > 0
        self.assertTrue((over & ~trade_days).sum() == 0)                       # 超標的日子一定有交易（年初換目標也算）

    def test_turnover_summary_single_is_half_of_double(self):
        _, _, _, res, _ = _run("quarterly", cost=0.003)
        s = rebalance.turnover_summary(res, 0.003)
        self.assertAlmostEqual(s["單邊週轉率（年）"] * 2, s["雙邊週轉率（年）"])
        self.assertAlmostEqual(s["成本（bps，每年）"], 0.003 * s["雙邊週轉率（年）"] * 1e4)
