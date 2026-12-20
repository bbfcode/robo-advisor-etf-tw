"""服務層（儀表板的計算）與稽核的測試：確保儀表板顯示的數字等於前面各模組已驗證過的結果。"""
import copy
import datetime as dt
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from robo_core import analytics, audit, config, market, profiling, service

# 已發表的 CSV 是在 macOS 25 算的。換作業系統或系統升級時，數學函式庫（Accelerate、OpenBLAS）的捨入不同，
# 最佳化收斂的最後幾位會變（實測：GitHub 的 Linux 差約 3e-9、macOS 27 差約 4e-9）。所以和已發表結果比到小數第 7 位，
# 仍遠細於報告顯示的精度；同一台電腦重跑必須逐位元相同，由 test_run_backtest 另外檢查。
PLACES = 7

TODAY = dt.date(2026, 11, 6)
INV = profiling.SIM_INVESTORS


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market()
        cls.recs = {fn.split("（")[0]: service.build(a, md=cls.md, today=TODAY) for fn, a in INV.items()}
        cls._hw3 = None

    @classmethod
    def hw3_recs(cls):
        """用作業三當時的原始價格檔重算（只給「和已發表 CSV 比對」的測試用）"""
        if cls._hw3 is None:
            md = market.load_market(config.HW3_DATA_FILE)
            # 已發表的 CSV 是方案 D 當預設時算的（2026-12-16 前），所以這裡明確用方案 D 重算
            cls._hw3 = {fn.split("（")[0]: service.build(a, "D", md=md, today=TODAY) for fn, a in INV.items()}
        return cls._hw3

    def test_matches_published_estimation_results(self):
        """樣本外績效要和『估計改進比較』腳本已發表的 CSV 完全一致（儀表板不能顯示不同的數字）。
        已發表的 CSV 是用作業三當時的原始價格檔算的，所以這裡也用同一份資料重算（同樣的輸入 → 同樣的輸出）。"""
        saved = pd.read_csv(config.BONUS_OUT / "est_compare_metrics.csv", encoding="utf-8-sig")
        key = {"S": "A 基準（樣本平均）", "D": "D 收縮＋限換手 30%（預先決定）", "E": "E 只看風險（完全收縮）"}
        for nm, rec in self.hw3_recs().items():
            for _, r in rec["oos"][rec["oos"]["方案"].isin(list(key))].iterrows():   # 風險平價是之後加的，不在已發表的表裡
                s = saved[(saved["投資人"] == nm) & (saved["方案"] == key[r["方案"]])].iloc[0]
                self.assertAlmostEqual(r["Sharpe"], s["Sharpe"], places=PLACES, msg=f"{nm} {r['方案']}")
                self.assertAlmostEqual(r["年化報酬"], s["年化報酬"], places=PLACES)

    def test_stress_matches_published_csv(self):
        saved = pd.read_csv(config.BONUS_OUT / "stress_historical.csv", encoding="utf-8-sig")
        for nm, rec in self.hw3_recs().items():
            for _, r in rec["stress"]["hist"].iterrows():
                s = saved[(saved["投資人"] == nm) & (saved["窗口"] == r["窗口"])].iloc[0]
                self.assertAlmostEqual(r["報酬"], s["報酬"], places=PLACES)

    def test_weights_valid_and_flags(self):
        for nm, rec in self.recs.items():
            w6 = rec["alloc"]["w6"]
            self.assertAlmostEqual(w6.sum(), 1.0, places=9)
            self.assertTrue((w6 >= -1e-9).all() and (w6[:-1] <= config.WEIGHT_CAP + 1e-6).all())
        self.assertTrue(self.recs["張小姐"]["profile"]["red_flag"])          # 紅燈案例
        lights = {x["項目"]: x["燈號"] for x in self.recs["張小姐"]["lights"]}
        self.assertEqual(lights["問卷一致性"], "紅")
        self.assertEqual(self.recs["張小姐"]["overall"], "紅")

    def test_lin_tsmc_light(self):
        l = {x["項目"]: x for x in self.recs["林同學"]["lights"]}
        self.assertEqual(l["單一股票集中度"]["燈號"], "黃")                    # 風險平價：台積電約 10.6%（> 10% 黃）
        self.assertIn("台積電", l["單一股票集中度"]["數值"])
        d = service.build(INV["林同學（22 歲，大學生）"], "D", md=self.md, today=TODAY, with_oos=False)
        pct = lambda rec: float({x["項目"]: x for x in rec["lights"]}["單一股票集中度"]["數值"].split()[-1].rstrip("%"))
        self.assertGreater(pct(d), pct(self.recs["林同學"]) + 5)            # 原本的方案 D 台積電明顯更集中（資料到 9/30 時 23.5%）

    def test_data_freshness_uses_today(self):
        di = self.recs["王阿姨"]["data_info"]
        oldest = min(self.md.returns.index[-1].date(), analytics.holdings_dates()[0])   # 價格與持股快照中較舊的那個
        self.assertEqual(di["age_days"], (TODAY - oldest).days)
        far = service.build(INV["王阿姨（58 歲，準備退休）"], md=self.md, today=dt.date(2027, 6, 1), with_oos=False)
        self.assertEqual({x["項目"]: x["燈號"] for x in far["lights"]}["資料新鮮度"], "紅")

    def test_methods_differ_as_expected(self):
        a = INV["林同學（22 歲，大學生）"]
        d = service.build(a, "D", md=self.md, today=TODAY, with_oos=False)["alloc"]["w6"]
        s = service.build(a, "S", md=self.md, today=TODAY, with_oos=False)["alloc"]["w6"]
        self.assertGreater(abs(d - s).max(), 0.05)                           # 收縮真的改變了配置
        self.assertAlmostEqual(s[2], 0.0, places=6)                          # 樣本平均：00646 為 0（作業三結論）

    def test_change_answers_change_result(self):
        a = copy.deepcopy(INV["陳先生（35 歲，上班族）"])
        base = service.build(a, md=self.md, today=TODAY, with_oos=False)
        a["risk_tol"], a["risk_pref"], a["composure"], a["perception"] = 1, 1, 1, 1      # 變保守
        cons = service.build(a, md=self.md, today=TODAY, with_oos=False)
        self.assertGreater(cons["profile"]["A"], base["profile"]["A"])
        self.assertGreater(cons["alloc"]["w6"][-1], base["alloc"]["w6"][-1])              # 定存變多


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = market.load_market()
        cls.ans = INV["陳先生（35 歲，上班族）"]
        cls.rec = service.build(cls.ans, md=cls.md, today=TODAY, with_oos=False)
        cls.record = audit.make_record(cls.ans, cls.rec, now=dt.datetime(2026, 11, 6, 12, 0, 0), commit="testcommit")

    def test_record_contains_required_fields(self):
        for k in ("時間", "模型版本", "資料", "參數", "輸入", "輸出", "結果指紋"):
            self.assertIn(k, self.record)
        self.assertEqual(len(self.record["資料"]["價格檔指紋"]), 64)

    def test_verify_reproducible(self):
        v = audit.verify(self.record, self.md)
        self.assertTrue(v["資料未變"] and v["結果可重現"], v)
        self.assertLess(v["最大權重差"], 1e-9)

    def test_verify_detects_tampering(self):
        bad = copy.deepcopy(self.record)
        bad["輸出"]["權重"]["0050"] += 0.05                                   # 有人偷改紀錄裡的權重
        v = audit.verify(bad, self.md)
        self.assertFalse(v["結果可重現"])
        self.assertIn("警告", v["說明"])                                       # 資料沒變卻不同 → 警告

    def test_verify_detects_data_change(self):
        bad = copy.deepcopy(self.record)
        bad["資料"]["價格檔指紋"] = "0" * 64
        bad["輸出"]["權重"]["0050"] += 0.05
        v = audit.verify(bad, self.md)
        self.assertFalse(v["資料未變"])
        self.assertIn("資料檔已經變了", v["說明"])

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = audit.save(self.record, Path(d))
            self.assertTrue(path.exists())
            back = audit.load(path)
            self.assertEqual(back["結果指紋"], self.record["結果指紋"])
            self.assertTrue(audit.verify(back, self.md)["結果可重現"])

    def test_fingerprint_stable_and_sensitive(self):
        again = audit.make_record(self.ans, self.rec, now=dt.datetime(2026, 11, 6, 13, 0, 0), commit="x")
        self.assertEqual(again["結果指紋"], self.record["結果指紋"])           # 同樣結果、不同時間 → 指紋相同
        other = service.build(INV["王阿姨（58 歲，準備退休）"], md=self.md, today=TODAY, with_oos=False)
        self.assertNotEqual(audit.make_record(INV["王阿姨（58 歲，準備退休）"], other, commit="x")["結果指紋"], self.record["結果指紋"])


if __name__ == "__main__":
    unittest.main()
