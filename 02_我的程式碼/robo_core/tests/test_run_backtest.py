"""
一鍵重現腳本 run_backtest.py：
  - 同一設定連跑兩次，輸出逐位元相同（老師：現場重跑數字不能差太多；這裡要求完全相同）
  - 輸出的交易紀錄 = 服務層直接算出的交易紀錄（腳本只寫檔，不另外算）
  - manifest 的價格檔指紋 = 實際資料檔的 SHA-256，且不含執行時間
  - check() 抓得到被改過或缺少的檔案（變異檢查：比對機制本身要能失敗）
  - compare() 只放過捨入差距（換電腦時），真的改動一定抓到
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import run_backtest
from robo_core import ledger, config, market, profiling, rebalance, service


class RunBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.a, cls.b = base / "a", base / "b"
        run_backtest.run(run_backtest.parse_args(["--out", str(cls.a)]))
        run_backtest.run(run_backtest.parse_args(["--out", str(cls.b)]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_two_runs_bitwise_identical(self):
        self.assertEqual(run_backtest.check(self.a, self.b), [])
        self.assertEqual((self.a / "SHA256SUMS.txt").read_bytes(), (self.b / "SHA256SUMS.txt").read_bytes())

    def test_other_reports_in_same_folder_do_not_break_check(self):
        extra = self.b / "ML兩條線"
        extra.mkdir(exist_ok=True)
        (extra / "x.csv").write_text("1")
        try:
            self.assertEqual(run_backtest.check(self.a, self.b), [])
        finally:
            (extra / "x.csv").unlink(); extra.rmdir()

    def test_every_client_has_outputs(self):
        for full in profiling.SIM_INVESTORS:
            d = self.a / run_backtest.short_name(full)
            for f in ("配置.csv", "樣本外績效.csv", "每年目標權重.csv", "再平衡策略比較.csv", "交易紀錄.csv", "週轉率.csv", "帳本每日.csv", "帳本對帳.csv", "持有總成本.csv", "再平衡政策.csv", "再平衡淨效益.csv"):
                self.assertTrue((d / f).exists(), d / f)

    def test_trade_log_equals_service_layer(self):
        full = list(profiling.SIM_INVESTORS)[0]
        md = market.load_market()
        rec = service.build(profiling.SIM_INVESTORS[full], config.DEFAULT_METHOD, md=md,
                            today=pd.Timestamp(run_backtest.TODAY).date())
        sim = rebalance.simulate(md.returns, rec["targets"], "band", band=0.05, cost=0.001)
        expect = ledger.run(sim, list(rec["targets"].columns))["trades"]
        got = pd.read_csv(self.a / run_backtest.short_name(full) / "交易紀錄.csv", encoding="utf-8-sig", dtype={"標的": str})
        self.assertEqual(len(got), len(expect))
        self.assertEqual(list(got["標的"]), list(expect["標的"]))
        self.assertEqual(list(got["股數"]), list(expect["股數"]))               # 整數股
        for col in ("成交價", "金額", "手續費", "交易稅"):
            pd.testing.assert_series_equal(got[col], expect[col], rtol=1e-9, check_names=False, check_dtype=False)

    def test_manifest_fingerprint_and_no_timestamp(self):
        m = json.loads((self.a / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["資料"]["價格檔SHA256"], hashlib.sha256(config.DATA_FILE.read_bytes()).hexdigest())
        self.assertNotIn("時間", json.dumps(m, ensure_ascii=False))

    def test_check_detects_changed_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "c"
            run_backtest.run(run_backtest.parse_args(["--out", str(c)]))
            f = c / "摘要.csv"
            f.write_text(f.read_text(encoding="utf-8-sig").replace("0.", "0.9", 1), encoding="utf-8-sig")
            (c / "manifest.json").rename(c / "manifest.bak")        # 缺一個檔、多一個檔（不刪檔，改名就好）
            self.assertEqual(run_backtest.check(c, self.a), ["manifest.bak", "manifest.json", "摘要.csv"])


    def test_compare_tolerates_rounding_but_not_real_changes(self):
        """換電腦時數學函式庫的捨入差距（相對 1e-9）算相同；改掉一個數字（0. → 0.9）一定要抓到"""
        import shutil
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "c"
            shutil.copytree(self.a, c)
            f = c / run_backtest.short_name(list(profiling.SIM_INVESTORS)[0]) / "樣本外績效.csv"
            df = pd.read_csv(f, encoding="utf-8-sig")
            df["Sharpe"] = df["Sharpe"] * (1 + 1e-9)
            df.to_csv(f, index=False, encoding="utf-8-sig")
            bad, close = run_backtest.compare(c, self.a)
            self.assertEqual(bad, [])
            self.assertEqual(list(close), [f.relative_to(c).as_posix()])
            self.assertLess(close[f.relative_to(c).as_posix()], 1e-8)
            df["Sharpe"] = df["Sharpe"] + 0.01
            df.to_csv(f, index=False, encoding="utf-8-sig")
            self.assertEqual(run_backtest.compare(c, self.a)[0], [f.relative_to(c).as_posix()])
            t = c / run_backtest.short_name(list(profiling.SIM_INVESTORS)[0]) / "交易紀錄.csv"
            g = pd.read_csv(t, encoding="utf-8-sig", dtype={"標的": str})
            g.loc[0, "標的"] = "0056"                                     # 文字欄不同：不是捨入
            g.to_csv(t, index=False, encoding="utf-8-sig")
            self.assertIn(t.relative_to(c).as_posix(), run_backtest.compare(c, self.a)[0])

    def test_git_commit_alone_does_not_break_check(self):
        """沒有 git 的資料夾（例如從公開 repo 下載的 zip）commit 是 null；只差這一欄仍算相同，其他欄位改了就要抓到"""
        import json, shutil
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / "c"
            shutil.copytree(self.a, c)
            f = c / "manifest.json"
            m = json.loads(f.read_text(encoding="utf-8"))
            m[run_backtest.GIT_KEY] = None
            f.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(run_backtest.check(c, self.a), [])
            m["參數"]["單邊成本"] = 0.002
            f.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(run_backtest.check(c, self.a), ["manifest.json"])

if __name__ == "__main__":
    unittest.main()
