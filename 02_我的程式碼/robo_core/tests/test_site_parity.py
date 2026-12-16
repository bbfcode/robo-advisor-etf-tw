"""獨立網頁（site/）：瀏覽器的問卷計分＝Python；每一種可能的輪廓都有預先算好的資料，且和 service 層一致。"""
import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path

from robo_core import config, profiling

SITE = Path(__file__).resolve().parents[2] / "site"
NODE = shutil.which("node")


def random_answers(rng):
    a = {}
    for key, _, opts in profiling.QUESTIONS:
        a[key] = rng.randint(18, 80) if opts is None else rng.choice(opts)[1]
    return a


@unittest.skipIf(NODE is None, "沒有 Node，略過瀏覽器計分比對")
class SiteParity(unittest.TestCase):
    def test_browser_profile_equals_python(self):
        rng = random.Random(0)
        cases = list(profiling.SIM_INVESTORS.values()) + [random_answers(rng) for _ in range(300)]
        js = ("const P=require(process.argv[1]);const c=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "const b=JSON.parse(process.argv[2]);process.stdout.write(JSON.stringify(c.map(a=>P.profileInvestor(a,b))));")
        out = subprocess.run([NODE, "-e", js, str(SITE / "js" / "profile.js"), json.dumps({str(k): v for k, v in config.A_BANDS.items()})],
                             input=json.dumps(cases), capture_output=True, text=True, check=True).stdout
        for ans, got in zip(cases, json.loads(out)):
            want = profiling.profile_with_A(ans)
            for k in ("need", "ability", "tol_total", "tol_cat", "final", "type", "red_flag", "low_tol_warning", "overconfidence", "resource_ok"):
                self.assertEqual(got[k], want[k], (k, ans))
            self.assertAlmostEqual(got["A"], want["A"], places=12)
            self.assertTrue((SITE / "data" / "p" / f"{got['key']}.json").exists())


class SiteData(unittest.TestCase):
    def test_every_profile_exported_and_weights_sum_to_one(self):
        for final in (1, 2, 3):
            for tol in range(6, 31):
                d = json.loads((SITE / "data" / "p" / f"{final}-{tol}.json").read_text(encoding="utf-8"))
                self.assertAlmostEqual(d["A"], profiling.risk_aversion(final, tol), places=4)
                self.assertAlmostEqual(sum(d["weights"]), 1.0, places=5)
                self.assertGreater(len(d["trades"]), 0)

    @unittest.skipIf(NODE is None, "沒有 Node，略過")
    def test_browser_rp_allocation_equals_export(self):
        """配置分頁的滑桿公式（profile.js rpAllocation）＝ Python 匯出的 75 組配置與預期報酬、波動"""
        meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
        keys = [(f, t) for f in (1, 2, 3) for t in range(6, 31)]
        As = [json.loads((SITE / "data" / "p" / f"{f}-{t}.json").read_text(encoding="utf-8"))["A"] for f, t in keys]
        js = ("const P=require(process.argv[1]);const rp=JSON.parse(process.argv[2]);"
              "const A=JSON.parse(require('fs').readFileSync(0,'utf8'));process.stdout.write(JSON.stringify(A.map(a=>P.rpAllocation(rp,a))));")
        exact = [profiling.risk_aversion(f, t) for f, t in keys]
        out = json.loads(subprocess.run([NODE, "-e", js, str(SITE / "js" / "profile.js"), json.dumps(meta["rp"])],
                                        input=json.dumps(exact), capture_output=True, text=True, check=True).stdout)
        for (f, t), got in zip(keys, out):
            d = json.loads((SITE / "data" / "p" / f"{f}-{t}.json").read_text(encoding="utf-8"))
            for a, b in zip(got["weights"], d["weights"]):
                self.assertAlmostEqual(a, b, places=5, msg=(f, t))
            self.assertAlmostEqual(got["er"], d["expected_return"], places=5)
            self.assertAlmostEqual(got["vol"], d["expected_vol"], places=5)

    def test_scoring_js_is_the_homework_file(self):
        hw = Path(__file__).resolve().parents[2] / "作業一_投資人風險輪廓問卷" / "scoring.js"
        self.assertEqual((SITE / "js" / "scoring.js").read_bytes(), hw.read_bytes())


if __name__ == "__main__":
    unittest.main()


class SiteWeather(unittest.TestCase):
    """天氣區（ML 風險線）：k 用獨立的算法重算（逐元素展開 DRD，不呼叫 risk_scale），必須相同；不加槓桿"""
    def setUp(self):
        f = SITE / "data" / "ml.json"
        if not f.exists():
            self.skipTest("沒有 ML 結果，網頁不顯示天氣區")
        self.ml = json.loads(f.read_text(encoding="utf-8"))

    def test_k_recomputed_independently(self):
        import numpy as np
        from robo_core import market
        md = market.load_market()
        D = np.array([self.ml["forecast"][c] for c in config.SHORT])
        R = md.returns.iloc[-config.TRADING_DAYS:].corr().values
        for final, tol in ((1, 6), (2, 18), (3, 30)):
            d = json.loads((SITE / "data" / "p" / f"{final}-{tol}.json").read_text(encoding="utf-8"))
            w = np.array(d["weights"][:5])
            var_hat = sum(w[i] * w[j] * D[i] * D[j] * R[i, j] for i in range(5) for j in range(5))
            var_star = sum(w[i] * w[j] * md.Sigma[i, j] for i in range(5) for j in range(5))
            k = min(1.0, (var_star / var_hat) ** 0.5)
            self.assertAlmostEqual(d["weather_k"], k, places=4)

    def test_every_profile_has_k_without_leverage(self):
        for final in (1, 2, 3):
            for tol in range(6, 31):
                d = json.loads((SITE / "data" / "p" / f"{final}-{tol}.json").read_text(encoding="utf-8"))
                self.assertTrue(0 < d["weather_k"] <= 1)

    def test_forecast_month_follows_price_data(self):
        meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(self.ml["asof"], meta["price_asof"])
        self.assertFalse(self.ml["adopted"])          # 沒轉正：網頁文字寫的是「實驗展示」；轉正了要改文案，這個測試會提醒
