"""獨立網頁（site/）：瀏覽器的問卷計分＝Python；每一種可能的輪廓都有預先算好的資料，且和 service 層一致。"""
import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path

import pandas as pd

from robo_core import config, ledger, market, profiling, rebalance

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


    @unittest.skipIf(NODE is None, "沒有 Node，略過")
    def test_browser_monthly_orders_equals_python(self):
        """每月投入分頁的下單股數（profile.js monthlyOrders）＝ rebalance.cashflow_orders，隨機 300 組持股、目標、金額、價格"""
        rng = random.Random(1)
        cases = []
        for k in range(300):
            tg = [rng.random() for _ in range(6)]
            if k % 3 == 0:
                tg[5] = 0.0
            tg = [x / sum(tg) for x in tg]
            vals = [0.0] * 6 if k % 5 == 0 else [rng.uniform(0, 300000) for _ in range(6)]
            cases.append([vals, tg, rng.choice([1000, 3000, 5000, 10000, 30000, 100000, rng.uniform(500, 200000)]),
                          [round(rng.uniform(15, 250), 2) for _ in range(5)]])
        js = ("const P=require(process.argv[1]);const c=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "process.stdout.write(JSON.stringify(c.map(x=>P.monthlyOrders(x[0],x[1],x[2],x[3],%r,%r))));" % (ledger.FEE_RATE, ledger.FEE_MIN))
        out = json.loads(subprocess.run([NODE, "-e", js, str(SITE / "js" / "profile.js")], input=json.dumps(cases),
                                        capture_output=True, text=True, check=True).stdout)
        for (vals, tg, amt, px), got in zip(cases, out):
            want = rebalance.cashflow_orders(vals, tg, amt, px, ledger.FEE_RATE, ledger.FEE_MIN)
            self.assertEqual(got["shares"], want["shares"], (vals, tg, amt, px))
            self.assertAlmostEqual(got["to_cash"], want["to_cash"], places=6)
            self.assertAlmostEqual(got["from_cash"], want["from_cash"], places=6)
            self.assertAlmostEqual(got["max_drift"], want["max_drift"], places=9)


class MonthlyOrders(unittest.TestCase):
    def test_never_sells_never_overspends_and_fills_the_gap(self):
        rng = random.Random(2)
        for _ in range(300):
            tg = [rng.random() for _ in range(6)]
            tg = [x / sum(tg) for x in tg]
            vals = [rng.uniform(0, 200000) for _ in range(6)]
            px = [rng.uniform(15, 250) for _ in range(5)]
            amt = rng.uniform(1000, 100000)
            o = rebalance.cashflow_orders(vals, tg, amt, px)
            self.assertTrue(all(n >= 0 for n in o["shares"]))                      # 不賣
            self.assertGreaterEqual(o["to_cash"], -1e-9)                            # 不超支
            self.assertAlmostEqual(sum(o["cost"]) + o["to_cash"], amt + o["from_cash"], places=6)   # 每一塊錢都有去處
            self.assertAlmostEqual(sum(o["after"]), sum(vals) + amt - sum(o["fee"]), places=4)   # 只少了手續費
            before = max(abs(v / sum(vals) - t) for v, t in zip(vals, tg))
            self.assertLessEqual(o["max_drift"], before + 0.01)                     # 新錢不會讓偏離變大（整數股的零頭除外）


class SiteOneDate(unittest.TestCase):
    """網頁所有數字都算到同一天：價格資料的最後一天（不再有另外接上的「最新價格」層）"""
    def test_everything_ends_on_the_last_price_day(self):
        meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
        last = str(market.load_market().returns.index[-1].date())
        self.assertEqual(meta["price_asof"], last)
        self.assertEqual(meta["oos_period"][1], last)
        self.assertEqual(meta["volmon"]["dates"][-1], last)
        for c in config.SHORT:
            self.assertEqual(meta["prices"][c][0], last)
        for key in ("1-6", "2-18", "3-30"):
            d = json.loads((SITE / "data" / "p" / f"{key}.json").read_text(encoding="utf-8"))
            self.assertEqual(d["nav"][-1][0], last)
            self.assertEqual(d["hold"]["date"], last)

    def test_no_separate_live_layer(self):
        """網頁不再讀「最新價格」層（舊的 live.json）"""
        for f in ("app.js", "help.js"):
            self.assertNotIn("live", (SITE / "js" / f).read_text(encoding="utf-8").replace("delivery", ""))


class SiteExtras(unittest.TestCase):
    def test_hold_matches_ledger_nav(self):
        """p/*.json 的 hold：帳本最後一天 股數 × 收盤價 ＋ 定存 ＝ 淨值"""
        meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
        for key in ("1-6", "2-18", "3-30"):
            d = json.loads((SITE / "data" / "p" / f"{key}.json").read_text(encoding="utf-8"))
            h = d["hold"]
            self.assertEqual(h["date"], meta["price_asof"])
            v = sum(n * meta["prices"][c][1] for n, c in zip(h["shares"], config.SHORT)) + h["cash"]
            self.assertAlmostEqual(v, h["nav"], delta=1.0)
            self.assertAlmostEqual(h["nav"], d["nav"][-1][1], delta=1.0)

    def test_ml_card_follows_verdict(self):
        meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
        v = json.loads((config.FINAL_OUT / "ML兩條線" / "轉正判定.json").read_text())
        for line in ("報酬線", "風險線"):
            self.assertEqual(meta["ml"][line]["adopted"], v[line]["轉正"])
            self.assertEqual(meta["ml"][line]["adopted"], all(meta["ml"][line]["cond"]))
        # 網頁「加進來會更好嗎」的表：和 ml_vs_now.py 的輸出一致，而且「四位都比較少」這句話是真的
        t = pd.read_csv(config.FINAL_OUT / "ML兩條線" / "和現在的方法比.csv", encoding="utf-8-sig").set_index(["客戶", "做法"])
        self.assertEqual(len(meta["ml"]["now"]["rows"]), 4)
        for c, x in meta["ml"]["now"]["rows"]:
            for k, n in (("now", "現在的方法"), ("brake", "加上踩煞車"), ("tilt", "加上挑強弱")):
                self.assertEqual(x[k][0], t.loc[(c, n), "100萬變成"])
                self.assertAlmostEqual(x[k][1], t.loc[(c, n), "Sharpe"], places=3)
            for k in ("brake", "tilt"):
                self.assertLess(x[k][0], x["now"][0])
                self.assertLess(x[k][1], x["now"][1])


HELP_JS = r"""
const fs = require('fs'), path = require('path');
const site = process.argv[1], keys = JSON.parse(process.argv[2]);
require(path.join(site, 'js', 'help.js'));
const meta = JSON.parse(fs.readFileSync(path.join(site, 'data', 'meta.json'), 'utf8'));
const pct = (x, d = 1, sign = false) => (sign && x > 0 ? '+' : '') + (x * 100).toFixed(d) + '%';
const out = {};
for (const a of meta.advisor) {
  const d = JSON.parse(fs.readFileSync(path.join(site, 'data', 'p', a.key + '.json'), 'utf8'));
  const ctx = { d, meta, prof: { type: a.type, final: Number(a.key[0]), tol_total: Number(a.key.slice(2)) }, applied: null,
    NAME: Object.fromEntries(meta.assets.map(x => [x.code, x.name])), CODES: meta.assets.slice(0, 5).map(x => x.code),
    pct, ppt: (x, d = 1) => (x * 100).toFixed(d), money: x => String(Math.round(x)), ymd: s => s, md: s => s,
    NOW: meta.price_asof, stockOf: d => 1 - d.weights[5],
    curTarget: d => d.targets[Object.keys(d.targets).sort().at(-1)], short: n => n, who: a.name };
  const H = globalThis.buildHelp(ctx);
  const need = keys.concat(['l-問卷一致性'], d.lights.map(l => 'l-' + l.項目));
  out[a.key] = { missing: need.filter(k => !H[k]), bad: [] };
  for (const [k, f] of Object.entries(H)) {
    try { const h = f(); if (!h.t || !h.one || !(h.how || h.why)) out[a.key].bad.push(k); if (/undefined|NaN/.test(JSON.stringify(h))) out[a.key].bad.push(k + '（undefined/NaN）'); }
    catch (e) { out[a.key].bad.push(k + '：' + e.message); }
  }
}
console.log(JSON.stringify(out));
"""


@unittest.skipIf(NODE is None, "沒有 Node，略過說明視窗檢查")
class SiteHelp(unittest.TestCase):
    def test_every_info_button_has_an_explanation(self):
        """網頁上每個「?」都有說明，而且四位示範客戶點開都算得出來（沒有 undefined、NaN 或錯誤）"""
        import re
        html = (SITE / "index.html").read_text(encoding="utf-8")
        js = (SITE / "js" / "app.js").read_text(encoding="utf-8")
        keys = sorted(k for k in set(re.findall(r'data-h="([^"$]+)"', html)) | set(re.findall(r"I\('([^']+)'", js))
                      if not k.endswith("-"))   # 'l-' + 燈號名稱 由下面的 d.lights 補上
        self.assertGreater(len(keys), 30)
        out = json.loads(subprocess.run([NODE, "-e", HELP_JS, str(SITE), json.dumps(keys)],
                                        capture_output=True, text=True, check=True).stdout)
        for key, r in out.items():
            self.assertEqual(r["missing"], [], key)
            self.assertEqual(r["bad"], [], key)


if __name__ == "__main__":
    unittest.main()
