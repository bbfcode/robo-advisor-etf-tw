"""
對照測試：作業一網頁用的 scoring.js 與 Python 版 profiling.py，在大量輸入下輸出必須完全相同。
做法：Python 產生測試輸入 → 丟給 Node 執行 scoring.js → 比對兩邊答案。
規則只要有一邊改了、另一邊沒同步，這裡就會失敗。沒有安裝 Node 時自動略過。
"""
import itertools
import json
import random
import shutil
import subprocess
import unittest

from robo_core import config, profiling

NODE_SCRIPT = r"""
const s = require(process.argv[1]);
const c = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const out = {
  need: c.growth.map(g => s.calcRiskNeed(g)),
  ability: c.ability.map(([h, l, r]) => s.calcRiskTakingAbility(h, l, r)),
  tol: c.tol.map(e => s.calcBehavioralTolerance({riskTolerance: e[0], riskPreference: e[1], riskPerception: e[2],
        riskComposure: e[3], investingExperience: e[4], financialKnowledge: e[5]})),
  over: c.over.map(([a, b]) => s.calcOverconfidence(a, b)),
  integ: c.integ.map(([n, a, t]) => { const r = s.integrateFinalType(n, a, t); return [r.finalVal, r.redFlag, r.lowToleranceWarning]; }),
};
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "沒有安裝 Node，略過對照測試")
class JsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rnd = random.Random(0)
        levels = ["LOW", "MODERATE", "HIGH"]
        cls.cases = {
            "growth": list(range(0, 101)) + [29.9, 30, 30.1, 70, 70.1],              # 含門檻邊界
            "ability": [[h, l, r] for h in ["short", "mid", "long"] for l in (False, True) for r in (False, True)],
            "tol": [[rnd.randint(1, 5) for _ in range(6)] for _ in range(3000)]
                   + [[1] * 6, [5] * 6, [2, 2, 2, 2, 2, 3], [4, 4, 4, 4, 3, 3], [4, 4, 4, 4, 4, 3]],   # 6、30、13/14、22/23 邊界
            "over": [[a, b] for a in range(1, 6) for b in (1, 3, 5)],
            "integ": [list(x) for x in itertools.product(levels, repeat=3)],          # 27 種組合全測
        }
        r = subprocess.run(["node", "-e", NODE_SCRIPT, str(config.SCORING_JS)], input=json.dumps(cls.cases),
                           capture_output=True, text=True, check=True)
        cls.js = json.loads(r.stdout)

    def test_risk_need(self):
        self.assertEqual(self.js["need"], [profiling.calc_risk_need(g) for g in self.cases["growth"]])

    def test_ability(self):
        self.assertEqual(self.js["ability"], [profiling.calc_risk_taking_ability(*c) for c in self.cases["ability"]])

    def test_tolerance(self):
        keys = ["risk_tol", "risk_pref", "perception", "composure", "exp_self", "fin_knowledge"]
        mine = [list(profiling.calc_behavioral_tolerance(dict(zip(keys, e)))) for e in self.cases["tol"]]
        theirs = [[t["total"], t["category"]] for t in self.js["tol"]]
        self.assertEqual(mine, theirs)

    def test_overconfidence(self):
        for (a, b), js in zip(self.cases["over"], self.js["over"]):
            self.assertAlmostEqual(profiling.calc_overconfidence(a, b), js, places=12)

    def test_integration_all_27(self):
        mine = [[v, red, low] for v, red, low in (profiling.integrate_final_type(*c) for c in self.cases["integ"])]
        self.assertEqual(mine, self.js["integ"])


if __name__ == "__main__":
    unittest.main()
