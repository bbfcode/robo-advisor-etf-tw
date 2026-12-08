"""互動視覺化（HTML 內的 JavaScript）和 Python 的 Black-Litterman 計算必須一致：用 Node 在沒有瀏覽器下執行頁面內的計算函式，逐項比對。沒有 node 時略過。"""
import json
import re
import shutil
import subprocess
import unittest

import numpy as np

from robo_core import black_litterman as bl
from robo_core import config

HTML = config.PROJECT_DIR / "04_最終成品/作業四_BL模型/作業四_BL互動視覺化.html"
RUNNER = r"""
const fs=require('fs');const html=fs.readFileSync(process.argv[1],'utf8');
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const m={exports:{}};new Function('module',code)(m);const {BL,DATA}=m.exports;
const cases=JSON.parse(process.argv[2]);const out=[];
for(const c of cases){
  const P=c.idx.map(k=>DATA.views[k].P), Q=c.idx.map(k=>c.Q[k]);
  const Pi=BL.implied(DATA.Sigma,DATA.w_mkt,c.delta);
  const Om=P.length?BL.omegaFrom(P,DATA.Sigma,c.tau,c.idx.map(k=>c.conf[k])):[];
  const mu=BL.posterior(DATA.Sigma,Pi,P,Q,Om,c.tau);
  out.push({Pi,mu,w:BL.weights(DATA.Sigma,mu,c.delta)});
}
console.log(JSON.stringify({views:DATA.views,out}));
"""


@unittest.skipIf(shutil.which("node") is None or not HTML.exists(), "沒有 node 或 HTML，略過")
class JsParity(unittest.TestCase):
    def test_js_matches_python(self):
        cases = [
            {"idx": [0, 1, 2], "Q": [0.06, 0.02, 0.05], "conf": [0.5, 0.5, 0.4], "delta": 2.5, "tau": 0.05},
            {"idx": [1], "Q": [0.06, 0.04, 0.05], "conf": [0.5, 0.9, 0.4], "delta": 1.5, "tau": 0.10},
            {"idx": [], "Q": [0, 0, 0], "conf": [0.5, 0.5, 0.5], "delta": 3.5, "tau": 0.01},
            {"idx": [0, 2], "Q": [-0.02, 0.0, 0.12], "conf": [0.95, 0.5, 0.05], "delta": 4.0, "tau": 0.2},
        ]
        r = subprocess.run(["node", "-e", RUNNER, str(HTML), json.dumps(cases)], capture_output=True, text=True, check=True)
        got = json.loads(r.stdout)
        from robo_core import market
        md = market.load_market(config.HW3_DATA_FILE)   # 已繳交的作業四網頁內嵌的是當時資料算出的 Σ
        wm = np.array(json.loads(HTML.read_text(encoding="utf-8").split("const DATA = ")[1].split(";\n")[0])["w_mkt"])
        for c, o in zip(cases, got["out"]):
            P = np.array([got["views"][k]["P"] for k in c["idx"]], float).reshape(len(c["idx"]), 5)
            Q = np.array([c["Q"][k] for k in c["idx"]])
            Pi = bl.implied_returns(md.Sigma, wm, c["delta"])
            if len(c["idx"]):
                Om = bl.omega_from_confidence(P, md.Sigma, c["tau"], [c["conf"][k] for k in c["idx"]])
                mu, _ = bl.posterior(md.Sigma, Pi, P, Q, Om, c["tau"])
            else:
                mu = Pi
            np.testing.assert_allclose(o["Pi"], Pi, atol=1e-10)
            np.testing.assert_allclose(o["mu"], mu, atol=1e-10)
            np.testing.assert_allclose(o["w"], bl.unconstrained_weights(md.Sigma, mu, c["delta"]), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
