"""把市場資料（Σ、市場權重、歷史平均報酬）與預設觀點寫進 template.html，產生單檔互動頁。
資料與作業腳本同一來源（robo_core + etf_aum_snapshot.csv）；執行：python3 build.py"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from robo_core import config, market

OUT = config.PROJECT_DIR / "04_最終成品/作業四_BL模型/作業四_BL互動視覺化.html"
md = market.load_market()
aum = pd.read_csv(HERE.parent / "資料/etf_aum_snapshot.csv", encoding="utf-8-sig", dtype={"ETF": str}).set_index("ETF").loc[md.short]
w = aum["資產規模_億元_Yahoo"] / aum["資產規模_億元_Yahoo"].sum()
names = md.short
def prow(coef):
    return [coef.get(n, 0) for n in names]
views = [
    {"name": "0050 超額報酬只有 6%", "P": prow({"0050": 1}), "Q": 0.06, "conf": 0.5, "why": "台積電占比高；AI 投資放緩時 0050 可能低於市場隱含值"},
    {"name": "00757 比 0050 高 2%", "P": prow({"00757": 1, "0050": -1}), "Q": 0.02, "conf": 0.5, "why": "FANG+ 集中美國大型科技；示範相對觀點"},
    {"name": "00635U 黃金超額報酬 5%", "P": prow({"00635U": 1}), "Q": 0.05, "conf": 0.4, "why": "避險需求與央行購金的假想理由，信心較低"},
]
data = {"names": names, "Sigma": md.Sigma.tolist(), "w_mkt": w.tolist(), "mu": md.mu.tolist(), "rf": config.RF, "views": views}
html = (HERE / "template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, ensure_ascii=False))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print("已產生", OUT, f"({len(html) / 1024:.0f} KB)")
