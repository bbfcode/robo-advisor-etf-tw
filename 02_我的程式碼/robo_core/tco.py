"""
持有總成本（TCO）：一位客戶照建議持有這個組合，一年實際花掉多少錢。

    內扣費用   ETF 每天從淨值扣掉的經理費、保管費等（優化與加分項目/資料/ETF費用率.csv，附出處）。
               已經反映在 ETF 價格裡，所以回測報酬「已經扣過」：這裡只揭露金額，不再從報酬扣一次。
               用真實帳本每天各檔市值 × 費用率 ÷ 252 估算；費用率用最新一年（2025）套用整段期間。
    交易成本   真實帳本實際付出的手續費與證交稅（robo_core.ledger）。
    定存       0 費用。

結果以「元」與「占平均資產的 bps／年」表示（1 bps = 0.01%）。
"""
import pandas as pd

from . import config
from .config import TRADING_DAYS

EXPENSE_FILE = config.CODE_DIR / "優化與加分項目/資料/ETF費用率.csv"


def expense_ratios(path=EXPENSE_FILE):
    """{簡稱: 年費用率（小數）}，和完整表格（含資料性質與來源）"""
    t = pd.read_csv(path, dtype={"簡稱": str})
    t["年費用率"] = t["合計"].str.rstrip("%").astype(float) / 100
    return dict(zip(t["簡稱"], t["年費用率"])), t


def summarize(book, ratios=None):
    """book：ledger.run() 的輸出。回傳一列 dict。"""
    ratios = expense_ratios()[0] if ratios is None else ratios
    d = book["daily"]
    years = len(d) / TRADING_DAYS
    avg = float(d["淨值"].mean())
    internal = {s: float((d[f"{s}_市值"] * r).sum() / TRADING_DAYS) for s, r in ratios.items() if f"{s}_市值" in d}
    tr = book["trades"]
    fee, tax = float(tr["手續費"].sum()), float(tr["交易稅"].sum())
    bps = lambda x: x / avg / years * 1e4
    tot_int = sum(internal.values())
    return {"期間（年）": years, "平均資產（元）": avg,
            "內扣費用（元）": tot_int, "內扣費用（bps／年）": bps(tot_int),
            **{f"內扣_{s}（元）": v for s, v in internal.items()},
            "手續費（元）": fee, "交易稅（元）": tax, "交易成本（bps／年）": bps(fee + tax),
            "持有總成本（元）": tot_int + fee + tax, "持有總成本（bps／年）": bps(tot_int + fee + tax),
            "每年每 100 萬約（元）": bps(tot_int + fee + tax) * 100}

