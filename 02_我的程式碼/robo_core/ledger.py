"""
真實帳本：把回測的再平衡決策，用「真的下得了單」的方式執行一次。

權重式回測（rebalance.simulate）用調整後價格、可以買 0.37 股，適合比較策略；但交易紀錄要回答
「哪一天、買哪一檔、什麼價格、幾股、付多少錢」（助教 2026-12-02 公告），所以這裡另外記一本帳：

    價格     證交所官方收盤價（未調整；優化與加分項目/資料/證交所原始/）
    股數     整數股（零股；2020-10-26 起盤中可交易零股，本回測從 2020-12-31 開始）
    手續費   成交金額 × 0.1425%（證券商法定上限），無條件捨去到元，最低 1 元（零股常見最低收費；各券商不同）
    交易稅   賣出 ETF 成交金額 × 0.1%（證券交易稅條例第 2 條第 2 款，無條件捨去到元）
    股利     除息日依前一日收盤後持有股數入帳為現金（簡化：實際約一個月後發放），放進定存部位，下次再平衡才投入
    分割     0050 於 2025-06-18 一拆四恢復交易（2025-06-11～06-17 停止交易），持股 × 4
    定存     現金與定存部位每個交易日以 rf ÷ 252 計息（和權重式回測相同）
    時點     和 rebalance.trade_log 相同：第 t 天的再平衡事件在第 t−1 天收盤成交（沒有偷看第 t 天）
    下單     先賣後買；錢不夠時減少最後一筆買進的股數；停止交易的標的當天不交易

帳本的淨值和權重式回測的淨值會有小差距（整數股、實際費用、股利晚投入），差距本身就是 TCO 的一部分，
由 reconcile() 報告。
"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .config import RF, TRADING_DAYS

RAW_DIR = config.CODE_DIR / "優化與加分項目/資料/證交所原始"
FEE_RATE = 0.001425
FEE_MIN = 1.0
TAX_ETF = 0.001
SPLITS = {(pd.Timestamp("2025-06-18"), "0050"): 4}     # 0050 一拆四（188.65 ÷ 4 = 47.16；2025-06-18 收 47.57）


def _roc(s):
    y, m, d = map(int, re.findall(r"\d+", s)[:3])
    return pd.Timestamp(y + 1911, m, d)


def official_closes(short=config.SHORT, raw=RAW_DIR):
    """證交所 STOCK_DAY 每日收盤價（未調整），欄位 = 5 檔簡稱；沒有成交的日子為 NaN"""
    out = {}
    for s in short:
        px = {}
        for f in sorted(Path(raw).glob(f"{s}_*.json")):
            for r in json.loads(f.read_text()).get("data", []):
                try:
                    px[_roc(r[0])] = float(r[6].replace(",", ""))
                except ValueError:
                    pass
        out[s] = pd.Series(px)
    return pd.DataFrame(out).sort_index()


def dividends(short=config.SHORT, raw=RAW_DIR):
    """證交所 TWT49U：{(除息日, 簡稱): 每股現金股利}"""
    out = {}
    for f in sorted(Path(raw).glob("twt49u_*.json")):
        d = json.loads(f.read_text())
        col = {k: i for i, k in enumerate(d["fields"])}
        for r in d["data"]:
            s = str(r[col["股票代號"]]).strip()
            if s in short:
                assert str(r[col["權/息"]]).strip() == "息"
                out[(_roc(r[col["資料日期"]]), s)] = float(str(r[col["權值+息值"]]).replace(",", ""))
    return out


def fee(amount):
    return max(FEE_MIN, math.floor(amount * FEE_RATE)) if amount > 0 else 0.0


def tax(amount):
    return float(math.floor(amount * TAX_ETF))


def run(result, columns, closes=None, divs=None, nav0=1_000_000.0, rf=RF):
    """
    result：rebalance.simulate() 的輸出（用它的 events 決定哪天換成什麼目標）；columns：5 檔簡稱 + 定存。
    回傳 dict：trades（交易紀錄）、daily（每日淨值、現金、各檔股數與市值）、skipped（因停止交易沒做的單）
    """
    closes = official_closes() if closes is None else closes
    divs = dividends() if divs is None else divs
    names = list(columns[:-1])
    sim_days = result["daily"].index
    cal = closes.index.union(sim_days)
    first_trade = cal[cal.get_loc(sim_days[0]) - 1]
    days = cal[(cal >= first_trade) & (cal <= sim_days[-1])]
    px_ff = closes.reindex(days).ffill()[names]
    trade_on = {}
    for e in result["events"]:
        d = cal[cal.get_loc(sim_days[e["t"]]) - 1]
        trade_on[d] = e
    shares = np.zeros(len(names), dtype=np.int64)
    cash = 0.0
    trades, daily, skipped = [], [], []
    for i, d in enumerate(days):
        if i == 0:
            cash = nav0
        else:
            cash *= 1 + rf / TRADING_DAYS
        for j, s in enumerate(names):
            if (d, s) in SPLITS:
                shares[j] *= SPLITS[(d, s)]
            if (d, s) in divs and shares[j] > 0:
                amt = shares[j] * divs[(d, s)]
                cash += amt
                trades.append(dict(日期=d, 標的=s, 買賣="股利", 成交價=divs[(d, s)], 股數=int(shares[j]), 金額=amt,
                                   手續費=0.0, 交易稅=0.0, 原因="除息，現金股利入帳"))
        p = px_ff.loc[d].values
        if d in trade_on:
            e = trade_on[d]
            tradable = ~np.isnan(closes.reindex([d])[names].values[0])
            nav = cash + float(shares @ p)
            want = np.floor(np.asarray(e.get("goal", e["target"])[:-1]) * nav / p).astype(np.int64)   # goal：實際要調到的權重（回到邊界時不等於目標）
            delta = np.where(tradable, want - shares, 0)
            for j in np.where(~tradable & (want != shares))[0]:
                skipped.append(dict(日期=d, 標的=names[j], 原因="停止交易，未成交"))
            for j in np.argsort(delta):                       # 先賣（delta < 0）後買
                q = int(delta[j])
                if q == 0:
                    continue
                if q < 0:
                    amt = -q * p[j]
                    f, t_ = fee(amt), tax(amt)
                    cash += amt - f - t_
                    shares[j] += q
                    trades.append(dict(日期=d, 標的=names[j], 買賣="賣出", 成交價=p[j], 股數=-q, 金額=amt,
                                       手續費=f, 交易稅=t_, 原因=e["reason"]))
                else:
                    while q > 0 and q * p[j] + fee(q * p[j]) > cash + 1e-9:   # 錢不夠就少買
                        q -= 1
                    if q == 0:
                        continue
                    amt = q * p[j]
                    f = fee(amt)
                    cash -= amt + f
                    shares[j] += q
                    trades.append(dict(日期=d, 標的=names[j], 買賣="買進", 成交價=p[j], 股數=q, 金額=amt,
                                       手續費=f, 交易稅=0.0, 原因=e["reason"]))
        assert cash > -1e-6 and (shares >= 0).all()
        daily.append(dict(日期=d, 淨值=cash + float(shares @ p), 現金與定存=cash,
                          **{f"{s}_股數": int(shares[j]) for j, s in enumerate(names)},
                          **{f"{s}_市值": float(shares[j] * p[j]) for j, s in enumerate(names)}))
    tr = pd.DataFrame(trades, columns=["日期", "標的", "買賣", "成交價", "股數", "金額", "手續費", "交易稅", "原因"])
    tr["日期"] = pd.to_datetime(tr["日期"]).dt.date.astype(str)
    return dict(trades=tr, daily=pd.DataFrame(daily).set_index("日期"), skipped=pd.DataFrame(skipped))


def reconcile(book, result, nav0=1_000_000.0):
    """帳本 vs 權重式回測：期末淨值、年化報酬差、日報酬相關、實際交易成本"""
    led = book["daily"]["淨值"]
    sim = nav0 * (1 + result["daily"]).cumprod()
    common = sim.index.intersection(led.index)
    led, sim = led.loc[common], sim.loc[common]
    years = len(common) / TRADING_DAYS
    ann = lambda s: (s.iloc[-1] / nav0) ** (1 / years) - 1
    tr = book["trades"]
    paid = tr["手續費"].sum() + tr["交易稅"].sum()
    return {"帳本期末淨值": float(led.iloc[-1]), "回測期末淨值": float(sim.iloc[-1]),
            "帳本年化報酬": ann(led), "回測年化報酬": ann(sim), "年化差距": ann(led) - ann(sim),
            "日報酬相關係數": float(np.corrcoef(led.pct_change().iloc[1:], sim.pct_change().iloc[1:])[0, 1]),
            "實付手續費": float(tr["手續費"].sum()), "實付交易稅": float(tr["交易稅"].sum()),
            "實際交易成本占平均淨值（bps／年）": float(paid / led.mean() / years * 1e4),
            "交易筆數（不含股利）": int((tr["買賣"] != "股利").sum())}


def split_order(shares, slices=1, lot=1000):
    """
    拆單示意：一筆股數先拆成整股（每張 1,000 股，整股市場）與零股（盤中零股市場），再平均分到 slices 天
    （大單分批，降低對價格的衝擊）。回傳每一天的 (張數, 零股股數)。股數守恆，前面的天數多分餘數。
    """
    assert shares >= 0 and slices >= 1
    base, extra = divmod(int(shares), slices)
    out = []
    for i in range(slices):
        q = base + (1 if i < extra else 0)
        out.append(divmod(q, lot))
    return out
