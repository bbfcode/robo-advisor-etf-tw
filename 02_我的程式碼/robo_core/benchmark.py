"""
跟「全部買 0050」比（2026-12-15 老師建議後加做）

老師的問題：組合輸給 0050，那還要機器人做什麼？這裡照實算，不改策略：
  1. 同一段樣本外期間（2021-01 ～ 2026-09），機器人（預設方法）每位客戶 vs 全部買 0050 vs「同樣波動的 0050＋定存」。
     最後一個是公平的比法：0050 的波動比多數客戶高，把 0050 和定存混到和客戶一樣晃，再比誰賺得多。
  2. 逐年比較：哪幾年贏、哪幾年輸。
  3. 為什麼 0050 這幾年特別好：台積電。用證交所官方收盤價逐年量 0050 跟著台積電動的程度
     （0050 日報酬對台積電日報酬的迴歸斜率與 R²），和 0050 本身的波動放在一起看。
  4. 0050 不是不會跌：用延伸資料（證交所 2004 起）看 2008 年。

2026-12-16 預設方法由方案 D 改為風險平價（看過這份比較後改，所以另用 2010–2020 延伸資料驗證，見說明書 4.4）。
"""
import numpy as np
import pandas as pd

from . import analytics
from .config import RF, TRADING_DAYS


def same_risk_mix(r0050, target_vol, rf=RF):
    """0050 與定存混合，使年化波動等於 target_vol（每天調回固定比例，和 walk-forward 的近似相同）。回傳 (每日報酬, 0050 比例)"""
    w = float(target_vol / (r0050.std() * np.sqrt(TRADING_DAYS)))
    assert 0 <= w <= 1, f"目標波動 {target_vol:.3f} 高於 0050，不能只靠混定存達到"
    return w * r0050 + (1 - w) * rf / TRADING_DAYS, w


def compare(client_daily, r0050, rf=RF):
    """一位客戶：機器人 vs 全部買 0050 vs 同波動的 0050＋定存（同一段日期）"""
    r0050 = r0050.loc[client_daily.index]
    mD = analytics.metrics(client_daily, rf)
    mix, w = same_risk_mix(r0050, mD["年化波動"], rf)
    rows = [{"做法": "機器人", **mD, "0050比例": np.nan},
            {"做法": "全部買 0050", **analytics.metrics(r0050, rf), "0050比例": 1.0},
            {"做法": "同樣波動的 0050＋定存", **analytics.metrics(mix, rf), "0050比例": w}]
    return pd.DataFrame(rows)


def yearly(dailies):
    """{名稱: 每日報酬} → 每年報酬（年 × 名稱）；最後一年不滿一年，照實際天數算"""
    return pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in dailies.items()})


def adjusted_returns(closes, divs):
    """官方收盤價（未調整）＋現金股利 → 每日報酬；除息日把股利加回：(收盤＋股利) ÷ 前一日收盤 − 1"""
    c = closes.dropna()
    r = c.pct_change()
    for d, amt in divs.items():
        if d in r.index and d > c.index[0]:
            r.loc[d] = (c.loc[d] + amt) / c.iloc[c.index.get_loc(d) - 1] - 1
    return r.iloc[1:]


def tsmc_link(r0050, r2330, first_year=2019):
    """逐年：0050 日報酬對台積電日報酬的迴歸（斜率 β、R²）與兩者的年化波動。
    斜率可以理解成「台積電漲 1%，0050 平均漲幾 %」，台積電在 0050 的權重越高，斜率越大；
    R² 是 0050 每天的漲跌有幾成可以用台積電解釋。"""
    d = pd.concat({"0050": r0050, "2330": r2330}, axis=1).dropna()
    rows = []
    for y, g in d.groupby(d.index.year):
        if y < first_year:
            continue
        x, z = g["2330"], g["0050"]
        beta = float(np.cov(z, x, ddof=1)[0, 1] / x.var(ddof=1))
        rows.append({"年": int(y), "斜率β": beta, "R2": float(z.corr(x) ** 2),
                     "0050年化波動": z.std() * np.sqrt(TRADING_DAYS), "台積電年化波動": x.std() * np.sqrt(TRADING_DAYS),
                     "交易日數": len(g)})
    return pd.DataFrame(rows)


def long_history(r0050):
    """0050 的長期紀錄（延伸資料）：每年報酬與最大回撤，說明「只買 0050」也有大跌的年份"""
    nav = (1 + r0050.dropna()).cumprod()
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    return {"起日": str(nav.index[0].date()), "迄日": str(nav.index[-1].date()),
            "最大回撤": float(dd.min()), "高點日": str(peak.date()), "低點日": str(trough.date()),
            "每年報酬": {int(y): float(v) for y, v in ((1 + r0050.dropna()).groupby(r0050.dropna().index.year).prod() - 1).items()}}
