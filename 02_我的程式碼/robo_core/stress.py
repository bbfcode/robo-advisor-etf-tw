"""
壓力測試（老師第 3、6、7 週：相關性突然升高、波動變大、流動性變差時，組合撐不撐得住？）。

三類測試，全部「資料驅動」：情境來自資料裡真的發生過的事，不憑空捏造數字。
  1. 歷史最糟窗口：把目前建議配置套進歷史，看最糟的 1 日、20 日、60 日、250 日報酬與最大回撤。
  2. 情境下的風險：用歷史上「壓力期」量到的波動與相關係數，重算目前配置的波動與 95% 一年期損失。
     壓力期有兩種定義：(a) 股票 ETF 等權報酬最糟的 20、60 個交易日窗口；(b) 2022 日曆年。
     （曾試過「只用 0050 跌最兇 10% 日子量相關係數」，結果相關性反而比平常低，原因是只依一個變數的極端值篩選
      會在統計上壓低相關係數（選擇偏誤），情境會誤導，已移除。窗口法依連續時間切，沒有這個問題。）
  3. 股市衝擊敏感度：股票類 ETF 一起跌 X% 時，組合損失多少（假設：黃金與定存不變；這是假設值，不是預測）。

注意：
  - 歷史窗口是「資料內」的結果（目前配置的權重用到了全部資料），是壓力測試，不是績效宣稱。
  - 95% 一年期損失 = 1.645 × 年化波動，假設常態分布、平均報酬為 0（只看風險）。實際市場尾端更厚，這是下限。
"""
import numpy as np
import pandas as pd

from .config import RF, TRADING_DAYS

EQUITY = ["0050", "0056", "00646", "00757"]          # 股票類；00635U 是黃金期貨、定存另計


def portfolio_daily(returns, w6, rf=RF):
    """固定權重 w6（5 檔 ETF + 定存）的每日報酬（每日再平衡的近似，與前面回測相同）"""
    with np.errstate(all="ignore"):
        d = returns.values @ w6[:-1] + w6[-1] * rf / TRADING_DAYS
    assert np.isfinite(d).all()
    return pd.Series(d, index=returns.index)


def worst_window(daily, n):
    """任意連續 n 個交易日的最糟累積報酬。回傳 (報酬, 窗口起始日, 窗口結束日)"""
    roll = (1 + daily).rolling(n).apply(np.prod, raw=True) - 1
    end = roll.idxmin()
    pos = daily.index.get_loc(end)
    return float(roll.min()), daily.index[pos - n + 1], end


def max_drawdown(daily):
    """最大回撤與發生日期。回傳 (回撤, 高點日, 谷底日)"""
    nav = (1 + daily).cumprod()
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    peak = nav[:trough].idxmax()
    return float(dd.min()), peak, trough


def worst_equity_window(returns, n):
    """股票類 ETF 等權報酬最糟的 n 日窗口（用來定義「壓力期」）。回傳 (起始日, 結束日)"""
    eq = returns[[c for c in returns.columns if c.replace(".TW", "") in EQUITY]].mean(axis=1)
    _, s, e = worst_window(eq, n)
    return s, e


def regime_cov(returns, start, end):
    """某段期間的年化共變異數、年化波動、相關係數矩陣（含頭尾日）"""
    sub = returns.loc[start:end]
    return sub.cov().values * TRADING_DAYS, sub.std().values * np.sqrt(TRADING_DAYS), sub.corr().values


def sigma_from(vols, corr):
    return np.outer(vols, vols) * corr


def vol_of(w, Sigma):
    return float(np.sqrt(w @ Sigma @ w))


def loss95(vol):
    """95% 一年期損失（常態、平均報酬 0）：1.645 × 年化波動"""
    return 1.645 * vol


def equity_exposure(w6, short):
    """組合中股票類 ETF 的資金合計（w6 = 5 檔 ETF + 定存；黃金與定存不算）。股票類同跌 X% 時，組合損益 ≈ 這個數字 × X"""
    return float(sum(w6[i] for i, s in enumerate(short) if s in EQUITY))


def avg_equity_corr(C, columns):
    """股票類 ETF 之間的平均兩兩相關係數（C = 相關係數矩陣，columns = 資產欄位名）"""
    idx = [i for i, c in enumerate(columns) if c.replace(".TW", "") in EQUITY]
    sub = C[np.ix_(idx, idx)]
    return float((sub.sum() - len(idx)) / (len(idx) * (len(idx) - 1)))


def report(returns, Sigma, w6, short, rf=RF, shocks=(-0.10, -0.20, -0.30, -0.40)):
    """
    對一組配置 w6（5 檔 ETF + 定存）做完整壓力測試，回傳 dict：
        hist      歷史最糟窗口（最糟 1/20/60/250 日、最大回撤，含起迄日）
        scen      壓力情境下的組合年化波動、相對基準倍數、95% 一年期損失
        corr      各情境下股票類 ETF 的平均相關係數
        shock     股票類一起跌 X% 的組合損益
        exposure  股票類資金占比
    Sigma = 基準共變異數（用來算「基準」情境）。
    """
    d = portfolio_daily(returns, w6, rf)
    rows = []
    for n, lab in [(1, "最糟 1 日"), (20, "最糟 20 日"), (60, "最糟 60 日"), (250, "最糟 250 日")]:
        r, s, e = worst_window(d, n)
        rows.append({"窗口": lab, "報酬": r, "起": s.date(), "迄": e.date()})
    mdd, pk, tr = max_drawdown(d)
    rows.append({"窗口": "最大回撤", "報酬": mdd, "起": pk.date(), "迄": tr.date()})
    s20, s60 = worst_equity_window(returns, 20), worst_equity_window(returns, 60)
    regimes = {"基準（全部資料）": (Sigma, returns.std().values * np.sqrt(TRADING_DAYS), returns.corr().values),
               f"最糟 20 日窗口（{s20[0].date()}～{s20[1].date()}）": regime_cov(returns, *s20),
               f"最糟 60 日窗口（{s60[0].date()}～{s60[1].date()}）": regime_cov(returns, *s60),
               "2022 年": regime_cov(returns, "2022-01-01", "2022-12-31")}
    w = w6[:-1]
    base = vol_of(w, Sigma)
    scen = pd.DataFrame([{"情境": rn, "組合年化波動": vol_of(w, Sg), "相對基準": vol_of(w, Sg) / base,
                          "95%一年期損失": loss95(vol_of(w, Sg))} for rn, (Sg, _, _) in regimes.items()])
    corr = pd.Series({rn: avg_equity_corr(C, list(returns.columns)) for rn, (_, _, C) in regimes.items()}, name="股票類平均相關係數")
    ex = equity_exposure(w6, short)
    shock = pd.DataFrame([{"股票類資金占比": ex, "股市衝擊": s, "組合損益": ex * s} for s in shocks])
    return dict(hist=pd.DataFrame(rows), scen=scen, corr=corr, shock=shock, exposure=ex, regimes=regimes)
