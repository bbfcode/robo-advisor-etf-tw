"""
波動預測反應有多快（2026-12-15 老師建議後加做；不是預先登記的內容，不改變 ML 兩條線的轉正判定，也不改變方案 D）

老師看到的問題：預測線總比實際晚一拍，2023 年後 0050 的大波動也沒預測到。原因有兩層：
  1. 更新頻率：ML 風險線每個月底才預測一次，下個月整個月都用同一個數字，先天就晚大約一個月。
  2. 配置時用的 Σ：每年用「從 2018-12 到當時的全部資料」估一次，最近變大的波動被舊資料平均掉。

這裡比較幾種「每天更新」的做法，量出每一種比實際晚幾天、準不準：
  - EWMA（RiskMetrics，J.P. Morgan 1996）：σ²_t = λ·σ²_{t−1} + (1−λ)·r²_t。日資料的標準 λ = 0.94，
    事先選定，不是看結果挑的；另列 0.90、0.97，看「反應快」和「穩定」的取捨。
  - 近 21 個交易日的實現波動，每天滾動。
對照：ML 風險線合併版（每月更新）、「下個月＝這個月」（每月更新）。

衡量方式（兩件事分開量）：
  - 延遲（交易日）：預測線比「當下的實際波動」晚幾天，也就是圖上看到的「慢一拍」。
    當下的實際波動 = 以 t 日為中心、前後共 21 個交易日的實現波動（只用來評估，預測本身不會用到未來）。
    延遲 L = 把預測線往左移 L 天後和它最相關的 L。
  - 準度：預測和「t 日之後 21 個交易日實際年化波動」的相關係數，以及 log 誤差平方平均
    （和 ML 風險線的評估同一個尺度）。這才是預測真正要猜的東西。
"""
import numpy as np
import pandas as pd

from .config import TRADING_DAYS

H = 21                        # 預測「之後 21 個交易日」≈ 一個月
LAMBDAS = (0.90, 0.94, 0.97)
MAIN_LAMBDA = 0.94            # RiskMetrics 日資料標準值，事先選定
MAX_LAG = 60
ANN = np.sqrt(TRADING_DAYS)


def forward_vol(r, h=H):
    """t 日之後 h 個交易日（t+1…t+h）的實際年化波動；最後 h 天沒有完整的未來，是 NaN"""
    return r[::-1].rolling(h).std()[::-1].shift(-1) * ANN


def centered_vol(r, h=H):
    """以 t 日為中心、前後共 h 個交易日的實現波動（評估「當下」的實際波動用；會看到未來，只拿來量延遲）"""
    return r.rolling(h, center=True).std() * ANN


def trailing_vol(r, h=H):
    """t 日（含）以前 h 個交易日的實現波動，每天更新"""
    return r.rolling(h).std() * ANN


def ewma_vol(r, lam=MAIN_LAMBDA):
    """EWMA 波動，每天更新，只用 t 日（含）以前的報酬；平均數假設為 0（RiskMetrics 的做法）"""
    return np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=True).mean()) * ANN


def calendar_month_vol(r):
    """每個日曆月的月內實現波動（年化），index = 該月最後一個交易日"""
    g = r.groupby(r.index.to_period("M"))
    return pd.Series((g.std() * ANN).values, index=g.apply(lambda s: s.index[-1]).values)


def monthly_step(track, index):
    """每月底 t 的預測 → 日資料：t 當天收盤後到下一個月底，每一天都用這個數字（每月更新的做法）"""
    t = pd.DatetimeIndex(pd.to_datetime(track.index))
    pos = t.searchsorted(index, side="right") - 1          # 最後一個 ≤ d 的月底
    vals = np.where(pos >= 0, np.asarray(track, float)[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=index)


def lag_days(f, c, max_lag=MAX_LAG):
    """預測線比當下的實際波動晚幾天：L = argmax corr(f_t, c_{t−L})，c = centered_vol"""
    cs = [f.corr(c.shift(L)) for L in range(max_lag + 1)]
    return int(np.nanargmax(cs))


def candidates(r, ml_track=None):
    """一檔 ETF 的各種預測（日資料）。ml_track：ML 風險線每月底的預測（index = 月底）；沒有就略過"""
    out = {}
    if ml_track is not None:
        out["ML 風險線（每月更新）"] = monthly_step(ml_track, r.index)
    out["下個月＝這個月（每月更新）"] = monthly_step(calendar_month_vol(r), r.index)
    out["近 21 日波動（每日更新）"] = trailing_vol(r)
    for lam in LAMBDAS:
        out[f"EWMA λ={lam:.2f}（每日更新）"] = ewma_vol(r, lam)
    return out


def evaluate(returns, ml_tracks=None, start="2021-01-01"):
    """每檔 ETF × 每種預測：延遲、相關係數、log 誤差平方平均（評估期 start 到最後一個有完整未來 21 日的交易日）"""
    rows = []
    for c in returns.columns:
        r = returns[c]
        y, now = forward_vol(r), centered_vol(r)
        for name, f in candidates(r, None if ml_tracks is None else ml_tracks.get(c)).items():
            d = pd.DataFrame({"f": f, "y": y}).loc[start:].dropna()
            lag = lag_days(f.loc[start:], now.loc[start:])
            rows.append({"ETF": c, "預測方法": name, "延遲（交易日）": lag,
                         "相關係數": d["f"].corr(d["y"]),
                         "log誤差平方平均": float(((np.log(d["f"]) - np.log(d["y"])) ** 2).mean()),
                         "天數": len(d)})
    return pd.DataFrame(rows)


def summary(table):
    """5 檔平均（延遲取中位數，避免一檔極端值主導）"""
    g = table.groupby("預測方法", sort=False)
    return pd.DataFrame({"延遲中位數（交易日）": g["延遲（交易日）"].median(),
                         "平均相關係數": g["相關係數"].mean(),
                         "平均log誤差平方": g["log誤差平方平均"].mean()}).reset_index()


def annual_check(returns, first_year=2021):
    """配置時估的年波動 vs 當年實際（每檔 ETF）：
    全部歷史 = 方案 D 用的 Σ（測試年以前的全部資料）；近一年 = 測試年以前最後 252 個交易日；
    EWMA = 測試年前一天的 EWMA λ=0.94"""
    rows = []
    for y in sorted({d.year for d in returns.index if d.year >= first_year}):
        past, now = returns[returns.index.year < y], returns[returns.index.year == y]
        for c in returns.columns:
            rows.append({"年": y, "ETF": c,
                         "估計_全部歷史（方案D）": past[c].std() * ANN,
                         "估計_近一年": past[c].iloc[-TRADING_DAYS:].std() * ANN,
                         "估計_EWMA0.94": float(ewma_vol(past[c]).iloc[-1]),
                         "實際": now[c].std() * ANN, "交易日數": len(now)})
    return pd.DataFrame(rows)
