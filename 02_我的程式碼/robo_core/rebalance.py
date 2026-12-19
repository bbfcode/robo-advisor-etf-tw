"""
再平衡模擬（老師第 2、3、7 週：再平衡是維持配置紀律，不是預測市場）。

為什麼需要：市場漲跌會讓權重偏離目標（60/40 漂移成 80/20），組合的風險結構就變了。
再平衡有三種觸發方式：日曆式（固定日期）、區間式（偏離超過門檻）、現金流式（新資金補低配）。
本模組模擬前兩種，另外加「每天再平衡」：這是前面回測（作業三與 walk-forward）隱含的簡化假設，
現實中不可能做到（每天交易、每天付成本），這裡用來檢驗這個假設差多少。

四種策略（policy）：
    daily      每天再平衡到目標（舊假設）
    annual     每年第一個交易日再平衡（新目標也在這天換上）
    quarterly  每季第一個交易日再平衡
    band       每年第一個交易日換上新目標；年中若任一資產偏離目標超過 band（絕對值，預設 5 個百分點）就整個拉回
所有策略在每年第一個交易日都會換上該年的目標權重（walk-forward 每年重新估計）。

觸發後回到哪裡（restore，只影響年中的區間式觸發；年初換新目標一律整個換上）：
    target     整個拉回目標（預設）
    edge       回到邊界：移到「每一檔都在目標 ± band 內、權重不為負、加總 1」這個範圍裡離現在最近的點
               （偏離向量對這個範圍做歐氏投影 = clip(d − λ, max(−band, −目標), band)，λ 用二分法讓加總為 0），交易量最小
    half       部分回復：每一檔都往目標移一半

交易成本：每買賣 1 元，付 cost 的比例（單邊）。cost 是假設值，不是查證過的實際費率（TCO 分析還沒做），
所以結果要看「不同 cost 下的敏感度」。進場第一次建倉的成本對所有策略相同，不計入。
"""
import numpy as np
import pandas as pd

from .config import RF, TRADING_DAYS

POLICIES = ("daily", "annual", "quarterly", "band")
RESTORES = ("target", "edge", "half")


def to_edge(w, target, band):
    """回到邊界：把偏離 d = w − target 投影到 {max(−band, −target_i) ≤ d_i ≤ band、Σd_i = 0}，回傳新權重。
    下限多了 −target_i：目標是 0 的資產不能被調成負的（不放空）。"""
    d = w - target
    low = np.maximum(-band, -target)
    lo, hi = d.min() - band, d.max() + band                  # λ = lo 時全部到上限（加總 > 0），λ = hi 時全部到下限（加總 < 0）
    for _ in range(100):
        lam = (lo + hi) / 2
        if np.clip(d - lam, low, band).sum() > 0:
            lo = lam
        else:
            hi = lam
    out = target + np.clip(d - (lo + hi) / 2, low, band)
    return out / out.sum()                                   # 消掉二分法的 1e-16 殘差


def simulate(returns, targets, policy="annual", band=0.05, cost=0.0, rf=RF, period="year", cash=None, restore="target"):
    """
    returns：日報酬 DataFrame（5 檔 ETF）；targets：index = 年度、欄位 = 5 檔 ETF + 定存 的目標權重（每列加總 1）。
    只模擬 targets 內有的年度。
    period="month" 時 targets 的 index 是 年×100＋月（例如 202201），每個月第一個交易日換上新目標
    （ML 逐月訊號用；這時 policy="annual" 的意思是「只在換目標時再平衡」）。
    cash：每日定存報酬（和 returns 同 index 的 Series）；None = 固定年利率 rf ÷ 252（原本的做法）。
    回傳 dict：
        daily      扣完成本後的每日組合報酬 Series
        turnover   每天因再平衡而買賣的金額（占組合淨值的比例，買進與賣出各算一次）
        n_trades   有交易的天數
        max_drift  持有期間（非年初）任何一天，任一資產偏離目標的最大值（絕對值）；年初是換新目標，不算市場漂移
        gross_daily 未扣成本的每日報酬（對照用）
        events     每次再平衡的事件（交易紀錄用）；weights、targets：每天再平衡前的實際權重與當天目標（偏離監控用）
    """
    assert policy in POLICIES and restore in RESTORES
    assert period in ("year", "month")
    key_of = (lambda ix: ix.year) if period == "year" else (lambda ix: ix.year * 100 + ix.month)
    sub = returns[key_of(returns.index).isin(targets.index)]
    r_all = sub.values
    cash_r = np.full(len(sub), rf / TRADING_DAYS) if cash is None else cash.reindex(sub.index).values
    assert np.isfinite(cash_r).all(), "定存日報酬有缺值"
    years, quarters = key_of(sub.index), sub.index.year * 10 + sub.index.quarter
    w = None
    gross, turnover, max_drift, events = [], [], 0.0, []
    pre_w, tgt_w = [], []                                         # 每天「再平衡前」的實際權重與當天目標（即時監控用）
    for t in range(len(sub)):
        target = targets.loc[years[t]].values
        new_year = t == 0 or years[t] != years[t - 1]
        if w is None:
            w = target.copy()                                     # 第一天建倉（不計成本）
        drift = np.abs(w - target).max()                          # 再平衡前，偏離目標多少
        pre_w.append(w.copy()); tgt_w.append(target.copy())
        if not new_year:                                          # 年初是換新目標，不算市場漂移
            max_drift = max(max_drift, drift)                     # 持有期間任何一天的最大偏離
        do = new_year
        if policy == "daily":
            do = True
        elif policy == "quarterly":
            do = do or quarters[t] != quarters[t - 1]
        elif policy == "band":
            do = do or drift > band
        goal = target
        if do and not new_year and policy == "band" and restore != "target":
            goal = to_edge(w, target, band) if restore == "edge" else w + 0.5 * (target - w)
        trade = 0.0
        if do and t > 0:
            trade = float(np.abs(goal - w).sum())                 # 買進與賣出各算一次
        if do:
            if t == 0:
                reason = "初始建倉"
            elif new_year:
                reason = "年度再平衡（換上新目標）" if period == "year" else "月度再平衡（換上新目標）"
            elif policy == "daily":
                reason = "每日再平衡"
            elif policy == "quarterly" and quarters[t] != quarters[t - 1]:
                reason = "季度再平衡"
            else:
                reason = f"偏離 {drift:.1%} 超過門檻 {band:.0%}" + {"target": "", "edge": "，回到邊界", "half": "，回復一半"}[restore]
            events.append(dict(t=t, reason=reason, w_pre=w.copy(), target=target.copy(), goal=goal.copy(), drift=float(drift)))
            w = goal.copy()
        turnover.append(trade)
        r = np.append(r_all[t], cash_r[t])
        g = float(w @ r)
        gross.append(g)
        w = w * (1 + r) / (1 + g)                                 # 價格漲跌讓權重漂移
    idx = sub.index
    return dict(daily=pd.Series(_net_daily(gross, turnover, cost), index=idx),
                turnover=pd.Series(turnover, index=idx),
                n_trades=int((np.array(turnover) > 1e-12).sum()), max_drift=float(max_drift),
                gross_daily=pd.Series(gross, index=idx), events=events,
                weights=pd.DataFrame(pre_w, index=idx, columns=targets.columns),
                targets=pd.DataFrame(tgt_w, index=idx, columns=targets.columns))


def _net_daily(gross, turnover, cost):
    """每天先付再平衡成本、再賺當天報酬：net_t = (1 − cost × trade_t) × (1 + g_t) − 1"""
    gross, turnover = np.asarray(gross), np.asarray(turnover)
    return (1 - cost * turnover) * (1 + gross) - 1


def compare(returns, targets, policies=POLICIES, costs=(0.0,), band=0.05, rf=RF):
    """
    比較各再平衡策略在不同單邊成本下的表現，回傳 DataFrame：
    策略、單邊成本、績效指標、交易天數、年均換手、年中最大漂移、成本拖累（= 零成本時年化報酬 − 該成本下年化報酬）。
    """
    from .analytics import metrics
    n_years = len(set(returns.index.year[returns.index.year.isin(targets.index)])) - 0.25   # 最後一年只有 9 個月
    rows = []
    for cost in costs:
        for pol in policies:
            r = simulate(returns, targets, pol, band=band, cost=cost, rf=rf)
            rows.append({"策略": pol, "單邊成本": cost, **metrics(r["daily"], rf), "交易天數": r["n_trades"],
                         "年均換手": r["turnover"].sum() / n_years, "年中最大漂移": r["max_drift"]})
    df = pd.DataFrame(rows)
    zero = df[df["單邊成本"] == 0].set_index("策略")["年化報酬"] if (df["單邊成本"] == 0).any() else None
    df["成本拖累"] = [zero.loc[p] - a for p, a in zip(df["策略"], df["年化報酬"])] if zero is not None else np.nan
    return df


def trade_log(prices, result, columns, nav0=1_000_000.0, cost=0.0, rf=RF):
    """
    把 simulate() 的再平衡事件攤成交易紀錄（每筆：日期、標的、買賣、價格、股數、金額、手續費、原因）。
    columns：targets 的欄位名（5 檔簡稱 + 定存）；prices：價格表（欄位為 0050.TW 之類，用來取成交價）。

    時點：每個再平衡事件在「第 t 天開盤前」用第 t−1 天收盤後的權重判斷，所以成交日取 t−1 日、成交價取 t−1 日收盤價
    （沒有偷看第 t 天的資料）。nav0 是起始淨值（元）；各日淨值由 simulate 的淨報酬推回。
    價格是調整後收盤價（還原股利），不是當天實際掛牌價，股數可為小數；定存當作現金部位，「價格」是每個交易日以 rf/252 複利成長的指數（和 simulate 的定存報酬一致）。
    手續費 = cost × 買賣金額（買進與賣出各算一次），和 simulate 扣成本的方式一致；初始建倉不計成本。
    """
    daily = result["daily"]
    idx = daily.index
    nav = nav0 * np.concatenate([[1.0], np.cumprod(1 + daily.values)])         # nav[t] = 第 t 天開盤前淨值
    px = prices.rename(columns=lambda c: c.replace(".TW", ""))
    rows = []
    for e in result["events"]:
        t = e["t"]
        pos = px.index.get_loc(idx[t]) - 1                                       # 第 t−1 個交易日
        date = px.index[pos]
        amounts = (e["target"] - e["w_pre"]) * nav[t] if t > 0 else e["target"] * nav[t]
        for name, amt in zip(columns, amounts):
            if abs(amt) < 1e-6:
                continue
            price = float(px.loc[date, name]) if name in px.columns else (1 + rf / TRADING_DAYS) ** pos
            rows.append({"日期": date.date().isoformat(), "標的": name, "買賣": "買進" if amt > 0 else "賣出",
                         "價格": price, "股數": abs(amt) / price, "金額": abs(amt),
                         "手續費": 0.0 if t == 0 else cost * abs(amt), "原因": e["reason"]})
    return pd.DataFrame(rows, columns=["日期", "標的", "買賣", "價格", "股數", "金額", "手續費", "原因"])


def drift_table(result):
    """每天、每個資產的偏離：絕對偏離（百分點）= |實際 − 目標|；相對偏離 = 絕對偏離 ÷ 目標（目標為 0 的資產給 NaN）"""
    diff = (result["weights"] - result["targets"]).abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = diff / result["targets"].where(result["targets"] > 0)
    return diff, rel


def turnover_summary(result, cost=0.0):
    """週轉率與成本（老師第 13 週）：
    雙邊 = (買進 + 賣出) ÷ 淨值，單邊 = 雙邊 ÷ 2（買賣金額相等）；都換成每年的平均。
    成本 bps = 累積手續費占平均淨值的基點數（1 個百分點 = 100 bps）；初始建倉不計。"""
    t = result["turnover"]
    years = len(t) / TRADING_DAYS
    two = float(t.sum() / years)
    return {"雙邊週轉率（年）": two, "單邊週轉率（年）": two / 2, "成本（bps，每年）": float(cost * two * 1e4), "再平衡次數": int(result["n_trades"])}


def compare_restore(returns, targets, band=0.05, costs=(0.0, 0.001, 0.003), rf=RF):
    """區間式觸發後「回到目標／回到邊界／回復一半」的比較（老師第 13 週的再平衡政策問題）"""
    from .analytics import metrics
    rows = []
    for cost in costs:
        for rs in RESTORES:
            r = simulate(returns, targets, "band", band=band, cost=cost, rf=rf, restore=rs)
            rows.append({"回到哪裡": rs, "單邊成本": cost, **metrics(r["daily"], rf), "交易天數": r["n_trades"],
                         "總換手": float(r["turnover"].sum()), "年中最大漂移": r["max_drift"]})
    return pd.DataFrame(rows)


def net_benefit(returns, targets, A, policy="band", band=0.05, cost=0.001, rf=RF, restore="target"):
    """
    淨效益 = 風險改善價值 − 交易成本，都用「確定等值報酬」CE = 年化平均 − A/2 × 年化變異數 表示（年化、小數）。
    基準是「年中不再平衡」（annual：只在年初換上新目標）。
        風險改善價值 = CE(策略, 零成本) − CE(基準, 零成本)
        交易成本     = CE(策略, 零成本) − CE(策略, cost)
    """
    def ce(r):
        return float(r.mean() * TRADING_DAYS - A / 2 * r.var() * TRADING_DAYS)
    base = simulate(returns, targets, "annual", rf=rf)["daily"]
    g = simulate(returns, targets, policy, band=band, cost=0.0, rf=rf, restore=restore)["daily"]
    n = simulate(returns, targets, policy, band=band, cost=cost, rf=rf, restore=restore)["daily"]
    value, drag = ce(g) - ce(base), ce(g) - ce(n)
    return {"策略": policy, "回到哪裡": restore, "A": A, "風險改善價值": value, "交易成本": drag, "淨效益": value - drag,
            "年化波動（策略）": float(n.std() * np.sqrt(TRADING_DAYS)), "年化波動（不再平衡）": float(base.std() * np.sqrt(TRADING_DAYS))}


def cashflow_orders(values, target, amount, prices, fee_rate=0.001425, fee_min=1.0):
    """
    現金流式再平衡（老師第 13 週）：每月新投入的錢優先補「比目標少」的部位，不賣任何一檔，所以沒有證交稅、手續費也少。
    網頁「每月投入」分頁用同一個規則（site/js/profile.js 的 monthlyOrders，tests/test_site_parity.py 逐筆比對）。

    values：6 個部位現在的市值（5 檔 ETF ＋ 定存），target：目標權重（加總 1），amount：這次投入的錢，
    prices：5 檔 ETF 的收盤價（元）。
    0. 定存超過目標的部分（例如領到的股利）一起拿來買：from_cash = max(0, values_定存 − target_定存 × (Σvalues + amount))。
    1. 可用的錢 M = amount + from_cash，投入後總額 T = Σvalues + amount；每個部位的缺口 gap_i = max(0, target_i × T − values_i)
       （定存的 values 先扣掉 from_cash）。
    2. 缺口總和 G ≥ amount：照缺口比例分配；G < amount：先補滿缺口，剩下的照目標比例分。
    3. ETF 換成整數股（零股，1 股為單位）：股數 = 分到的錢能買的最多股數（含手續費 max(最低 1 元, ⌊金額 × 0.1425%⌋)）；
       買不滿一股的零頭和定存那一份一起放定存。
    回傳 dict：shares（5 檔要買的股數）、cost（含手續費）、fee、from_cash（從定存拿出來買的錢）、to_cash（放回定存的錢）、
              after（投入後 6 個部位市值）、
              weights（投入後權重）、max_drift（投入後離目標最遠的絕對偏離）
    """
    v = np.asarray(values, float).copy()
    tg = np.asarray(target, float)
    total = v.sum() + amount
    from_cash = max(0.0, v[5] - tg[5] * total)
    v[5] -= from_cash
    amount = amount + from_cash
    gap = np.maximum(0.0, tg * total - v)
    G = gap.sum()
    alloc = amount * gap / G if G >= amount and G > 0 else gap + (amount - G) * tg
    shares, cost, fee = [], [], []
    for i, px in enumerate(prices):
        n = int(np.floor(alloc[i] / (px * (1 + fee_rate)) + 1e-9))
        while n > 0:
            f = max(fee_min, float(np.floor(n * px * fee_rate + 1e-9)))
            if n * px + f <= alloc[i] + 1e-9:
                break
            n -= 1
        f = max(fee_min, float(np.floor(n * px * fee_rate + 1e-9))) if n > 0 else 0.0
        shares.append(n); fee.append(f); cost.append(n * px + f)
    to_cash = amount - sum(cost)
    after = v.copy()
    after[:5] += np.array(shares) * np.asarray(prices, float)
    after[5] += to_cash
    w = after / after.sum()
    return {"shares": shares, "cost": cost, "fee": fee, "from_cash": float(from_cash), "to_cash": float(to_cash), "after": after.tolist(),
            "weights": w.tolist(), "max_drift": float(np.abs(w - tg).max())}
