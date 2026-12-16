"""
服務層：把「問卷 → 風險類型 → A → 配置 → 風險預算 → 持股穿透 → 壓力測試 → 樣本外回測 → 再平衡 → 紅綠燈」
串成一個函式 build()。儀表板（dashboard/app.py）只呼叫這裡、只負責顯示，不含任何計算。
計算有測試保護，介面壞了也不會算出錯的數字。
"""
import copy
import datetime as dt

import numpy as np
import pandas as pd

from . import analytics, black_litterman, config, market, ml_views, optimize, profiling, rebalance, registry, stress, walkforward
from .registry import Context

# 預期報酬來源（METHODS 就是註冊表的說明，之後新增來源時這裡會自動多一個）
registry.register_source("D", "方案 D：Bayes-Stein 收縮＋換手上限 30%（2026-12-16 前的預設，對照）", lambda md, **_: market.bayes_stein(md)[:2],
                         wf_kwargs=dict(method="bayes_stein", turnover=config.TURNOVER_LIMIT), oos_order=1)
registry.register_source("E", "方案 E：只看風險（對照基準）", lambda md, **_: (market.equal_mu(md), 1.0),
                         wf_kwargs=dict(method="equal_mu"), oos_order=2)
registry.register_source("S", "樣本平均報酬（作業三做法，對照）", lambda md, **_: (md, 0.0),
                         wf_kwargs=dict(method="sample"), oos_order=0)
registry.register_source("BL", "Black-Litterman：市場先驗＋我的觀點（不參與樣本外回測）", black_litterman.prepare_bl, a_scale=config.BL_A_SCALE)
registry.register_source("BL_ML", "Black-Litterman：市場先驗＋機器學習觀點（逐月樣本外回測另見 ML 報告）", ml_views.prepare_bl_ml,
                         a_scale=config.BL_A_SCALE)
registry.register_source("RP", "風險平價：股票內反波動加權，股票比例由 A 決定（預設）", lambda md, **_: market.bayes_stein(md)[:2],
                         wf_kwargs=dict(method="risk_parity"), oos_order=3, solver=optimize.risk_parity_portfolio)
METHODS = registry.LABELS
FIRST_TEST_YEAR = 2021
LEVEL_ORDER = {"綠": 0, "黃": 1, "紅": 2}


def allocate(md, A, method=config.DEFAULT_METHOD, cap=config.WEIGHT_CAP, rf=config.RF, views=None):
    """依方法估計預期報酬後，求效用最大化的配置（用客戶自己的 A）。
    回傳 dict：w6（5 檔 ETF + 定存）、預期報酬、波動、收縮強度、detail（來源給的細節，例如 BL 的先驗與後驗；沒有就是 None）"""
    src = registry.source(method)
    A_use = A * src.a_scale        # 多數來源 = A；BL 的預期報酬尺度不同，A 以市場 δ 為中心縮放（config.BL_A_SCALE）
    out = src.prepare(md, A=A, views=views)
    md_use, shrink = out[0], out[1]
    detail = out[2] if len(out) > 2 else None
    w, cash, er, vol = (src.solver or optimize.optimal_portfolio)(md_use, A_use, cap, rf)
    return dict(w6=np.append(w, cash), er=er, vol=vol, shrink=shrink, detail=detail)


def oos(returns, A, method, cap=config.WEIGHT_CAP, rf=config.RF):
    """樣本外回測：有 walk-forward 設定的方案在同一計分板上的表現。
    回傳 (績效表, 所選方案的每年目標權重, 所選方案的 forecast 表, {方案: 每日報酬})；
    所選方案若不參與樣本外（例如 BL：歷史上沒有當時的市場規模與觀點可用），目標權重與 forecast 為 None。"""
    rows, chosen, dailies = [], (None, None), {}
    for src in registry.oos_sources():
        m = src.key
        wts, daily, fc = walkforward.walk_forward(returns, A, cap, rf, FIRST_TEST_YEAR, **src.wf_kwargs)
        rows.append({"方案": m, "名稱": METHODS[m], **analytics.metrics(daily, rf), "年平均換手": float(fc["實際換手"].mean())})
        dailies[m] = daily
        if m == method:
            chosen = (wts, fc)
    return pd.DataFrame(rows), chosen[0], chosen[1], dailies


# ---- 內建分析模組（作業三之後的加分模組；新增模組照這個樣子註冊就好）----
def _risk(ctx):
    vol, rc, rw = analytics.risk_budget(ctx.w6[:-1], ctx.md.Sigma)
    return dict(vol=vol, rc=rc, rw=rw)


def _lookthrough(ctx):
    holdings, names = analytics.load_holdings()
    expo = analytics.lookthrough(holdings, dict(zip(ctx.md.short, ctx.w6[:-1])))
    return [(names[c], float(v)) for c, v in expo.items()]


def _overlap(ctx):
    holdings, _ = analytics.load_holdings()
    return analytics.overlap_matrix(holdings, ctx.md.short)


def _stress(ctx):
    return stress.report(ctx.md.returns, ctx.md.Sigma, ctx.w6, ctx.md.short, ctx.rf)


registry.register_analysis("risk", "風險預算", _risk, order=10)
registry.register_analysis("lookthrough", "穿透式持股", _lookthrough, order=20)
registry.register_analysis("overlap", "ETF 重疊", _overlap, order=30)
registry.register_analysis("stress", "壓力測試", _stress, order=40)


def lights(profile, expo, rw, short, hist, data_age_days):
    """
    紅綠燈。每項回傳 dict：名稱、燈號（綠／黃／紅）、數值、規則說明。門檻與出處在 config.LIGHTS。
    """
    L = config.LIGHTS
    out = []

    def level(v, lo, hi):
        return "紅" if v > hi else ("黃" if v > lo else "綠")

    # 1 問卷一致性
    if profile["red_flag"]:
        lv, msg = "紅", "想要的報酬（Risk Need）高於能承擔的風險（Ability），系統已強制改用保守型"
    elif profile["low_tol_warning"] or profile["overconfidence"] >= 50:
        lv, msg = "黃", "心理承受度低於建議風險等級，或自評知識高於測驗結果（過度自信）"
    else:
        lv, msg = "綠", "三因子一致，沒有紅燈或提醒"
    out.append({"項目": "問卷一致性", "燈號": lv, "數值": profile["type"], "說明": msg})

    # 2 單一股票集中度（穿透式）
    top_name, top_v = expo[0] if expo else ("—", 0.0)
    lo, hi = L["單一股票集中度"]
    out.append({"項目": "單一股票集中度", "燈號": level(top_v, lo, hi), "數值": f"{top_name} {top_v:.1%}",
                "說明": f"穿透後單一股票占全部資金；黃 > {lo:.0%}、紅 > {hi:.0%}"})

    # 3 ETF 風險集中度
    i = int(np.argmax(rw))
    lo, hi = L["ETF 風險集中度"]
    out.append({"項目": "ETF 風險集中度", "燈號": level(rw[i], lo, hi), "數值": f"{short[i]} 占風險 {rw[i]:.1%}",
                "說明": f"單一 ETF 占組合風險；黃 > {lo:.0%}、紅 > {hi:.0%}"})

    # 4 壓力承受度：歷史最大回撤 vs 該風險類型的容忍上限
    mdd = -float(hist.loc[hist["窗口"] == "最大回撤", "報酬"].iloc[0])
    cap_ = L["壓力承受度"][profile["type"]]
    mult = L["壓力承受度紅燈倍數"]
    lv = "綠" if mdd <= cap_ else ("黃" if mdd <= cap_ * mult else "紅")
    out.append({"項目": "壓力承受度", "燈號": lv, "數值": f"歷史最大回撤 {-mdd:.1%}",
                "說明": f"{profile['type']}容忍上限 {cap_:.0%}；超過上限為黃、超過 {mult:.2f} 倍為紅"})

    # 5 資料新鮮度
    lo, hi = L["資料新鮮度（天）"]
    out.append({"項目": "資料新鮮度", "燈號": level(data_age_days, lo, hi), "數值": f"最舊資料距今 {data_age_days} 天",
                "說明": f"價格資料與持股快照；黃 > {lo} 天、紅 > {hi} 天"})
    return out


def overall(light_list):
    """整體燈號 = 各項最嚴重的一個"""
    return max((x["燈號"] for x in light_list), key=lambda k: LEVEL_ORDER[k])


def build(answers, method=config.DEFAULT_METHOD, cap=config.WEIGHT_CAP, rf=config.RF, md=None, today=None,
          with_oos=True, with_rebalance=True, views=None):
    """
    問卷作答 → 完整建議。回傳 dict（全部是儀表板要顯示的東西，不含任何繪圖）：
        profile, method, alloc（w6、預期報酬、波動、收縮強度）, short（含定存的名稱）, risk（風險預算）,
        lookthrough（穿透式單一股票曝險，已排序）, overlap（ETF 重疊矩陣）, stress（壓力測試）,
        oos（樣本外績效表）、targets（所選方案每年目標權重）, rebalance（再平衡策略比較）, lights, overall, data_info
    """
    return build_from_profile(profiling.profile_with_A(answers), method, cap, rf, md, today, with_oos, with_rebalance, views)


def build_from_profile(profile, method=config.DEFAULT_METHOD, cap=config.WEIGHT_CAP, rf=config.RF, md=None, today=None,
                       with_oos=True, with_rebalance=True, views=None):
    """和 build 相同，但直接給風險輪廓（含 A）；獨立網頁預先算好每一種輪廓時用"""
    md = md or market.load_market()
    today = today or dt.date.today()
    a = allocate(md, profile["A"], method, cap, rf, views)
    w6 = a["w6"]
    short6 = md.short + ["定存"]

    ctx = Context(md=md, w6=w6, rf=rf, profile=profile)
    for mod in registry.analyses_in_order():            # 已註冊的分析模組依序執行，後面的可以讀前面的結果（ctx.extra）
        ctx.extra[mod.key] = mod.compute(ctx)
    ex = ctx.extra

    price_asof = md.returns.index[-1].date()
    h_min, h_max = analytics.holdings_dates()
    oldest = min(price_asof, h_min)
    age = (today - oldest).days
    lt = lights(profile, ex["lookthrough"], ex["risk"]["rw"], md.short, ex["stress"]["hist"], age)

    res = dict(profile=profile, method=method, alloc=a, short=short6, md_short=md.short,
               views=copy.deepcopy(config.DEFAULT_VIEWS if views is None else views) if method == "BL" else None,   # 複製一份，避免之後被改到預設值
               **ex, lights=lt, overall=overall(lt),
               data_info=dict(price_asof=price_asof, holdings_asof=(h_min, h_max), age_days=age,
                              n_returns=len(md.returns), today=today))
    if with_oos:
        res["oos"], res["targets"], res["forecast"], res["oos_daily"] = oos(md.returns, profile["A"], method, cap, rf)
        if with_rebalance and res["targets"] is not None:
            res["rebalance"] = rebalance.compare(md.returns, res["targets"], rebalance.POLICIES, (0.0, 0.001, 0.003), 0.05, rf)
    return res


def a_curve(md, method=config.DEFAULT_METHOD, cap=config.WEIGHT_CAP, rf=config.RF, grid=None, views=None):
    """A 的敏感度：A 從 2 掃到 40，所選方案的每檔權重與定存（儀表板的 A 敏感度圖）"""
    grid = np.arange(2.0, 40.5, 1.0) if grid is None else grid
    src = registry.source(method)
    md_use = src.prepare(md, views=views)[0]
    curve = optimize.a_sweep(md_use, np.asarray(grid) * src.a_scale, cap, rf, solver=src.solver)
    curve["A"] = np.asarray(grid)      # 橫軸仍是客戶的 A（BL 內部用縮放後的 A 求解）
    return curve
