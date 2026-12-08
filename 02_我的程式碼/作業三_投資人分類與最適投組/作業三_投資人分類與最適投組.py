# %% [markdown]
# # 作業三：Investor Profiling and Optimal Portfolio Selection
# 問卷作答 → 風險分數 → 風險類型 → 風險趨避係數 A → 最大化效用的最適投組 → 白話投資建議
#
# - 問卷與計分：沿用作業一（CFA Institute IRP 三因子：Risk Need / Risk-Taking Ability / Behavioral Loss Tolerance）
# - 資產與資料：沿用作業二（5 檔台灣上市 ETF，2018-12-06 到 2026-09-30，日資料、調整後收盤價）
# - 新增：無風險資產（臺灣銀行一年期定存 1.70%）、CML、最大 Sharpe 組合、效用函數最適化
#
# 執行方式：
# - `python3 作業三_投資人分類與最適投組.py`                 跑內建 4 位模擬投資人（可重現）
# - `python3 作業三_投資人分類與最適投組.py --interactive`   另外加上自己現場作答的一位

# %%
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                       # 用 .py 執行時不開視窗，直接存圖
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")              # 隱藏 LibreSSL 版本警告（不影響計算）
matplotlib.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 所有設定集中在這裡，方便檢查與修改
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT_DIR = HERE / "輸出" if (HERE / "輸出").exists() else (HERE / "../../03_我的產出結果/作業三_輸出").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = OUT_DIR / "adj_close_clean.csv"
HW2_DATA = (HERE / "../../03_我的產出結果/作業二_輸出/adj_close_clean.csv").resolve()

TICKERS = {
    "0050.TW":   "元大台灣50（台股大盤）",
    "0056.TW":   "元大高股息（台股高股息）",
    "00646.TW":  "元大S&P500（美股大盤）",
    "00635U.TW": "元大S&P黃金（黃金）",
    "00757.TW":  "統一FANG+（美股科技）",
}
TRADING_DAYS = 252
RF = 0.017            # 臺灣銀行新臺幣一年期定期存款「一般、固定利率」牌告 1.70%（2026-10-13 查詢 rate.bot.com.tw）
WEIGHT_CAP = 0.40     # 主結果：單一 ETF 最多 40%；對照組不設上限（1.0）
CAPS = {"上限40%": WEIGHT_CAP, "無上限": 1.0}
INTERACTIVE = "--interactive" in sys.argv

# 風險類型 → 風險趨避係數 A 的區間（A 越大越怕風險）。
# 同一類型內，再用 Behavioral Loss Tolerance 分數（6 到 30）線性內插：容忍度越高，A 越小。
# 區間在相鄰類型的交界相接（15、8），所以 A 從保守到積極是連續、單調的。
A_BANDS = {1: (15.0, 30.0), 2: (8.0, 15.0), 3: (3.0, 8.0)}   # 類型: (A_min, A_max)
TYPE_NAME = {1: "保守型", 2: "穩健型", 3: "積極型"}
TYPE_COLOR = {1: "#2a9d8f", 2: "#e9a23b", 3: "#c44e52"}

# %% [markdown]
# ## Part 1：投資人風險評估問卷（由作業一的網頁版移植成 Python）
# 題目與選項、計分門檻、三因子整合規則都和作業一 `scoring.js` 相同，只是從 JavaScript 改寫成 Python。

# %%
# 題目定義：(題號, 題目, [(選項文字, 存入的值), ...])
QUESTIONS = [
    ("age", "P1-1 您的年齡？（直接輸入數字）", None),
    ("horizon", "P1-4 這筆資金預計多久後會用到？",
     [("5 年以內（含）", "short"), ("6～9 年", "mid"), ("10 年以上（含）", "long")]),
    ("growth_pct", "P1-5 這筆投資的主要目標是？",
     [("保本", 10), ("穩定收入", 25), ("均衡成長", 50), ("積極成長", 75), ("高成長", 90)]),
    ("risk_tol", "P1-6 能接受投資組合短期下跌多少而不驚慌？",
     [("幾乎不能忍受虧損", 1), ("只能忍受小幅波動", 2), ("可接受中度波動", 3),
      ("能忍受較大波動", 4), ("願意承受大幅波動換取長期報酬", 5)]),
    ("risk_pref", "P1-7 偏好穩定低報酬，還是波動大但報酬可能較高？",
     [("完全偏好穩定", 1), ("偏向穩定", 2), ("兩者兼顧", 3), ("偏向較高報酬", 4), ("完全偏好高報酬高波動", 5)]),
    ("composure", "P2-1 投資組合一個月內下跌 20%，您會？",
     [("賣出全部或大部分", 1), ("維持不動，繼續觀察", 3), ("加碼買進", 5)]),
    ("perception", "P2-2 (a) 保證拿回 95% 本金；(b) 可能拿回 100% 也可能只剩 85%。您選？",
     [("一定選 (a)", 1), ("比較偏向 (a)", 2), ("難以決定", 3), ("比較偏向 (b)", 4), ("一定選 (b)", 5)]),
    ("anxiety", "P2-3 最近市場波動較大，您的感受是？",
     [("完全不擔心", 1), ("稍微在意", 2), ("會留意但還好", 3), ("頗為焦慮", 4), ("非常焦慮", 5)]),
    ("herding", "P2-4 朋友靠 AI 選股一個月賺 30%，您只賺 5%，您會？",
     [("完全不受影響", 1), ("會研究但先觀察", 3), ("立刻跟進", 5)]),
    ("exp_self", "P2-5 自我評估：您對投資／金融的了解程度？",
     [("完全不熟悉", 1), ("略懂皮毛", 2), ("普通", 3), ("相當熟悉", 4), ("非常熟悉", 5)]),
    ("quiz1", "P2-6 分散投資的主要目的最接近？",
     [("保證投資組合一定獲利", False), ("降低單一資產失靈對整體組合的衝擊", True), ("讓報酬率一定高於大盤", False)]),
    ("quiz2", "P2-7 某資產「流動性低」代表？",
     [("這個資產完全沒有風險", False), ("短時間內要用合理價格變現會比較困難", True), ("這個資產的報酬率一定比較高", False)]),
    ("cashflow", "P3-1 您每個月的收支狀況？", [("經常入不敷出", 0), ("大致打平", 1), ("固定有結餘", 2)]),
    ("emergency", "P3-2 是否有 3～6 個月生活費的緊急預備金？", [("有", True), ("沒有", False)]),
    ("debt", "P3-3 總負債（房貸除外）占總資產比例？",
     [("10% 以下", 0), ("10～30%", 1), ("30～50%", 2), ("50～70%", 3), ("70% 以上", 4)]),
    ("liquidity_high", "P3-4 未來 12 個月預估提領金額占投組比例？", [("低於 5%", False), ("5% 以上", True)]),
]


def calc_risk_need(growth_pct):
    """Risk Need：成長型資產佔比 <30% LOW、30-70% MODERATE、>70% HIGH（CFA IRP 門檻）"""
    return "LOW" if growth_pct < 30 else ("MODERATE" if growth_pct <= 70 else "HIGH")


def calc_risk_taking_ability(horizon, liquidity_high, resource_ok):
    """Risk-Taking Ability：CFA IRP 的 EITHER / ALL 非對稱邏輯"""
    if horizon == "short" or (liquidity_high and not resource_ok):
        return "LOW"                                         # 任一條件成立就是 LOW
    if horizon == "long" and not liquidity_high and resource_ok:
        return "HIGH"                                        # 三者同時成立才是 HIGH
    return "MODERATE"


def calc_behavioral_tolerance(elements):
    """Behavioral Loss Tolerance：六要素各 1-5 分加總 6-30；<=13 LOW、<=22 MODERATE、其餘 HIGH"""
    total = sum(elements.values())
    category = "LOW" if total <= 13 else ("MODERATE" if total <= 22 else "HIGH")
    return total, category


def integrate_final_type(need, ability, tolerance):
    """三因子整合（改編 CFA Appendix D）：紅燈規則 → 多數決 → Ability 上限 → 低容忍度提醒"""
    val = {"LOW": 1, "MODERATE": 2, "HIGH": 3}
    n, a, t = val[need], val[ability], val[tolerance]
    red_flag = n > a                                         # 想要的報酬超過能承擔的風險
    if red_flag:
        final = 1
    else:
        counts = pd.Series([n, a, t]).value_counts()
        modes = counts[counts == counts.max()].index
        base = int(modes[0]) if len(modes) == 1 else 2       # 三者互不相同 → 取中間 2
        final = min(base, a)
    return final, red_flag, t < final


def profile_investor(ans):
    """把一份問卷作答轉成風險輪廓（與作業一網頁的計算完全相同）"""
    correct = int(ans["quiz1"]) + int(ans["quiz2"])
    fin_knowledge = {0: 1, 1: 3, 2: 5}[correct]              # 客觀測驗答對 0/1/2 題 → 1/3/5 分
    resource_ok = ans["cashflow"] >= 1 and ans["emergency"] and ans["debt"] <= 1
    need = calc_risk_need(ans["growth_pct"])
    ability = calc_risk_taking_ability(ans["horizon"], ans["liquidity_high"], resource_ok)
    tol_total, tol_cat = calc_behavioral_tolerance({
        "risk_tol": ans["risk_tol"], "risk_pref": ans["risk_pref"], "perception": ans["perception"],
        "composure": ans["composure"], "exp_self": ans["exp_self"], "fin_knowledge": fin_knowledge})
    final, red_flag, low_tol = integrate_final_type(need, ability, tol_cat)
    overconf = max(0, ans["exp_self"] - fin_knowledge) / 4 * 100
    return {"need": need, "ability": ability, "tol_total": tol_total, "tol_cat": tol_cat,
            "final": final, "type": TYPE_NAME[final], "red_flag": red_flag,
            "low_tol_warning": low_tol, "overconfidence": overconf, "resource_ok": resource_ok}


def risk_aversion(final, tol_total):
    """風險類型 + 容忍度分數 → 風險趨避係數 A（類型決定區間，分數決定區間內的位置）"""
    a_min, a_max = A_BANDS[final]
    pos = (tol_total - 6) / 24                               # 6 分 → 0，30 分 → 1
    return a_max - pos * (a_max - a_min)


# %%
# 內建 4 位模擬投資人（作答是「輸入」，配置完全由後面的最佳化算出，沒有寫死任何權重）
SIM_INVESTORS = {
    "王阿姨（58 歲，準備退休）": dict(
        age=58, horizon="short", growth_pct=10, risk_tol=1, risk_pref=2, composure=1, perception=1,
        anxiety=4, herding=1, exp_self=2, quiz1=True, quiz2=False,
        cashflow=1, emergency=True, debt=0, liquidity_high=True),
    "陳先生（35 歲，上班族）": dict(
        age=35, horizon="mid", growth_pct=50, risk_tol=3, risk_pref=3, composure=3, perception=3,
        anxiety=3, herding=3, exp_self=3, quiz1=True, quiz2=False,
        cashflow=2, emergency=True, debt=1, liquidity_high=False),
    "林同學（22 歲，大學生）": dict(
        age=22, horizon="long", growth_pct=75, risk_tol=4, risk_pref=4, composure=5, perception=4,
        anxiety=2, herding=3, exp_self=4, quiz1=True, quiz2=True,
        cashflow=2, emergency=True, debt=0, liquidity_high=False),
    "張小姐（30 歲，3 年內要買房）": dict(       # 紅燈案例：想要高成長，但資金 3 年內要用
        age=30, horizon="short", growth_pct=90, risk_tol=5, risk_pref=5, composure=5, perception=4,
        anxiety=2, herding=5, exp_self=5, quiz1=True, quiz2=False,
        cashflow=2, emergency=True, debt=0, liquidity_high=False),
}


def ask_questionnaire():
    """互動模式：在終端機一題一題作答，輸入選項編號"""
    ans = {}
    print("\n=== 投資人風險評估問卷（輸入選項編號後按 Enter）===")
    for qid, text, opts in QUESTIONS:
        if opts is None:
            ans[qid] = int(input(f"{text} "))
            continue
        print(text)
        for k, (label, _) in enumerate(opts, 1):
            print(f"  {k}. {label}")
        while True:
            choice = input("  請選擇：").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(opts):
                ans[qid] = opts[int(choice) - 1][1]
                break
            print("  請輸入有效的選項編號")
    return ans


investors = dict(SIM_INVESTORS)
if INTERACTIVE:
    investors["您（現場作答）"] = ask_questionnaire()

profiles = {}
for name, ans in investors.items():
    p = profile_investor(ans)
    p["A"] = risk_aversion(p["final"], p["tol_total"])
    profiles[name] = p

profile_tbl = pd.DataFrame(profiles).T[["need", "ability", "tol_total", "tol_cat", "type",
                                        "red_flag", "low_tol_warning", "overconfidence", "A"]]
profile_tbl.columns = ["Risk Need", "Risk-Taking Ability", "容忍度分數", "Behavioral Tolerance",
                       "風險類型", "紅燈", "低容忍度提醒", "過度自信指數", "風險趨避係數A"]
print(profile_tbl.to_string())
profile_tbl.to_csv(OUT_DIR / "part1_investor_profiles.csv", encoding="utf-8-sig")

# %% [markdown]
# ## Part 2：資料、報酬與共變異數、效率前緣、MVP、最大 Sharpe 組合
# 價格資料沿用作業二（來源 yfinance 調整後收盤價，已與證交所官方資料核對）。
# μ = 日平均報酬 × 252，Σ = 日共變異數 × 252（與作業二相同，第三、四週講義的年化方式）。

# %%
if not DATA_FILE.exists():
    shutil.copy(HW2_DATA, DATA_FILE)            # 第一次執行時，從作業二的輸出複製一份資料
adj = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)[list(TICKERS)]
returns = adj.pct_change().dropna()
short = [t.replace(".TW", "") for t in TICKERS]
mu = (returns.mean() * TRADING_DAYS).values
Sigma = (returns.cov() * TRADING_DAYS).values
n = len(short)
print(f"資料期間 {adj.index[0].date()} 到 {adj.index[-1].date()}，{len(returns)} 個交易日報酬")
print(pd.DataFrame({"年化報酬": mu, "年化波動": np.sqrt(np.diag(Sigma))}, index=short).round(4).to_string())


def port_ret(w):
    return w @ mu


def port_vol(w):
    return np.sqrt(w @ Sigma @ w)


def solve(obj, cap, cons, x0_list, jac=None):
    """多個起點跑 SLSQP，取目標值最小且成功的解（避免卡在局部解或數值問題）"""
    best = None
    for x0 in x0_list:
        r = minimize(obj, x0, jac=jac, method="SLSQP", bounds=[(0.0, cap)] * n, constraints=cons,
                     options={"ftol": 1e-12, "maxiter": 3000})
        if r.success and (best is None or r.fun < best.fun - 1e-12):
            best = r
    assert best is not None, "所有起點都求解失敗"
    return np.clip(best.x, 0, None)


def starts(cap, k=8):
    """起點：等權重 + 幾組隨機權重（都先縮到符合上限）"""
    pts = [np.ones(n) / n] + [np.random.default_rng(s).dirichlet(np.ones(n)) for s in range(k)]
    return [np.minimum(p, cap) / np.minimum(p, cap).sum() for p in pts]


sum1 = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
results = {}
for label, cap in CAPS.items():
    # Global MVP：minimize wᵀΣw（放大 100 倍，和作業二相同的數值處理）
    w_mvp = solve(lambda w: 1e2 * (w @ Sigma @ w), cap, [sum1], starts(cap))
    # 最大 Sharpe（切點組合）：maximize (μᵀw − Rf) ÷ σ
    w_tan = solve(lambda w: -(port_ret(w) - RF) / port_vol(w), cap, [sum1], starts(cap))
    # 效率前緣：從 MVP 報酬到「上限內能達到的最高報酬」，每個目標報酬求最小波動
    w_max = solve(lambda w: -port_ret(w), cap, [sum1], starts(cap))
    targets = np.linspace(port_ret(w_mvp), port_ret(w_max), 120)
    f_vol, f_w = [], []
    for t in targets:
        cons_t = [sum1, {"type": "eq", "fun": lambda w, t=t: w @ mu - t}]
        w_t = solve(lambda w: 1e2 * (w @ Sigma @ w), cap, cons_t, [w_mvp, w_max] + starts(cap, 3))
        f_vol.append(port_vol(w_t))
        f_w.append(w_t)
    results[label] = dict(cap=cap, w_mvp=w_mvp, w_tan=w_tan, f_ret=targets,
                          f_vol=np.array(f_vol), f_w=np.array(f_w))
    sr = (port_ret(w_tan) - RF) / port_vol(w_tan)
    print(f"\n[{label}] MVP：報酬 {port_ret(w_mvp):.2%}、波動 {port_vol(w_mvp):.2%}  權重 {np.round(w_mvp, 4)}")
    print(f"[{label}] 最大 Sharpe：報酬 {port_ret(w_tan):.2%}、波動 {port_vol(w_tan):.2%}、"
          f"Sharpe {sr:.3f}  權重 {np.round(w_tan, 4)}")

# 檢查：無上限的 MVP 必須和作業二一致（波動 12.45%、報酬 16.57%）
r0 = results["無上限"]
assert abs(port_vol(r0["w_mvp"]) - 0.12448) < 1e-4 and abs(port_ret(r0["w_mvp"]) - 0.16570) < 1e-4
print("\n檢查通過：無上限 MVP 與作業二結果一致")

# %% [markdown]
# ## Part 3：依風險類型選出最適投組（效用函數最大化）
# 投資人可以把錢放在 5 檔 ETF 和定存（無風險資產）。對每位投資人求
#
#     maximize  U = E[Rp] − 0.5 × A × σp²
#     E[Rp] = Σ wᵢμᵢ + (1 − Σ wᵢ) × Rf，   σp² = wᵀΣw
#     限制：0 ≤ wᵢ ≤ 上限，Σ wᵢ ≤ 1（剩下放定存，不借錢）
#
# A 大 → 變異數的懲罰重 → 多放定存、靠近原點；A 小 → 往效率前緣右上方移動。

# %%
x0_cash = [np.ones(n) * 0.1] + [0.9 * w for w in starts(1.0, 4)]
no_lev = {"type": "ineq", "fun": lambda w: 1.0 - w.sum()}   # Σw ≤ 1：不借錢


def optimal_portfolio(A, cap):
    # 目標函數取負號（minimize = 最大化效用），放大 100 倍；並提供解析梯度 −(μ − Rf − AΣw)，求解更穩定
    w = solve(lambda w: -(port_ret(w) + (1 - w.sum()) * RF - 0.5 * A * (w @ Sigma @ w)) * 1e2,
              cap, [no_lev], [np.minimum(x, cap) for x in x0_cash],
              jac=lambda w: -(mu - RF - A * (Sigma @ w)) * 1e2)
    cash = max(0.0, 1 - w.sum())
    return w, cash, port_ret(w) + cash * RF, port_vol(w)


rows, alloc = [], {}
for label, cap in CAPS.items():
    res = results[label]
    for name, p in profiles.items():
        w, cash, er, vol = optimal_portfolio(p["A"], cap)
        # 檢查 1：權重非負、加總 = 1、不超過上限
        assert (w >= -1e-9).all() and (w <= cap + 1e-6).all() and abs(w.sum() + cash - 1) < 1e-9
        # 檢查 2：有放定存的人，股票部位的內部比例應等於最大 Sharpe 組合（兩基金分離定理）
        if cash > 1e-4:
            assert np.abs(w / w.sum() - res["w_tan"]).max() < 2e-3, "應落在 CML 上"
        # 檢查 3：沒放定存的人，必須落在效率前緣上（同報酬下波動不能比前緣低或高太多）
        else:
            assert abs(vol - np.interp(er, res["f_ret"], res["f_vol"])) < 2e-3, "應落在效率前緣上"
        alloc[(label, name)] = np.append(w, cash)
        rows.append({"情境": label, "投資人": name, "風險類型": p["type"], "A": round(p["A"], 2),
                     **{s: w[i] for i, s in enumerate(short)}, "定存": cash,
                     "預期年報酬": er, "年化波動": vol, "Sharpe": (er - RF) / vol})
alloc_tbl = pd.DataFrame(rows)
alloc_tbl.to_csv(OUT_DIR / "part3_optimal_allocations.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(alloc_tbl.round(4).to_string(index=False))
print("\n檢查通過：權重合法；有放定存者落在 CML 上，全部投入者落在效率前緣上")

# 改變作答 → 配置跟著改變（證明配置來自最佳化，不是寫死）
vols_main = alloc_tbl[alloc_tbl["情境"] == "上限40%"].set_index("投資人")["年化波動"]
print("主結果的年化波動：", {k: f"{v:.2%}" for k, v in vols_main.items()})

# %%
# A 的敏感度：A 從 2 到 40，最適組合的波動與定存比例怎麼變（用來說明 A 區間的設定）
A_grid = np.round(np.concatenate([np.arange(2, 10, 0.5), np.arange(10, 41, 1)]), 2)
sens = []
for label, cap in CAPS.items():
    for A in A_grid:
        w, cash, er, vol = optimal_portfolio(A, cap)
        sens.append({"情境": label, "A": A, "年化波動": vol, "預期年報酬": er, "定存": cash})
sens_tbl = pd.DataFrame(sens)
sens_tbl.to_csv(OUT_DIR / "part3_A_sensitivity.csv", index=False, encoding="utf-8-sig")
for label in CAPS:
    s_ = sens_tbl[sens_tbl["情境"] == label].set_index("A")
    print(f"[{label}] A=3 波動 {s_.loc[3, '年化波動']:.2%}｜A=8 {s_.loc[8, '年化波動']:.2%}｜"
          f"A=15 {s_.loc[15, '年化波動']:.2%}｜A=30 {s_.loc[30, '年化波動']:.2%}")

# %% [markdown]
# ## Part 4：圖、歷史回測與白話投資建議

# %%
ASSET_COLORS = ["#3b6fb6", "#7fb0dc", "#2f8f83", "#d4a72c", "#9b59b6", "#b0b0b0"]   # 5 檔 + 定存
labels6 = short + ["定存"]

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
for ax, label in zip(axes, CAPS):
    res = results[label]
    sel = res["f_ret"] >= port_ret(res["w_mvp"]) - 1e-12
    ax.plot(res["f_vol"][sel] * 100, res["f_ret"][sel] * 100, color="#1f4e79", lw=2.5, label="效率前緣（只有股票 ETF）")
    tv, tr = port_vol(res["w_tan"]), port_ret(res["w_tan"])
    ax.plot([0, tv * 100], [RF * 100, tr * 100], color="#555", ls="--", lw=1.6,
            label=f"CML（定存 {RF:.2%} ＋ 最大 Sharpe 組合）")
    ax.scatter(port_vol(res["w_mvp"]) * 100, port_ret(res["w_mvp"]) * 100, marker="*", s=260,
               color="#d62728", zorder=5, label="Global MVP")
    ax.scatter(tv * 100, tr * 100, marker="D", s=80, color="black", zorder=5, label="最大 Sharpe 組合")
    for i, s_ in enumerate(short):
        v_, m_ = np.sqrt(Sigma[i, i]), mu[i]
        ax.scatter(v_ * 100, m_ * 100, color="#999", s=30)
        ax.annotate(s_, (v_ * 100, m_ * 100), xytext=(5, -10), textcoords="offset points", fontsize=9, color="#666")
    sub = alloc_tbl[alloc_tbl["情境"] == label]
    for _, r in sub.iterrows():
        p = profiles[r["投資人"]]
        mk = "X" if p["red_flag"] else "o"
        ax.scatter(r["年化波動"] * 100, r["預期年報酬"] * 100, s=170, marker=mk, color=TYPE_COLOR[p["final"]],
                   edgecolor="white", linewidth=1.5, zorder=6)
        ax.annotate(f"{r['投資人'].split('（')[0]}｜{p['type']}\nA={p['A']:.1f}",
                    (r["年化波動"] * 100, r["預期年報酬"] * 100), textcoords="offset points",
                    xytext=(-10, 6) if p["final"] == 3 else (8, -4), ha="right" if p["final"] == 3 else "left",
                    fontsize=9.5, color=TYPE_COLOR[p["final"]], fontweight="bold")
    ax.set_title(f"效率前緣與各投資人的最適組合（{label}）", fontsize=13)
    ax.set_xlabel("年化波動 σ（%）", fontsize=12)
    ax.set_xlim(0, 31)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
axes[0].set_ylabel("年化預期報酬（%）", fontsize=12)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_efficient_frontier_investors.png", dpi=160)
plt.show()

# %%
# 資產配置比較圖（堆疊橫條，對應作業 PDF 的 Figure 2）
names = list(profiles)
fig, axes = plt.subplots(1, 2, figsize=(15, 0.9 * len(names) + 1.6), sharey=True)
for ax, label in zip(axes, CAPS):
    for row, name in enumerate(names):
        left = 0.0
        for j, wj in enumerate(alloc[(label, name)]):
            if wj > 1e-4:
                ax.barh(row, wj * 100, left=left, color=ASSET_COLORS[j], edgecolor="white")
                if wj >= 0.06:
                    ax.text(left + wj * 50, row, f"{wj:.0%}", ha="center", va="center", fontsize=9.5,
                            color="white" if j not in (1, 5) else "black")
                left += wj * 100
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{nm.split('（')[0]}｜{profiles[nm]['type']}" for nm in names], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("配置比例（%）", fontsize=11)
    ax.set_title(f"各投資人的最適資產配置（{label}）", fontsize=13)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ASSET_COLORS]
fig.legend(handles, labels6, loc="lower center", ncol=6, fontsize=10, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT_DIR / "fig2_allocation_comparison.png", dpi=160)
plt.show()

# %%
# A 敏感度圖：A 越大，波動越低、定存越多；灰色帶是三種類型的 A 區間
fig, ax1 = plt.subplots(figsize=(10, 4.8))
for label, ls in zip(CAPS, ["-", "--"]):
    s_ = sens_tbl[sens_tbl["情境"] == label]
    ax1.plot(s_["A"], s_["年化波動"] * 100, ls=ls, color="#1f4e79", lw=2, label=f"年化波動（{label}）")
s_ = sens_tbl[sens_tbl["情境"] == "上限40%"]
ax1.plot(s_["A"], s_["定存"] * 100, color="#888", lw=2, label="定存比例（上限40%）")
for k, (lo, hi) in A_BANDS.items():
    ax1.axvspan(lo, hi, color=TYPE_COLOR[k], alpha=0.12)
    ax1.text((lo + hi) / 2, 92, TYPE_NAME[k], ha="center", fontsize=11, color=TYPE_COLOR[k], fontweight="bold")
ax1.set_xlabel("風險趨避係數 A", fontsize=12)
ax1.set_ylabel("%", fontsize=12)
ax1.set_ylim(0, 100)
ax1.set_xlim(2, 40)
ax1.grid(alpha=0.3)
ax1.legend(loc="center right", fontsize=9.5)
ax1.set_title("A 值與最適組合的風險、定存比例", fontsize=13)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_A_sensitivity.png", dpi=160)
plt.show()

# %%
# 歷史回測（每日再平衡到目標權重的近似）：最大回撤 = 從最高點跌到最低點的最大跌幅
def backtest(w6):
    daily = returns.values @ w6[:n] + w6[n] * RF / TRADING_DAYS
    nav = np.cumprod(1 + daily)
    mdd = (nav / np.maximum.accumulate(nav) - 1).min()
    yearly = pd.Series(daily, index=returns.index).groupby(returns.index.year).apply(lambda x: np.prod(1 + x) - 1)
    return nav[-1] - 1, mdd, yearly.min(), yearly.idxmin()


bt_rows = []
for (label, name), w6 in alloc.items():
    tot, mdd, worst, worst_y = backtest(w6)
    bt_rows.append({"情境": label, "投資人": name, "期間累積報酬": tot, "最大回撤": mdd,
                    "最差日曆年報酬": worst, "最差年份": worst_y})
bt_tbl = pd.DataFrame(bt_rows)
bt_tbl.to_csv(OUT_DIR / "part4_backtest.csv", index=False, encoding="utf-8-sig")
print(bt_tbl.round(4).to_string(index=False))

# %%
# 白話投資建議（主結果：單一 ETF 上限 40%）
ETF_PLAIN = {"0050": "台股大盤", "0056": "台股高股息", "00646": "美股大盤", "00635U": "黃金", "00757": "美股科技",
             "定存": "銀行定存"}


def advice(name, amount=1_000_000):
    p = profiles[name]
    r = alloc_tbl[(alloc_tbl["情境"] == "上限40%") & (alloc_tbl["投資人"] == name)].iloc[0]
    b = bt_tbl[(bt_tbl["情境"] == "上限40%") & (bt_tbl["投資人"] == name)].iloc[0]
    w6 = alloc[("上限40%", name)]
    er, vol = r["預期年報酬"], r["年化波動"]
    lines = [f"【{name}】風險類型：{p['type']}（A = {p['A']:.1f}）",
             f"  問卷結果：Risk Need {p['need']}、Risk-Taking Ability {p['ability']}、"
             f"容忍度 {p['tol_total']} 分（{p['tol_cat']}）",
             f"  建議配置（以 {amount:,} 元為例）："]
    for j in np.argsort(-w6):
        if w6[j] > 1e-3:
            lines.append(f"    {labels6[j]:<7}{ETF_PLAIN[labels6[j]]:<6}{w6[j]:>6.1%}   約 {w6[j] * amount:>9,.0f} 元")
    lines += [f"  預期年報酬約 {er:.1%}，年化波動約 {vol:.1%}。",
              f"  一般年份（約 2/3 機率）報酬大約落在 {er - vol:.1%} 到 {er + vol:.1%} 之間；",
              f"  比較差的年份（約 5% 機率）可能低於 {er - 1.645 * vol:.1%}，以 {amount:,} 元計約"
              f"{'虧損' if er - 1.645 * vol < 0 else '僅賺'} {abs(er - 1.645 * vol) * amount:,.0f} 元。",
              f"  歷史回測（2018-12 到 2026-09）：最大回撤 {b['最大回撤']:.1%}，"
              f"最差的一年是 {b['最差年份']} 年（{b['最差日曆年報酬']:.1%}）。"]
    if p["red_flag"]:
        lines.append("  ⚠ 紅燈：您希望的報酬（Risk Need）高於您能承擔的風險（Risk-Taking Ability），"
                     "系統依規則改用保守配置。若要追求更高報酬，需要先延長投資期限或降低提領需求。")
    if p["low_tol_warning"]:
        lines.append("  ⚠ 提醒：您的心理承受度低於建議配置的風險等級，下跌時請避免恐慌賣出，必要時可再降低股票比例。")
    if p["overconfidence"] >= 50:
        lines.append(f"  ⚠ 提醒：自評知識高於測驗結果（過度自信指數 {p['overconfidence']:.0f}），"
                     "建議先熟悉基本觀念再加大投資。")
    lines.append("  ※ 以上依歷史資料估計，不代表未來報酬；建議每年或配置偏離超過 5 個百分點時再平衡一次。")
    return "\n".join(lines)


advice_text = "\n\n".join(advice(nm) for nm in profiles)
print(advice_text)
(OUT_DIR / "part4_investment_advice.txt").write_text(advice_text, encoding="utf-8")
