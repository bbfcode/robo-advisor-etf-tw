"""
問卷計分 → 風險輪廓 → 風險趨避係數 A。
規則來自作業一 scoring.js（CFA IRP 三因子與整合規則）。tests/test_js_parity.py 會用 Node 執行 scoring.js，
和這裡逐項比對；兩邊只要有一個改了規則沒同步，測試就會失敗。
"""
from collections import Counter

from .config import A_BANDS, TYPE_NAME

# 題目定義：(題號, 題目, [(選項文字, 存入的值), ...])；選項是 None 代表直接輸入數字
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

# 內建 4 位模擬投資人（作答是「輸入」，配置完全由最佳化算出，沒有寫死任何權重）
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

_VAL = {"LOW": 1, "MODERATE": 2, "HIGH": 3}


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


def calc_overconfidence(self_exp, test_score):
    """過度自信指數：自評知識高於測驗分數的落差，轉成 0-100"""
    return max(0, self_exp - test_score) / 4 * 100


def integrate_final_type(need, ability, tolerance):
    """三因子整合（改編 CFA Appendix D）：紅燈規則 → 多數決 → Ability 上限 → 低容忍度提醒"""
    n, a, t = _VAL[need], _VAL[ability], _VAL[tolerance]
    red_flag = n > a                                         # 想要的報酬超過能承擔的風險
    if red_flag:
        final = 1
    else:
        counts = Counter([n, a, t])
        top = max(counts.values())
        modes = [k for k, c in counts.items() if c == top]
        base = modes[0] if len(modes) == 1 else 2            # 三者互不相同 → 取中間 2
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
    return {"need": need, "ability": ability, "tol_total": tol_total, "tol_cat": tol_cat,
            "final": final, "type": TYPE_NAME[final], "red_flag": red_flag,
            "low_tol_warning": low_tol, "overconfidence": calc_overconfidence(ans["exp_self"], fin_knowledge),
            "resource_ok": resource_ok}


def risk_aversion(final, tol_total):
    """風險類型 + 容忍度分數 → 風險趨避係數 A（類型決定區間，分數決定區間內的位置）"""
    a_min, a_max = A_BANDS[final]
    pos = (tol_total - 6) / 24                               # 6 分 → 0，30 分 → 1
    return a_max - pos * (a_max - a_min)


def profile_with_A(ans):
    """問卷作答 → 風險輪廓 + A（一步到位，給 Dashboard 與其他模組用）"""
    p = profile_investor(ans)
    p["A"] = risk_aversion(p["final"], p["tol_total"])
    return p
