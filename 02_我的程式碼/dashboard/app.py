"""
理財機器人 Dashboard（B2B／顧問工具）

啟動：在「02_我的程式碼」資料夾執行
    python3 -m streamlit run dashboard/app.py

這支程式只負責「顯示與輸入」，所有數字都來自 robo_core.service.build()（有自動測試保護）。
流程：客戶問卷 → 風險類型與 A → 配置 → 風險預算與持股穿透 → 壓力測試 → 樣本外回測與再平衡 → 紅綠燈 → 稽核紀錄
"""
import copy
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 讓 Python 找得到 robo_core
from robo_core import audit, config, ledger, market, profiling, rebalance, registry, service, tco

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans TC", "PingFang TC", "Heiti TC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False
INK, MUTED, RULE = config.PALETTE["ink"], config.PALETTE["muted"], config.PALETTE["rule"]
matplotlib.rcParams.update({                          # 和獨立網頁同一套設計：淺底、深藍黑字、細格線、不要上右框線
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    "axes.edgecolor": RULE, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": RULE, "legend.frameon": False})

st.set_page_config(page_title="理財機器人 Dashboard", page_icon="📊", layout="wide")
EMOJI = {"綠": "🟢", "黃": "🟡", "紅": "🔴"}
COLORS = list(config.ASSET_COLORS.values())      # 5 檔 ETF + 定存，和獨立網頁同色
ASSET_PLAIN = {"0050": "台股大盤", "0056": "台股高股息", "00646": "美股大盤", "00635U": "黃金", "00757": "美股科技", "定存": "銀行定存"}


@st.cache_resource(show_spinner="載入市場資料…")
def get_md():
    return market.load_market()


def get_book(sim):
    return ledger.run(sim, list(sim["weights"].columns), *get_official())


@st.cache_data
def get_official():
    return ledger.official_closes(), ledger.dividends()


@st.cache_data(show_spinner="計算中…")
def get_rec(ans_json, method, cap, today_iso, modules, views_json):   # modules：已註冊的分析模組，加入快取鍵，新增模組後不會讀到舊結果
    return service.build(json.loads(ans_json), method, cap=cap, md=get_md(), today=dt.date.fromisoformat(today_iso),
                         views=json.loads(views_json))


@st.cache_data(show_spinner=False)
def get_a_curve(method, cap, views_json):
    return service.a_curve(get_md(), method, cap, views=json.loads(views_json))


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


# ---------------------------------------------------------------- 側欄：客戶與設定
st.sidebar.title("📊 理財機器人")
st.sidebar.caption("顧問工具（B2B）· 全部計算來自 robo_core，有自動測試保護")
sim_names = list(profiling.SIM_INVESTORS)
src = st.sidebar.selectbox("客戶", sim_names + ["自行填寫問卷（從陳先生的答案開始改）"])
method = st.sidebar.radio("配置方法", list(service.METHODS), format_func=lambda k: service.METHODS[k],
                          index=list(service.METHODS).index(config.DEFAULT_METHOD),
                          help="預設風險平價（2026-12-16 起）；方案 D 是原本的預設，E、S 是對照基準。")
views = None
if method == "BL":
    with st.sidebar.expander("🧭 我的觀點（BL）", expanded=True):
        st.caption("Q = 我認為的年化超額報酬；信心越高越往觀點偏離。三個預設觀點是示範，不是預測。")
        views = copy.deepcopy(config.DEFAULT_VIEWS)
        for k, v in enumerate(views):
            v["on"] = st.checkbox(v["name"], value=True, key=f"v_on{k}", help=v["why"])
            if v["on"]:
                v["Q"] = st.slider("Q（%）", -10.0, 15.0, v["Q"] * 100, 0.5, key=f"v_q{k}") / 100
                v["conf"] = st.slider("信心", 0.05, 0.95, v["conf"], 0.05, key=f"v_c{k}")
views_json = json.dumps(views)
cap = st.sidebar.slider("單一 ETF 上限", 0.20, 1.00, config.WEIGHT_CAP, 0.05)
today = st.sidebar.date_input("今天（資料新鮮度用）", dt.date.today())

base_name = src if src in sim_names else sim_names[1]
defaults = profiling.SIM_INVESTORS[base_name]

# ---------------------------------------------------------------- 問卷（預設用所選客戶的答案）
with st.expander("📝 問卷作答（可修改，下方結果即時重算）", expanded=src not in sim_names):
    answers, cols = {}, st.columns(3)
    for k, (qid, text, opts) in enumerate(profiling.QUESTIONS):
        with cols[k % 3]:
            key = f"{src}|{qid}"
            if opts is None:
                answers[qid] = int(st.number_input(text, 18, 100, int(defaults[qid]), key=key))
            else:
                labels = [o[0] for o in opts]
                idx = next((i for i, o in enumerate(opts) if o[1] == defaults[qid] and type(o[1]) is type(defaults[qid])), 0)
                answers[qid] = opts[labels.index(st.selectbox(text, labels, index=idx, key=key))][1]

rec = get_rec(json.dumps(answers, sort_keys=True), method, float(cap), today.isoformat(), tuple(registry.ANALYSES), views_json)
p, a, di = rec["profile"], rec["alloc"], rec["data_info"]
short6, w6 = rec["short"], a["w6"]

# ---------------------------------------------------------------- 頂部摘要
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("整體燈號", f"{EMOJI[rec['overall']]} {rec['overall']}燈")
c2.metric("風險類型", p["type"])
c3.metric("風險趨避係數 A", f"{p['A']:.1f}")
c4.metric("組合年化波動", pct(a["vol"]))
c5.metric("預期年報酬（僅供參考）", pct(a["er"]), help="用歷史資料估的預期報酬很不可靠（樣本外回測發現誤差約 9 到 11 個百分點），不能拿來對客戶承諾報酬。")
if p["red_flag"]:
    st.error("🔴 紅燈：客戶想要的報酬（Risk Need）高於能承擔的風險（Risk-Taking Ability），系統已依規則強制改用保守型。")

BUILTIN_MODULES = {"risk", "lookthrough", "overlap", "stress"}        # 已有專屬分頁的內建模組
extra_modules = [m for m in registry.analyses_in_order() if m.key not in BUILTIN_MODULES]   # 之後新增的模組自動長出分頁
fixed_tabs = ["總覽", "問卷與 A", "配置與風險", "壓力測試", "回測與再平衡", "稽核與限制", "再平衡監控"] + (["觀點（BL）"] if method == "BL" else [])
tabs = st.tabs(fixed_tabs + [m.title for m in extra_modules])

# ================================================================ 1. 總覽
with tabs[0]:
    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("建議配置")
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        left_x = 0.0
        for j, (s, w) in enumerate(zip(short6, w6)):
            if w > 1e-4:
                ax.barh(0, w * 100, left=left_x, color=COLORS[j], edgecolor="white", label=f"{s} {w:.0%}")
                left_x += w * 100
        ax.set_xlim(0, 100); ax.set_yticks([]); ax.set_xlabel("配置比例（%）")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, fontsize=8, frameon=False)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        amount = 1_000_000
        lines = [f"- **{s}**（{ASSET_PLAIN[s]}）{w:.1%}，約 {w * amount:,.0f} 元" for s, w in sorted(zip(short6, w6), key=lambda t: -t[1]) if w > 1e-3]
        st.markdown(f"以 {amount:,} 元為例：\n" + "\n".join(lines))
    with right:
        st.subheader("紅綠燈")
        st.dataframe(pd.DataFrame([{"燈": EMOJI[x["燈號"]], "項目": x["項目"], "數值": x["數值"], "規則": x["說明"]} for x in rec["lights"]]),
                     hide_index=True, width="stretch")
        st.caption("紅綠燈門檻與出處：單一股票 10%／20%（《證券投資信託基金管理辦法》第 10 條的 10% 單一持股限制）、單一 ETF 風險貢獻 50%／60%（第 7 週風險預算）、最大回撤依問卷的可承受虧損。")
        mdd = rec["stress"]["hist"].set_index("窗口").loc["最大回撤"]
        eq = rec["stress"]["exposure"]
        st.markdown(f"**壞情況長什麼樣**：這組配置套進 2018 到 2026 的歷史，最大回撤 **{pct(mdd['報酬'])}**（{mdd['起']} 到 {mdd['迄']}）；"
                    f"若股票類一起跌 30%，約損失 **{pct(eq * 0.30)}**，以 100 萬計約 {eq * 0.30 * 1_000_000:,.0f} 元。")

# ================================================================ 2. 問卷與 A
with tabs[1]:
    st.subheader("三因子與風險趨避係數 A")
    f1, f2, f3 = st.columns(3)
    f1.metric("Risk Need（想要的報酬）", p["need"])
    f2.metric("Risk-Taking Ability（能承擔的風險）", p["ability"])
    f3.metric("Behavioral Loss Tolerance", f"{p['tol_total']} 分（{p['tol_cat']}）")
    lo, hi = config.A_BANDS[p["final"]]
    st.markdown(f"類型決定 A 的區間，容忍度分數決定在區間內的位置：**{p['type']}** 的 A 區間是 {lo:.0f} 到 {hi:.0f}，"
                f"這位客戶落在 **{p['A']:.1f}**。公式：A = A_max − (容忍度分數 − 6) ÷ 24 × (A_max − A_min)。")
    if p["low_tol_warning"]:
        st.warning("提醒：客戶心理承受度低於建議配置的風險等級，下跌時請避免恐慌賣出。")
    if p["overconfidence"] >= 50:
        st.warning(f"提醒：自評知識高於測驗結果（過度自信指數 {p['overconfidence']:.0f}）。")
    st.markdown("**A 的敏感度**：A 越大越保守，配置往定存移動。紅線是這位客戶的位置。")
    curve = get_a_curve(method, float(cap), views_json)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(curve["A"], [curve[s] * 100 for s in config.SHORT] + [curve["定存"] * 100], labels=short6, colors=COLORS, alpha=0.9)
    for k, (l_, h_) in config.A_BANDS.items():
        ax.axvline(l_, color="k", lw=0.6, ls="--")
        ax.text((l_ + h_) / 2, 102, config.TYPE_NAME[k], ha="center", fontsize=9)
    ax.axvline(p["A"], color="red", lw=2)
    ax.set_xlim(2, 40); ax.set_ylim(0, 108); ax.set_xlabel("風險趨避係數 A"); ax.set_ylabel("配置（%）")
    ax.legend(loc="center right", fontsize=8)
    st.pyplot(fig); plt.close(fig)
    st.caption("A 的區間（保守 15–30、穩健 8–15、積極 3–8）是依本資料校準的設計判斷，沒有學術來源直接支持；教科書常見的 A 為 2 到 10。")

# ================================================================ 3. 配置與風險
with tabs[2]:
    r = rec["risk"]
    st.subheader("風險預算：資本權重不等於風險權重")
    tbl = pd.DataFrame({"資產": short6, "說明": [ASSET_PLAIN[s] for s in short6], "資本權重": list(w6),
                        "風險權重": list(r["rw"]) + [0.0]})
    st.dataframe(tbl.style.format({"資本權重": "{:.1%}", "風險權重": "{:.1%}"}), hide_index=True, width="stretch")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(short6))
    ax.bar(x - 0.2, tbl["資本權重"] * 100, 0.4, color=config.ASSET_COLORS["定存"], label="資本權重（錢放多少）")
    ax.bar(x + 0.2, tbl["風險權重"] * 100, 0.4, color=INK, label="風險權重（風險占多少）")
    ax.set_xticks(x); ax.set_xticklabels(short6); ax.set_ylabel("%"); ax.legend(fontsize=9)
    st.pyplot(fig); plt.close(fig)
    st.subheader("穿透式持股：買了 ETF 之後，單一股票實際占多少")
    lt = pd.DataFrame(rec["lookthrough"][:10], columns=["股票", "占全部資金"])
    c_a, c_b = st.columns([1, 1])
    c_a.dataframe(lt.style.format({"占全部資金": "{:.1%}"}), hide_index=True, width="stretch")
    with c_b:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.barh(lt["股票"][::-1], lt["占全部資金"][::-1] * 100, color=config.ASSET_COLORS["0050"])
        ax.set_xlabel("占全部資金（%）")
        st.pyplot(fig); plt.close(fig)
    st.subheader("ETF 兩兩持股重疊度")
    ov = rec["overlap"]
    st.dataframe((ov * 100).round(1).style.format("{:.1f}%"), width="stretch")
    st.caption(f"持股資料是 {rec['data_info']['holdings_asof'][1]} 前後的快照，不是回測期間的持股；00646 只比對與 00757 相同的成分股；00635U 是黃金期貨，沒有股票。")

# ================================================================ 4. 壓力測試
with tabs[3]:
    st_ = rec["stress"]
    st.subheader(f"歷史最糟窗口（這組配置套進 2018-12 到 {rec['data_info']['price_asof']:%Y-%m}）")
    h = st_["hist"].copy()
    h["報酬"] = h["報酬"].map(pct)
    st.dataframe(h, hide_index=True, width="stretch")
    st.subheader("壓力情境：如果那段期間的波動與相關性持續一整年")
    sc = st_["scen"].copy()
    sc["組合年化波動"] = sc["組合年化波動"].map(pct)
    sc["相對基準"] = sc["相對基準"].map(lambda v: f"{v:.2f} 倍")
    sc["95%一年期損失"] = sc["95%一年期損失"].map(pct)
    st.dataframe(sc, hide_index=True, width="stretch")
    st.markdown("**股票類 ETF 之間的平均相關係數**（老師：壓力期相關性會升高）：")
    st.dataframe(st_["corr"].map(lambda v: f"{v:.2f}").to_frame(), width="stretch")
    st.subheader("股市衝擊：股票類 ETF 一起下跌")
    shock = st.slider("股票類下跌幅度", 0, 60, 30, 5, format="%d%%")
    loss = st_["exposure"] * shock / 100
    st.metric(f"股票類跌 {shock}%，組合損失", pct(loss), f"約 {loss * 1_000_000:,.0f} 元（以 100 萬計）", delta_color="off")
    st.caption("假設黃金與定存不變（假設值，不是預測）。95% 損失 = 1.645 × 波動（常態、平均報酬 0），實際市場尾端更厚，是下限。"
               "**流動性變差沒有資料可量，沒有測。**")

# ================================================================ 5. 回測與再平衡
with tabs[4]:
    st.subheader(f"樣本外回測（walk-forward）：每年只用過去資料重新配置，隔年檢驗（2021～{rec['data_info']['price_asof']:%Y-%m}）")
    o = rec["oos"].copy()
    show = o[["方案", "名稱", "Sharpe", "年化報酬", "年化波動", "最大回撤", "年平均換手"]].copy()
    for c in ["年化報酬", "年化波動", "最大回撤", "年平均換手"]:
        show[c] = show[c].map(pct)
    show["Sharpe"] = show["Sharpe"].map(lambda v: f"{v:.2f}")
    st.dataframe(show, hide_index=True, width="stretch")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for m, d in rec["oos_daily"].items():
        ax.plot((1 + d).cumprod() * 100, label=service.METHODS[m], lw=2 if m == method else 1.2)
    ax.set_ylabel("淨值（測試期起點 = 100）"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    st.pyplot(fig); plt.close(fig)
    st.info("只有一段測試期（台股大多頭）、沒有交易成本與顯著性檢定。方案 D 比樣本平均穩定；『只看風險』E 這段期間更好，"
            "但它幾乎不看報酬、各客戶差異小，所以只當對照基準。不能宣稱任何方案在所有時期都較好。")
    if rec["targets"] is None:
        st.warning("所選方案（BL）不參與樣本外回測與再平衡模擬：歷史上沒有「當時」的市場規模與觀點可用，硬回測會偷看未來。上表是對照方案（S、D、E）的樣本外結果。")
    else:
        st.markdown("**所選方案每年的目標權重**")
        t = rec["targets"]
        fig, ax = plt.subplots(figsize=(10, 3.4))
        bottom = np.zeros(len(t))
        for j, s in enumerate(short6):
            ax.bar(t.index.astype(str), t[s] * 100, bottom=bottom, color=COLORS[j], label=s, edgecolor="white")
            bottom += t[s].values * 100
        ax.set_ylabel("%"); ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
        st.pyplot(fig); plt.close(fig)
        st.subheader("再平衡策略比較")
        cost = st.select_slider("單邊交易成本（假設值，不是查證過的費率）", options=[0.0, 0.001, 0.003], value=0.003, format_func=lambda v: f"{v:.1%}")
        rb = rec["rebalance"]
        rb = rb[rb["單邊成本"] == cost][["策略", "Sharpe", "年化報酬", "最大回撤", "交易天數", "年均換手", "成本拖累", "年中最大漂移"]].copy()
        rb["策略"] = rb["策略"].map({"daily": "每天（舊假設）", "annual": "每年", "quarterly": "每季", "band": "區間式（偏離 > 5%）"})
        for c in ["年化報酬", "最大回撤", "年均換手", "成本拖累", "年中最大漂移"]:
            rb[c] = rb[c].map(pct)
        rb["Sharpe"] = rb["Sharpe"].map(lambda v: f"{v:.2f}")
        st.dataframe(rb, hide_index=True, width="stretch")
        st.caption("『每天再平衡』是前面回測隱含的簡化假設，現實做不到（每年買賣超過 100% 的資金）。結果來自一條多頭路徑，不能推論每年再平衡一定最好。")

# ================================================================ 6. 稽核與限制
with tabs[5]:
    st.subheader("稽核軌跡")
    st.markdown(f"- 價格資料截止日：**{di['price_asof']}**（{di['n_returns']:,} 筆日報酬）\n"
                f"- 持股快照日期：**{di['holdings_asof'][0]} 到 {di['holdings_asof'][1]}**\n"
                f"- 最舊資料距今：**{di['age_days']} 天**\n- 模型版本：{config.MODEL_VERSION}，程式碼版本：{audit.git_commit() or '（無 git）'}")
    record = audit.make_record(answers, rec, float(cap), config.RF)
    b1, b2 = st.columns(2)
    if b1.button("💾 儲存這次建議的稽核紀錄"):
        st.session_state["last_audit"] = str(audit.save(record))
        st.success(f"已儲存：{st.session_state['last_audit']}")
    if b2.button("🔁 重現驗證最近一份紀錄") and st.session_state.get("last_audit"):
        v = audit.verify(audit.load(st.session_state["last_audit"]), get_md())
        (st.success if v["結果可重現"] else st.error)(v["說明"])
        st.json(v)
    with st.expander("這次建議的完整稽核紀錄（JSON）"):
        st.json(record)
    st.subheader("這個機器人的限制（誠實版）")
    st.markdown(
        "- **預期報酬不可靠**：用歷史平均當預期，樣本外回測誤差約 9 到 11 個百分點；Sharpe 從樣本內約 1.2～1.3 掉到樣本外約 0.6～0.9。\n"
        "- **回測只有一條多頭路徑**（2021～2026 台股），沒有交易成本與顯著性檢定。\n"
        "- **交易成本是假設值**，TCO 分析還沒做。\n"
        "- **持股是 MoneyDJ 最新一期的快照**，不是回測期間的持股；用 研究模組/資料/下載ETF持股.py 手動更新。\n"
        "- **流動性風險沒有測**。\n"
        "- **紅綠燈門檻**有出處（見紅綠燈分頁），但仍是政策參數，可在 config.LIGHTS 調整；A 的區間是設計判斷，沒有學術來源直接支持。\n"
        f"- 只有 5 檔 ETF，沿用作業二，沒有做 ETF 選擇流程；價格資料目前到 {rec['data_info']['price_asof']}。\n"
        "- 本工具為課程作業，**不是投資建議**。")

# ================================================================ 7.（選 BL 時）觀點與先驗後驗
if method == "BL":
    with tabs[7]:
        d = a["detail"]
        names = rec["md_short"]
        st.subheader("Black-Litterman：市場先驗 + 我的觀點 → 後驗報酬 → 這位客戶的配置")
        st.caption(f"先驗 Π = δ × Σ × 市場權重，市場的 δ = {config.BL_MARKET_DELTA}（假設）、τ = {config.BL_TAU}（假設）；"
                   f"市場權重 = 5 檔 ETF 的基金規模比例（近似市場組合，0050 占約 74%）。最後求配置用的是**這位客戶自己的 A = {p['A']:.1f}**。")
        l, r = st.columns(2)
        with l:
            st.markdown("**預期超額報酬（年化 %）：歷史平均 vs 先驗 Π vs 後驗**")
            hist_ex = (get_md().mu - config.RF) * 100
            fig, ax = plt.subplots(figsize=(6, 3.4))
            x, wd = np.arange(len(names)), 0.27
            ax.bar(x - wd, hist_ex, wd, label="歷史平均", color=config.ASSET_COLORS["定存"])
            ax.bar(x, d["Pi"] * 100, wd, label="先驗 Π", color=config.ASSET_COLORS["00646"])
            ax.bar(x + wd, d["mu_bl"] * 100, wd, label="後驗 μ_BL", color=INK)
            ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
            st.pyplot(fig); plt.close(fig)
        with r:
            st.markdown("**這位客戶的配置：BL vs 其他方案**")
            cmp_ = {"BL": a["w6"]}
            for m in (config.DEFAULT_METHOD, "D"):
                cmp_[m] = service.allocate(get_md(), p["A"], m, float(cap))["w6"]
            tbl = pd.DataFrame({k: v * 100 for k, v in cmp_.items()}, index=short6).round(1)
            st.dataframe(tbl, width="stretch")
            st.caption("同一位客戶、同一個 A、同樣的上限，只有預期報酬的來源不同。")
        st.markdown("**我的觀點（P、Q、信心）**")
        if len(d["Q"]):
            act = [v for v in rec["views"] if v.get("on", True)]
            vt = pd.DataFrame({"觀點": [v["name"] for v in act], "Q（%）": d["Q"] * 100, "市場先驗對同一件事的看法（%）": (d["P"] @ d["Pi"]) * 100,
                               "差距 Q−PΠ（百分點）": d["views_gap"] * 100, "信心": d["conf"], "Ω": np.diag(d["Omega"])})
            st.dataframe(vt.round(4), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(d["P"], columns=names, index=[v["name"] for v in act]), width="stretch")
        else:
            st.info("目前沒有啟用任何觀點：後驗 = 先驗，配置只反映市場隱含的報酬。")
        st.warning("市場權重只是 5 檔 ETF 的規模比例；δ、τ 與信心換算成 Ω 都是假設；觀點是示範用的主觀看法，不是預測。"
                   "BL 不參與樣本外回測（歷史上沒有當時的市場規模與觀點）。另外：客戶的 A 區間是依歷史報酬校準的，"
                   "BL 的預期報酬比歷史平均低得多，所以同一個 A 會得到更保守（定存更多）的配置。")

# ================================================================ 之後新增的模組（自動出現）
# ================================================================ 7. 再平衡監控
POLICY_NAMES = {"annual": "每年（日曆式）", "quarterly": "每季（日曆式）", "band": "區間式（年初換目標＋偏離超過門檻）", "daily": "每天（舊假設）"}
with tabs[6]:
    st.subheader("再平衡監控（用歷史資料模擬，測試期 2021 起）")
    if rec["targets"] is None:
        st.warning("所選方案（BL）沒有逐年目標權重，無法模擬再平衡監控。請改選 D、E 或 S。")
    else:
        m1, m2, m3 = st.columns(3)
        policy = m1.selectbox("再平衡規則", list(POLICY_NAMES), index=2, format_func=POLICY_NAMES.get)
        band = m2.slider("警戒門檻（絕對偏離，百分點）", 1, 10, 5) / 100
        cost = m3.select_slider("單邊交易成本（假設值）", options=[0.0, 0.001, 0.003], value=0.003, format_func=lambda v: f"{v:.1%}", key="mon_cost")
        sim = rebalance.simulate(get_md().returns, rec["targets"], policy, band=band, cost=cost)
        diff, rel = rebalance.drift_table(sim)
        dates = [d.date() for d in sim["daily"].index]
        obs = st.slider("觀察日", min_value=dates[0], max_value=dates[-1], value=dates[-1], key="mon_obs")
        i = max(0, int(np.searchsorted(np.array(dates), obs, side="right")) - 1)
        st.markdown(f"**{dates[i]}（再平衡前的權重）**")
        rows = []
        for name in sim["weights"].columns:
            tgt, act = float(sim["targets"].iloc[i][name]), float(sim["weights"].iloc[i][name])
            ab, rl = float(diff.iloc[i][name]), rel.iloc[i][name]
            status = "🔴 警戒" if ab > band else ("🟡 接近" if ab > 0.6 * band else "🟢 正常")
            rows.append({"資產": f"{name}（{ASSET_PLAIN.get(name, '')}）", "目標": pct(tgt), "實際": pct(act),
                         "絕對偏離（百分點）": f"{ab * 100:.2f}", "相對偏離": "—" if pd.isna(rl) else pct(float(rl)), "狀態": status})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        worst = float(diff.iloc[i].max())
        (st.error if worst > band else st.success)(f"最大絕對偏離 {worst * 100:.2f} 個百分點，警戒門檻 {band * 100:.0f} 個百分點："
                                                     + ("已觸發警戒。" if worst > band else "未觸發。"))
        fig, ax = plt.subplots(figsize=(10, 3.4))
        ax.plot(diff.index, diff.max(axis=1) * 100, lw=1.2, color=INK, label="最大絕對偏離")
        ax.axhline(band * 100, color=config.PALETTE["stop"], ls="--", label=f"警戒門檻 {band * 100:.0f}")
        trade_days = sim["turnover"].index[sim["turnover"] > 0]
        ax.scatter(trade_days, [0] * len(trade_days), marker="|", s=120, color=config.ASSET_COLORS["00646"], label="再平衡日")
        ax.axvline(pd.Timestamp(dates[i]), color=MUTED, lw=1)
        ax.set_ylabel("百分點"); ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3)
        st.pyplot(fig); plt.close(fig)
        ts = rebalance.turnover_summary(sim, cost)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("再平衡次數", ts["再平衡次數"])
        k2.metric("單邊週轉率（年）", pct(ts["單邊週轉率（年）"]))
        k3.metric("雙邊週轉率（年）", pct(ts["雙邊週轉率（年）"]))
        k4.metric("交易成本（bps／年）", f"{ts['成本（bps，每年）']:.1f}", help="1 個百分點 = 100 bps。成本率是假設值，不是查證過的費率。")
        st.markdown("**交易紀錄**（真實帳本：起始本金 100 萬；判斷日前一個交易日的證交所收盤價成交、整數股、"
                    "手續費 0.1425%（最低 1 元）、賣出證交稅 0.1%、現金股利入帳、0050 分割）")
        book = get_book(sim)
        log = book["trades"]
        rc = ledger.reconcile(book, sim)
        st.caption(f"帳本年化報酬 {rc['帳本年化報酬']:.2%}（權重式回測 {rc['回測年化報酬']:.2%}，差 {rc['年化差距']:+.2%}）；"
                   f"實付手續費 {rc['實付手續費']:,.0f} 元、交易稅 {rc['實付交易稅']:,.0f} 元")
        cost_row = tco.summarize(book)
        c1, c2, c3 = st.columns(3)
        c1.metric("持有總成本（每年每 100 萬）", f"{cost_row['每年每 100 萬約（元）']:,.0f} 元",
                  help="ETF 內扣費用＋實付手續費與交易稅。內扣費用已經反映在 ETF 價格裡，回測報酬沒有重複扣。")
        c2.metric("ETF 內扣費用", f"{cost_row['內扣費用（bps／年）']:.1f} bps／年",
                  help="投信投顧公會 2025 全年實際費用率（00635U 為契約費率），出處見 研究模組/資料/ETF費用率.csv")
        c3.metric("實付交易成本", f"{cost_row['交易成本（bps／年）']:.1f} bps／年")
        st.dataframe(log.style.format({"成交價": "{:,.2f}", "股數": "{:,.0f}", "金額": "{:,.0f}", "手續費": "{:,.0f}", "交易稅": "{:,.0f}"}),
                     hide_index=True, width="stretch")
        st.download_button("⬇️ 下載交易紀錄（CSV）", log.to_csv(index=False).encode("utf-8-sig"), "trade_log.csv", "text/csv")

for tab, m in zip(tabs[len(fixed_tabs):], extra_modules):
    with tab:
        result = rec[m.key]
        if m.render:
            m.render(st, result)
        elif hasattr(result, "to_frame") or hasattr(result, "columns"):
            st.dataframe(result, width="stretch")
        else:
            st.json(result)
