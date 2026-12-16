"""
說明書第 6 章「結果」由 run_backtest.py 的輸出產生，不手抄數字。

執行：/usr/bin/python3 產生說明書結果章.py          （改寫 docs/說明書.md 兩個標記之間的內容）
      /usr/bin/python3 產生說明書結果章.py --check  （只檢查說明書是不是最新的；測試用）
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from robo_core import config

HERE = Path(__file__).resolve().parent
MANUAL = HERE / "docs" / "說明書.md"
OUT = config.FINAL_OUT
START = "<!-- 第 6 章：以下由 產生說明書結果章.py 產生，不要手改 -->"
END = "<!-- 第 6 章：自動產生結束 -->"
START8 = "<!-- 第 8 章：以下由 產生說明書結果章.py 產生，不要手改 -->"
END8 = "<!-- 第 8 章：自動產生結束 -->"
ML_OUT = OUT / "ML兩條線"
CLIENTS = ("王阿姨", "陳先生", "林同學", "張小姐")
NAMES = {"RP": "風險平價", "D": "方案 D（Bayes-Stein 收縮＋換手上限）", "E": "方案 E（只看風險）", "S": "樣本平均"}


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def table(rows, head):
    """純文字空格對齊表（中文字算 2 格寬）"""
    def w(s):
        return sum(2 if ord(c) > 0x2E80 else 1 for c in str(s))
    cols = list(zip(head, *rows))
    width = [max(w(c) for c in col) for col in cols]
    line = lambda r: "  ".join(str(c) + " " * (width[i] - w(c)) for i, c in enumerate(r)).rstrip()
    return "```text\n" + "\n".join([line(head)] + [line(r) for r in rows]) + "\n```"


def load(out=OUT):
    summ = pd.read_csv(out / "摘要.csv", encoding="utf-8-sig").set_index("客戶")
    perf = {c: pd.read_csv(out / c / "樣本外績效.csv", encoding="utf-8-sig").set_index("方案") for c in CLIENTS}
    reb = {c: pd.read_csv(out / c / "再平衡策略比較.csv", encoding="utf-8-sig") for c in CLIENTS}
    rec = {c: pd.read_csv(out / c / "帳本對帳.csv", encoding="utf-8-sig").iloc[0] for c in CLIENTS}
    tco = {c: pd.read_csv(out / c / "持有總成本.csv", encoding="utf-8-sig").iloc[0] for c in CLIENTS}
    import json
    man = json.loads((out / "manifest.json").read_text())
    return summ, perf, reb, rec, tco, man


def render(out=OUT):
    summ, perf, reb, rec, tco, man = load(out)
    p = man["參數"]
    first = p["樣本外第一個測試年"]
    end = man["資料"]["期間"][1]
    L = [START, ""]
    m = p["方案"]
    mname = NAMES.get(m, m)
    extra = (f"換手上限 {pct(p['換手上限'], 0)}、" if p.get("換手上限") else "") + \
            (f"預期 Sharpe 在 {p['上線年']} 年上線時估一次（{p['上線時預期Sharpe']:.2f}）、" if p.get("上線時預期Sharpe") else "")
    L.append(f"測試期間：{first}-01 起到 {end}（每年底只用當時以前的資料配置，隔年才面對沒看過的報酬）。"
             f"正式方法 {mname}、單檔上限 {pct(p['單檔上限'], 0)}、{extra}"
             f"再平衡「偏離 {p['門檻'] * 100:.0f} 個百分點才調」、單邊成本 {p['單邊成本'] * 1e4:.0f} bps、"
             f"無風險利率 {pct(p['無風險利率'])}。數字全部來自 `03_我的產出結果/期末作品_輸出/`。")
    L += ["", f"### 6.1 四位模擬客戶（{mname}，正式版）", ""]
    rows = []
    for c in CLIENTS:
        s, d = summ.loc[c], perf[c].loc[m]
        rows.append([c, s["風險類型"], f"{s['A']:.2f}", pct(d["年化報酬"]), pct(d["年化波動"]), f"{d['Sharpe']:.2f}",
                     pct(d["最大回撤"]), int(s["交易筆數"]), f"{tco[c]['每年每 100 萬約（元）']:,.0f}"])
    L.append(table(rows, ["客戶", "類型", "A", "年化報酬", "年化波動", "Sharpe", "最大回撤", "交易筆數", "每年每百萬成本（元）"]))
    order = sorted(CLIENTS, key=lambda c: summ.loc[c, "A"], reverse=True)
    mono = all(perf[a].loc[m, "年化波動"] <= perf[b].loc[m, "年化波動"] for a, b in zip(order, order[1:]))
    L += ["", f"A 越大（越怕風險）波動越小：{'四位客戶完全照 A 的順序排列' if mono else '有客戶沒照 A 的順序排列，要檢查'}"
              f"（{' > '.join(order)}，A 由大到小）。成本含 ETF 內扣費用與實付手續費、稅（7.2 節）。"]

    L += ["", "### 6.2 四種配置方法（樣本外）", ""]
    keys = ("S", "D", "E", "RP")
    rows = []
    for c in CLIENTS:
        f = perf[c]
        rows.append([c] + [f"{f.loc[k, 'Sharpe']:.2f}／{pct(f.loc[k, '最大回撤'])}" for k in keys])
    L.append(table(rows, ["客戶", "S 樣本平均（作業三）", "D 收縮＋換手上限", "E 只看風險", "RP 風險平價（正式）"]))
    d_beats_s = sum(perf[c].loc["D", "Sharpe"] > perf[c].loc["S", "Sharpe"] for c in CLIENTS)
    rp_beats = sum(perf[c].loc["RP", "Sharpe"] > max(perf[c].loc[k, "Sharpe"] for k in ("S", "D", "E")) for c in CLIENTS)
    L += ["", f"格式：Sharpe／最大回撤。D 的 Sharpe 高於 S 的客戶 {d_beats_s} 位（4 位中）；"
              f"風險平價高於其他三種的客戶 {rp_beats} 位。E 和風險平價都不靠「估哪一檔會漲多少」，"
              "它們贏 D 代表這段期間估計報酬本身很難做準。原本的正式方案 D 在 2026-11-06 事先決定；"
              "2026-12-16 看過這張表與 0050 對照後改成風險平價，所以另用 2010–2020 的延伸資料檢查（4.4 節），不只靠這段期間。"]

    L += ["", f"### 6.3 再平衡方式（單邊成本 {p['單邊成本'] * 1e4:.0f} bps）", ""]
    names = {"daily": "每天", "annual": "每年", "quarterly": "每季", "band": "偏離才調（正式）"}
    rows = []
    for c in CLIENTS:
        r = reb[c][reb[c]["單邊成本"] == p["單邊成本"]].set_index("策略")
        rows.append([c] + [f"{r.loc[k, 'Sharpe']:.2f}／{r.loc[k, '交易天數']:.0f} 天" for k in names])
    L.append(table(rows, ["客戶"] + list(names.values())))
    L += ["", "格式：Sharpe／有交易的天數。每天調整的成本拖累最大；偏離才調用很少的交易天數，把漂移控制在門檻內（第 7 章）。"]

    L += ["", "### 6.4 真實帳本對帳（整數股、實際手續費與稅）", ""]
    rows = [[c, pct(rec[c]["帳本年化報酬"], 2), pct(rec[c]["回測年化報酬"], 2), f"{rec[c]['年化差距'] * 100:+.2f}",
             f"{rec[c]['日報酬相關係數']:.4f}", f"{rec[c]['實付手續費'] + rec[c]['實付交易稅']:,.0f}"] for c in CLIENTS]
    L.append(table(rows, ["客戶", "帳本年化", "權重回測年化", "差距（百分點）", "日報酬相關", "實付手續費＋稅（元）"]))
    gap = max(abs(rec[c]["年化差距"]) for c in CLIENTS)
    L += ["", f"兩種算法的年化報酬最多差 {gap * 100:.2f} 個百分點，差距來自整數股的零頭現金、手續費取整與股利入帳時點，"
              "不是算錯（7.1 節）。", "", END]
    return "\n".join(L)


def yes(b):
    return "通過" if b else "未通過"


def render_ml(out=ML_OUT):
    import json
    v = json.loads((out / "轉正判定.json").read_text())
    cl = {k: pd.read_csv(out / f"客戶_{k}.csv", encoding="utf-8-sig").set_index("客戶") for k in ("報酬線", "風險線")}
    q = pd.read_csv(out / "報酬線_訊號品質.csv", encoding="utf-8-sig").set_index("模型")
    vq = pd.read_csv(out / "風險線_預測品質.csv", encoding="utf-8-sig").set_index("模型")
    dec = pd.read_csv(out / "報酬線_結構拆解.csv", encoding="utf-8-sig").set_index("客戶")
    perm = pd.read_csv(out / "置換檢定.csv", encoding="utf-8-sig")
    rv = pd.read_csv(out / "風險線_各模型客戶表現.csv", encoding="utf-8-sig").set_index("風險預測")
    L = [START8, "", "數字全部來自 `03_我的產出結果/期末作品_輸出/ML兩條線/`（圖也在同一個資料夾）。", "",
         "**轉正判定**", ""]
    rows = [[k, yes(x["條件1_四位客戶Sharpe都不輸方案D"]), yes(x["條件2_四位客戶最大回撤都較小"]),
             f"{x['條件3_置換檢定p值']:.2f}（{yes(x['條件3_通過'])}）", "轉正" if x["轉正"] else "不轉正，維持方案 D"]
            for k, x in v.items()]
    L.append(table(rows, ["線", "條件 1 Sharpe 不輸", "條件 2 回撤較小", "條件 3 置換檢定 p", "結果"]))
    L += ["", "**客戶層級（2022-01 起，Sharpe／最大回撤）**", ""]
    rows = []
    for c in CLIENTS:
        r, k = cl["報酬線"].loc[c], cl["風險線"].loc[c]
        rows.append([c, f"{r['Sharpe（方案D）']:.2f}／{pct(r['最大回撤（方案D）'])}",
                     f"{r['Sharpe（ML）']:.2f}／{pct(r['最大回撤（ML）'])}", f"{k['Sharpe（ML）']:.2f}／{pct(k['最大回撤（ML）'])}"])
    L.append(table(rows, ["客戶", "方案 D", "報酬線（合併版）", "風險線（合併版）"]))

    L += ["", "**報酬線：進步來自哪裡**（同一條流程完全不給觀點 vs 給 ML 觀點）", ""]
    rows = [[c, f"{dec.loc[c, '方案D_Sharpe']:.2f}", f"{dec.loc[c, '同流程不給觀點_Sharpe']:.2f}",
             f"{dec.loc[c, '報酬線合併版_Sharpe']:.2f}"] for c in CLIENTS]
    L.append(table(rows, ["客戶", "方案 D", "不給觀點（只有結構）", "加上 ML 觀點"]))
    struct = dec["同流程不給觀點_Sharpe"].mean() - dec["方案D_Sharpe"].mean()
    mlpart = dec["報酬線合併版_Sharpe"].mean() - dec["同流程不給觀點_Sharpe"].mean()
    r = v["報酬線"]
    L += ["", f"4 位平均：結構貢獻 {struct:+.2f}、ML 觀點貢獻 {mlpart:+.2f} 的 Sharpe。置換檢定中，打亂標籤 "
              f"{len(perm)} 次的平均 Sharpe 為 {perm['報酬線平均Sharpe'].mean():.2f}（範圍 {perm['報酬線平均Sharpe'].min():.2f}～"
              f"{perm['報酬線平均Sharpe'].max():.2f}），真實版 {r['真實版平均Sharpe']:.2f}。"]

    summ = json.loads((out / "摘要.json").read_text())
    L += ["", f"**報酬線訊號品質（{int(q['樣本外月數'].max())} 個樣本外月，{summ['樣本外期間'][0][:7]} 起）**", ""]
    rows = [[m, f"{q.loc[m, '平均每月Rank_IC']:.3f}" if pd.notna(q.loc[m, '平均每月Rank_IC']) else "沒有訊號",
             f"{q.loc[m, 'Rank_IC的NW_t']:.2f}" if pd.notna(q.loc[m, 'Rank_IC的NW_t']) else "—",
             f"{q.loc[m, 'Rank_IC為正的月份比例']:.0%}", int(q.loc[m, "有訊號月數"])] for m in q.index]
    L.append(table(rows, ["模型", "平均每月 Rank IC", "NW t 值", "IC 為正的月份", "有訊號月數"]))
    t = q["Rank_IC的NW_t"].abs()
    sig = [m for m in q.index if t.get(m, 0) >= 2]
    silent = [m for m in q.index if q.loc[m, "有訊號月數"] == 0]
    L += ["", ("|t| 都小於 2，沒有一個模型的排名能力在統計上顯著" if not sig else f"|t| ≥ 2 的模型：{'、'.join(sig)}")
          + (f"；{'、'.join(silent)} 每個月都沒選任何特徵（＝不表態）。" if silent else "。")]

    L += ["", "**風險線預測品質與客戶表現**", ""]
    rows = [[m, f"{vq.loc[m, '相對naive的R2']:.2f}", f"{vq.loc[m, '相關係數']:.2f}",
             f"{rv.loc[m, '4位客戶平均Sharpe']:.2f}" if m in rv.index else "—"] for m in vq.index]
    rows.append(["方案 D（不調整）", "—", "—", f"{rv.loc['方案 D（不調整）', '4位客戶平均Sharpe']:.2f}"])
    L.append(table(rows, ["風險預測", "比 naive 改善的 R²", "預測與實際相關", "4 位客戶平均 Sharpe"]))
    best = vq.drop(index=[i for i in vq.index if "naive" in i])["相對naive的R2"]
    plan = rv.loc["方案 D（不調整）", "4位客戶平均Sharpe"]
    all_better = bool((best > 0).all())
    all_worse = bool((rv.drop(index="方案 D（不調整）")["4位客戶平均Sharpe"] < plan).all())
    L += ["", (f"每個模型都比「下個月＝本月」準（R² 改善 {best.min():.2f}～{best.max():.2f}）" if all_better
               else f"R² 改善 {best.min():.2f}～{best.max():.2f}，不是每個模型都比 naive 準")
          + ("，但用來減碼後的 Sharpe 都低於方案 D：這段期間減碼放定存少賺的報酬，比躲掉的波動多。" if all_worse
             else "；用來減碼後，有的設定 Sharpe 不低於方案 D，見上表。"), "", END8]
    return "\n".join(L)


def splice(text, block, start=START, end=END):
    a, b = text.index(start), text.index(end) + len(end)
    return text[:a] + block + text[b:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = MANUAL.read_text()
    new = splice(splice(text, render()), render_ml(), START8, END8)
    if a.check:
        if new != text:
            print("說明書第 6 章不是最新的：請執行 /usr/bin/python3 產生說明書結果章.py")
            return 1
        return 0
    MANUAL.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
