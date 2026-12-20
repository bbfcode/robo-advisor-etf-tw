"""
跟全部買 0050 比、波動預測反應速度的兩份對照（2026-12-15 加做；不改 ML 的轉正判定）：
  一、跟「全部買 0050」比：每位客戶、逐年、台積電的影響、0050 的長期紀錄（robo_core/benchmark.py）
  二、波動預測反應有多快：每月更新 vs 每天更新的延遲與準度；配置時估的年波動 vs 實際（robo_core/vol_forecast.py）

執行：/usr/bin/python3 對照報告.py [--out 資料夾]
需要先有 ML 風險線的輸出（ml_lines_report.py → ML兩條線/風險線_預測波動.csv），以及台積電原始資料
（研究模組/資料/下載台積電.py → 台積電原始/）。

輸出（預設 03_我的產出結果/期末作品_輸出/0050對照與波動預測/）：
    0050對照_各客戶.csv        每位客戶：機器人（預設方法）、全部買 0050、同樣波動的 0050＋定存
    逐年報酬.csv               4 位客戶與 0050 每年的報酬
    台積電連動.csv             逐年：0050 對台積電的斜率、R²、兩者年化波動
    波動預測_延遲與準度.csv     5 檔 × 6 種預測：延遲（交易日）、相關係數、log 誤差平方
    波動預測_摘要.csv           6 種預測的 5 檔平均
    年波動_估計vs實際_ETF.csv   每個測試年：配置時估的年波動（全部歷史／近一年／EWMA）vs 當年實際
    年波動_估計vs實際_客戶.csv  每位客戶每年：配置時預估的組合波動 vs 當年實際
    每日波動預測.csv            5 檔每日：當下實際、之後 21 日實際、ML（每月更新）、EWMA λ=0.94（每日更新）
    摘要.json、圖_*.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robo_core import benchmark, config, ledger, market, method_check, profiling, service, vol_forecast as vf  # noqa: E402

FLOAT = "%.10g"
HERE = Path(__file__).resolve().parent
TSMC_RAW = HERE / "研究模組" / "資料" / "台積電原始"
EXTENDED = HERE / "研究模組" / "資料" / "ML訓練資料" / "日報酬_延伸.csv"
ML_FC = config.FINAL_OUT / "ML兩條線" / "風險線_預測波動.csv"
TODAY = "2026-10-01"            # 和 run_backtest、export_site 相同


def write(df, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, float_format=FLOAT, encoding="utf-8-sig")


def tsmc_returns():
    closes = ledger.official_closes(["2330"], raw=TSMC_RAW)["2330"]
    assert len(closes) > 1800, f"台積電資料只有 {len(closes)} 天，先執行 下載台積電.py"
    divs = {d: v for (d, s), v in ledger.dividends(["2330"]).items()}
    return benchmark.adjusted_returns(closes, divs)


def ml_tracks(short):
    fc = pd.read_csv(ML_FC, encoding="utf-8-sig", index_col=0, parse_dates=True)
    return {c: fc[f"預測_{c}"] for c in short}


def run(out):
    md = market.load_market()
    r = md.returns.copy()
    r.columns = md.short
    r0050 = r["0050"]
    today = pd.Timestamp(TODAY).date()

    # ---------------- 一、跟 0050 比
    cmp_rows, daily, fc_rows = [], {}, []
    for full, answers in profiling.SIM_INVESTORS.items():
        nm = full.split("（")[0]
        rec = service.build(answers, md=md, today=today, with_rebalance=False)
        d = rec["oos_daily"][config.DEFAULT_METHOD]
        daily[nm] = d
        t = benchmark.compare(d, r0050)
        t.insert(0, "客戶", nm)
        t.insert(1, "風險類型", rec["profile"]["type"])
        cmp_rows.append(t)
        real = d.groupby(d.index.year).std() * np.sqrt(config.TRADING_DAYS)
        for y, row in rec["forecast"].iterrows():
            fc_rows.append({"客戶": nm, "年": int(y), "配置時預估波動": row["預期波動"], "當年實際波動": real.loc[y]})
    cmp = pd.concat(cmp_rows, ignore_index=True)
    first = next(iter(daily.values())).index
    yr = benchmark.yearly({**daily, "全部買 0050": r0050.loc[first]})
    yr.index.name = "年"
    t2330 = tsmc_returns()
    link = benchmark.tsmc_link(r0050, t2330)
    ext = pd.read_csv(EXTENDED, index_col=0, parse_dates=True)["0050.TW"]
    hist = benchmark.long_history(ext)

    write(cmp, out / "0050對照_各客戶.csv")
    write(yr, out / "逐年報酬.csv", index=True)
    write(link, out / "台積電連動.csv")
    write(pd.DataFrame(fc_rows), out / "年波動_估計vs實際_客戶.csv")

    # ---------------- 二、波動預測
    tracks = ml_tracks(md.short)
    # ML 風險線是固定在 2026-09-30 的研究（訓練資料只到那天），預測不會往後延；之後只有 EWMA 繼續每天更新。
    # 所以 ML 和 EWMA 的比較只用 ML 有預測的期間，不拿 ML 最後一個數字往後硬撐。
    ml_end = max(t.index.max() for t in tracks.values())
    ev = vf.evaluate(r.loc[:ml_end], tracks)
    sm = vf.summary(ev)
    ann = vf.annual_check(r)
    write(ev, out / "波動預測_延遲與準度.csv")
    write(sm, out / "波動預測_摘要.csv")
    write(ann, out / "年波動_估計vs實際_ETF.csv")
    cols = {}
    for c in md.short:
        cols[f"{c}_當下實際"] = vf.centered_vol(r[c])
        cols[f"{c}_之後21日實際"] = vf.forward_vol(r[c])
        cols[f"{c}_ML每月更新"] = vf.monthly_step(tracks[c], r.index).where(r.index <= ml_end)
        cols[f"{c}_EWMA每日更新"] = vf.ewma_vol(r[c])
    dv = pd.DataFrame(cols).loc["2021-01-01":]
    dv.index.name = "日期"
    write(dv, out / "每日波動預測.csv", index=True)

    # ---------------- 三、配置方法跨期間檢查（改成風險平價的依據，說明書 4.4）
    ext_all = pd.read_csv(EXTENDED, index_col=0, parse_dates=True).dropna()
    clients = {f.split("（")[0]: service.build(a, md=md, today=today, with_oos=False)["profile"]["A"]
               for f, a in profiling.SIM_INVESTORS.items()}
    sleeve, share = method_check.report(md.returns, ext_all, clients)
    write(sleeve, out / "方法驗證_股票部位.csv")
    write(share, out / "方法驗證_股票比例.csv")

    main = f"EWMA λ={vf.MAIN_LAMBDA:.2f}（每日更新）"
    s = sm.set_index("預測方法")
    summary = {
        "說明": "事後檢查；預設方法 2026-12-16 改為風險平價（見說明書 4.4），ML 的轉正判定不變",
        "0050_同期間": {k: float(v) for k, v in cmp[cmp["做法"] == "全部買 0050"].iloc[0][["年化報酬", "年化波動", "Sharpe", "最大回撤"]].items()},
        "各客戶": {row["客戶"]: {"機器人_年化報酬": float(row["年化報酬"]), "機器人_Sharpe": float(row["Sharpe"])} for _, row in cmp[cmp["做法"] == "機器人"].iterrows()},
        "同波動0050加定存": {row["客戶"]: {"0050比例": float(row["0050比例"]), "年化報酬": float(row["年化報酬"])} for _, row in cmp[cmp["做法"] == "同樣波動的 0050＋定存"].iterrows()},
        "方法驗證_股票部位Sharpe": {f"{row['期間']}｜{row['方法']}": float(row["Sharpe"]) for _, row in sleeve.iterrows()},
        "台積電連動": {int(row["年"]): {"斜率β": float(row["斜率β"]), "R2": float(row["R2"])} for _, row in link.iterrows()},
        "0050長期": hist,
        "波動預測": {"ML每月更新_延遲中位數": float(s.loc["ML 風險線（每月更新）", "延遲中位數（交易日）"]),
                    "EWMA0.94_延遲中位數": float(s.loc[main, "延遲中位數（交易日）"]),
                    "ML每月更新_平均相關": float(s.loc["ML 風險線（每月更新）", "平均相關係數"]),
                    "EWMA0.94_平均相關": float(s.loc[main, "平均相關係數"])},
    }
    (out / "摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    figures(out, cmp, yr, link, dv)
    return summary


def figures(out, cmp, yr, link, dv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Heiti TC", "Arial Unicode MS", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.hashsalt"] = "robo"
    meta = {"Software": None}

    # 1. 0050 對照
    fig, ax = plt.subplots(figsize=(10, 4.2))
    piv = cmp.pivot(index="客戶", columns="做法", values="年化報酬").loc[list(dict.fromkeys(cmp["客戶"]))]
    piv = piv[["機器人", "同樣波動的 0050＋定存", "全部買 0050"]]
    piv.plot.bar(ax=ax, color=["#1B2631", "#E58A96", config.ASSET_COLORS["0050"]], rot=0, width=0.75)
    ax.set_ylabel("年化報酬"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("2021-01 ～ 2026-09 樣本外：機器人 vs 0050（同樣波動的比法最公平）"); ax.legend(frameon=False)
    ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(out / "圖_客戶vs0050.png", dpi=150, metadata=meta); plt.close(fig)

    # 2. 台積電連動
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(link["年"] - 0.2, link["R2"], width=0.4, color=config.ASSET_COLORS["0050"], label="R²：0050 每天漲跌有幾成跟著台積電")
    ax1.bar(link["年"] + 0.2, link["0050年化波動"], width=0.4, color="#8C9BA5", label="0050 年化波動")
    ax1.set_xticks(link["年"]); ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax1.set_title("台積電權重越高，0050 越跟著台積電動，波動也跟著變大"); ax1.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "圖_台積電連動.png", dpi=150, metadata=meta); plt.close(fig)

    # 3. 波動預測延遲（0050）
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dv.index, dv["0050_當下實際"], color="#1B2631", lw=1.6, label="當下的實際波動")
    ax.plot(dv.index, dv["0050_ML每月更新"], color="#E35D0B", lw=1.3, label="舊：ML 風險線（每月更新）")
    ax.plot(dv.index, dv["0050_EWMA每日更新"], color="#1F6FB2", lw=1.3, label="新：EWMA λ=0.94（每日更新）")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.set_ylabel("年化波動")
    ax.set_title("0050 波動：每天更新的預測比每月更新快一半"); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "圖_波動預測延遲_0050.png", dpi=150, metadata=meta); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", type=Path, default=config.FINAL_OUT / "0050對照與波動預測")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    s = run(a.out)
    print(json.dumps(s["波動預測"], ensure_ascii=False))
    print("已輸出到", a.out)


if __name__ == "__main__":
    main()
