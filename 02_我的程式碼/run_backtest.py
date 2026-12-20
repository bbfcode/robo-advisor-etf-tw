"""
一鍵重現：固定資料檔與參數，重新產生期末作品的回測結果與交易紀錄。

    /usr/bin/python3 run_backtest.py                      # 輸出到預設資料夾
    /usr/bin/python3 run_backtest.py --out 某資料夾
    /usr/bin/python3 run_backtest.py --check 之前的輸出資料夾   # 重跑一次逐檔比對：同一台電腦要逐位元相同；換電腦只容許捨入差距

輸出（每位模擬客戶一個子資料夾）：
    manifest.json        資料檔 SHA-256 指紋、資料期間、模型版本、git commit、全部參數、套件版本
    SHA256SUMS.txt       每個輸出檔的指紋；兩次執行的這個檔相同 = 輸出逐位元相同
    <客戶>/配置.csv              今天的建議配置（5 檔 ETF + 定存）
    <客戶>/樣本外績效.csv        walk-forward 樣本外回測，各預期報酬方案並列
    <客戶>/每年目標權重.csv      所選方案每個測試年的目標權重（只用當年以前的資料算出）
    <客戶>/再平衡策略比較.csv    每日／每年／每季／區間式 × 交易成本
    <客戶>/交易紀錄.csv          真實帳本（robo_core.ledger）：證交所官方收盤價、整數股、實際手續費與交易稅、現金股利、0050 分割
                                （日期、標的、買賣、成交價、股數、金額、手續費、交易稅、原因）
    <客戶>/帳本每日.csv          帳本每天的淨值、現金與定存、各檔股數與市值
    <客戶>/帳本對帳.csv          帳本 vs 權重式回測：淨值、年化差距、日報酬相關、實付成本
    <客戶>/持有總成本.csv        TCO：ETF 內扣費用（已含在價格內，只揭露）＋實付手續費與交易稅
    <客戶>/再平衡政策.csv        區間式觸發後回到目標／回到邊界／回復一半 × 交易成本
    <客戶>/再平衡淨效益.csv      淨效益 = 風險改善價值 − 交易成本（確定等值報酬，基準 = 年中不再平衡）
    <客戶>/週轉率.csv            單邊／雙邊週轉率、成本 bps、再平衡次數

所有計算都在 robo_core，這支腳本只負責「用固定設定呼叫、把結果寫成檔案」。
輸出不含執行時間，所以同一份程式與資料重跑，檔案會逐位元相同。
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robo_core import audit, config, ledger, market, optimize, profiling, rebalance, service, tco  # noqa: E402

FLOAT = "%.10g"          # 10 位有效數字：足以重現，又不會因最後一位浮點雜訊讓不同電腦的檔案不同
NET_BENEFIT_CASES = [("band", "target"), ("band", "edge"), ("band", "half"), ("quarterly", "target"), ("daily", "target")]
# 資料新鮮度燈號的「今天」＝價格資料最後一天的隔天：結果只由資料決定，不隨執行日期改變
TODAY = str((pd.read_csv(config.DATA_FILE, usecols=[0], parse_dates=[0]).iloc[-1, 0] + pd.Timedelta(days=1)).date())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="理財機器人：一鍵重現回測與交易紀錄")
    p.add_argument("--out", type=Path, default=config.FINAL_OUT, help="輸出資料夾")
    p.add_argument("--method", default=config.DEFAULT_METHOD, help="配置方法（RP 風險平價＝預設／D／E／S；BL 不參與樣本外回測）")
    p.add_argument("--cap", type=float, default=config.WEIGHT_CAP, help="單一 ETF 上限")
    p.add_argument("--policy", default="band", choices=rebalance.POLICIES, help="交易紀錄用的再平衡規則")
    p.add_argument("--band", type=float, default=0.05, help="區間式的警戒門檻（絕對偏離）")
    p.add_argument("--cost", type=float, default=0.001, help="單邊交易成本（比例）")
    p.add_argument("--nav0", type=float, default=1_000_000.0, help="起始本金（元）")
    p.add_argument("--check", type=Path, help="與之前的輸出資料夾逐檔比對")
    return p.parse_args(argv)


def short_name(full):
    return full.split("（")[0]                                  # 「王阿姨（58 歲，準備退休）」→「王阿姨」


def write_csv(df, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, float_format=FLOAT, encoding="utf-8-sig", lineterminator="\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    out = args.out
    md = market.load_market()
    prices = pd.read_csv(config.DATA_FILE, index_col=0, parse_dates=True)[list(config.TICKERS)]
    today = pd.Timestamp(TODAY).date()
    closes, divs = ledger.official_closes(), ledger.dividends()
    summary = []
    for full, answers in profiling.SIM_INVESTORS.items():
        nm = short_name(full)
        rec = service.build(answers, args.method, cap=args.cap, md=md, today=today)
        d = out / nm
        write_csv(pd.DataFrame({"資產": rec["short"], "權重": rec["alloc"]["w6"]}), d / "配置.csv")
        write_csv(rec["oos"], d / "樣本外績效.csv")
        if rec["targets"] is None:                              # 不參與樣本外回測的方案（BL）沒有回測與交易紀錄
            summary.append({"客戶": nm, "風險類型": rec["profile"]["type"], "A": rec["profile"]["A"]})
            continue
        write_csv(rec["targets"], d / "每年目標權重.csv", index=True)
        write_csv(rec["rebalance"], d / "再平衡策略比較.csv")
        sim = rebalance.simulate(md.returns, rec["targets"], args.policy, band=args.band, cost=args.cost)
        book = ledger.run(sim, list(rec["targets"].columns), closes, divs, nav0=args.nav0)
        log = book["trades"]
        rc = ledger.reconcile(book, sim, nav0=args.nav0)
        write_csv(log, d / "交易紀錄.csv")
        write_csv(book["daily"], d / "帳本每日.csv", index=True)
        write_csv(pd.DataFrame([rc]), d / "帳本對帳.csv")
        cost_row = tco.summarize(book)
        write_csv(pd.DataFrame([cost_row]), d / "持有總成本.csv")
        write_csv(rebalance.compare_restore(md.returns, rec["targets"], band=args.band, costs=(0.0, 0.001, 0.003)), d / "再平衡政策.csv")
        write_csv(pd.DataFrame([rebalance.net_benefit(md.returns, rec["targets"], rec["profile"]["A"], pol, band=args.band, cost=c, restore=rs)
                                | {"單邊成本": c}
                                for c in (0.001, 0.003)
                                for pol, rs in NET_BENEFIT_CASES]), d / "再平衡淨效益.csv")
        to = rebalance.turnover_summary(sim, args.cost)
        write_csv(pd.DataFrame([to]), d / "週轉率.csv")
        row = rec["oos"].set_index("方案").loc[args.method]
        summary.append({"客戶": nm, "風險類型": rec["profile"]["type"], "A": rec["profile"]["A"],
                        "樣本外年化報酬": row["年化報酬"], "Sharpe": row["Sharpe"], "最大回撤": row["最大回撤"],
                        "交易筆數": rc["交易筆數（不含股利）"], **to,
                        "帳本年化報酬": rc["帳本年化報酬"], "帳本實際成本（bps／年）": rc["實際交易成本占平均淨值（bps／年）"],
                        "持有總成本（bps／年）": cost_row["持有總成本（bps／年）"]})
    write_csv(pd.DataFrame(summary), out / "摘要.csv")

    manifest = {
        "說明": "理財機器人期末作品：一鍵重現的設定與資料指紋。同樣的資料指紋＋參數＋程式版本，輸出逐位元相同。",
        "模型版本": config.MODEL_VERSION,
        "程式碼版本(git)": audit.git_commit(),
        "資料": {
            "價格檔": config.DATA_FILE.name, "價格檔SHA256": sha256(config.DATA_FILE),
            "期間": [str(prices.index[0].date()), str(prices.index[-1].date())], "交易日數": len(prices),
            "規模檔": config.AUM_FILE.name, "規模檔SHA256": sha256(config.AUM_FILE),
            "持股檔": config.HOLDINGS_FILE.name, "持股檔SHA256": sha256(config.HOLDINGS_FILE),
            "費用率檔": tco.EXPENSE_FILE.name, "費用率檔SHA256": sha256(tco.EXPENSE_FILE),
            "證交所原始檔SHA256": hashlib.sha256(b"".join(sha256(f).encode() for f in sorted(ledger.RAW_DIR.glob("*.json")))).hexdigest(),
        },
        "參數": {"方案": args.method, "單檔上限": args.cap, "無風險利率": config.RF,
                 "換手上限": config.TURNOVER_LIMIT if args.method == "D" else None,
                 "上線年": config.LAUNCH_YEAR if args.method == "RP" else None,
                 "上線時預期Sharpe": round(optimize.launch_sharpe(md.returns), 10) if args.method == "RP" else None,
                 "樣本外第一個測試年": service.FIRST_TEST_YEAR, "再平衡規則": args.policy, "門檻": args.band,
                 "單邊成本": args.cost, "起始本金": args.nav0, "燈號用的今天": TODAY,
                 "帳本": {"手續費率": ledger.FEE_RATE, "最低手續費": ledger.FEE_MIN, "ETF證交稅": ledger.TAX_ETF,
                        "分割": {f"{d.date()} {s}": r for (d, s), r in ledger.SPLITS.items()}}},
        "環境": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sums = "".join(f"{h}  {f}\n" for f, h in fingerprints(out).items())
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return out


OTHER_REPORTS = ("ML觀點", "ML兩條線", "0050對照與波動預測")   # 同一個輸出資料夾裡、由其他腳本（ml_report.py、ml_lines_report.py、對照報告.py）寫的子資料夾


GIT_KEY = "程式碼版本(git)"


def _manifest_fingerprint(p):
    """manifest 的指紋不含 git commit：它記錄「程式從哪個版本來」，不是結果（沒有 git 的資料夾是 null）；其餘欄位照樣比對"""
    m = json.loads(p.read_text(encoding="utf-8"))
    m.pop(GIT_KEY, None)
    return hashlib.sha256(json.dumps(m, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def fingerprints(d):
    """資料夾內每個本腳本的輸出檔（相對路徑）→ SHA-256；不含 SHA256SUMS.txt 本身與其他腳本的報告"""
    return {p.relative_to(d).as_posix(): (_manifest_fingerprint(p) if p.relative_to(d).as_posix() == "manifest.json" else sha256(p))
            for p in sorted(Path(d).rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS.txt" and p.relative_to(d).parts[0] not in OTHER_REPORTS}


def check(new_dir, old_dir):
    """逐檔比對兩次輸出（直接重算兩邊檔案的指紋，不信任舊的 SHA256SUMS）；回傳不同或缺少的檔案清單（空 = 完全相同）"""
    new, old = fingerprints(new_dir), fingerprints(old_dir)
    return sorted(f for f in set(new) | set(old) if new.get(f) != old.get(f))


# 跨電腦容許的差距：|新 − 舊| ≤ TOL × max(1, |舊|)。同一台電腦重跑要求逐位元相同（check）；
# 換作業系統或系統升級時，數學函式庫（macOS Accelerate、Linux OpenBLAS）的捨入不同，會在小數點後第 8 位以後出現差異。
TOL = 1e-6


def numeric_gap(new_file, old_file):
    """兩個 CSV 只差數字的捨入時，回傳最大相對差距；欄位、列數、文字或空值位置不同就回傳 None（真的不一樣）"""
    try:
        x, y = (pd.read_csv(f, encoding="utf-8-sig") for f in (new_file, old_file))
    except (ValueError, OSError, UnicodeDecodeError):
        return None
    if list(x.columns) != list(y.columns) or x.shape != y.shape:
        return None
    num = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c])]
    if not x.drop(columns=num).equals(y.drop(columns=num)):
        return None
    a, b = x[num].to_numpy(float), y[num].to_numpy(float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return None
    ok = ~np.isnan(b)
    return float((np.abs(a - b)[ok] / np.maximum(1.0, np.abs(b[ok]))).max(initial=0.0))


def compare(new_dir, old_dir):
    """先逐位元比對；不同的 CSV 再看是不是只差捨入。回傳 (真的不同的檔案, {只差捨入的檔案: 最大相對差距})"""
    bad, close = [], {}
    for f in check(new_dir, old_dir):
        n, o = Path(new_dir) / f, Path(old_dir) / f
        gap = numeric_gap(n, o) if f.endswith(".csv") and n.exists() and o.exists() else None
        if gap is not None and gap <= TOL:
            close[f] = gap
        else:
            bad.append(f)
    return bad, close


def main(argv=None):
    args = parse_args(argv)
    if args.check:
        if args.out.resolve() == args.check.resolve():
            sys.exit("--out 和 --check 不能是同一個資料夾（會覆蓋掉要比對的舊結果）")
    out = run(args)
    print(f"已輸出到：{out}")
    print(pd.read_csv(out / "摘要.csv", encoding="utf-8-sig").to_string(index=False))
    if args.check:
        bad, close = compare(out, args.check)
        if bad:
            print("✗ 與", args.check, "不同的檔案：", *bad, sep="\n  ")
            sys.exit(1)
        if close:
            print(f"✓ 與 {args.check} 的數字相同：{len(close)} 個檔案只在小數點後很多位不同"
                  f"（最大相對差距 {max(close.values()):.1e}，容許 {TOL:.0e}），其餘逐位元相同（SHA-256）")
            print("  原因：不同作業系統或系統版本的數學函式庫捨入方式不同；交易紀錄與結論不受影響。")
            print("  只差捨入的檔案：", *close, sep="\n    ")
        else:
            print(f"✓ 與 {args.check} 逐檔完全相同（SHA-256）")
        g = [json.loads((x / "manifest.json").read_text(encoding="utf-8")).get(GIT_KEY) for x in (out, args.check)]
        if g[0] != g[1]:
            print(f"  （程式碼版本不同：這次 {g[0]}、比對對象 {g[1]}；結果相同）")


if __name__ == "__main__":
    main()
