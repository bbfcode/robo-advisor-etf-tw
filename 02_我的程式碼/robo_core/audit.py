"""
稽核軌跡（老師第 3 週：系統要能被稽核；每個版本要有說明；要做成「可重現的食譜」）。

每次產生建議，都存一份紀錄，內容：
    誰／何時：時間戳記、模型版本、程式碼版本（git commit，若可取得）
    資料：價格與持股檔案的 SHA-256 指紋、價格資料截止日、持股快照日期
    參數：方案、單檔上限、無風險利率、紅綠燈門檻
    輸入：問卷作答
    輸出：風險類型、A、各資產權重、預期報酬、波動、收縮強度、紅綠燈
    結果指紋：輸出內容的 SHA-256
verify() 會用紀錄裡的輸入與參數重新算一次，確認結果一樣（可重現）；
資料檔如果變了（指紋不同），會分開告訴你「結果不同是因為資料換了」。
"""
import copy
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

from . import config, market, profiling, service


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def git_commit():
    """目前程式碼的 git commit（短版）；不在 git 資料夾或沒有 git 時回傳 None"""
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.CODE_DIR, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:
        return None


def make_record(answers, rec, cap=config.WEIGHT_CAP, rf=config.RF, now=None, commit="auto"):
    """rec = service.build() 的結果。回傳可存成 JSON 的稽核紀錄 dict"""
    now = now or dt.datetime.now()
    p, a = rec["profile"], rec["alloc"]
    outputs = {
        "風險類型": p["type"], "A": round(float(p["A"]), 10), "Risk Need": p["need"], "Risk-Taking Ability": p["ability"],
        "容忍度分數": int(p["tol_total"]), "紅燈": bool(p["red_flag"]),
        "權重": {s: round(float(w), 10) for s, w in zip(rec["short"], a["w6"])},
        "預期年報酬": round(float(a["er"]), 10), "年化波動": round(float(a["vol"]), 10), "收縮強度": round(float(a["shrink"]), 10),
        "紅綠燈": {x["項目"]: x["燈號"] for x in rec["lights"]}, "整體燈號": rec["overall"],
    }
    di = rec["data_info"]
    return {
        "時間": now.isoformat(timespec="seconds"),
        "模型版本": config.MODEL_VERSION,
        "程式碼版本(git)": git_commit() if commit == "auto" else commit,
        "資料": {"價格檔": config.DATA_FILE.name, "價格檔指紋": sha256_file(config.DATA_FILE),
                 "價格資料截止日": str(di["price_asof"]), "報酬筆數": di["n_returns"],
                 "持股檔": config.HOLDINGS_FILE.name, "持股檔指紋": sha256_file(config.HOLDINGS_FILE),
                 "持股快照日期": [str(d) for d in di["holdings_asof"]],
                 "規模檔": config.AUM_FILE.name, "規模檔指紋": sha256_file(config.AUM_FILE)},
        "參數": {"方案": rec["method"], "方案說明": service.METHODS[rec["method"]], "單檔上限": cap, "無風險利率": rf,
                 "換手上限": config.TURNOVER_LIMIT, "紅綠燈門檻": config.LIGHTS,
                 "BL": {"市場δ": config.BL_MARKET_DELTA, "τ": config.BL_TAU, "觀點": copy.deepcopy(rec["views"])} if rec["method"] == "BL" else None},
        "輸入": answers,
        "輸出": outputs,
        "結果指紋": sha256_obj(outputs),
    }


def save(record, directory=None):
    """存成 JSON 檔，檔名 = 時間 + 結果指紋前 8 碼。回傳路徑"""
    directory = directory or config.AUDIT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{record['時間'].replace(':', '').replace('-', '').replace('T', '_')}_{record['結果指紋'][:8]}.json"
    path = directory / name
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify(record, md=None, tol=1e-6):
    """
    重現驗證：用紀錄裡的輸入與參數重新算一次，和紀錄的輸出比對。回傳 dict：
        資料未變    價格檔與持股檔的指紋和紀錄一致
        結果可重現  重新算出的權重、A、風險類型和紀錄一致（誤差 < tol）
        結果指紋一致
        說明        白話結論
    """
    md = md or market.load_market()
    data_ok = (record["資料"]["價格檔指紋"] == sha256_file(config.DATA_FILE)
               and record["資料"]["持股檔指紋"] == sha256_file(config.HOLDINGS_FILE)
               and record["資料"].get("規模檔指紋", sha256_file(config.AUM_FILE)) == sha256_file(config.AUM_FILE))   # 舊紀錄沒有規模檔指紋，略過
    p = profiling.profile_with_A(record["輸入"])
    prm = record["參數"]
    bl = prm.get("BL")
    a = service.allocate(md, p["A"], prm["方案"], prm["單檔上限"], prm["無風險利率"], views=bl["觀點"] if bl else None)
    old = record["輸出"]["權重"]
    short6 = md.short + ["定存"]
    diff = max(abs(float(w) - old[s]) for s, w in zip(short6, a["w6"]))
    same = p["type"] == record["輸出"]["風險類型"] and abs(p["A"] - record["輸出"]["A"]) < tol and diff < tol
    if same:
        msg = "可重現：用同樣的輸入與參數重算，結果與紀錄一致。"
    elif not data_ok:
        msg = "結果不同，原因是資料檔已經變了（指紋不一致），不是程式出錯。"
    else:
        msg = "警告：資料檔沒變但結果不同，需要檢查程式或參數。"
    return {"資料未變": data_ok, "結果可重現": same, "最大權重差": diff, "說明": msg}
