"""
ML 兩條線（第二版；設計與轉正規則見 docs/預先登記_ML兩條線.md，實作前已 commit）。

    報酬線：ML 預測「下個月誰比較強」→ 校準成 Black-Litterman 觀點（第 11–12 週；論文式 21–28）
    風險線：ML 預測「下個月每檔會晃多大」→ 預測動盪時把部分資金移到定存（第 6 週 CAL；不借錢、不加槓桿）

和第一版（ml_views.py）的差別
    1. 訓練資料延伸到 2004 年（ml_data.py；只當教材，回測與投資只用已驗證價格檔）
    2. 特徵多了市場線索（VIX、美債殖利率、匯率、定存利率）與市場狀態（平靜／動盪）
    3. 模型：Lasso、Ridge（numpy 自寫，沿用第一版）＋XGBoost（照老師範例的參數）＋LightGBM，正式版＝合併版
    4. 第一版只和等權比；第二版和機器人真正的預設「方案 D」比，用同一個回測引擎（rebalance.simulate）

不偷看（每個月底 t）
    特徵只用 t（含）以前的資料（美國的資料用嚴格早於 t 的收盤）；訓練只用「標籤在 t 以前已經實現」的月份
    （特徵月份 s < t）；λ 用時間序列交叉驗證；樹模型參數事先寫死，從不看樣本外結果調整。
"""
import warnings
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import black_litterman as bl
from . import config, ml_views as v1, optimize, rebalance
from .analytics import metrics
from .config import BL_MARKET_DELTA, BL_TAU, TRADING_DAYS, WEIGHT_CAP
from .market import MarketData

OOS_START = "2016-01-01"     # 第一個樣本外預測的月底（訓練至少 9 年、含 2008 金融海嘯；見預先登記變更紀錄）
TEST_START = v1.TEST_START   # 回測從 2022-01 起（與第一版相同）
COST = v1.COST               # 單邊 15 bps（與第一版相同）
MODELS = ("lasso", "ridge", "xgboost", "lightgbm")
MODEL_NAME = {"lasso": "Lasso", "ridge": "Ridge", "xgboost": "XGBoost", "lightgbm": "LightGBM", "ensemble": "合併版（正式）"}

# 老師範例 06_Fundamental_XGBoost.py 的參數（逐字照抄）；唯一差別 n_jobs=1：單執行緒結果逐位元可重現，平行改在「月份」層級做
XGB_PARAMS = dict(objective="reg:squarederror", n_estimators=500, learning_rate=0.03, max_depth=3, min_child_weight=10,
                  gamma=0.0, subsample=0.80, colsample_bytree=0.80, reg_alpha=0.10, reg_lambda=1.00, random_state=42,
                  n_jobs=1, tree_method="hist", verbosity=0)
# LightGBM：與上面對應的保守設定（淺樹、收縮、抽樣、L1/L2），預先登記 §3
LGBM_PARAMS = dict(n_estimators=500, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=20, subsample=0.80,
                   subsample_freq=1, colsample_bytree=0.80, reg_alpha=0.10, reg_lambda=1.00, random_state=42, n_jobs=1,
                   deterministic=True, force_col_wise=True, verbose=-1)

MACRO_FEATURES = {
    "vix":         "VIX 水準（取對數）：美股恐慌程度",
    "vix_chg":     "VIX 近 1 個月變動（對數差）",
    "us10y":       "美國 10 年期公債殖利率（%）：全球資金成本",
    "us10y_chg":   "美債殖利率近 1 個月變動（百分點）",
    "usdtwd":      "美元兌台幣（取對數）",
    "usdtwd_chg":  "美元兌台幣近 1 個月變動（對數差；正＝台幣貶值）",
    "tw_rate":     "臺灣銀行一年期定存利率（%）",
    "tw_rate_chg": "定存利率近 1 個月變動（百分點）",
}
REGIME_FEATURE = {"regime": "市場狀態：0050 近 1 個月實現波動高於過去 36 個月中位數＝1（動盪），否則 0（平靜）；論文的 regime"}
RISK_FEATURES = {
    "lvol_1m":  "近 1 個月實現波動（對數）：波動聚集，最近晃得大，下個月通常也大",
    "lvol_3m":  "近 3 個月實現波動（對數）",
    "lvol_12m": "近 12 個月實現波動（對數）：長期水準，波動會往這裡回歸",
    "ldvol_3m": "近 3 個月下行波動（對數）：下跌時的波動",
    "absr_1m":  "上個月報酬的絕對值：大漲大跌之後",
    "vix":      MACRO_FEATURES["vix"],
    "vix_chg":  MACRO_FEATURES["vix_chg"],
    "regime":   REGIME_FEATURE["regime"],
}
REL_FEATURES = list(v1.FEATURES) + list(MACRO_FEATURES) + ["regime"] + [f"regime×{k}" for k in v1.FEATURES]
ABS_FEATURES = REL_FEATURES
VOL_FEATURES = list(RISK_FEATURES)
_quiet = v1._quiet



# ---------------------------------------------------------------- 1. 月資料
@dataclass
class Monthly:
    dates: pd.DatetimeIndex
    assets: list
    X: dict                 # 目標 → 月 × 資產 × 特徵（缺值 NaN）
    y: dict                 # 目標 → 月 × 資產（最後一個月與缺值 NaN）
    names: dict             # 目標 → 特徵名稱
    ret_next: np.ndarray    # 月 × 資產：下個月報酬
    rf_next: np.ndarray     # 月：下個月的定存月利率
    lvol_now: np.ndarray    # 月 × 資產：近 1 個月實現波動（對數；風險線的 naive 對照）
    mom12: np.ndarray       # 月 × 資產：12 個月動能（對照訊號）


def month_vol(rets):
    """每個月的月內實現波動（日報酬標準差 × √21），index = 月底"""
    me = v1.month_ends(rets.index)
    g = rets.groupby([rets.index.year, rets.index.month])
    sd = g.std() * np.sqrt(21)
    sd.index = me
    return sd


def build_monthly(rets, macro, rate):
    """日資料 → 月資料（每個月底 t 的特徵只用 ≤ t 的資料；標籤是 t → t+1 月）"""
    me = v1.month_ends(rets.index)
    f = v1.features(rets)
    asset = np.stack([f[k].loc[me].values for k in v1.FEATURES], axis=2)            # 月 × 資產 × 10
    px = (1 + rets.fillna(0)).cumprod().where(rets.notna().cumsum() > 0)
    safe_log = lambda d: np.log(d.where(d > 0))                                    # 波動為 0（例如停牌）→ 缺值，不留 −∞
    lv = lambda w: safe_log(rets.rolling(w).std() * np.sqrt(21))
    dvol = safe_log(rets.clip(upper=0).pow(2).rolling(63).mean().pow(0.5) * np.sqrt(21))
    risk = {"lvol_1m": lv(21), "lvol_3m": lv(63), "lvol_12m": lv(252), "ldvol_3m": dvol,
            "absr_1m": (px / px.shift(21) - 1).abs()}
    T, N = len(me), rets.shape[1]

    m = macro.loc[me]
    rt = rate.reindex(me.to_period("M")).values * 100
    mac = pd.DataFrame({
        "vix": np.log(m["VIX"].values), "us10y": m["US10Y"].values, "usdtwd": np.log(m["USDTWD"].values),
        "tw_rate": rt}, index=me)
    mac["vix_chg"] = mac["vix"].diff()
    mac["us10y_chg"] = mac["us10y"].diff()
    mac["usdtwd_chg"] = mac["usdtwd"].diff()
    mac["tw_rate_chg"] = mac["tw_rate"].diff()
    mv = month_vol(rets)["0050.TW"]
    med = mv.shift(1).rolling(36).median()
    regime = (mv > med).astype(float).where(med.notna())
    mac = mac[list(MACRO_FEATURES)]

    macro_b = np.repeat(mac.values[:, None, :], N, axis=1)                          # 月 × 資產 × 8
    reg_b = np.repeat(regime.values[:, None, None], N, axis=1)                      # 月 × 資產 × 1
    ok_asset = ~np.isnan(asset).any(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                          # 早期月份沒有任何資產有特徵 → NaN
        mu = np.nanmean(np.where(ok_asset[..., None], asset, np.nan), axis=1, keepdims=True)
        sd = np.nanstd(np.where(ok_asset[..., None], asset, np.nan), axis=1, keepdims=True)
    with _quiet():
        z = np.where(sd > 1e-12, (asset - mu) / sd, 0.0)                              # 每月橫斷面 Z-score
    z[~ok_asset] = np.nan
    X_rel = np.concatenate([z, macro_b, reg_b, z * reg_b], axis=2)
    X_abs = np.concatenate([asset, macro_b, reg_b, asset * reg_b], axis=2)
    vix_b = macro_b[:, :, :2]
    X_vol = np.concatenate([np.stack([risk[k].loc[me].values for k in list(RISK_FEATURES)[:5]], axis=2), vix_b, reg_b], axis=2)

    pxm = px.loc[me]
    ret_next = (pxm.shift(-1) / pxm - 1).values
    have = ~np.isnan(ret_next) & ok_asset
    with _quiet(), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cs_mean = np.nanmean(np.where(have, ret_next, np.nan), axis=1, keepdims=True)
    y_rel = np.where(have, ret_next - cs_mean, np.nan)
    rf_next = pd.Series(rt / 100 / 12, index=me).shift(-1).values
    y_abs = ret_next - rf_next[:, None]
    vol = month_vol(rets).loc[me].values
    nxt = np.vstack([vol[1:], np.full((1, N), np.nan)])
    y_vol = np.log(np.where(nxt > 0, nxt, np.nan))
    return Monthly(dates=me, assets=[c.replace(".TW", "") for c in rets.columns],
                   X={"rel": X_rel, "abs": X_abs, "vol": X_vol}, y={"rel": y_rel, "abs": y_abs, "vol": y_vol},
                   names={"rel": REL_FEATURES, "abs": ABS_FEATURES, "vol": VOL_FEATURES},
                   ret_next=ret_next, rf_next=rf_next, lvol_now=X_vol[:, :, 0], mom12=asset[:, :, 3])


# ---------------------------------------------------------------- 2. 模型
def _std(X):
    mx, sx = X.mean(axis=0), X.std(axis=0)
    sx[sx < 1e-12] = 1.0
    return mx, sx


def lasso_path(Xs, yc, lams, iters=1000, tol=1e-10):
    """Lasso 座標下降（同第一版 ml_views.fit_lasso，含 λ_max 的浮點殘渣容許誤差），λ 由大到小、每個 λ 從上一個解開始（warm start）"""
    n, k = Xs.shape
    b, r = np.zeros(k), yc.copy()
    col_ss = (Xs ** 2).sum(axis=0) / n
    out = []
    for lam in lams:
        for _ in range(iters):
            delta = 0.0
            for j in range(k):
                old = b[j]
                zj = Xs[:, j] @ r / n + col_ss[j] * old
                excess = abs(zj) - lam
                b[j] = np.sign(zj) * excess / col_ss[j] if excess > 1e-12 * max(lam, 1e-12) else 0.0
                if b[j] != old:
                    r -= Xs[:, j] * (b[j] - old)
                    delta = max(delta, abs(b[j] - old))
            if delta < tol:
                break
        out.append(b.copy())
    return out


def _linear_fit(kind, X, y, lams_idx=None, lams=None):
    """在 (X, y) 上對每個 λ 回傳 (截距, 原始尺度係數)；Lasso 用 warm-start 路徑、Ridge 用封閉解"""
    mx, sx = _std(X)
    Xs, my = (X - mx) / sx, y.mean()
    yc = y - my
    with _quiet():
        if kind == "lasso":
            bs = lasso_path(Xs, yc, lams)
        else:
            n, k = Xs.shape
            G, g = Xs.T @ Xs, Xs.T @ yc
            bs = [np.linalg.solve(G + n * lam * np.eye(k), g) for lam in lams]
        out = [(my - mx @ (b / sx), b / sx, b) for b in bs]
    for c, b, _ in out:
        assert np.isfinite(c) and np.isfinite(b).all()
    return out


def lambda_grid(kind, X, y, n=10):
    if kind == "lasso":
        mx, sx = _std(X)
        with _quiet():
            lam_max = np.abs(((X - mx) / sx).T @ (y - y.mean())).max() / len(y)
        return lam_max * np.logspace(0, -2, n)
    return np.logspace(1, -3, n)


def ts_cv(kind, X, y, month, folds=v1.CV_FOLDS):
    """時間序列交叉驗證（擴展視窗，同第一版）：月份後半切成 folds 段，每段用它之前的月份訓練、自己驗證，選平均 MSE 最小的 λ"""
    lams = lambda_grid(kind, X, y)
    um = np.unique(month)
    start = max(len(um) // 2, 6)
    cuts = np.linspace(start, len(um), folds + 1).astype(int)
    errs = np.zeros(len(lams))
    used = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            continue
        tr, va = month < um[a], (month >= um[a]) & (month < (um[b] if b < len(um) else np.inf))
        fits = _linear_fit(kind, X[tr], y[tr], lams=lams)
        with _quiet():
            errs += [np.mean((y[va] - c - X[va] @ w) ** 2) for c, w, _ in fits]
        used += 1
    score = errs / used
    best = min(range(len(lams)), key=lambda i: (score[i], -lams[i]))
    return lams[best], lams[:best + 1]


def fit_predict(kind, X, y, month, X_now):
    """一個模型在一個月：訓練 → 對 X_now 預測。回傳 (預測, 診斷)。診斷：線性模型＝標準化係數；樹模型＝gain 重要度（加總 1）"""
    if kind in ("lasso", "ridge"):
        lam, path = ts_cv(kind, X, y, month)
        c, w, wstd = _linear_fit(kind, X, y, lams=path if kind == "lasso" else [lam])[-1]
        with _quiet():
            pred = c + X_now @ w
        return pred, dict(lam=float(lam), coef=wstd)
    if kind == "xgboost":
        from xgboost import XGBRegressor
        m = XGBRegressor(**XGB_PARAMS, importance_type="total_gain").fit(X, y)
    else:
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(**LGBM_PARAMS, importance_type="gain").fit(X, y)
    imp = np.asarray(m.feature_importances_, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # LightGBM 對 numpy 陣列的「沒有欄位名稱」提示，無害
        pred = np.asarray(m.predict(X_now), float)
    imp = imp / imp.sum() if imp.sum() > 0 else imp
    return pred, dict(importance=imp)


# ---------------------------------------------------------------- 3. 逐月 walk-forward（各月份互相獨立 → 可以平行）
def _month_job(args):
    target, X, y, t, shuffle_seed = args
    T, N, K = X.shape
    ym = y[:t]
    if shuffle_seed is not None:                         # 對照組：只在當時的訓練窗內打亂「月份」，特徵和報酬的對應被破壞
        rng = np.random.default_rng((shuffle_seed, t))
        ym = ym[rng.permutation(t)]
    Xm = X[:t]
    mask = ~np.isnan(Xm).any(axis=2) & ~np.isnan(ym)
    month = np.repeat(np.arange(t)[:, None], N, axis=1)[mask]
    Xtr, ytr = Xm[mask], ym[mask]
    out = {}
    for kind in MODELS:
        out[kind] = fit_predict(kind, Xtr, ytr, month, X[t])
    return t, out, int(mask.sum())


@dataclass
class Signals:
    target: str
    dates: pd.DatetimeIndex
    pred: dict                  # 模型（含 ensemble）→ 月 × 資產
    y: np.ndarray               # 月 × 資產（標籤；最後一個月 NaN）
    diag: dict                  # 模型 → 每月診斷 list
    n_train: list = field(default_factory=list)


def oos_index(mo, start=OOS_START):
    """樣本外預測的月份：start 以後、5 檔特徵都齊全"""
    X = mo.X["rel"]
    ok = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(mo.X["vol"]).any(axis=(1, 2))
    return [t for t in range(len(mo.dates)) if mo.dates[t] >= pd.Timestamp(start) and ok[t]]


def walk_forward(mo, target, shuffle_seed=None, workers=1, start=OOS_START):
    """每個樣本外月底 t：用特徵月份 < t 的資料訓練 4 個模型並預測 t 月 5 檔，再合併。"""
    X, y = mo.X[target], mo.y[target]
    ts = oos_index(mo, start)
    jobs = [(target, X, y, t, shuffle_seed) for t in ts]
    if workers > 1:
        # 一律用 spawn（macOS 預設）：Linux 預設 fork 會複製已啟動的 OpenMP 執行緒，XGBoost／LightGBM 在子行程會卡死
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            res = list(ex.map(_month_job, jobs, chunksize=4))
    else:
        res = [_month_job(j) for j in jobs]
    res.sort(key=lambda r: r[0])
    pred = {k: np.array([r[1][k][0] for r in res]) for k in MODELS}
    diag = {k: [r[1][k][1] for r in res] for k in MODELS}
    if target == "rel":                                   # 合併：4 個模型各自轉成排名分數後平均（預先登記 §3）
        zs = np.mean([[v1.score_z(p) for p in pred[k]] for k in MODELS], axis=0)
        pred["ensemble"] = np.array([v1.score_z(z) for z in zs])    # 平均後重新排名，和單一模型的分數同一尺度
    else:                                                 # 絕對報酬與波動：預測值直接平均
        pred["ensemble"] = np.mean([pred[k] for k in MODELS], axis=0)
    return Signals(target=target, dates=mo.dates[ts], pred=pred, y=y[ts], diag=diag, n_train=[r[2] for r in res])


# ---------------------------------------------------------------- 4. 訊號品質（照老師範例的輸出格式）
def _pooled_corr(a, b, rank=False):
    m = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[m], b[m]
    if rank:
        a, b = pd.Series(a).rank().values, pd.Series(b).rank().values
    return float(np.corrcoef(a, b)[0, 1])


def quality_table(sig, models=MODELS + ("ensemble",)):
    """報酬線：老師範例 XGB_Overall_Performance 的欄位＋前段班減後段班（Q1−Q5；5 檔時＝最看好減最不看好）"""
    rows = []
    for k in models:
        p, y = sig.pred[k], sig.y
        known = ~np.isnan(y).any(axis=1)
        p, y = p[known], y[known]
        ic = v1.rank_ic(p, y)
        pic = np.array([np.corrcoef(a, b)[0, 1] if v1.has_signal(a) else np.nan for a, b in zip(p, y)])
        top = np.array([y[i][np.argmax(p[i])] - y[i][np.argmin(p[i])] if v1.has_signal(p[i]) else np.nan for i in range(len(p))])
        row = {"模型": MODEL_NAME[k], "樣本外月數": int(known.sum()), "有訊號月數": int((~np.isnan(ic)).sum())}
        if k != "ensemble":                                 # 合併版是排名分數，沒有報酬尺度的 RMSE／R²
            e = (y - p).ravel()
            row.update({"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
                        "樣本外R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))})
        row.update({"合併Pearson_IC": _pooled_corr(p.ravel(), y.ravel()), "合併Rank_IC": _pooled_corr(p.ravel(), y.ravel(), True),
                    "平均每月Pearson_IC": float(np.nanmean(pic)), "平均每月Rank_IC": float(np.nanmean(ic)),
                    "中位數每月Rank_IC": float(np.nanmedian(ic)), "Rank_IC為正的月份比例": float(np.nanmean(ic > 0)),
                    "Rank_IC的NW_t": v1.newey_west_t(ic), "Q1減Q5平均（月）": float(np.nanmean(top)),
                    "Q1減Q5的NW_t": v1.newey_west_t(top)})
        rows.append(row)
    return pd.DataFrame(rows)


def vol_quality_table(sig, mo, models=MODELS + ("ensemble",)):
    """風險線：預測對數波動的樣本外表現；對照「下個月＝本月」（naive）"""
    idx = [mo.dates.get_loc(d) for d in sig.dates]
    naive = mo.lvol_now[idx]
    known = ~np.isnan(sig.y).any(axis=1)
    y = sig.y[known]
    mse_naive = float(np.mean((y - naive[known]) ** 2))
    rows = [{"模型": "下個月＝本月（naive 對照）", "MSE": mse_naive, "相對naive的R2": 0.0,
             "相關係數": _pooled_corr(naive[known].ravel(), y.ravel())}]
    for k in models:
        p = sig.pred[k][known]
        mse = float(np.mean((y - p) ** 2))
        rows.append({"模型": MODEL_NAME[k], "MSE": mse, "相對naive的R2": 1 - mse / mse_naive,
                     "相關係數": _pooled_corr(p.ravel(), y.ravel())})
    return pd.DataFrame(rows)


def importance_table(sig, names):
    """特徵重要度（老師範例 XGB_Feature_Importance 的格式）：樹模型 gain、Lasso 選中頻率、Ridge |標準化係數|"""
    cols = {}
    for k in MODELS:
        d = sig.diag[k]
        if k in ("xgboost", "lightgbm"):
            M = np.array([x["importance"] for x in d])
            cols[f"{MODEL_NAME[k]}_平均重要度"] = M.mean(axis=0)
            cols[f"{MODEL_NAME[k]}_平均名次"] = pd.DataFrame(-M).rank(axis=1).mean().values
        else:
            C = np.array([x["coef"] for x in d])
            if k == "lasso":
                cols["Lasso_選中比例"] = (np.abs(C) > 1e-12).mean(axis=0)
            cols[f"{MODEL_NAME[k]}_平均|標準化係數|"] = np.abs(C).mean(axis=0)
    return pd.DataFrame(cols, index=names).rename_axis("特徵")


# ---------------------------------------------------------------- 5. 報酬線 → BL
def calibrate_abs(pred_hist, y_hist, pred_now):
    """絕對觀點（變體）：合併迴歸 r = a + b·預測，Q = a + b·預測、Ω 同論文式 24；P = I"""
    p, r = np.ravel(pred_hist), np.ravel(y_hist)
    m = ~np.isnan(p) & ~np.isnan(r)
    p, r = p[m], r[m]
    Xd = np.column_stack([np.ones_like(p), p])
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    a, b = XtX_inv @ Xd.T @ r
    s2 = float(np.sum((r - a - b * p) ** 2) / (len(r) - 2))
    xn = np.column_stack([np.ones_like(pred_now), pred_now])
    q = a + b * pred_now
    om = s2 * (1 + np.einsum("ij,jk,ik->i", xn, XtX_inv, xn))
    n = len(pred_now)
    return v1.View(Q=12 * q, Omega=np.diag(12 * om), P=np.eye(n), beta=float(b), sigma2=s2, n_obs=len(r))


def views_for(sig, model, t_date, w_b):
    """t 月底的 BL 觀點（只用預測日 < t 的歷史校準；沒有訊號就不表態 → None）"""
    i = sig.dates.get_loc(t_date)
    past = sig.dates < t_date
    known = past & ~np.isnan(sig.y).any(axis=1)
    if sig.target == "rel":
        z_all = np.array([v1.score_z(p) for p in sig.pred[model]])   # 合併版本來就是分數，score_z 不改變它
        z_now = z_all[i]
        if not v1.has_signal(z_now):
            return None
        assert known.sum() >= v1.MIN_CALIB_MONTHS
        return v1.calibrate(z_all[known], sig.y[known], z_now, w_b)
    return calibrate_abs(sig.pred[model][known], sig.y[known], sig.pred[model][i])


def posterior_mu(Sigma, w_b, view):
    Pi = bl.implied_returns(Sigma, w_b, BL_MARKET_DELTA)
    return Pi if view is None else bl.posterior(Sigma, Pi, view.P, view.Q, view.Omega, BL_TAU)[0]


def rebal_dates(sig, returns, start=TEST_START):
    """調整日：測試期開始前的最後一個月底（決定第一個月的配置）＋測試期內的每個月底。
    月底是「當月最後一個交易日」，不一定是 31 日（例如 2021-12-31 休市，最後交易日是 12-30）。"""
    s = pd.Timestamp(start)
    before = [d for d in sig.dates if d < s]
    if before:
        assert before[-1] >= s - pd.Timedelta(days=31), f"測試期前一個月沒有訊號（最近是 {before[-1].date()}）"
    first = before[-1] if before else None
    return [d for d in sig.dates if (d >= s or d == first) and d < returns.index[-1]]


def paper_targets(sig, model, returns, cap=WEIGHT_CAP):
    """論文式組合（同第一版，比較訊號本身）：基準等權、γ=2.5、全額投資、每月"""
    n = returns.shape[1]
    w_b = np.ones(n) / n
    out = {}
    for t in rebal_dates(sig, returns):
        S = v1._sigma(returns, t)
        out[t] = v1.utility_weights(posterior_mu(S, w_b, views_for(sig, model, t, w_b)), S, v1.GAMMA, cap)
    return out


def _next_key(t):
    n = t + pd.offsets.MonthBegin(1)
    return n.year * 100 + n.month


def client_return_targets(sig, model, returns, A, cap=WEIGHT_CAP, rf=config.RF):
    """報酬線的客戶配置：每月用 BL 後驗（先驗＝等權基準的隱含報酬）當 μ，Σ 用和方案 D 相同的擴展視窗樣本共變異，
    用客戶自己的 A（乘上 BL 的尺度係數，同 service.allocate）求效用最大化（含定存）。回傳 DataFrame（年×100＋月 × 5 檔＋定存）"""
    n = returns.shape[1]
    w_b = np.ones(n) / n
    rows = {}
    for t in rebal_dates(sig, returns):
        md = MarketData.from_returns(returns.loc[:t])
        mu = posterior_mu(md.Sigma, w_b, views_for(sig, model, t, w_b))
        w, cash, _, _ = optimize.optimal_portfolio(replace(md, mu=mu + rf), A * config.BL_A_SCALE, cap, rf)
        rows[_next_key(t)] = np.append(w, cash)
    return pd.DataFrame(rows, index=[c.replace(".TW", "") for c in returns.columns] + ["定存"]).T


# ---------------------------------------------------------------- 6. 風險線 → 動盪前移到定存
def risk_scale(wr, S_star, vol_annual, R):
    """風險性組合要保留的比例 k = min(1, σ*/σ̂)：σ* = 配置當時 Σ 下的組合波動，σ̂ = 預測波動 D 與相關係數 R 組成 DRD 下的波動"""
    sig_star = float(np.sqrt(wr @ S_star @ wr))
    D = np.asarray(vol_annual, float)
    sig_hat = float(np.sqrt(wr @ (np.outer(D, D) * R) @ wr))
    return min(1.0, sig_star / sig_hat) if sig_hat > 0 else 1.0


def risk_targets(vol_pred, dates, returns, plan_d, A_years_sigma):
    """
    vol_pred：月 × 資產的預測對數月波動（和 dates 對齊）；plan_d：方案 D 的每年目標（年 × 5 檔＋定存）；
    A_years_sigma：{年: 方案 D 決定該年配置時用的年化 Σ}。
    k = min(1, σ* / σ̂)，σ* = 該年配置在當時 Σ 下的波動（客戶同意的風險水準），σ̂ = 用預測波動與近 252 日相關係數算的波動。
    回傳 (目標 DataFrame（年×100＋月 × 6）, k Series)
    """
    rows, ks = {}, {}
    for t in rebal_dates(_Dates(dates), returns):
        i = dates.get_loc(t)
        key = _next_key(t)
        w6 = plan_d.loc[key // 100].values
        wr = w6[:-1]
        k = risk_scale(wr, A_years_sigma[key // 100], np.exp(vol_pred[i]) * np.sqrt(12),
                       returns.loc[:t].iloc[-TRADING_DAYS:].corr().values)
        rows[key] = np.append(k * wr, 1 - k * wr.sum())
        ks[t] = k
    cols = [c.replace(".TW", "") for c in returns.columns] + ["定存"]
    return pd.DataFrame(rows, index=cols).T, pd.Series(ks)


@dataclass
class _Dates:
    dates: pd.DatetimeIndex


def plan_d(returns, A, cap=WEIGHT_CAP, rf=config.RF):
    """方案 D 的每年目標（和 service／run_backtest 相同的設定）與每年配置時用的 Σ"""
    from . import registry, walkforward, service  # noqa: F401（service 匯入時註冊各方案）
    kw = registry.source("D").wf_kwargs
    wts, _, _ = walkforward.walk_forward(returns, A, cap, rf, service.FIRST_TEST_YEAR, **kw)
    sig = {y: MarketData.from_returns(returns[returns.index.year < y]).Sigma for y in wts.index}
    return wts, sig


def cash_daily(returns, rate):
    """每日定存報酬：當月臺灣銀行一年期定存固定利率 ÷ 252"""
    r = rate.reindex(returns.index.to_period("M")).values / TRADING_DAYS
    return pd.Series(r, index=returns.index)


# ---------------------------------------------------------------- 7. 客戶層級回測與轉正規則
CLIENT_POLICY = dict(policy="band", band=0.05)      # 方案 D 的再平衡規則（同 run_backtest 的預設）


def clients():
    from . import profiling
    out = {}
    for full, ans in profiling.SIM_INVESTORS.items():
        p = profiling.profile_with_A(ans)
        out[full.split("（")[0]] = float(p["A"])
    return out


def simulate_plan_d(returns, wts, cash, cost=COST):
    yrs = wts.loc[wts.index >= pd.Timestamp(TEST_START).year]
    return rebalance.simulate(returns, yrs, cost=cost, cash=cash, **CLIENT_POLICY)["daily"]


def simulate_monthly(returns, targets, cash, cost=COST):
    return rebalance.simulate(returns, targets, policy="annual", cost=cost, cash=cash, period="month")["daily"]


def adoption(strategy, plan, rf_mean):
    """轉正條件 1、2（預先登記 §5）：每位客戶 Sharpe ≥ 方案 D、最大回撤比方案 D 小"""
    rows = []
    for c in strategy:
        assert strategy[c].index.equals(plan[c].index), \
            f"{c}：ML 與方案 D 的回測期間不同（{strategy[c].index[0].date()} vs {plan[c].index[0].date()}），不能比較"
        a, b = metrics(strategy[c], rf_mean), metrics(plan[c], rf_mean)
        rows.append({"客戶": c, "Sharpe（ML）": a["Sharpe"], "Sharpe（方案D）": b["Sharpe"],
                     "最大回撤（ML）": a["最大回撤"], "最大回撤（方案D）": b["最大回撤"],
                     "年化報酬（ML）": a["年化報酬"], "年化報酬（方案D）": b["年化報酬"],
                     "條件1_Sharpe不輸": a["Sharpe"] >= b["Sharpe"], "條件2_回撤較小": a["最大回撤"] > b["最大回撤"]})
    return pd.DataFrame(rows)


def mean_sharpe(dailies, rf_mean):
    return float(np.mean([metrics(d, rf_mean)["Sharpe"] for d in dailies.values()]))


def holm(pvals):
    """Holm 逐步校正（控制族錯誤率）：p 由小到大乘上 (m − i)，再取累積最大值"""
    p = pd.Series(pvals, dtype=float)
    order = p.sort_values().index
    m = len(p)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return pd.Series(adj)[p.index]


# ---------------------------------------------------------------- 8. 整條流程（報告與置換檢定共用）
@dataclass
class Context:
    returns: pd.DataFrame       # 已驗證價格檔的日報酬（回測只用這個）
    mo: Monthly                 # 延伸資料的月資料（訓練用）
    cash: pd.Series
    rf_mean: float
    clients: dict
    plan: dict                  # 客戶 → (方案 D 每年目標, 每年 Σ)
    plan_daily: dict            # 客戶 → 方案 D 樣本外每日報酬


def context():
    from . import market, ml_data
    md = market.load_market()
    rets_long, macro, rate = ml_data.load()
    returns = md.returns
    cash = cash_daily(returns, rate)
    test = cash.loc[TEST_START:]
    rf_mean = float(test.mean() * TRADING_DAYS)
    cl = clients()
    plan = {c: plan_d(returns, A) for c, A in cl.items()}
    plan_daily = {c: simulate_plan_d(returns, plan[c][0], cash) for c in cl}
    return Context(returns=returns, mo=build_monthly(rets_long, macro, rate), cash=cash, rf_mean=rf_mean,
                   clients=cl, plan=plan, plan_daily=plan_daily)


def return_line_clients(ctx, sig, model="ensemble"):
    return {c: simulate_monthly(ctx.returns, client_return_targets(sig, model, ctx.returns, A), ctx.cash)
            for c, A in ctx.clients.items()}


def risk_line_clients(ctx, vol_pred, dates):
    out, ks = {}, {}
    for c in ctx.clients:
        tg, k = risk_targets(vol_pred, dates, ctx.returns, *ctx.plan[c])
        out[c], ks[c] = simulate_monthly(ctx.returns, tg, ctx.cash), k
    return out, ks


def permutation_once(ctx, seed, workers=1):
    """置換檢定的一次：兩條線的訓練標籤都在訓練窗內打亂，重跑整條流程，回傳 4 位客戶的平均 Sharpe"""
    rel = walk_forward(ctx.mo, "rel", shuffle_seed=seed, workers=workers)
    vol = walk_forward(ctx.mo, "vol", shuffle_seed=seed, workers=workers)
    r = mean_sharpe(return_line_clients(ctx, rel), ctx.rf_mean)
    k = mean_sharpe(risk_line_clients(ctx, vol.pred["ensemble"], vol.dates)[0], ctx.rf_mean)
    return {"種子": seed, "報酬線平均Sharpe": r, "風險線平均Sharpe": k,
            "報酬線平均RankIC": float(np.nanmean(v1.rank_ic(rel.pred["ensemble"], rel.y)))}
