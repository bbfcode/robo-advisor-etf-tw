"""
註冊表：讓「新作業 = 新增一個模組」，不必改既有程式。
有兩種可以註冊的東西：

  1. 預期報酬來源（Source）：怎麼從市場資料得到預期報酬 μ（歷史平均、Bayes-Stein 收縮、只看風險、之後的 BL、機器學習觀點…）。
     介面：prepare(md, **opts) → (md_use, shrink) 或 (md_use, shrink, detail)；md_use 是換成該來源預期報酬的 MarketData，
     shrink 是收縮強度（沒有就 0.0），detail 是選配的細節（例如 BL 的先驗與後驗），會放進配置結果的 alloc['detail']。
     opts 目前有 A（客戶的風險趨避係數）、views（觀點清單）；用不到的忽略就好（寫成 **_）。
     選配：wf_kwargs（給 walk-forward 樣本外回測用的參數；沒有就不參與樣本外比較）、oos_order（樣本外表中的順序）。
  2. 分析模組（Analysis）：給定一個配置之後的分析（風險預算、穿透持股、壓力測試、之後的 TCO…）。
     介面：compute(ctx) → 任何可顯示的結果（dict、list、表格都行）。ctx 是 Context（市場資料 md、配置 w6、無風險利率 rf、客戶 profile…）。
     模組的結果會放進 service.build() 的回傳值，key = 模組 key；儀表板會為每個模組自動長出一個分頁。

新增一個來源或模組：寫一個函式，呼叫 register_source() 或 register_analysis() 就好（見下面內建的註冊）。
"""
import inspect
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Source:
    key: str
    label: str
    prepare: Callable                       # prepare(md, **opts) -> (md_use, shrink[, detail])
    wf_kwargs: Optional[dict] = None        # walk-forward 的參數；None = 不參與樣本外比較
    oos_order: int = 99
    a_scale: float = 1.0                    # 客戶 A 換成這個來源「自己的尺度」要乘的倍數（BL 的預期報酬尺度和歷史不同，見 config.BL_A_SCALE）
    solver: Optional[Callable] = None       # 選配：配置求解器 solver(md, A, cap, rf) -> (w, cash, er, vol)；None = 效用最大化（optimize.optimal_portfolio）


@dataclass
class Analysis:
    key: str
    title: str                              # 儀表板分頁名稱
    compute: Callable                       # compute(ctx) -> 結果（放進 build() 回傳值的同名 key）
    order: int = 99
    render: Optional[Callable] = None       # 選配：render(st, 結果) 自訂儀表板分頁內容；沒給就用通用顯示（表格或 JSON）


@dataclass
class Context:
    """傳給分析模組的資料：不含任何客戶以外的隱藏狀態，方便測試"""
    md: object                              # MarketData（5 檔 ETF 的日報酬、μ、Σ）
    w6: object                              # 配置：5 檔 ETF + 定存
    rf: float
    profile: Optional[dict] = None
    extra: dict = field(default_factory=dict)   # 之前模組的結果（後面的模組可以讀前面的）


SOURCES: dict = {}
LABELS: dict = {}                           # key -> 說明，service.METHODS 就是它（同一個 dict，註冊後自動更新）
ANALYSES: dict = {}


def _accepting_only_known(fn):
    """prepare 可以只寫 prepare(md)；registry 會只把它宣告過的參數（A、views…）傳進去，沒宣告的自動略過"""
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn
    names = {n for n, p in params.items() if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    return lambda md, **opts: fn(md, **{k: v for k, v in opts.items() if k in names})


def register_source(key, label, prepare, wf_kwargs=None, oos_order=99, a_scale=1.0, solver=None):
    if key in SOURCES:
        raise ValueError(f"預期報酬來源 {key!r} 已經註冊過")
    SOURCES[key] = Source(key, label, _accepting_only_known(prepare), wf_kwargs, oos_order, a_scale, solver)
    LABELS[key] = label


def register_analysis(key, title, compute, order=99, render=None):
    if key in ANALYSES:
        raise ValueError(f"分析模組 {key!r} 已經註冊過")
    ANALYSES[key] = Analysis(key, title, compute, order, render)


def source(key):
    if key not in SOURCES:
        raise KeyError(f"沒有這個預期報酬來源：{key!r}（已註冊：{list(SOURCES)}）")
    return SOURCES[key]


def analyses_in_order():
    return sorted(ANALYSES.values(), key=lambda a: (a.order, a.key))


def oos_sources():
    return sorted((s for s in SOURCES.values() if s.wf_kwargs is not None), key=lambda s: (s.oos_order, s.key))
