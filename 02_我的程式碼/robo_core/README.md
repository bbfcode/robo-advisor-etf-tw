# robo_core：理財機器人共用核心

作業一到三與期末專案共用的計算核心。它解決的問題：同一套計算（報酬、共變異數、最佳化、問卷規則）原本在作業三和兩個研究模組各複製一份，改一處要改多處。

## 檔案分工

```
config.py     設定：資產、Rf、單檔上限、A 區間、檔案路徑。要改假設只改這裡
market.py     價格 → 日報酬 → 年化預期報酬 μ、共變異數 Σ；Bayes-Stein 收縮、只看風險
profiling.py  問卷計分 → 風險類型 → 風險趨避係數 A（規則來自作業一 scoring.js）
optimize.py   Global MVP、最大 Sharpe、效率前緣、效用最大化（含換手上限版）、風險平價（2026-12-16 起預設）、A 的敏感度掃描
analytics.py  風險預算、歷史回測、績效指標、ETF 持股重疊、穿透式單一股票曝險
walkforward.py 樣本外回測：每年只用過去資料重新配置，隔年檢驗
rebalance.py  再平衡模擬：每天、每年、每季、區間式，含交易成本
stress.py     壓力測試：歷史最糟窗口、壓力情境下的風險、股市衝擊
black_litterman.py  Black-Litterman：反推先驗 Π、觀點調整後驗 μ_BL、無限制與不放空權重（作業四）
service.py / audit.py  服務層（問卷→配置→風險→燈號）與稽核紀錄（SHA-256 指紋、可重現驗證）
ledger.py     真實帳本：證交所收盤價、整數股、手續費 0.1425%、賣出證交稅 0.1%、現金股利、0050 分割；和權重式回測對帳
tco.py        持有總成本：ETF 內扣費用（只揭露，不重扣）＋帳本實付手續費與稅
../dashboard/app.py    Streamlit 儀表板：`python3 -m streamlit run dashboard/app.py`（http://127.0.0.1:8791；需 `pip3 install --user streamlit`）
../export_site.py ＋ ../site/  獨立網頁：75 種輪廓預先算好成 JSON，瀏覽器只用作業一 scoring.js 計分與查表
../更新價格.py                  回測之後的最新收盤價（site/data/live.json），GitHub Actions 每週六自動更新；不改回測
registry.py   註冊表：新增預期報酬來源或分析模組，不必改既有程式（見「新作業怎麼加進來」）
tests/        這裡的測試數以 `python3 -m unittest discover` 輸出為準（目前 230 個）
../run_backtest.py   一鍵重現：固定資料與參數，輸出回測、交易紀錄、週轉率與 manifest（SHA-256），`--check` 逐檔比對
../研究模組/資料/清理價格資料.py  由作業三原始價格檔產生已驗證價格檔（逐日對證交所官方收盤與除權息：刪 1 天、補 3 天、修 19 筆日報酬）
ml_views.py   機器學習形成 BL 觀點：特徵工程、Lasso／Ridge（numpy 自寫）、時間序列 CV、歷史校準 Q 與 Ω、逐月回測、置換檢定
../ml_report.py  第一版 ML 觀點的表與圖（已由兩條線取代，說明書 8.1 引用它的診斷）
ml_data.py    機器學習延伸訓練資料：證交所 2004 起（MI_INDEX、STOCK_DAY、TWT49U 自己還原）、代理指數、FRED、央行定存；不連網重建
ml_lines.py   ML 兩條線（設計見 docs/預先登記_ML兩條線.md）：報酬線（4 模型＋合併版 → BL 觀點）、風險線（預測波動 → 移到定存，不加槓桿）
../ml_lines_report.py  兩條線的完整報告、置換檢定與轉正判定
../產生說明書結果章.py  說明書第 6 章由回測輸出產生（test_manual 檢查沒過期）
benchmark.py  跟全部買 0050 比：同波動的 0050＋定存、逐年報酬、0050 對台積電的連動（斜率、R²）、0050 長期紀錄
method_check.py  配置方法的跨期間檢查（2010–2020 延伸資料 vs 2021–2026），改用風險平價的依據（說明書 4.4）
vol_forecast.py  波動預測反應有多快：每月更新 vs 每天更新（EWMA）的延遲與準度、配置時估的年波動 vs 實際
../對照報告.py  上面兩個模組的報告（說明書 6.5、8.8），輸出到 期末作品_輸出/0050對照與波動預測/
```

## 怎麼用

```python
from robo_core import market, optimize, profiling

md = market.load_market()                                   # 市場資料
p = profiling.profile_with_A(profiling.SIM_INVESTORS["林同學（22 歲，大學生）"])
w, cash, er, vol = optimize.optimal_portfolio(md, p["A"], cap=0.40)
```

## 作業 ↔ 模組對照表（活文件：新作業來時加一列）

```text
作業／延伸            程式位置                                   測試                          儀表板
作業一 問卷           profiling.py（規則另有 JS 版給網頁）       test_js_parity、迴歸           問卷與 A
作業二 MPT、MVP       market.py、optimize.py                    迴歸                          配置與風險
作業三 問卷→A→配置    profiling.py、optimize.py、service.allocate 迴歸、test_service_audit       總覽、問卷與 A
作業四 Black-Litterman black_litterman.py、service（註冊來源 BL）  test_black_litterman、test_bl_integration、JS 對照  觀點（BL）
延伸 風險預算/重疊/壓力 analytics.py、stress.py（已註冊模組）    test_rebalance_stress 等       配置與風險、壓力測試
延伸 樣本外/估計改進/再平衡 walkforward.py、rebalance.py、market.bayes_stein  test_walkforward 等  回測與再平衡
稽核                  audit.py                                  test_service_audit            稽核與限制
```

## 新作業怎麼加進來（期末作品是會長大的框架）

流程：先 commit 存檔點 → 加模組與測試 → 註冊 → 儀表板自動出現 → 更新上面的對照表與過程紀錄。

```python
from robo_core import registry
# 新的預期報酬來源（例如 BL、機器學習形成的觀點）：prepare(md) → (換成新報酬的 md, 收縮強度)
registry.register_source("BL", "Black-Litterman", prepare_bl, wf_kwargs=None)
# 新的分析模組（例如 TCO）：compute(ctx) → 結果；結果會出現在 build() 的回傳值，儀表板自動多一個分頁
registry.register_analysis("tco", "總持有成本", compute_tco, order=50)
```

`service.METHODS` 就是註冊表的說明，所以來源一註冊，儀表板的方案選單就多一個選項。重複註冊會報錯，查不到的 key 會給清楚的錯誤訊息。

## 執行測試

在 `02_我的程式碼` 資料夾：

```
python3 -m unittest discover -s robo_core/tests -t . -v
```

七組測試：

1. **迴歸測試**（test_regression.py）：用 robo_core 重算，和作業三已繳交版本存下的結果逐項比對（問卷分類、A、4 人配置、A 敏感度、回測）。證明整理程式沒有改變結果。
2. **對照測試**（test_js_parity.py）：用 Node 執行作業一的 `scoring.js`，和 Python 版 `profiling.py` 在大量輸入下比對（含門檻邊界、三因子 27 種組合全測）。兩邊任何一邊改了規則沒同步，測試就會失敗。沒有 Node 時自動略過。
3. **不偷看未來測試**（test_walkforward.py）：把 2024 年以後的報酬全部竄改，2021～2024 年的權重必須完全不變；同時 2025 年的權重必須改變（證明竄改有影響）。這是檢查 data leakage（資料洩漏）；收縮、換手上限等新設定也各測一次。
4. **估計與求解測試**（test_estimation.py）：收縮的數學性質、換手上限有遵守、換手限制下的解用獨立求解器（trust-constr）驗證最佳性。
5. **再平衡與壓力測試**（test_rebalance_stress.py）：再平衡的交易次數與成本邏輯、每天再平衡且零成本時與前面回測一致；壓力測試的最糟窗口與最大回撤用暴力法對照。
6. **服務層／稽核／儀表板測試**（test_service_audit.py、test_dashboard.py）：用 Streamlit 的 AppTest 無瀏覽器執行介面，顯示的數字必須等於服務層結果；稽核紀錄必須能重現。
7. **Black-Litterman 測試**（test_black_litterman.py、test_bl_js_parity.py）：無觀點後驗＝先驗、反推再最佳化＝市場權重、信心 0／1 的極限、兩種公式一致；互動視覺化 HTML 內的 JavaScript 用 Node 與 Python 逐項比對。公式被改壞時測試會以 AssertionError 失敗（已做突變檢查）。

## 要知道的取捨

- **問卷規則仍有兩份**（JavaScript 給作業一網頁、Python 給機器人），目前靠對照測試保證一致，不是真正只有一份。真正只有一份要等期末選定介面技術後決定：介面用網頁就讓 Python 當後端，或把規則改成共用的資料檔。
- 作業三已繳交的程式（`作業三_投資人分類與最適投組/`）刻意不動，它是繳交版本。
- 用 numpy 2.0.2 在這台電腦做矩陣乘法會出現 divide by zero 警告，結果是正常的有限數；`analytics.backtest` 只在那一行局部靜音，並用 assert 確認結果有限。
