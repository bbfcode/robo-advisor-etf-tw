# ETF 理財機器人（robo-advisor-etf-tw）

[![tests](https://github.com/bbfcode/robo-advisor-etf-tw/actions/workflows/tests.yml/badge.svg)](https://github.com/bbfcode/robo-advisor-etf-tw/actions/workflows/tests.yml)

用 5 檔臺灣上市 ETF，把「問卷 → 風險趨避係數 → 最適配置 → 風險檢查 → 樣本外回測 → 再平衡 → 真實帳本與成本」做成一條可以重現的流程。大學「理財機器人」課程的期末作品。

這個期末作品把一學期的四個作業整合成同一套系統，並逐項改進：

```text
作業                    原本做什麼                     整合後改進了什麼
作業一 問卷             16 題風險輪廓問卷（網頁）       同一份計分程式同時給網頁與 Python 用，測試逐項比對
作業二 MPT、MVP         效率前緣與最小變異組合          收進共用核心，加上單檔上限、可放定存
作業三 問卷 → A → 配置  樣本內配置                     改成樣本外（walk-forward）、風險平價、真實帳本；Bayes-Stein 收縮（方案 D）留作對照
作業四 Black-Litterman  主觀觀點的 BL                  併入核心；另做機器學習形成觀點的實驗（說明書第 8 章）
```

- 線上版（自己填問卷）：https://bbfcode.github.io/robo-advisor-etf-tw/
- 完整說明書：[`02_我的程式碼/docs/說明書.md`](02_我的程式碼/docs/說明書.md)
- 每個檔案是什麼、評分要看的東西在哪：[`檔案導覽.md`](檔案導覽.md)

> 本專案是課程作業，不構成投資建議。

## 能做什麼

```text
步驟             內容
問卷             16 題，分承擔能力、承擔意願、行為容忍度三面向 → 保守／穩健／積極 + 風險趨避係數 A
配置             風險平價：股票內各檔與波動成反比（單檔 ≤ 40%）；股票與定存比例 = 上線時預期 Sharpe ÷（A × 股票波動），即效用最大化，不借錢
Black-Litterman  市場隱含報酬 + 觀點；另有機器學習形成觀點的實驗（說明書第 8 章）
風險檢查         風險預算、ETF 持股穿透、壓力測試、五顆紅綠燈（門檻附法規或課堂出處）
樣本外回測       walk-forward：每年底只用過去資料重新配置，2021 起逐年檢驗；測試證明沒有偷看未來
再平衡           任一檔偏離目標 5 個百分點才調；比較回到目標／邊界／一半與淨效益
真實帳本         證交所官方收盤、整數股、手續費 0.1425%、ETF 證交稅 0.1%、現金股利、0050 分割
持有總成本       ETF 內扣費用（投信投顧公會）+ 實付手續費與稅
跟 0050 比       同期間、同波動和全部買 0050 比較：同波動下四位客戶都小幅贏；方法另用 2010–2020 驗證（說明書 4.4、6.5）
```

## 兩個畫面

```text
畫面              給誰                    位置
獨立網頁          一般人填問卷；顧問分頁  02_我的程式碼/site/（GitHub Pages，八個分頁）
Streamlit 儀表板  顧問進階操作、改參數    02_我的程式碼/dashboard/app.py
```

網頁的 75 種可能輪廓（3 種風險類型 × 容忍度 6～30 分）都由 Python 預先算好，瀏覽器只計分和查表；計分程式和 Python 版用測試逐項比對。

網頁、回測、帳本、燈號全部算到同一天：最新收盤 2026-12-18。價格 2018-12～2026-09 是 Yahoo Finance 調整後收盤價（逐日和證交所核對過），之後由 `02_我的程式碼/更新價格.py` 下載證交所收盤價與除息接上去。要再更新時手動執行 `更新價格.py`，再依序重跑 `run_backtest.py`、`產生說明書結果章.py`、`對照報告.py`、`export_site.py`；沒有自動排程。

## 執行

需要 Python 3.9～3.12 與 Node（對照測試用）。

```bash
pip install -r requirements.txt
cd 02_我的程式碼
python -m unittest discover -s robo_core/tests -t .                             # 全部測試
python run_backtest.py --out /tmp/out --check ../03_我的產出結果/期末作品_輸出  # 重跑並逐檔比對
python -m streamlit run dashboard/app.py                                        # 儀表板 http://127.0.0.1:8791
cd site && python -m http.server 8792                                           # 網頁 http://127.0.0.1:8792
```

同一台電腦重跑，每個輸出檔逐位元相同。換電腦或作業系統時，數學函式庫的捨入不同，數字會在小數點後第 8 位以後出現差異；`--check` 會先比 SHA-256，不同的再比數字，只差捨入（相對差距 ≤ 10⁻⁶）會標示「數字相同」並列出差距，其他差異一律判為不同。

## 資料夾

```text
02_我的程式碼/robo_core/            共用核心（每個模組的分工見 robo_core/README.md）
02_我的程式碼/研究模組/資料/  價格、證交所原始檔、費用率、機器學習訓練資料（含下載腳本）
02_我的程式碼/作業一～三_*/         作業一到三的原始程式（問卷計分 scoring.js 也被網頁使用）
02_我的程式碼/研究模組/       作業四 BL 與各項優化、延伸功能的程式；作業四互動頁在 04_最終成品/作業四_BL模型/
03_我的產出結果/                    回測輸出、作業輸出（迴歸測試的基準）
.github/workflows/                  tests：每次推送跑全部測試；pages：推送後部署網頁
```

## 資料來源

```text
資料                       來源
ETF 價格（2018-12 起）     Yahoo Finance 調整後收盤，逐日對臺灣證券交易所官方收盤與除權息驗證
官方收盤、除權息           臺灣證券交易所 STOCK_DAY、MI_INDEX、TWT49U
ETF 費用率                 中華民國證券投資信託暨顧問商業同業公會；00635U 為元大投信公開說明
定存利率                   中央銀行（臺灣銀行一年期定存固定利率）
美元匯率、美債殖利率、VIX  FRED（DEXTAUS、DGS10、VIXCLS）
SPY、GLD、QQQ（訓練教材）  Yahoo Finance
```

資料版權屬原提供者，此處僅供教學與重現研究結果使用；如有疑慮請開 issue，會移除。

## 授權

程式碼：MIT（見 `LICENSE`）。圖表使用 [TradingView Lightweight Charts](https://www.tradingview.com/lightweight-charts/)（Apache-2.0，授權檔在 `02_我的程式碼/site/vendor/`）。
