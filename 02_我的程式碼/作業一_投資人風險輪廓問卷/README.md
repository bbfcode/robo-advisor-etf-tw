# 作業一：投資人風險輪廓問卷 — 題目與計分依據對照表

單一檔案 `index.html`，純前端（HTML + CSS + 內嵌 JS + Chart.js CDN），不需後端、不接 LLM、不儲存任何使用者資料。屬於課程整學期理財機器人專案的第一個進度檢查點，完整規劃見專案計畫檔（Claude 對話中已核准的 plan）。


## 一、Panel 1：Traditional Risk Profiling

```
P1-1  年齡                          描述性欄位，不進計分公式
P1-2  年收入區間                     描述性欄位，細節由 Panel 3 現金流問題承接
P1-3  可投資總資產區間                描述性欄位，細節由 Panel 3 承接
P1-4  資金預計使用時間                CFA IRP：Risk-Taking Ability 的 Goal Time Horizon
      （<=5年/6-9年/>=10年）          門檻：<=5年=短期，>=10年=長期
P1-5  投資主要目標                   CFA IRP：Risk Need 的簡化代理變數
      保本(10%)/穩定收入(25%)/        括號%對應「成長型資產佔比」，直接套用
      均衡成長(50%)/積極成長(75%)/     CFA 報告門檻：<30% LOW／30-70% MODERATE／
      高成長(90%)                    >70% HIGH
P1-6  短期下跌承受度（1-5分）          CFA IRP：Behavioral Loss Tolerance 六要素之
                                     Risk Tolerance
P1-7  穩定 vs 波動偏好（1-5分）        CFA IRP：Behavioral Loss Tolerance 六要素之
                                     Risk Preference
```


## 二、Panel 2：Behavioral & Emotional Assessment（進度檢查點簡化版）

助教規則本身提供三個開放式問題範例（下跌20%、市場波動感受、朋友靠AI賺30%），本版本沿用情境但改為結構化選擇題模擬，理由見下方「簡化說明」。

```
P2-1  投組下跌20%會怎麼做              CFA IRP：Risk Composure，官方評分即為
      賣出=1分／不動=3分／加碼=5分       1/3/5 三級制
P2-2  95%保證 vs 100%/85%賭注         CFA IRP：Risk Perception
      （1-5分，越保守分越高）
P2-3  市場波動時的感受（1-5分）         情緒指標：焦慮（需求文件範例問題直接量化）
P2-4  朋友靠AI賺30%你會怎麼做           情緒指標：從眾傾向（需求文件範例問題量化）
      不受影響=1／觀察=3／跟進=5
P2-5  自我評估投資知識（1-5分）         CFA IRP：Investing Experience（自陳）
P2-6  分散投資的目的（測驗題）          CFA IRP：Financial Knowledge（客觀測驗，
P2-7  流動性低代表什麼（測驗題）        呼應 Hunt 2016 對自陳知識效度存疑的批評）
```

衍生指標——過度自信指數（呼應 Hunt 2016）：
```
過度自信指數 = max(0, 自陳經驗分數 − 客觀測驗分數換算) / 4 × 100
```


## 三、Panel 3：Financial Capacity

```
P3-1  每月收支狀況                    CFA IRP：Risk Capacity（外部收入是否充足）
P3-2  是否有3-6個月緊急預備金           CFA IRP：Risk Capacity
P3-3  總負債(房貸除外)占總資產比例       CFA IRP：Risk Capacity（負債壓力）
P3-4  未來12個月預估提領比例            CFA IRP：Need for Liquidity，5% 門檻
      （<5%/>=5%）
```
投資期限已在 P1-4 收集，Panel 3 不重複問，避免同一構念前後矛盾。


## 四、三因子計分公式

**Risk Need**：P1-5 對應%數字，<30%=LOW、30-70%=MODERATE、>70%=HIGH

**Risk-Taking Ability**（EITHER / ALL 非對稱邏輯，來自 CFA IRP 原文，不是對稱規則）：
```
LOW  若「期限<=5年」 或 「流動性需求>=5% 且 外部資源不足」
HIGH 若「期限>=10年」 且 「流動性需求<5%」 且 「外部資源充足」（三者同時成立）
其餘 → MODERATE
```

**Behavioral Loss Tolerance**：六要素各1-5分加總，範圍6-30
LOW=6-13　MODERATE=14-22　HIGH=23-30（CFA IRP Table 2 原文門檻）


## 五、Investor Type 整合邏輯（改編自 CFA Appendix D，屬本規劃簡化設計）

CFA 原文的三因子整合本質上仰賴顧問專業判斷（27種組合中18種可用，但判斷過程非固定公式）。以下是把 Appendix D 的四條核心規則轉譯成決定性演算法的簡化設計：

```
1. 轉順序值：LOW=1／MODERATE=2／HIGH=3
2. 紅燈規則（引用 Appendix D）：Need > Ability → 強制「保守型」+警示文字
3. 多數決：三者眾數為Base；三者互不相同時 Base=2（本規劃收尾規則）
4. 上限規則（引用 Appendix D）：Final = min(Base, Ability)
5. 低容忍度提醒（引用 Appendix D）：Tolerance < Final 時不下修分數，
   但強制附加教育提醒文字
6. Final 對應：1=保守型／2=穩健型／3=積極型
```

**重要：這是簡化設計，不等同 CFA 原文的完整顧問判斷流程**，是為了讓網頁能「按鈕按下去立即出結果」而做的決定性演算法轉譯，繳交時應說明這個簡化過程與理由。


## 六、雷達圖 8 軸

```
Baseline Risk 群組：風險需求／風險承受能力／行為容忍度／財務能力
Current Emotional State 群組：過度自信指數／焦慮指數
Behavioral Alert 群組：損失反應指數／從眾傾向指數
```
所有軸統一轉換為 0-100：(原始分-最小值)/(最大值-最小值)×100


## 七、已知限制（進度檢查點階段，非最終版本）

- Panel 2 全部用選擇題模擬，未串接真正的 LLM/NLP 情緒分析（未來作業升級路徑：保留情境文字、改開放式輸入、後端代理呼叫 LLM API 回傳結構化分數，銜接現有雷達圖軸位）
- 不儲存任何使用者填答資料，重新整理頁面即清空
- 未做多語系（僅繁體中文）
- 未部署上線，僅供本機瀏覽器開啟使用


## 八、測試

測試腳本與案例記錄在 `03_我的產出結果/作業一_測試紀錄/`，用 CFA 報告內 Clint & Pat、Eric & Ariel 兩個案例的輸入數字驗證計分邏輯是否符合預期方向。
