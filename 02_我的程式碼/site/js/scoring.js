/* ===================================================================
 * 純計分邏輯（不觸碰 DOM），供 index.html 與 Node 測試腳本共用
 * 每個函式上方註解對應「作業一_實作計畫」的章節與講義出處
 * =================================================================== */

// 對應計畫「Risk Need」：CFA IRP 成長型資產佔比門檻 <30% / 30-70% / >70%
function calcRiskNeed(growthPct) {
  if (growthPct < 30) return 'LOW';
  if (growthPct <= 70) return 'MODERATE';
  return 'HIGH';
}

// 對應計畫「Risk-Taking Ability」：CFA IRP 的 EITHER / ALL 非對稱邏輯
// horizon: 'short' | 'mid' | 'long'　liquidityHigh: boolean（提領需求 >=5%）　resourceOk: boolean（外部資源充足）
function calcRiskTakingAbility(horizon, liquidityHigh, resourceOk) {
  const isLow = (horizon === 'short') || (liquidityHigh && !resourceOk);
  if (isLow) return 'LOW';
  const isHigh = (horizon === 'long') && !liquidityHigh && resourceOk;
  if (isHigh) return 'HIGH';
  return 'MODERATE';
}

// 對應計畫「Behavioral Loss Tolerance」：六要素合計 6-30 分，CFA IRP Table 2 門檻
function calcBehavioralTolerance(elements) {
  const total = elements.riskTolerance + elements.riskPreference + elements.riskPerception +
                elements.riskComposure + elements.investingExperience + elements.financialKnowledge;
  let category;
  if (total <= 13) category = 'LOW';
  else if (total <= 22) category = 'MODERATE';
  else category = 'HIGH';
  return { total, category };
}

// 對應計畫「過度自信指數」：呼應 Hunt(2016) 自陳知識與實測落差
// selfExp: 1-5　testScore: 1/3/5（客觀測驗轉換分數）
function calcOverconfidence(selfExp, testScore) {
  const diff = Math.max(0, selfExp - testScore);
  return diff / 4 * 100;
}

// 對應計畫「三因子整合為 Investor Type」：改編 CFA Appendix D 的簡化決定性演算法
// needCat / abilityCat / toleranceCat: 'LOW' | 'MODERATE' | 'HIGH'
function integrateFinalType(needCat, abilityCat, toleranceCat) {
  const val = { LOW: 1, MODERATE: 2, HIGH: 3 };
  const needVal = val[needCat], abilityVal = val[abilityCat], toleranceVal = val[toleranceCat];

  let finalVal, redFlag;

  if (needVal > abilityVal) {
    // 步驟2：紅燈檢查 — Risk Need 不能高於 Risk-Taking Ability
    redFlag = true;
    finalVal = 1;
  } else {
    redFlag = false;
    // 步驟3：多數決（三者眾數），若三者互不相同則收尾規則 Base=2
    const counts = {};
    [needVal, abilityVal, toleranceVal].forEach(v => counts[v] = (counts[v] || 0) + 1);
    const maxCount = Math.max(...Object.values(counts));
    const modes = Object.keys(counts).filter(k => counts[k] === maxCount).map(Number);
    const base = modes.length === 1 ? modes[0] : 2;
    // 步驟4：上限規則 — Risk-Taking Ability 設定波動度上限
    finalVal = Math.min(base, abilityVal);
  }

  // 步驟5：低容忍度提醒 — 不下修數值，但要提示
  const lowToleranceWarning = toleranceVal < finalVal;

  const typeMap = { 1: '保守型', 2: '穩健型', 3: '積極型' };
  return { finalVal, type: typeMap[finalVal], redFlag, lowToleranceWarning };
}

// 對應計畫「雷達圖設計」8 軸，統一轉換為 0-100
function calcRadarAxes(inputs) {
  const clamp = v => Math.max(0, Math.min(100, v));
  const scale15to100 = v => (v - 1) / 4 * 100; // 1-5 分量表轉 0-100

  // Baseline Risk 群組
  const axisRiskNeed = inputs.growthPct; // P1-5 對應%數字直接使用
  const horizonScore = { short: 0, mid: 50, long: 100 }[inputs.horizon];
  const liquidityScore = inputs.liquidityHigh ? 0 : 100;
  const resourceScore = inputs.resourceOk ? 100 : 0;
  const axisAbility = (horizonScore + liquidityScore + resourceScore) / 3;
  const axisTolerance = (inputs.toleranceTotal - 6) / 24 * 100;
  const cashflowScore = { 0: 0, 1: 50, 2: 100 }[inputs.cashflow];
  const emergencyScore = inputs.emergencyFund ? 100 : 0;
  const debtScore = { 0: 100, 1: 75, 2: 50, 3: 25, 4: 0 }[inputs.debtLevel];
  const axisCapacity = (cashflowScore + emergencyScore + debtScore) / 3;

  // Current Emotional State 群組
  const axisOverconfidence = inputs.overconfidence;
  const axisAnxiety = scale15to100(inputs.anxiety);

  // Behavioral Alert 群組
  const axisLossReaction = (scale15to100(inputs.composure) + scale15to100(inputs.perception)) / 2;
  const axisHerding = scale15to100(inputs.herding);

  return [
    clamp(axisRiskNeed),
    clamp(axisAbility),
    clamp(axisTolerance),
    clamp(axisCapacity),
    clamp(axisOverconfidence),
    clamp(axisAnxiety),
    clamp(axisLossReaction),
    clamp(axisHerding)
  ];
}

// Node（測試腳本）與瀏覽器共用：瀏覽器環境沒有 module，安全略過即可
if (typeof module !== 'undefined') {
  module.exports = { calcRiskNeed, calcRiskTakingAbility, calcBehavioralTolerance, calcOverconfidence, integrateFinalType, calcRadarAxes };
}
