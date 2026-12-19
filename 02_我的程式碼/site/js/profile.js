/* 問卷作答 → 風險輪廓 → 查表鍵（類型-總分）。規則全部來自 scoring.js（作業一同一份檔案），
 * 組合方式和 robo_core/profiling.py 的 profile_investor／risk_aversion 一樣；tests/test_site_parity.py 逐項比對。 */
(function (root) {
  const S = typeof module !== 'undefined' ? require('./scoring.js') : root;

  function profileInvestor(ans, aBands) {
    const correct = Number(ans.quiz1) + Number(ans.quiz2);
    const finKnowledge = { 0: 1, 1: 3, 2: 5 }[correct];
    const resourceOk = ans.cashflow >= 1 && ans.emergency && ans.debt <= 1;
    const need = S.calcRiskNeed(ans.growth_pct);
    const ability = S.calcRiskTakingAbility(ans.horizon, ans.liquidity_high, resourceOk);
    const tol = S.calcBehavioralTolerance({
      riskTolerance: ans.risk_tol, riskPreference: ans.risk_pref, riskPerception: ans.perception,
      riskComposure: ans.composure, investingExperience: ans.exp_self, financialKnowledge: finKnowledge });
    const f = S.integrateFinalType(need, ability, tol.category);
    const [aMin, aMax] = aBands[String(f.finalVal)];
    const A = aMax - (tol.total - 6) / 24 * (aMax - aMin);
    return { need, ability, tol_total: tol.total, tol_cat: tol.category, final: f.finalVal, type: f.type,
             red_flag: f.redFlag, low_tol_warning: f.lowToleranceWarning,
             overconfidence: S.calcOverconfidence(ans.exp_self, finKnowledge), resource_ok: resourceOk, A,
             key: `${f.finalVal}-${tol.total}` };
  }

  // 和 service.lights 第 1 項相同的規則
  function consistencyLight(p) {
    if (p.red_flag) return ['紅', '想要的報酬高於能承擔的風險，系統已改用保守型'];
    if (p.low_tol_warning || p.overconfidence >= 50) return ['黃', '心理承受度低於建議的風險等級，或自評知識高於測驗結果'];
    return ['綠', '三個面向一致'];
  }

  // 風險平價（和 robo_core/optimize.risk_parity_portfolio 同一個公式）：股票比例 s = min(1, SR ÷ (A·σ))，
  // 股票內各檔 = s × rp.w，其餘放定存。stockShare 給定時（滑桿）直接用它，A 不用。
  function rpAllocation(rp, A, stockShare) {
    const s = stockShare != null ? Math.min(1, Math.max(0, stockShare)) : Math.min(1, Math.max(0, rp.sr0 / (A * rp.sigma)));
    return { s, weights: rp.w.map(x => s * x).concat([1 - s]), er: rp.rf + s * rp.sr0 * rp.sigma, vol: s * rp.sigma };
  }


  // 每月投入（現金流式再平衡）：新錢先補比目標少的部位，不賣任何一檔。和 robo_core/rebalance.py 的 cashflow_orders 同一個規則
  function monthlyOrders(values0, target, amount0, prices, feeRate = 0.001425, feeMin = 1) {
    const total = values0.reduce((a, b) => a + b, 0) + amount0;
    const fromCash = Math.max(0, values0[5] - target[5] * total);   // 定存超過目標的部分（例如股利）一起拿來買
    const values = values0.slice(); values[5] -= fromCash;
    const amount = amount0 + fromCash;
    const gap = target.map((t, i) => Math.max(0, t * total - values[i]));
    const G = gap.reduce((a, b) => a + b, 0);
    const alloc = G >= amount && G > 0 ? gap.map(g => amount * g / G) : gap.map((g, i) => g + (amount - G) * target[i]);
    const feeOf = (n, px) => (n > 0 ? Math.max(feeMin, Math.floor(n * px * feeRate + 1e-9)) : 0);
    const shares = [], cost = [], fee = [];
    prices.forEach((px, i) => {
      let n = Math.floor(alloc[i] / (px * (1 + feeRate)) + 1e-9);
      while (n > 0 && n * px + feeOf(n, px) > alloc[i] + 1e-9) n--;
      shares.push(n); fee.push(feeOf(n, px)); cost.push(n * px + feeOf(n, px));
    });
    const toCash = amount - cost.reduce((a, b) => a + b, 0);
    const after = values.slice();
    prices.forEach((px, i) => { after[i] += shares[i] * px; });
    after[5] += toCash;
    const sum = after.reduce((a, b) => a + b, 0);
    const weights = after.map(x => x / sum);
    return { shares, cost, fee, from_cash: fromCash, to_cash: toCash, after, weights, max_drift: Math.max(...weights.map((w, i) => Math.abs(w - target[i]))) };
  }

  const api = { profileInvestor, consistencyLight, rpAllocation, monthlyOrders };
  if (typeof module !== 'undefined') module.exports = api; else Object.assign(root, api);
})(typeof window !== 'undefined' ? window : globalThis);
