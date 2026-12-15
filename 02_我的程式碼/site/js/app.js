/* 獨立網頁：只查表與畫圖。所有數字都由 export_site.py 從 robo_core 匯出，這裡不做任何金融計算。 */
(async function () {
  'use strict';
  const $ = (s, el = document) => el.querySelector(s);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
  const money = x => Math.round(x).toLocaleString('zh-TW');
  const LAMP = { 綠: 'var(--go)', 黃: 'var(--caution)', 紅: 'var(--stop)' };
  const ORDER = { 綠: 0, 黃: 1, 紅: 2 };

  const meta = await (await fetch('data/meta.json')).json();
  const ml = await fetch('data/ml.json').then(r => (r.ok ? r.json() : null)).catch(() => null);   // 沒有 ML 結果就不顯示天氣區
  const color = Object.fromEntries(meta.assets.map(a => [a.code, a.color]));
  const cache = {};
  const load = async key => (cache[key] ||= await (await fetch(`data/p/${key}.json`)).json());

  $('#data-credit').textContent =
    `資料：臺灣證券交易所（收盤價、除權息）、投信投顧公會與元大投信（費用率）、臺灣銀行（定存利率 ${pct(meta.rf, 2)}）。` +
    `價格資料到 ${meta.price_asof}，持股快照 ${meta.holdings_asof[0]}。`;

  /* ---------- 路線圖：量出每條線的長度，讓開場只畫一次 ---------- */
  document.querySelectorAll('.routemap path').forEach(p => p.style.setProperty('--len', Math.ceil(p.getTotalLength())));

  /* ---------- 左側路線：目前在哪一站 ---------- */
  const links = [...document.querySelectorAll('.rail a')];
  const io = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (!e.isIntersecting) return;
      const i = links.findIndex(a => a.dataset.station === e.target.id);
      links.forEach((a, j) => { a.toggleAttribute('aria-current', j === i); if (j === i) a.setAttribute('aria-current', 'step'); a.classList.toggle('done', j < i); });
    });
  }, { rootMargin: '-45% 0px -50% 0px' });
  document.querySelectorAll('main > section').forEach(s => io.observe(s));

  /* ---------- 問卷 ---------- */
  const Q = meta.questions;
  const answers = {};
  let qi = 0;
  const clean = t => t.replace(/^P\d-\d+(\s*\(a\))?\s*/, m => (m.includes('(a)') ? '(a) ' : ''));

  function showQuestion() {
    const q = Q[qi];
    $('#q-count').textContent = `第 ${qi + 1} 題，共 ${Q.length} 題`;
    $('#q-bar').style.width = `${(qi / Q.length) * 100}%`;
    $('#q-text').textContent = clean(q.text);
    $('#q-error').textContent = '';
    const box = $('#q-options');
    if (q.options === null) {
      const v = answers[q.key] ?? '';
      box.innerHTML = `<input type="number" inputmode="numeric" min="18" max="100" id="q-input" aria-label="${esc(clean(q.text))}" value="${v}">`;
    } else {
      box.innerHTML = q.options.map(([lab], i) => {
        const on = q.key in answers && answers[q.key] === q.options[i][1] ? ' checked' : '';
        return `<label><input type="radio" name="opt" value="${i}"${on}><span>${esc(lab)}</span></label>`;
      }).join('');
    }
    $('#q-back').disabled = qi === 0;
    $('#q-next').textContent = qi === Q.length - 1 ? '看我的配置' : '下一題';
  }

  function readAnswer() {
    const q = Q[qi];
    if (q.options === null) {
      const v = Number($('#q-input').value);
      if (!Number.isInteger(v) || v < 18 || v > 100) { $('#q-error').textContent = '請輸入 18 到 100 之間的整數。'; return false; }
      answers[q.key] = v;
      return true;
    }
    const sel = $('#q-options input:checked');
    if (!sel) { $('#q-error').textContent = '選一個最接近你的答案，再按下一題。'; return false; }
    answers[q.key] = q.options[Number(sel.value)][1];
    return true;
  }

  $('#quiz').addEventListener('submit', async e => {
    e.preventDefault();
    if (!readAnswer()) return;
    if (qi < Q.length - 1) { qi += 1; showQuestion(); $('#q-options input')?.focus(); return; }
    $('#q-bar').style.width = '100%';
    await show(profileInvestor(answers, meta.a_bands), '你的結果', '你');
    document.querySelectorAll('#demo-chips .chip').forEach(c => c.setAttribute('aria-pressed', 'false'));
    $('#alloc').scrollIntoView();
  });
  $('#q-back').addEventListener('click', () => { if (qi > 0) { qi -= 1; showQuestion(); } });
  $('#q-options').addEventListener('change', () => { $('#q-error').textContent = ''; });

  /* ---------- 示範客戶 ---------- */
  const demoNames = Object.keys(meta.demo);
  $('#demo-chips').innerHTML = demoNames.map((n, i) =>
    `<button type="button" class="chip" data-i="${i}" aria-pressed="${i === 1}">${esc(n.split('（')[0])}</button>`).join('');
  $('#demo-chips').addEventListener('click', async e => {
    const b = e.target.closest('.chip'); if (!b) return;
    document.querySelectorAll('#demo-chips .chip').forEach(c => c.setAttribute('aria-pressed', String(c === b)));
    const n = demoNames[Number(b.dataset.i)];
    await show(profileInvestor(meta.demo[n], meta.a_bands), `示範客戶：${n}`, n.split('（')[0]);
    $('#alloc').scrollIntoView();
  });

  /* ---------- 圖表（TradingView Lightweight Charts） ---------- */
  const LC = window.LightweightCharts;
  const chart = LC.createChart($('#chart'), {
    autoSize: true,
    layout: { background: { type: 'solid', color: 'transparent' }, textColor: '#5D6A75', fontFamily: 'Noto Sans TC, system-ui, sans-serif', fontSize: 12 },
    grid: { vertLines: { visible: false }, horzLines: { color: '#EAEEF1' } },
    rightPriceScale: { borderVisible: false, mode: LC.PriceScaleMode.Logarithmic }, timeScale: { borderVisible: false, minBarSpacing: 0.01 },
    crosshair: { horzLine: { labelBackgroundColor: '#1B2631' }, vertLine: { labelBackgroundColor: '#1B2631' } },
    localization: { locale: 'zh-TW', priceFormatter: v => `${(v / 10000).toFixed(0)} 萬` },
    handleScroll: false, handleScale: false,
  });
  const bm = chart.addSeries(LC.LineSeries, { color: color['0050'], lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
  const navS = chart.addSeries(LC.LineSeries, { color: '#1B2631', lineWidth: 2, priceLineVisible: false });
  bm.setData(meta.benchmark_0050.map(([time, value]) => ({ time, value })));
  const markers = LC.createSeriesMarkers(navS, []);

  /* ---------- 天氣（ML 風險線；只在有結果時顯示） ---------- */
  if (ml) {
    $('#weather').hidden = false;
    document.querySelector('.weather-only').hidden = false;
    $('#wx-sub').textContent = `用 ${ml.asof} 以前的資料，預測 ${ml.month} 每檔 ETF 的波動（一年化）。波動是「晃多大」，不是漲或跌。`;
    $('#forecast').innerHTML = meta.assets.filter(a => a.code !== '定存').map(a => {
      const f = ml.forecast[a.code], last = ml.last_actual[a.code], med = ml.median_actual[a.code];
      const m = Number(ml.last_actual_month.slice(5));
      const dir = f > last ? ['up', '高'] : ['down', '低'];
      return `<div><span class="code" style="--c:${a.color}">${esc(a.code)}</span><b>${pct(f, 0)}</b>` +
        `<small class="${dir[0]}">比 ${m} 月的 ${pct(last, 0)} ${dir[1]}</small><small>${ml.track_0050[0][0].slice(0, 4)} 年以來中位數 ${pct(med, 0)}</small></div>`;
    }).join('');
    $('#wx-honest').textContent =
      `這條線沒有通過事先寫好的三條轉正規則：照它減碼，4 位示範客戶的平均 Sharpe 是 ${ml.sharpe_ml.toFixed(2)}，不調整（方案 D）是 ${ml.sharpe_d.toFixed(2)}；` +
      `這段期間是多頭，減碼放定存少賺的報酬比躲掉的波動多。所以機器人不會照它調整，這裡只是實驗展示。` +
      `它的預測本身是有用的：預測誤差比「下個月＝這個月」小 ${pct(ml.r2_vs_naive, 0)}，和實際波動的相關係數 ${ml.corr.toFixed(2)}。`;
  }

  function showWeather(d) {
    if (!ml || d.weather_k == null) return;
    const k = d.weather_k, cut = 1 - k, risky = d.weights.slice(0, 5).reduce((s, w) => s + w, 0);
    const sunny = cut < 0.0005 || risky === 0;
    $('#wx-icon').dataset.wx = sunny ? 'sun' : 'rain';
    $('#wx-word').textContent = sunny ? '晴：不用調整' : '有雨：建議減碼';
    $('#wx-say').textContent = risky === 0 ? '這個配置全部在定存，不受波動影響。'
      : sunny ? `照預測的波動，你的配置下個月的整體風險沒有超過你同意的水準，風險線不會調整。`
      : `照預測的波動，你的配置下個月會比你同意的風險大，風險線會把股票部位縮到 ${pct(k, 0)}，等於大約 ${pct(cut * risky, 0)} 的資金暫時移到定存（不借錢、不加碼）。`;
  }


  /* ---------- 共用：百分比折線圖（TradingView） ---------- */
  const pctChart = el => LC.createChart(el, {
    autoSize: true,
    layout: { background: { type: 'solid', color: 'transparent' }, textColor: '#5D6A75', fontFamily: 'Noto Sans TC, system-ui, sans-serif', fontSize: 12 },
    grid: { vertLines: { visible: false }, horzLines: { color: '#EAEEF1' } },
    rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.08, bottom: 0.08 } }, timeScale: { borderVisible: false, minBarSpacing: 0.01 },
    crosshair: { horzLine: { labelBackgroundColor: '#1B2631' }, vertLine: { labelBackgroundColor: '#1B2631' } },
    localization: { locale: 'zh-TW', priceFormatter: v => `${(v * 100).toFixed(0)}%` },
    handleScroll: false, handleScale: false,
  });
  const line = (c, o) => c.addSeries(LC.LineSeries, { priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, ...o });
  const codes = meta.assets.filter(a => a.code !== '定存');
  function chips(box, onPick, first = '0050') {
    box.innerHTML = codes.map(a => `<button type="button" class="chip" style="--c:${a.color}" data-code="${esc(a.code)}" aria-pressed="${a.code === first}">${esc(a.code)} ${esc(a.name)}</button>`).join('');
    box.addEventListener('click', e => {
      const b = e.target.closest('.chip'); if (!b) return;
      box.querySelectorAll('.chip').forEach(c => c.setAttribute('aria-pressed', String(c === b)));
      onPick(b.dataset.code);
    });
  }
  const svgEl = (tag, attrs, text) => `<${tag} ${Object.entries(attrs).map(([k, v]) => `${k}="${v}"`).join(' ')}>${text ?? ''}</${tag}>`;

  /* ---------- 方法：效率前緣（作業二）＋這位客戶的點 ---------- */
  function drawFrontier(d, name) {
    const m = meta.method, W = 640, H = 420, L = 58, R = 20, T = 16, B = 50;
    const you = [d.expected_vol, d.expected_return];
    const all = [...m.frontier, ...m.etfs.map(e => [e[1], e[2]]), you];
    const xmax = Math.ceil(Math.max(...all.map(p => p[0])) * 20 + 0.4) / 20, ymax = Math.ceil(Math.max(...all.map(p => p[1])) * 20 + 0.4) / 20;
    const X = v => L + (v / xmax) * (W - L - R), Y = v => H - B - (v / ymax) * (H - T - B);
    let g = '';
    for (let v = 0; v <= xmax + 1e-9; v += 0.05) g += svgEl('line', { x1: X(v), x2: X(v), y1: T, y2: H - B, class: 'grid' }) + svgEl('text', { x: X(v), y: H - B + 20, class: 'tick', 'text-anchor': 'middle' }, `${Math.round(v * 100)}%`);
    for (let v = 0; v <= ymax + 1e-9; v += 0.05) g += svgEl('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: 'grid' }) + svgEl('text', { x: L - 8, y: Y(v) + 4, class: 'tick', 'text-anchor': 'end' }, `${Math.round(v * 100)}%`);
    g += svgEl('text', { x: (L + W - R) / 2, y: H - 8, class: 'axis', 'text-anchor': 'middle' }, '波動（一年化，越右越晃）');
    g += svgEl('text', { x: 14, y: (T + H - B) / 2, class: 'axis', 'text-anchor': 'middle', transform: `rotate(-90 14 ${(T + H - B) / 2})` }, '預期報酬（一年）');
    const [tv, tr] = m.tangency;
    g += svgEl('line', { x1: X(0), y1: Y(meta.rf), x2: X(tv), y2: Y(tr), class: 'cal' });
    g += svgEl('path', { d: 'M' + m.frontier.map(([v, r]) => `${X(v).toFixed(1)} ${Y(r).toFixed(1)}`).join('L'), class: 'front' });
    g += svgEl('circle', { cx: X(0), cy: Y(meta.rf), r: 6, fill: color['定存'] }) + svgEl('text', { x: X(0) + 10, y: Y(meta.rf) - 8, class: 'lab' }, '定存');
    m.etfs.forEach(([c, v, r]) => { g += svgEl('circle', { cx: X(v), cy: Y(r), r: 6, fill: color[c] }) + svgEl('text', { x: X(v) + 9, y: Y(r) + 4, class: 'lab' }, c); });
    g += svgEl('circle', { cx: X(tv), cy: Y(tr), r: 4.5, class: 'tan' }) + svgEl('text', { x: X(tv) - 8, y: Y(tr) - 10, class: 'lab small', 'text-anchor': 'end' }, '切點（Sharpe 最高）');
    g += svgEl('circle', { cx: X(you[0]), cy: Y(you[1]), r: 11, class: 'you' }) + svgEl('circle', { cx: X(you[0]), cy: Y(you[1]), r: 4, fill: 'var(--ink)' });
    g += svgEl('text', { x: X(you[0]) + 16, y: Y(you[1]) + 22, class: 'lab you-lab' }, esc(name));
    $('#frontier').innerHTML = g;
    $('#frontier-cap').textContent = `實線是 5 檔 ETF 在單檔上限 ${pct(m.cap, 0)} 下的效率前緣，虛線是「定存＋切點組合」。${name}的點：預期報酬 ${pct(you[1])}、波動 ${pct(you[0])}。` +
      `保守的人沿著虛線往左下（多放定存），積極的人走到曲線上。`;
    if (ml) $('#ml-verdict').textContent = `有做兩條線：報酬線（預測哪一檔會漲，轉成 Black–Litterman 觀點）和風險線（預測下個月波動）。照事先寫好的三條規則判定，兩條都沒有通過：` +
      `例如風險線照預測減碼，平均 Sharpe ${ml.sharpe_ml.toFixed(2)}，比不用它的 ${ml.sharpe_d.toFixed(2)} 低。所以正式配置沒有用機器學習，波動預測只放在下面當參考。`;
  }

  /* ---------- 再平衡：實際比重、目標、警戒線、調整日 ---------- */
  const rbChart = pctChart($('#rebal-chart'));
  rbChart.priceScale('right').applyOptions({ scaleMargins: { top: 0.08, bottom: 0.02 } });
  const rbBand = { lineWidth: 1, lineStyle: 1, color: '#8C9BA5', lineType: LC.LineType.WithSteps };
  const rbU = line(rbChart, rbBand), rbL = line(rbChart, { ...rbBand, autoscaleInfoProvider: f => { const r = f(); if (r) r.priceRange.minValue = Math.max(0, r.priceRange.minValue); return r; } });
  const rbT = line(rbChart, { color: '#1B2631', lineWidth: 1.5, lineStyle: 2, lineType: LC.LineType.WithSteps });
  const rbW = line(rbChart, { lineWidth: 2.5, crosshairMarkerVisible: true });
  const rbM = LC.createSeriesMarkers(rbW, []);
  let rbCode = '0050';
  function drawRebal(code = rbCode) {
    rbCode = code;
    const d = current, rb = d.rebal, i = codes.findIndex(a => a.code === code);
    const yrs = Object.keys(d.targets).sort();
    const tgt = day => d.targets[yrs.includes(day.slice(0, 4)) ? day.slice(0, 4) : yrs[0]][i];
    rbW.applyOptions({ color: color[code] });
    $('#rebal').style.setProperty('--wc', color[code]);
    rbW.setData(rb.dates.map((t, k) => ({ time: t, value: rb.w[k][i] })));
    rbT.setData(rb.dates.map(t => ({ time: t, value: tgt(t) })));
    rbU.setData(rb.dates.map(t => ({ time: t, value: tgt(t) + rb.band })));
    rbL.setData(rb.dates.map(t => ({ time: t, value: Math.max(0, tgt(t) - rb.band) })));
    rbM.setMarkers(rb.events.filter(e => e[1] !== 'init').map(([time, kind]) => kind === 'band'
      ? { time, position: 'aboveBar', color: '#C3352B', shape: 'circle', size: 0.8 }
      : { time, position: 'belowBar', color: '#1B2631', shape: 'square', size: 0.7 }));
    rbChart.timeScale().fitContent();
  }
  chips($('#rebal-pick'), drawRebal);

  /* ---------- 跟全部買 0050 比 ---------- */
  function drawVs(d, name) {
    const b = meta.vs0050.buyhold, x = d.vs0050, D = d.oos.D;
    const rows = [[`${name}（機器人，方案 D）`, D, 'you'], [`同樣波動的 0050＋定存（0050 占 ${pct(x.mix_w, 0)}）`, x.mix, 'mix'], ['全部買 0050', b, 'bh']];
    $('#vs-table tbody').innerHTML = rows.map(([lab, m, cls]) => `<tr class="${cls}"><td>${esc(lab)}</td><td class="num">${pct(m['年化報酬'])}</td><td class="num">${pct(m['年化波動'])}</td>` +
      `<td class="num">${m.Sharpe.toFixed(2)}</td><td class="num">${pct(m['最大回撤'])}</td></tr>`).join('');
    const lose = D['年化報酬'] < x.mix['年化報酬'];
    $('#vs-verdict').textContent = lose
      ? `${meta.oos_first_return.slice(0, 7)} ～ ${meta.oos_period[1].slice(0, 7)} 這段期間，機器人輸給 0050；就算把 0050 混定存調到和${name}一樣晃，也還是輸。`
      : `這段期間，${name}的配置在同樣波動下沒有輸給 0050。`;
    $('#vs-note').textContent = `為什麼要看第二列：全部買 0050 的波動是 ${pct(b['年化波動'], 0)}，比多數人能接受的高。把 0050 和定存混到和${name}一樣晃，再比誰賺得多，才是同樣風險下的比較。`;
    const ys = x.years, span = Math.max(...ys.flatMap(([, a, c]) => [Math.abs(a), Math.abs(c)]));
    const neg = Math.max(0, ...ys.flatMap(([, a, c]) => [-a, -c])), z = neg / (span + neg);
    const bar = (v, cls) => {
      const s0 = (v < 0 ? z + v / (span + neg) : z) * 100, w = Math.abs(v) / (span + neg) * 100;
      const lab = v < 0 ? `right:${100 - s0}%` : `left:${s0 + w}%`;               // 負的寫在長條左邊，正的寫在右邊
      return `<i class="${cls}" style="left:${s0}%;width:${w}%"></i><b class="${cls}" style="${lab}">${pct(v, 0)}</b>`;
    };
    $('#vs-years').innerHTML = `<p class="years-key"><span class="you">${esc(name)}</span><span class="bh">全部買 0050</span></p>` + ys.map(([y, a, c]) =>
      `<div class="yr"><span class="y">${y}${y === Number(meta.oos_period[1].slice(0, 4)) ? '（到 9 月）' : ''}</span><div class="bars" style="--z:${z * 100}%">${bar(a, 'you')}${bar(c, 'bh')}</div></div>`).join('');
    $('#vs-years').setAttribute('aria-label', ys.map(([y, a, c]) => `${y} 年 ${name} ${pct(a, 0)}、0050 ${pct(c, 0)}`).join('；'));
    const v = meta.vs0050, worst = ys.find(([y]) => y === 2022);
    const conc = d.lights.find(x => x.項目 === '單一股票集中度');
    $('#vs-why').innerHTML = [
      `<b>配置時只看得到過去。</b>2021 年初沒有人知道 AI 會讓台積電連漲好幾年（0050 在 2024 年漲 ${pct(ys.find(r => r[0] === 2024)[2], 0)}、2026 年到 9 月漲 ${pct(ys.find(r => r[0] === 2026)[2], 0)}）。看過結果才回頭加碼 0050，就是偷看答案，所以方案 D 不改。`,
      `<b>機器人刻意分散。</b>單檔上限 40%，再加上美股、黃金和定存。分散這幾年拖累了報酬，換到的是不把一半以上的錢押在同一家公司：0050 有 ${pct(v.tsmc_weight, 0)} 是台積電，體檢的「單一股票集中度」看的就是這件事${conc && conc.燈號 !== '綠' ? `（${esc(name)}現在是${conc.燈號}燈：${esc(conc.數值)}）` : ''}。`,
      worst ? `<b>下跌的年份少賠。</b>2022 年 0050 跌 ${pct(-worst[2], 0)}，${esc(name)}${worst[1] > worst[2] + 0.005 ? `只跌 ${pct(-worst[1], 0)}` : `也跌了 ${pct(-worst[1], 0)}（積極型的股票比重高，跌的時候保護有限）`}。` : '',
      v.long ? `<b>0050 也會大跌。</b>2008 年 0050 跌了 ${pct(-v.long.y2008, 0)}，從 ${v.long.peak.slice(0, 7)} 的高點到 ${v.long.trough.slice(0, 7)} 最多跌 ${pct(-v.long.mdd, 0)}（證交所資料）。` : '',
      `<b>結論。</b>如果能接受一半以上押在一家公司、跌一半也不賣，這幾年全部買 0050 確實比較好。機器人的價值是照你的風險承受度配置、有紀律地再平衡，不是保證贏大盤。`,
    ].filter(Boolean).map(t => `<li>${t}</li>`).join('');
  }
  function drawTsmc() {
    const t = meta.vs0050.tsmc; if (!t) { $('#tsmc-chart').closest('.tsmc').hidden = true; return; }
    const W = 640, H = 260, L = 44, R = 12, T = 24, B = 34, n = t.length, bw = (W - L - R) / n;
    const ymax = Math.ceil(Math.max(...t.map(r => Math.max(r[1], r[3]))) * 10) / 10, Y = v => H - B - v / ymax * (H - T - B);
    let g = '';
    for (let v = 0; v <= ymax + 1e-9; v += 0.2) g += svgEl('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: 'grid' }) + svgEl('text', { x: L - 6, y: Y(v) + 4, class: 'tick', 'text-anchor': 'end' }, v.toFixed(1));
    t.forEach(([y, beta, , vol], k) => {
      const x0 = L + k * bw + bw * 0.14, w = bw * 0.34;
      g += svgEl('rect', { x: x0, y: Y(beta), width: w, height: Y(0) - Y(beta), fill: color['0050'], rx: 2 }) + svgEl('text', { x: x0 + w / 2, y: Y(beta) - 5, class: 'val', 'text-anchor': 'middle' }, beta.toFixed(2));
      g += svgEl('rect', { x: x0 + w + 3, y: Y(vol), width: w, height: Y(0) - Y(vol), fill: '#8C9BA5', rx: 2 }) + svgEl('text', { x: x0 + w * 1.5 + 3, y: Y(vol) - 5, class: 'val', 'text-anchor': 'middle' }, pct(vol, 0));
      g += svgEl('text', { x: x0 + w + 1.5, y: H - B + 18, class: 'tick', 'text-anchor': 'middle' }, y);
    });
    $('#tsmc-chart').innerHTML = g;
    const a = t[0], z = t[t.length - 1];
    $('#tsmc-cap').innerHTML = `<span class="k-beta">紅：0050 對台積電的斜率</span><span class="k-v">灰：0050 年化波動</span><br>` +
      `斜率是「台積電漲 1%，0050 平均跟著漲幾 %」，用證交所每日收盤價逐年算。${a[0]} 年是 ${a[1].toFixed(2)}，${z[0]} 年升到 ${z[1].toFixed(2)}；` +
      `台積電現在占 0050 的 ${pct(meta.vs0050.tsmc_weight, 1)}（${meta.vs0050.tsmc_weight_date} 持股資料）。台積電權重越高，0050 越跟著台積電晃，波動也從 ${pct(a[3], 0)} 變成 ${pct(z[3], 0)}。`;
  }
  drawTsmc();

  /* ---------- 波動預測跟得上嗎：每月更新 vs 每天更新 ---------- */
  function setupVol() {
    const sp = ml.speed, vc = pctChart($('#vol-chart'));
    const sNow = line(vc, { color: 'rgba(27,38,49,.5)', lineWidth: 2 });
    const sOld = line(vc, { color: '#E35D0B', lineWidth: 2, lineType: LC.LineType.WithSteps });
    const sNew = line(vc, { color: color['00646'], lineWidth: 2 });
    const avg = k => codes.reduce((t, c) => t + sp.score[c.code][k].corr, 0) / codes.length;
    const ser = arr => sp.dates.map((t, k) => ({ time: t, value: arr[k] })).filter(x => x.value != null);
    function draw(code) {
      const s = sp.series[code], sc = sp.score[code];
      sNow.setData(ser(s.now)); sOld.setData(ser(s.ml)); sNew.setData(ser(s.ewma));
      vc.timeScale().fitContent();
      $('#vol-score').innerHTML =
        `<div><b>${sc.ml.lag} 天</b><span>舊：每月更新，比實際晚</span></div>` +
        `<div><b>${sc.ewma.lag} 天</b><span>新：每天更新，比實際晚</span></div>` +
        `<div><b>${sc.ml.corr.toFixed(2)} → ${sc.ewma.corr.toFixed(2)}</b><span>準度（${esc(code)}）：預測和之後 21 個交易日實際波動的相關係數</span></div>` +
        `<div><b>${avg('ml').toFixed(2)} → ${avg('ewma').toFixed(2)}</b><span>5 檔平均準度</span></div>`;
      const rows = sp.annual[code];
      $('#vol-annual tbody').innerHTML = rows.map(([y, all, one, act]) => {
        const flag = act > all * 1.2 ? ' class="under"' : act < all / 1.2 ? ' class="over"' : '';
        return `<tr${flag}><td>${y}${y === Number(meta.oos_period[1].slice(0, 4)) ? '（到 9 月）' : ''}</td><td class="num">${pct(all)}</td><td class="num">${pct(one)}</td><td class="num">${pct(act)}</td></tr>`;
      }).join('');
      const under = rows.filter(([, all, , act]) => act > all * 1.2).map(r => r[0]);
      $('#vol-annual-sub').textContent = `每年初配置時，方案 D 用「到當時為止的全部資料」估 ${code} 一年會晃多大。紅色列是實際比估計高兩成以上的年份。`;
      $('#vol-annual-foot').textContent = (under.length ? `${code} 在 ${under.join('、')} 年被低估。` : `${code} 沒有哪一年被低估兩成以上。`) +
        `用全部歷史估，最近變大的波動會被舊資料平均掉；只看最近一年在某些年比較準，有些年反而更差，沒有一種估法每年都對。` +
        `這是老師提醒後的事後檢查，方案 D 先不換：改用近期資料的配置要另外完整回測，才知道值不值得。`;
    }
    chips($('#vol-pick'), draw);
    draw('0050');
  }
  if (ml && ml.speed) setupVol();

  /* ---------- 畫出一位客戶 ---------- */
  async function show(p, label, name) {
    const d = await load(p.key);
    const A = meta.a_bands[String(p.final)];
    $('#who').textContent = label;
    $('#alloc-title').textContent = name === '你' ? `你是${p.type}` : `${name}，${p.type}`;
    $('#alloc-sub').textContent = `風險趨避係數 A = ${p.A.toFixed(2).replace(/\.?0+$/, '')}（${p.type}的範圍是 ${A[0]}～${A[1]}，數字越大代表越不喜歡波動）。` +
      `這是用 ${meta.price_asof} 以前的資料算出的今天配置。`;

    // 配置
    const rows = meta.assets.map((a, i) => ({ ...a, w: d.weights[i] }));
    $('#stack').innerHTML = rows.map(r => `<i style="flex-grow:${r.w};background:${r.color}" title="${esc(r.code)} ${pct(r.w)}"></i>`).join('');
    $('#stack').setAttribute('aria-label', '配置：' + rows.map(r => `${r.code} ${pct(r.w)}`).join('、'));
    $('#legend tbody').innerHTML = rows.map(r =>
      `<tr><td><span class="code" style="--c:${r.color}">${esc(r.code)}</span></td><td>${esc(r.name)}</td>` +
      `<td class="num">${pct(r.w)}</td><td class="num">${money(r.w * 1e6)}</td></tr>`).join('');
    const o = d.oos;
    $('#figures').innerHTML =
      `<div><b>${pct(o.D['年化報酬'], 2)}</b><span>樣本外年化報酬</span></div>` +
      `<div><b>${o.D.Sharpe.toFixed(2)}</b><span>Sharpe（每承擔一單位波動多賺多少）</span></div>` +
      `<div><b>${pct(o.D['最大回撤'])}</b><span>最大回撤（最慘時從高點跌多少）</span></div>`;
    $('#figures-note').textContent =
      `${meta.oos_first_return.slice(0, 7)} ～ ${meta.oos_period[1].slice(0, 7)} 樣本外回測：每年只用當年以前的資料重新配置。` +
      `同期間對照：作業三的「樣本平均報酬」做法年化 ${pct(o.S['年化報酬'])}、Sharpe ${o.S.Sharpe.toFixed(2)}；` +
      `完全不看報酬、只壓低風險的做法 Sharpe ${o.E.Sharpe.toFixed(2)}、年化 ${pct(o.E['年化報酬'])}。過去的報酬不代表未來。`;

    // 紅綠燈
    const [c1, c1msg] = consistencyLight(p);
    const oldest = [meta.price_asof, ...meta.holdings_asof].sort()[0];
    const age = Math.floor((Date.now() - Date.parse(oldest)) / 864e5);
    const [fy, fr] = meta.lights['資料新鮮度（天）'];
    const fl = age > fr ? '紅' : age > fy ? '黃' : '綠';
    const items = [
      { 項目: '問卷一致性', 燈號: c1, 數值: p.type, 說明: `${c1msg}（作業一的三面向整合規則）` },
      ...d.lights.map(x => ({ ...x, 說明: x.說明 + ({ 單一股票集中度: '。10% 出自《證券投資信託基金管理辦法》第 10 條單一股票上限；指數型 ETF 可依指數權重例外，所以是提醒集中，不是違法。', 'ETF 風險集中度': '。第 7 週風險預算：資金分散不等於風險分散。', 壓力承受度: '。上限依問卷的風險類型。' }[x.項目] || '') })),
      { 項目: '資料新鮮度', 燈號: fl, 數值: `最舊資料距今 ${age} 天`, 說明: `價格資料到 ${meta.price_asof}；黃 > ${fy} 天、紅 > ${fr} 天。這是課程作品的固定資料，所以會隨時間變黃、變紅。` },
    ];
    const worst = items.reduce((m, x) => (ORDER[x.燈號] > ORDER[m] ? x.燈號 : m), '綠');
    $('#lamps').innerHTML =
      `<li class="overall"><span class="lamp" style="--lamp:${LAMP[worst]}"></span><span class="item">整體</span><span class="val">${worst}燈</span><span class="rule">取五個燈裡最嚴重的一個</span></li>` +
      items.map(x => `<li><span class="lamp" style="--lamp:${LAMP[x.燈號]}"><span class="lamp-word">${x.燈號}燈</span></span>` +
        `<span class="item">${esc(x.項目)}</span><span class="val">${esc(x.數值)}</span><span class="rule">${esc(x.說明)}</span></li>`).join('');

    // 存摺
    const rc = d.reconcile;
    $('#book-sub').textContent = `從 ${meta.oos_period[0]} 起拿 100 萬照建議投資。成交價是判斷日前一個交易日的證交所收盤價，股數是整數，手續費 0.1425%（最低 1 元）、賣出證交稅 0.1%，除息日把現金股利記進帳裡。`;
    $('#book-meta').innerHTML = `<dt>戶名</dt><dd>${esc(name)}（${esc(p.type)}）</dd><dt>期間</dt><dd>${meta.oos_period[0]} ～ ${meta.oos_period[1]}</dd>` +
      `<dt>調整規則</dt><dd>偏離目標 ${pct(meta.policy.band, 0)}（百分點）才交易</dd><dt>期末淨值</dt><dd>${money(rc['帳本期末淨值'])} 元</dd>`;
    navS.setData(d.nav.map(([time, value]) => ({ time, value })));
    const tradeDays = [...new Set(d.trades.filter(t => t[2] !== '股利').map(t => t[0]))];
    markers.setMarkers(tradeDays.map(time => ({ time, position: 'belowBar', color: color['00646'], shape: 'circle', size: 0.6 })));
    chart.timeScale().fitContent();
    renderLedger(d, 'all');
    document.querySelectorAll('.filters .chip').forEach(c => c.classList.toggle('on', c.dataset.f === 'all'));
    const nTrade = d.trades.filter(t => t[2] !== '股利').length, nDiv = d.trades.length - nTrade;
    $('#book-foot').textContent = `共 ${nTrade} 筆買賣、${nDiv} 筆股利；實付手續費 ${money(rc['實付手續費'])} 元、證交稅 ${money(rc['實付交易稅'])} 元。` +
      `帳本年化報酬 ${pct(rc['帳本年化報酬'], 2)}，權重式回測 ${pct(rc['回測年化報酬'], 2)}，差距來自整數股、實際費用與股利晚一點才投入。`;
    current = d;
    showWeather(d);
    drawFrontier(d, name);
    $('#rebal-sub').textContent = `規則：每天比較每一檔的實際比重和目標差多少（絕對偏離）。任何一檔差超過 ${pct(d.rebal.band, 0)}（5 個百分點），就把全部調回目標；每年第一個交易日換上新的年度目標。成交價是判斷日前一個交易日的收盤價。`;
    $('#rebal-stats').innerHTML = `<div><b>${d.rebal.n_band} 次</b><span>偏離超過 5 個百分點，觸發調整</span></div>` +
      `<div><b>${d.rebal.n_annual} 次</b><span>每年初換上新目標</span></div><div><b>${pct(d.rebal.turnover)}</b><span>單邊週轉率（每年）</span></div>`;
    $('#rebal-foot').textContent = `紅點是偏離觸發的調整日，黑色方塊是每年換新目標。實際比重碰到灰色警戒線就會被拉回虛線（目標）。點上面的 ETF 看每一檔。`;
    drawRebal();
    drawVs(d, name);

    // 成本
    const t = d.tco, yr = t['期間（年）'], per = 1e6 / t['平均資產（元）'] / yr;
    const internal = meta.assets.filter(a => t[`內扣_${a.code}（元）`]).map(a => ({ code: a.code, c: a.color, v: t[`內扣_${a.code}（元）`] * per }));
    const trade = (t['手續費（元）'] + t['交易稅（元）']) * per;
    const total = t['每年每 100 萬約（元）'];
    $('#cost-line').innerHTML = `照這個配置，每年每 100 萬大約花 <b>${money(total)}</b> 元（${pct(total / 1e6, 2)}）：` +
      `ETF 內扣約 ${money(internal.reduce((s, x) => s + x.v, 0))} 元，買賣的手續費與稅約 ${money(trade)} 元。定存不收費。`;
    $('#cost-bar').innerHTML = internal.map(x => `<i style="flex-grow:${x.v};background:${x.c}" title="${x.code} 內扣約 ${money(x.v)} 元"></i>`).join('') +
      `<i style="flex-grow:${trade};background:var(--ink)" title="手續費與稅約 ${money(trade)} 元"></i>`;
    $('#cost-bar').setAttribute('aria-label', internal.map(x => `${x.code} 內扣 ${money(x.v)} 元`).join('、') + `、手續費與稅 ${money(trade)} 元`);
  }

  let current = null;
  function renderLedger(d, f) {
    const rows = d.trades.filter(t => f === 'all' || (f === 'div' ? t[2] === '股利' : t[2] !== '股利'));
    $('#ledger tbody').innerHTML = rows.map(([date, code, side, px, sh, amt, fee, tax, why]) => {
      const cls = side === '買進' ? 'buy' : side === '賣出' ? 'sell' : 'div';
      const sum = side === '股利' ? '現金股利' : `${side}・${why.replace('（換上新目標）', '')}`;
      const shares = side === '股利' ? sh.toLocaleString('zh-TW') : `${side === '賣出' ? '−' : '+'}${sh.toLocaleString('zh-TW')}`;
      return `<tr class="${cls}"><td>${date}</td><td class="sum">${esc(sum)}</td><td><span class="tag" style="--c:${color[code]}">${esc(code)}</span></td>` +
        `<td class="num sh">${shares}</td><td class="num">${px.toFixed(2)}</td><td class="num">${money(amt)}</td><td class="num">${fee + tax ? money(fee + tax) : ''}</td></tr>`;
    }).join('');
  }
  document.querySelector('.filters').addEventListener('click', e => {
    const b = e.target.closest('.chip'); if (!b || !current) return;
    document.querySelectorAll('.filters .chip').forEach(c => c.classList.toggle('on', c === b));
    renderLedger(current, b.dataset.f);
  });

  $('#fees tbody').innerHTML = meta.assets.filter(a => a.code !== '定存').map(a => {
    const [label, url] = a.expense_source.split(/\s+(?=https:)/);
    return `<tr><td><span class="code" style="--c:${a.color}">${esc(a.code)}</span></td><td class="num">${pct(a.expense, 2)}</td>` +
      `<td>${esc(a.expense_kind)}，<a href="${esc(url)}" rel="noopener">${esc(label)}</a></td></tr>`;
  }).join('');

  showQuestion();
  const first = demoNames[1];
  await show(profileInvestor(meta.demo[first], meta.a_bands), `示範客戶：${first}`, first.split('（')[0]);
})();
