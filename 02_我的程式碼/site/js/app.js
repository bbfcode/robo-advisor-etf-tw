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
  let wxChart = null;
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
    wxChart = LC.createChart($('#wx-chart'), {
      autoSize: true,
      layout: { background: { type: 'solid', color: 'transparent' }, textColor: '#5D6A75', fontFamily: 'Noto Sans TC, system-ui, sans-serif', fontSize: 12 },
      grid: { vertLines: { visible: false }, horzLines: { color: '#EAEEF1' } },
      rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.08, bottom: 0.08 } }, timeScale: { borderVisible: false, minBarSpacing: 0.01 },
      localization: { locale: 'zh-TW', priceFormatter: v => `${(v * 100).toFixed(0)}%` },
      handleScroll: false, handleScale: false,
    });
    const act = wxChart.addSeries(LC.LineSeries, { color: 'rgba(27,38,49,.45)', lineWidth: 2, priceLineVisible: false, lastValueVisible: false });
    const fc = wxChart.addSeries(LC.LineSeries, { color: color['00646'], lineWidth: 2, priceLineVisible: false });
    // 第 i 列是「i 月底預測下個月」：畫在下個月的第一天，和那個月的實際值對齊
    const nextMonth = d => { const t = new Date(d + 'T00:00:00Z'); t.setUTCDate(1); t.setUTCMonth(t.getUTCMonth() + 1); return t.toISOString().slice(0, 10); };
    fc.setData(ml.track_0050.map(([d, f]) => ({ time: nextMonth(d), value: f })));
    act.setData(ml.track_0050.filter(x => x[2] != null).map(([d, , a]) => ({ time: nextMonth(d), value: a })));
    wxChart.timeScale().fitContent();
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
