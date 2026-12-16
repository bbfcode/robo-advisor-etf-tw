/* ETF 理財機器人網頁：分頁式 App。所有回測、帳本、燈號都由 export_site.py 從 robo_core 匯出，這裡只查表與畫圖；
 * 唯一的公式是「配置」分頁的股票比例滑桿（profile.js 的 rpAllocation，tests/test_site_parity.py 檢查和匯出的配置一致）。 */
(async function () {
  'use strict';
  const $ = s => document.querySelector(s);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const meta = await fetch('data/meta.json').then(r => r.json());
  const LC = window.LightweightCharts;
  const ASSETS = meta.assets;                                   // 5 檔 ETF ＋ 定存
  const CODES = ASSETS.slice(0, 5).map(a => a.code);
  const COLOR = Object.fromEntries(ASSETS.map(a => [a.code, a.color]));
  const NAME = Object.fromEntries(ASSETS.map(a => [a.code, a.name]));
  const ALL = ASSETS.map(a => a.code);
  const BRAND = '#5B3FD9', INK = '#141A2E', MUTED = '#5A6378', GRAY = '#9AA3B5', LINE = '#E4E8F0';
  const M = meta.default_method;
  const cache = {};
  const loadP = key => (cache[key] ||= fetch(`data/p/${key}.json`).then(r => r.json()));

  // ---------- 格式 ----------
  const pct = (x, d = 1, sign = false) => (sign && x > 0 ? '+' : '') + (x * 100).toFixed(d).replace('-', '−') + '%';
  const ppt = (x, d = 1) => (x > 0 ? '+' : '') + (x * 100).toFixed(d).replace('-', '−');
  const money = x => Math.round(x).toLocaleString('zh-TW');
  const wan = x => (x / 10000).toLocaleString('zh-TW', { maximumFractionDigits: 1 }) + ' 萬';
  const ymd = s => s.replaceAll('-', '/');
  const short = n => (n ? n.split('（')[0] : '你');
  const icon = {
    shield: '<path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z"/>',
    trend: '<path d="M4 17l6-6 4 4 6-7"/><path d="M15 8h5v5"/>',
    scale: '<path d="M12 4v16M5 8h14M7 8l-3 6h6zM17 8l-3 6h6z"/>',
    alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17h.01"/>',
    wallet: '<rect x="3" y="6" width="18" height="13" rx="3"/><path d="M16 12h2"/>',
    check: '<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',
  };
  const ic = k => `<span class="ic"><svg viewBox="0 0 24 24">${icon[k]}</svg></span>`;

  // ---------- 狀態 ----------
  const S = { answers: null, name: null, prof: null, d: null, applied: null, amount: 1_000_000, ver: 0 };
  const store = {
    save() { try { localStorage.setItem('robo-v2', JSON.stringify({ answers: S.answers, name: S.name, applied: S.applied, amount: S.amount })); } catch (e) { /* 無痕模式 */ } },
    load() { try { return JSON.parse(localStorage.getItem('robo-v2')); } catch (e) { return null; } },
  };
  const stockOf = d => 1 - d.weights[5];

  async function setProfile(answers, name, applied = null) {
    S.answers = answers; S.name = name; S.prof = profileInvestor(answers, meta.a_bands);
    S.applied = applied;
    S.d = await loadP(applied ? applied.key : S.prof.key);
    S.ver++; store.save(); header();
  }

  function header() {
    $('#tabs').hidden = !S.d;
    const who = $('#who');
    who.hidden = !S.d;
    if (S.d) who.textContent = `${short(S.name)}｜${S.applied ? `自訂 股票 ${pct(stockOf(S.d), 0)}` : S.prof.type}`;
    who.title = '換一位客戶或重新填問卷';
  }

  // ---------- 路由 ----------
  const TABS = ['overview', 'alloc', 'perf', 'rebal', 'risk', 'cost', 'advisor'];
  const VIEWS = ['start', 'quiz', 'result', ...TABS];
  const rendered = {};
  const R = {};                                                  // 各分頁的 render
  async function route() {
    let v = location.hash.replace(/^#\/?/, '') || 'start';
    if (!VIEWS.includes(v)) v = 'start';
    if (TABS.includes(v) && !S.d) await setProfile(meta.demo[DEMOS[1]], DEMOS[1]);
    if (v === 'result' && !S.prof) v = 'start';
    VIEWS.forEach(x => { $(`#v-${x}`).hidden = x !== v; });
    document.querySelectorAll('#tabs a').forEach(a => { if (a.dataset.view === v) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
    const cur = document.querySelector('#tabs a[aria-current]');
    if (cur) cur.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    window.scrollTo(0, 0);
    if (R[v] && (rendered[v] !== S.ver || v === 'quiz')) { rendered[v] = S.ver; await R[v](); }
    if (R[v + 'Show']) R[v + 'Show']();
  }
  window.addEventListener('hashchange', route);
  window.addEventListener('scroll', () => $('.bar').classList.toggle('scrolled', scrollY > 4), { passive: true });

  // ---------- 開始 ----------
  const DEMOS = Object.keys(meta.demo);
  const AV = ['#5B3FD9', '#1F6FB2', '#12855A', '#C2410C'];
  R.start = async () => {
    const ds = await Promise.all(DEMOS.map(n => loadP(profileInvestor(meta.demo[n], meta.a_bands).key)));
    $('#personas').innerHTML = DEMOS.map((n, i) => {
      const p = profileInvestor(meta.demo[n], meta.a_bands);
      const sub = n.split('（')[1].replace('）', '');
      return `<button class="persona" type="button" data-i="${i}">
        <span class="av" style="background:${AV[i]}">${esc(n[0])}</span>
        <span><b>${esc(short(n))}｜${p.type}</b><small>${esc(sub)}</small></span>
        <span class="pct">${pct(stockOf(ds[i]), 0)}<small>股票</small></span></button>`;
    }).join('');
  };
  $('#personas').addEventListener('click', async e => {
    const b = e.target.closest('.persona'); if (!b) return;
    const n = DEMOS[Number(b.dataset.i)];
    await setProfile(meta.demo[n], n);
    location.hash = '#/overview';
  });
  $('#start-btn').addEventListener('click', () => { qi = 0; qa = {}; location.hash = '#/quiz'; });

  // ---------- 問卷（一題一張卡）----------
  const Q = meta.questions;
  const GROUP = { P1: '你的目標', P2: '你的感受與知識', P3: '你的財務狀況' };
  let qi = 0, qa = {};
  R.quiz = () => {
    const q = Q[qi];
    $('#q-group').textContent = GROUP[q.text.slice(0, 2)] || '';
    $('#q-text').textContent = q.text.replace(/^P\d-\d+\s*/, '').replace('（直接輸入數字）', '');
    $('#q-count').textContent = `${qi + 1} / ${Q.length}`;
    $('#q-bar').style.width = `${(qi / Q.length) * 100}%`;
    $('#q-back').style.visibility = qi ? 'visible' : 'hidden';
    if (q.options === null) {
      $('#q-opts').innerHTML = `<div class="age-row"><input id="q-age" type="number" min="18" max="100" inputmode="numeric" value="${qa[q.key] ?? 30}" aria-label="年齡"><span>歲</span>
        <button class="primary" id="q-next" type="button">下一題</button></div>`;
      const go = () => { const v = Math.round(Number($('#q-age').value)); if (v >= 18 && v <= 100) { qa[q.key] = v; next(); } else $('#q-age').focus(); };
      $('#q-next').onclick = go;
      $('#q-age').onkeydown = e => { if (e.key === 'Enter') go(); };
      $('#q-age').focus();
    } else {
      $('#q-opts').innerHTML = q.options.map(([lab, v], i) =>
        `<button class="opt" type="button" data-i="${i}" aria-pressed="${qa[q.key] === v}"><kbd>${i + 1}</kbd>${esc(lab)}</button>`).join('');
      $('#q-opts .opt').focus({ preventScroll: true });
    }
  };
  $('#q-opts').addEventListener('click', e => {
    const b = e.target.closest('.opt'); if (!b) return;
    pick(Number(b.dataset.i));
  });
  function pick(i) {
    const q = Q[qi]; if (!q.options || !q.options[i]) return;
    qa[q.key] = q.options[i][1];
    document.querySelectorAll('#q-opts .opt').forEach((o, j) => o.setAttribute('aria-pressed', String(j === i)));
    setTimeout(next, 160);
  }
  function next() {
    if (qi < Q.length - 1) { qi++; R.quiz(); return; }
    $('#q-bar').style.width = '100%';
    setProfile({ ...qa }, null).then(() => { location.hash = '#/result'; });
  }
  $('#q-back').addEventListener('click', () => { if (qi > 0) { qi--; R.quiz(); } });
  document.addEventListener('keydown', e => {
    if ($('#v-quiz').hidden || e.target.tagName === 'INPUT') return;
    const n = Number(e.key); if (n >= 1 && n <= 9) pick(n - 1);
  });

  // ---------- 問卷結果 ----------
  const LEVEL = { LOW: ['低', 1 / 3], MODERATE: ['中', 2 / 3], HIGH: ['高', 1] };
  function profileNotes(p) {
    const out = [];
    if (p.red_flag) out.push(['stop', '想要的報酬高於能承擔的風險', '你希望的報酬需要承擔較大的波動，但資金用途或期間撐不住，系統改用較保守的配置。']);
    if (p.low_tol_warning) out.push(['warn', '心裡能接受的波動比建議的低', '配置照你的目標與條件給；市場大跌時，記得這是事先算過的範圍，別急著賣。']);
    if (p.overconfidence >= 50) out.push(['warn', '自評的投資知識比測驗結果高', '兩題觀念題答對的比自評少，建議先看右上角「怎麼運作」。']);
    return out;
  }
  R.result = () => {
    const p = S.prof, d = S.d;
    $('#r-type').textContent = p.type;
    $('#r-say').innerHTML = `股票 <b>${pct(stockOf(d), 0)}</b>、定存 <b>${pct(d.weights[5], 0)}</b>。預期每年約 <b>${pct(d.expected_return)}</b>，一般年份上下約 <b>${pct(d.expected_vol)}</b>。`;
    const f = [['需要多少報酬', ...LEVEL[p.need]], ['承擔得起多少損失', ...LEVEL[p.ability]],
      ['心裡受得了多少波動', `${LEVEL[p.tol_cat][0]}（${p.tol_total} / 30 分）`, p.tol_total / 30]];
    $('#r-facets').innerHTML = f.map(([k, v, m]) => `<div class="facet"><span>${k}</span><b>${v}</b><div class="meter"><i style="width:${m * 100}%"></i></div></div>`).join('');
    const notes = profileNotes(p);
    const n = $('#r-note');
    n.className = 'note' + (notes.length ? ' ' + notes[0][0] : '');
    n.innerHTML = notes.length ? notes.map(x => `<b>${x[1]}</b>：${x[2]}`).join('<br>') : '三個面向一致，直接照這個風險程度配置。';
  };
  $('#r-go').addEventListener('click', () => { location.hash = '#/overview'; });

  // ---------- 圖表共用 ----------
  const chartBase = (el, extra = {}) => LC.createChart(el, {
    autoSize: true,
    layout: { background: { type: 'solid', color: 'transparent' }, textColor: MUTED, fontFamily: 'Manrope, Noto Sans TC, sans-serif', fontSize: 14 },
    grid: { vertLines: { visible: false }, horzLines: { color: '#EEF1F6' } },
    rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.12, bottom: 0.06 } },
    timeScale: { borderVisible: false, minBarSpacing: 0.01, fixLeftEdge: true, fixRightEdge: true,
      tickMarkFormatter: (t, type) => { const b = typeof t === 'string' ? { year: +t.slice(0, 4), month: +t.slice(5, 7) } : t; return type === 0 ? `${b.year}` : type === 1 ? `${b.month}月` : ''; } },
    crosshair: { mode: LC.CrosshairMode.Magnet, horzLine: { visible: false, labelVisible: false }, vertLine: { color: '#C9CFDB', width: 1, style: 0, labelBackgroundColor: INK } },
    localization: { locale: 'zh-TW', dateFormat: 'yyyy/MM/dd' },
    ...extra,
  });
  const wanFmt = { type: 'custom', formatter: v => `${(v / 10000).toFixed(0)} 萬`, minMove: 1 };
  const area = (c, o = {}) => c.addSeries(LC.AreaSeries, {
    lineColor: BRAND, lineWidth: 3, topColor: 'rgba(91,63,217,0.30)', bottomColor: 'rgba(91,63,217,0.00)',
    priceLineVisible: false, lastValueVisible: false, crosshairMarkerRadius: 5, crosshairMarkerBorderColor: '#fff', ...o });
  const line = (c, o) => c.addSeries(LC.LineSeries, { priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, ...o });
  const pts = arr => arr.filter(x => x[1] != null).map(([t, v]) => ({ time: t, value: v }));

  // ---------- 總覽 ----------
  let oChart, oSeries, oData = [], oRange = 0;
  function maxDrawdown(nav) {
    let peak = -Infinity, mdd = 0;
    for (const [, v] of nav) { peak = Math.max(peak, v); mdd = Math.min(mdd, v / peak - 1); }
    return mdd;
  }
  function heroAt(i) {
    const first = oData[rangeStart()], cur = oData[i];
    $('#o-value').innerHTML = `${money(cur.value)}<small>元</small>`;
    const ch = cur.value / first.value - 1;
    $('#o-change').innerHTML = `<b>${pct(ch, 1, true)}</b>（${cur.value >= first.value ? '+' : '−'}${money(Math.abs(cur.value - first.value))} 元）　${ymd(first.time)} → ${ymd(cur.time)}`;
  }
  function rangeStart() {
    if (!oRange) return 0;
    const last = new Date(oData[oData.length - 1].time);
    last.setFullYear(last.getFullYear() - oRange);
    const iso = last.toISOString().slice(0, 10);
    return Math.max(0, oData.findIndex(p => p.time >= iso));
  }
  function setRange(y) {
    oRange = y;
    document.querySelectorAll('#o-range button').forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.y) === y)));
    oSeries.setData(oData.slice(rangeStart()));
    oChart.timeScale().fitContent();
    heroAt(oData.length - 1);
  }
  $('#o-range').addEventListener('click', e => { const b = e.target.closest('button'); if (b) setRange(Number(b.dataset.y)); });

  function adviceItems() {
    const d = S.d, items = [];
    for (const [k, t, s] of (S.applied ? [] : profileNotes(S.prof))) items.push([k, 'alert', t, s]);
    const worst = d.vs0050.years.reduce((a, b) => (b[1] < a[1] ? b : a));
    items.push(['', 'shield', `最差的一年：${worst[0]} 年 ${pct(worst[1])}`, `同一年全部買 0050 是 ${pct(worst[2])}。這是照規則操作、沒有事後調整的結果。`]);
    const lo = d.expected_return - d.expected_vol, hi = d.expected_return + d.expected_vol;
    items.push(['', 'trend', `預期每年約 ${pct(d.expected_return)}`, `大約 3 年裡有 2 年會落在 ${pct(lo, 0)} 到 ${pct(hi, 0)} 之間；不是保證，是依過去的波動估的範圍。`]);
    const dr = drift(d);
    const top = dr.reduce((a, b) => (Math.abs(b.diff) > Math.abs(a.diff) ? b : a));
    const band = d.rebal.band;
    if (Math.abs(top.diff) >= band * 0.7) items.push(['warn', 'scale', `${NAME[top.code]} 比目標${top.diff > 0 ? '多' : '少'} ${Math.abs(top.diff * 100).toFixed(1)} 個百分點`, `接近 ${band * 100} 個百分點的調整門檻，超過就會自動調回目標。`]);
    else items.push(['', 'check', '各檔都在目標附近，不用動', `偏離最多的是 ${NAME[top.code]}（${ppt(top.diff)} 個百分點），門檻是 ±${band * 100}。資料日 ${ymd(d.rebal.dates.at(-1))}。`]);
    for (const l of d.lights) if (l.燈號 !== '綠') items.push([l.燈號 === '紅' ? 'stop' : 'warn', 'alert', `${l.項目}：${l.數值}`, l.說明]);
    const a = S.answers || {};
    if (!S.applied && a.emergency === false) items.push(['warn', 'wallet', '先存好緊急預備金', '還沒有 3～6 個月的生活費備用，建議先存，再把多的錢投入。']);
    if (!S.applied && a.liquidity_high === true) items.push(['', 'wallet', `一年內要提領的錢，先從定存拿`, `定存占 ${pct(d.weights[5], 0)}，不用在股市下跌時被迫賣股票。`]);
    return items.slice(0, 5);
  }
  function drift(d) {
    const w = d.rebal.w.at(-1), yrs = Object.keys(d.targets).sort(), tg = d.targets[yrs.at(-1)];
    const cur = w.concat([1 - w.reduce((a, b) => a + b, 0)]);
    return ALL.map((c, i) => ({ code: c, cur: cur[i], tgt: tg[i], diff: cur[i] - tg[i] }));
  }
  R.overview = () => {
    const d = S.d;
    $('#o-who').textContent = `${short(S.name)}的帳戶　100 萬從 ${ymd(meta.oos_period[0])} 開始，照機器人的規則操作`;
    oData = pts(d.nav);
    if (!oChart) {
      oChart = chartBase($('#o-chart'), { handleScroll: false, handleScale: false, rightPriceScale: { visible: false } });
      oSeries = area(oChart);
      oChart.subscribeCrosshairMove(p => {
        if (!p.time) { heroAt(oData.length - 1); return; }
        const i = oData.findIndex(x => x.time === p.time);
        if (i >= 0) heroAt(i);
      });
    }
    $('#o-keys').innerHTML = `<span><i style="background:${BRAND}"></i>你的帳戶（證交所收盤價、整數股、含手續費與股利）</span>`;
    setRange(oRange);
    const yrs = d.vs0050.years, worst = yrs.reduce((a, b) => (b[1] < a[1] ? b : a));
    $('#o-kpis').innerHTML = [
      ['年化報酬', pct(d.reconcile.帳本年化報酬), '每年平均'],
      ['最大跌幅', pct(maxDrawdown(d.nav)), '從高點跌到低點'],
      ['最差的一年', pct(worst[1]), `${worst[0]} 年`],
      ['股票比例', pct(stockOf(d), 0), `其餘 ${pct(d.weights[5], 0)} 放定存`],
    ].map(([k, v, s]) => `<div class="kpi"><span>${k}</span><b>${v}</b><small>${s}</small></div>`).join('');
    $('#o-advice').innerHTML = adviceItems().map(([cls, ik, t, s]) => `<li class="${cls}">${ic(ik)}<div><b>${esc(t)}</b><p>${esc(s)}</p></div></li>`).join('');
    $('#o-alloc').innerHTML = ALL.map((c, i) => `<div class="ma-row"><span class="tk"><i style="background:${COLOR[c]}"></i>${NAME[c]}</span>
      <span class="track"><i style="width:${d.weights[i] * 100}%;background:${COLOR[c]}"></i></span><b>${pct(d.weights[i], 0)}</b></div>`).join('');
  };

  // ---------- 配置 ----------
  const KEYS = [1, 2, 3].flatMap(f => Array.from({ length: 25 }, (_, i) => {
    const [lo, hi] = meta.a_bands[String(f)], tol = i + 6;
    return { key: `${f}-${tol}`, s: rpAllocation(meta.rp, hi - (tol - 6) / 24 * (hi - lo)).s, f };
  }));
  let aShare = null;
  function donut(w) {
    let a0 = -Math.PI / 2, out = '';
    const R0 = 92, R1 = 64, gap = 0.012;
    w.forEach((x, i) => {
      if (x < 0.0005) return;
      const a1 = a0 + x * 2 * Math.PI, s = a0 + gap, e = Math.max(s, a1 - gap), big = e - s > Math.PI ? 1 : 0;
      const P = (r, a) => `${(100 + r * Math.cos(a)).toFixed(2)} ${(100 + r * Math.sin(a)).toFixed(2)}`;
      out += `<path d="M${P(R0, s)} A${R0} ${R0} 0 ${big} 1 ${P(R0, e)} L${P(R1, e)} A${R1} ${R1} 0 ${big} 0 ${P(R1, s)}Z" fill="${COLOR[ALL[i]]}"><title>${NAME[ALL[i]]} ${pct(x)}</title></path>`;
      a0 = a1;
    });
    return out;
  }
  function allocNow() { return aShare == null ? { s: stockOf(S.d), weights: S.d.weights, er: S.d.expected_return, vol: S.d.expected_vol } : rpAllocation(meta.rp, null, aShare); }
  function renderAlloc() {
    const al = allocNow(), d = S.d;
    $('#a-donut').innerHTML = donut(al.weights);
    $('#a-stock').textContent = pct(al.s, 0);
    $('#a-risk').value = Math.round(al.s * 1000);
    $('#a-mark').textContent = `建議 ${pct(stockOf(d), 0)}`;
    const sk = stockOf(d), mk = $('#a-mark');
    mk.style.left = `${sk * 100}%`; mk.style.transform = `translateX(${sk > 0.85 ? -100 : sk < 0.15 ? 0 : -50}%)`;
    const custom = aShare != null && Math.abs(aShare - stockOf(d)) > 0.005;
    $('#a-reset').hidden = !custom;
    const near = KEYS.reduce((a, b) => (Math.abs(b.s - al.s) < Math.abs(a.s - al.s) ? b : a));
    $('#a-out').innerHTML = `預期每年約 <b>${pct(al.er)}</b>，一般年份上下約 <b>${pct(al.vol)}</b>。` +
      (custom ? `<br><button class="link apply" type="button" data-key="${near.key}">用股票 ${pct(near.s, 0)} 看完整回測與帳本</button>` : '');
    const amt = S.amount;
    let used = 0;
    const rows = CODES.map((c, i) => {
      const [, px] = meta.prices[c], target = amt * al.weights[i], sh = Math.floor(target / px), cost = sh * px;
      used += cost;
      return `<tr><td><span class="tk"><i style="background:${COLOR[c]}"></i><span><b>${c}</b><small>${NAME[c]}</small></span></span></td>
        <td class="n">${pct(al.weights[i])}</td><td class="n">${money(sh)} 股<small class="hide-sm" style="display:block;color:${MUTED};font-size:14px">@ ${px}</small></td><td class="n">${money(cost)}</td></tr>`;
    });
    rows.push(`<tr><td><span class="tk"><i style="background:${COLOR['定存']}"></i><span><b>定存</b><small>年利率 ${pct(meta.rf)}</small></span></span></td><td class="n">${pct(al.weights[5])}</td><td class="n">—</td><td class="n">${money(amt - used)}</td></tr>`);
    $('#a-table').innerHTML = `<thead><tr><th>標的</th><th class="n">比例</th><th class="n">要買</th><th class="n">金額</th></tr></thead><tbody>${rows.join('')}</tbody>`;
    const fee = CODES.reduce((s, c, i) => { const v = Math.floor(amt * al.weights[i] / meta.prices[c][1]) * meta.prices[c][1]; return s + (v > 0 ? Math.max(meta.policy.fee_min, Math.floor(v * meta.policy.fee_rate)) : 0); }, 0);
    $('#a-foot').textContent = `股數依 ${ymd(meta.prices['0050'][0])} 收盤價計算，可用零股買進；這次買進的手續費約 ${money(fee)} 元（0.1425%）。買不滿一股的零頭放定存。`;
  }
  R.alloc = () => {
    aShare = null;
    $('#a-amount').value = money(S.amount);
    const rp = meta.rp, maxV = Math.max(...rp.vols), maxW = Math.max(...rp.w);
    $('#a-why').innerHTML = `<div class="why-row why-head"><span></span><span>這檔一年上下晃動</span><span>在股票裡占</span></div>` +
      CODES.map((c, i) => `<div class="why-row"><span class="tk"><i style="background:${COLOR[c]}"></i><span><b>${c}</b><small>${NAME[c]}</small></span></span>
        <span class="why-bar"><i style="width:${rp.vols[i] / maxV * 70}%;background:${GRAY}"></i><span>${pct(rp.vols[i], 0)}</span></span>
        <span class="why-bar"><i style="width:${rp.w[i] / maxW * 70}%;background:${COLOR[c]}"></i><span>${pct(rp.w[i], 0)}</span></span></div>`).join('');
    renderAlloc();
  };
  $('#a-risk').addEventListener('input', e => { aShare = Number(e.target.value) / 1000; renderAlloc(); });
  $('#a-reset').addEventListener('click', () => { aShare = null; renderAlloc(); });
  $('#a-out').addEventListener('click', async e => {
    const b = e.target.closest('.apply'); if (!b) return;
    await setProfile(S.answers, S.name, { key: b.dataset.key });
    location.hash = '#/overview';
  });
  for (const id of ['#a-amount', '#c-amount']) {
    $(id).addEventListener('input', e => {
      const v = Number(e.target.value.replace(/[^\d]/g, ''));
      S.amount = Math.min(v || 0, 1e10); store.save();
      if (id === '#a-amount') renderAlloc(); else renderCost();
    });
    $(id).addEventListener('blur', e => { e.target.value = money(S.amount); });
  }

  // ---------- 績效 ----------
  let pChart, pSeries = {};
  R.perf = () => {
    const d = S.d, o = d.oos[M], mix = d.vs0050.mix, bh = meta.vs0050.buyhold;
    if (!pChart) {
      pChart = chartBase($('#p-chart'), { rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.08, bottom: 0.04 } } });
      pSeries.b = line(pChart, { color: COLOR['0050'], lineWidth: 2, lineStyle: 2, priceFormat: wanFmt });
      pSeries.m = line(pChart, { color: GRAY, lineWidth: 2, priceFormat: wanFmt });
      pSeries.y = area(pChart, { priceFormat: wanFmt, lastValueVisible: true });
    }
    pSeries.y.setData(pts(d.nav)); pSeries.m.setData(pts(d.vs0050.nav)); pSeries.b.setData(pts(meta.benchmark_0050));
    pChart.timeScale().fitContent();
    const K = [['y', BRAND, '你的帳戶'], ['m', GRAY, `同樣波動的 0050＋定存（0050 占 ${pct(d.vs0050.mix_w, 0)}）`], ['b', COLOR['0050'], '全部買 0050']];
    $('#p-keys').innerHTML = K.map(([k, c, t]) => `<button type="button" data-k="${k}" aria-pressed="true"><i style="background:${c}"></i>${t}</button>`).join('');
    const dr = o.年化報酬 - mix.年化報酬, dd = o.最大回撤 - mix.最大回撤;
    $('#p-sub').textContent = `同樣的波動下，你的配置每年${dr >= 0 ? '多' : '少'} ${Math.abs(dr * 100).toFixed(1)} 個百分點，最大跌幅${dd >= 0 ? '少' : '多'} ${Math.abs(dd * 100).toFixed(1)} 個百分點。全部買 0050 報酬最高，但波動是你的 ${(bh.年化波動 / o.年化波動).toFixed(1)} 倍。`;
    const row = (cls, name, m) => `<tr class="${cls}"><td>${name}</td><td class="n">${pct(m.年化報酬)}</td><td class="n">${pct(m.年化波動)}</td><td class="n">${pct(m.最大回撤)}</td><td class="n">${m.Sharpe.toFixed(2)}</td></tr>`;
    $('#p-cmp').innerHTML = `<thead><tr><th></th><th class="n">年化報酬</th><th class="n">年化波動</th><th class="n">最大跌幅</th><th class="n">Sharpe</th></tr></thead><tbody>
      ${row('you', '你的配置', o)}${row('', `0050 ${pct(d.vs0050.mix_w, 0)}＋定存`, mix)}${row('', '全部買 0050', bh)}</tbody>`;
    if (!$('#p-foot')) $('#p-cmp').parentElement.insertAdjacentHTML('afterend', '<p class="foot" id="p-foot"></p>');
    $('#p-foot').textContent = `Sharpe ＝ 每承擔 1 單位波動多賺的報酬，越高越有效率。表格三列用同一種算法（每年依目標比例），上方曲線是真實帳本（整數股、手續費、股利），年化 ${pct(d.reconcile.帳本年化報酬)}。`;
    $('#p-years').innerHTML = yearsSvg(d.vs0050.years);
    ledgerFilter = 'all'; ledgerN = 12; renderLedger();
  };
  $('#p-keys').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    const on = b.getAttribute('aria-pressed') !== 'true';
    b.setAttribute('aria-pressed', String(on));
    pSeries[b.dataset.k].applyOptions({ visible: on });
  });
  function yearsSvg(years) {
    const W = 760, H = 280, top = 30, bot = 60, n = years.length;
    const vals = years.flatMap(y => [y[1], y[2]]), hi = Math.max(0.1, ...vals), lo = Math.min(0, ...vals);
    const y = v => top + (hi - v) / (hi - lo) * (H - top - bot), gw = W / n, bw = Math.min(34, gw * 0.3);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="每年報酬：你的配置與全部買 0050"><line x1="0" x2="${W}" y1="${y(0)}" y2="${y(0)}" stroke="${GRAY}"/>`;
    years.forEach(([yr, a, b], i) => {
      const cx = gw * i + gw / 2;
      [[a, BRAND, -1], [b, '#C9CFDB', 1]].forEach(([v, c, side]) => {
        const x = cx + side * (bw / 2 + 2) - bw / 2, y0 = y(Math.max(0, v)), h = Math.abs(y(v) - y(0));
        s += `<rect x="${x}" y="${y0}" width="${bw}" height="${Math.max(1, h)}" rx="4" fill="${c}"/>`;
        s += `<text x="${x + bw / 2}" y="${v >= 0 ? y0 - 6 : y0 + h + 16}" text-anchor="middle" class="${c === BRAND ? 'ink' : ''}">${ppt(v, 0)}</text>`;
      });
      s += `<text x="${cx}" y="${H - 12}" text-anchor="middle">${yr}${i === n - 1 ? '（到 9 月）' : ''}</text>`;
    });
    return s + '</svg><div class="keys" style="margin-top:6px"><span><i class="dot" style="background:' + BRAND + '"></i>你的配置（%）</span><span><i class="dot" style="background:#C9CFDB"></i>全部買 0050（%）</span></div>';
  }
  let ledgerFilter = 'all', ledgerN = 12;
  const KIND = { 買進: ['buy', '買進'], 賣出: ['sell', '賣出'], 股利: ['div', '股利'] };
  function renderLedger() {
    const all = S.d.trades.filter(t => ledgerFilter === 'all' || (ledgerFilter === 'trade' ? t[2] !== '股利' : t[2] === '股利')).slice().reverse();
    $('#p-filter').innerHTML = [['all', '全部'], ['trade', '買賣'], ['div', '股利']].map(([k, t]) => `<button class="chip" type="button" data-f="${k}" aria-pressed="${k === ledgerFilter}">${t}</button>`).join('');
    $('#p-ledger').innerHTML = all.slice(0, ledgerN).map(([dt, c, k, px, sh, amt, fee, tax, why]) => {
      const [cls, lab] = KIND[k];
      const detail = k === '股利' ? `${money(sh)} 股 × ${px} 元` : `${money(sh)} 股 @ ${px}${fee ? `｜手續費 ${money(fee)}` : ''}${tax ? `｜稅 ${money(tax)}` : ''}`;
      return `<li><span class="d">${ymd(dt)}</span><span><span class="tag ${cls}">${lab}</span><b>${c}</b> ${NAME[c]}<span class="why-t">${esc(why)}</span></span><span class="amt">${money(amt)}<small>${detail}</small></span></li>`;
    }).join('');
    $('#p-more').hidden = all.length <= ledgerN;
    $('#p-more').textContent = `顯示更多（共 ${all.length} 筆）`;
  }
  $('#p-filter').addEventListener('click', e => { const b = e.target.closest('.chip'); if (b) { ledgerFilter = b.dataset.f; ledgerN = 12; renderLedger(); } });
  $('#p-more').addEventListener('click', () => { ledgerN += 30; renderLedger(); });

  // ---------- 再平衡 ----------
  R.rebal = () => {
    const d = S.d, rb = d.rebal;
    $('#b-kpis').innerHTML = [
      ['調整次數', `${rb.n_band + rb.n_annual} 次`, `偏離觸發 ${rb.n_band}、年初換目標 ${rb.n_annual}`],
      ['每年換手', pct(rb.turnover, 0), '一年買賣的金額占資產'],
      ['手續費＋證交稅', `${money(d.tco['手續費（元）'] + d.tco['交易稅（元）'])} 元`, `${ymd(meta.oos_period[0])} 起共 ${d.reconcile['交易筆數（不含股利）']} 筆`],
      ['調整門檻', `±${rb.band * 100}`, '個百分點'],
    ].map(([k, v, s]) => `<div class="kpi"><span>${k}</span><b>${v}</b><small>${s}</small></div>`).join('');
    const lim = 0.1;
    $('#b-drift').innerHTML = drift(d).map(x => {
      const pos = v => (Math.max(-lim, Math.min(lim, v)) + lim) / (2 * lim) * 100;
      return `<div class="drift-row"><span class="tk"><i style="background:${COLOR[x.code]}"></i>${NAME[x.code]}</span>
        <span class="drift-axis" aria-label="偏離 ${ppt(x.diff)} 個百分點"><span class="band" style="left:${pos(-rb.band)}%;right:${100 - pos(rb.band)}%"></span><span class="zero" style="left:50%"></span><span class="dot" style="left:${pos(x.diff)}%;background:${COLOR[x.code]}"></span></span>
        <span class="v">${ppt(x.diff)}<small>現在 ${pct(x.cur)}／目標 ${pct(x.tgt)}</small></span></div>`;
    }).join('') + `<div class="drift-row" aria-hidden="true"><span></span><span class="slider-scale"><span>−10</span><span>0</span><span>+10 個百分點</span></span><span></span></div>`;
    const byDay = {};
    for (const t of d.trades) if (t[2] !== '股利') (byDay[t[0]] ||= []).push(t);
    const KL = { init: '開始建倉', annual: '年初換上新目標', band: '偏離超過門檻' };
    $('#b-events').innerHTML = rb.events.slice().reverse().map(([dt, k, why]) => `<li><span class="d">${ymd(dt)}</span><div><span class="k">${KL[k]}</span>${k === 'band' ? `<span class="why-t" style="color:${MUTED};font-size:14px">　${esc(why)}</span>` : ''}
      <div class="t">${(byDay[dt] || []).map(t => `<span><span class="tag ${KIND[t[2]][0]}">${t[2] === '買進' ? '買' : '賣'}</span>${t[1]} ${money(t[4])} 股</span>`).join('')}</div></div></li>`).join('');
    $('#b-keys').innerHTML = ALL.map(c => `<span><i class="dot" style="background:${COLOR[c]}"></i>${NAME[c]}</span>`).join('') +
      `<span><i style="background:${BRAND}"></i>偏離觸發</span><span><i style="background:${INK}"></i>年初換目標</span>`;
  };
  R.rebalShow = () => drawStack();
  function drawStack() {
    const svg = $('#b-stack'), d = S.d, rb = d.rebal;
    const W = svg.clientWidth || 800, H = 320, L = 8, Rr = 44, T = 8, B = 28;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const t0 = Date.parse(rb.dates[0]), t1 = Date.parse(rb.dates.at(-1));
    const X = s => L + (Date.parse(s) - t0) / (t1 - t0) * (W - L - Rr), Y = v => T + (1 - v) * (H - T - B);
    const cum = rb.w.map(r => { let a = 0; return r.map(v => (a += v)).concat([1]); });
    let s = '';
    for (let k = ALL.length - 1; k >= 0; k--) {
      const upper = rb.dates.map((dt, i) => `${X(dt).toFixed(1)},${Y(cum[i][k]).toFixed(1)}`);
      const lower = k ? rb.dates.map((dt, i) => `${X(dt).toFixed(1)},${Y(cum[i][k - 1]).toFixed(1)}`).reverse() : [`${X(rb.dates.at(-1)).toFixed(1)},${Y(0)}`, `${X(rb.dates[0]).toFixed(1)},${Y(0)}`];
      s += `<polygon points="${upper.join(' ')} ${lower.join(' ')}" fill="${COLOR[ALL[k]]}" opacity="${k === 5 ? 0.35 : 0.9}"/>`;
    }
    for (const [dt, k] of rb.events) if (k !== 'init') s += `<line x1="${X(dt)}" x2="${X(dt)}" y1="${T}" y2="${H - B}" stroke="${k === 'band' ? BRAND : INK}" stroke-width="${k === 'band' ? 2 : 1}" stroke-dasharray="${k === 'band' ? '' : '3 3'}"/>`;
    for (let yr = new Date(t0).getFullYear() + 1; yr <= new Date(t1).getFullYear(); yr++) if (X(`${yr}-01-01`) > L + 20) s += `<text x="${X(`${yr}-01-01`)}" y="${H - 6}" text-anchor="middle">${yr}</text>`;
    [0, 0.5, 1].forEach(v => { s += `<text x="${W - Rr + 6}" y="${Y(v) + 5}">${v * 100}%</text>`; });
    s += `<line id="b-hover" x1="0" x2="0" y1="${T}" y2="${H - B}" stroke="#fff" stroke-width="2" visibility="hidden"/>`;
    svg.innerHTML = s;
    svg.onmousemove = e => {
      const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width;
      const t = t0 + (x - L) / (W - L - Rr) * (t1 - t0);
      let i = 0; while (i < rb.dates.length - 1 && Date.parse(rb.dates[i + 1]) <= t) i++;
      const hv = $('#b-hover'); hv.setAttribute('x1', X(rb.dates[i])); hv.setAttribute('x2', X(rb.dates[i])); hv.setAttribute('visibility', 'visible');
      const w6 = rb.w[i].concat([1 - rb.w[i].reduce((a, b) => a + b, 0)]);
      const tip = $('#b-tip');
      tip.innerHTML = `<b>${ymd(rb.dates[i])}</b>` + ALL.map((c, j) => `<div class="r"><span><i style="background:${COLOR[c]}"></i>${NAME[c]}</span><b>${pct(w6[j])}</b></div>`).join('');
      tip.hidden = false;
      const px = (e.clientX - r.left);
      tip.style.left = `${px > r.width / 2 ? px - tip.offsetWidth - 14 : px + 14}px`; tip.style.top = '10px';
    };
    svg.onmouseleave = () => { $('#b-tip').hidden = true; $('#b-hover').setAttribute('visibility', 'hidden'); };
  }

  // ---------- 風險 ----------
  let rChart, rS = {}, rCode = '0050';
  R.risk = () => {
    const d = S.d, p = S.prof;
    const [cl, cs] = consistencyLight(p);
    const L = [{ 項目: '問卷一致性', 燈號: S.applied ? '黃' : cl, 數值: S.applied ? '自訂風險程度' : (cl === '綠' ? '一致' : cl === '紅' ? '已降一級' : '需留意'), 說明: S.applied ? '目前看的是你在配置分頁自己調的比例，不是問卷建議。' : cs }].concat(d.lights.map(l => l.項目 !== '壓力承受度' ? l :
      { ...l, 數值: l.數值.replace('歷史最大回撤', '最大跌幅'), 說明: `把現在的比例放回 ${meta.history_from.slice(0, 7).replace("-", "/")} 以來的價格算。${l.說明}` }));
    $('#r-lights').innerHTML = L.map(l => `<div class="light"><div class="h"><i class="lv-${l.燈號}"></i>${l.項目}</div><b>${esc(l.數值)}</b><p>${esc(l.說明)}</p></div>`).join('');
    const top = Math.max(0.12, d.lookthrough[0][1] * 1.1);
    $('#r-look').innerHTML = d.lookthrough.map(([n, v]) => `<div class="bar-row"><span>${esc(n)}</span><span class="track"><i style="width:${v / top * 100}%"></i></span><b>${pct(v)}</b></div>`).join('') +
      `<p class="foot">台積電占 0050 約 ${pct(meta.vs0050.tsmc_weight, 0)}（${ymd(meta.vs0050.tsmc_weight_date)}），所以全部買 0050 等於把一半以上押在一家公司；你的配置把它壓在 ${pct(d.lookthrough[0][1])}。</p>`;
    const vy = d.vol_years, tgt = d.expected_vol;
    const lo = Math.min(...vy.map(x => x[1])), hi = Math.max(...vy.map(x => x[1]));
    $('#r-vol-sub').textContent = `目標：一年上下約 ${pct(tgt)}（依你的風險程度設定）。過去每年實際介於 ${pct(lo)} 到 ${pct(hi)}。`;
    $('#r-volyears').innerHTML = volYearsSvg(vy, tgt);
    const vm = meta.volmon;
    $('#r-tiles').innerHTML = CODES.map(c => {
      const r = vm.now[c] / vm.typical[c], [cls, lab] = r < 0.85 ? ['calm', '平靜'] : r > 1.2 ? ['high', '偏高'] : ['norm', '正常'];
      return `<button class="vt" type="button" data-c="${c}" aria-pressed="${c === rCode}"><span>${c} ${NAME[c]}</span><b>${pct(vm.now[c], 0)}</b><em class="${cls}">${lab}</em><span>平常 ${pct(vm.typical[c], 0)}</span></button>`;
    }).join('');
    if (!rChart) {
      rChart = chartBase($('#r-chart'), { localization: { locale: 'zh-TW', dateFormat: 'yyyy/MM/dd', priceFormatter: v => `${(v * 100).toFixed(0)}%` } });
      rS.real = line(rChart, { color: GRAY, lineWidth: 2 });
      rS.ewma = line(rChart, { color: BRAND, lineWidth: 2, crosshairMarkerVisible: true });
    }
    $('#r-keys').innerHTML = `<span><i style="background:${BRAND}"></i>每天的估計（EWMA）</span><span><i style="background:${GRAY}"></i>實際（事後用前後 10 個交易日算）</span>`;
    drawVol();
  };
  function drawVol() {
    const vm = meta.volmon, sr = vm.series[rCode];
    rS.ewma.setData(pts(vm.dates.map((t, i) => [t, sr.ewma[i]])));
    rS.real.setData(pts(vm.dates.map((t, i) => [t, sr.real[i]])));
    rChart.timeScale().fitContent();
  }
  $('#r-tiles').addEventListener('click', e => {
    const b = e.target.closest('.vt'); if (!b) return;
    rCode = b.dataset.c;
    document.querySelectorAll('#r-tiles .vt').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    drawVol();
  });
  function volYearsSvg(vy, tgt) {
    const W = Math.min(560, Math.max(280, $('#r-volyears').clientWidth || 520)), H = 230, top = 26, bot = 34, n = vy.length;
    const hi = Math.max(tgt, ...vy.map(x => x[1])) * 1.15, y = v => top + (1 - v / hi) * (H - top - bot), gw = W / n, bw = Math.min(46, gw * 0.55);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="每年實際波動與目標">`;
    vy.forEach(([yr, v], i) => {
      const cx = gw * i + gw / 2;
      s += `<rect x="${cx - bw / 2}" y="${y(v)}" width="${bw}" height="${y(0) - y(v)}" rx="5" fill="${v > tgt * 1.25 ? '#E8B64C' : '#C7BDF3'}"/>`;
      s += `<text x="${cx}" y="${y(v) - 7}" text-anchor="middle" class="ink">${(v * 100).toFixed(1)}</text>`;
      s += `<text x="${cx}" y="${H - 10}" text-anchor="middle">${yr}</text>`;
    });
    s += `<line x1="0" x2="${W}" y1="${y(tgt)}" y2="${y(tgt)}" stroke="${BRAND}" stroke-width="2" stroke-dasharray="6 4"/><text x="2" y="${y(tgt) - 6}" style="fill:${BRAND};font-weight:700">目標 ${(tgt * 100).toFixed(1)}%</text>`;
    return s + `<line x1="0" x2="${W}" y1="${y(0)}" y2="${y(0)}" stroke="${GRAY}"/></svg>`;
  }

  // ---------- 成本 ----------
  const EXP = Object.fromEntries(ASSETS.map(a => [a.code, a.expense]));
  function renderCost() {
    const d = S.d, amt = S.amount, w = d.weights;
    const parts = CODES.map((c, i) => [c, amt * w[i] * EXP[c]]);
    const internal = parts.reduce((s, x) => s + x[1], 0);
    const trading = amt * d.tco['交易成本（bps／年）'] / 1e4;
    const first = CODES.reduce((s, c, i) => s + (amt * w[i] > 0 ? Math.max(meta.policy.fee_min, Math.floor(amt * w[i] * meta.policy.fee_rate)) : 0), 0);
    const total = internal + trading;
    $('#c-year').innerHTML = `本金 ${money(amt)} 元，每年持有成本約 <b>${money(total)}</b> 元（${pct(amt ? total / amt : 0, 2)}）`;
    const segs = parts.map(([c, v]) => [COLOR[c], v, `${c} 內扣`]).concat([[INK, trading, '買賣手續費＋證交稅']]);
    $('#c-bar').innerHTML = segs.map(([c, v, t]) => `<i style="width:${total ? v / total * 100 : 0}%;background:${c}" title="${t} ${money(v)} 元"></i>`).join('');
    $('#c-keys').innerHTML = segs.map(([c, v, t]) => `<span><i class="dot" style="background:${c}"></i>${t} ${money(v)}</span>`).join('');
    $('#c-fees').innerHTML = `<thead><tr><th>ETF</th><th class="n">費用率（一年）</th><th class="n">你的比例</th><th class="n">一年約</th><th class="hide-sm">資料來源</th></tr></thead><tbody>` +
      CODES.map((c, i) => `<tr><td><span class="tk"><i style="background:${COLOR[c]}"></i><span><b>${c}</b><small>${NAME[c]}</small></span></span></td><td class="n">${pct(EXP[c], 2)}</td><td class="n">${pct(w[i])}</td><td class="n">${money(parts[i][1])} 元</td><td class="hide-sm" style="color:${MUTED};font-size:14px">${esc(ASSETS[i].expense_kind)}</td></tr>`).join('') +
      `<tr><td><span class="tk"><i style="background:${COLOR['定存']}"></i><b>定存</b></span></td><td class="n">0</td><td class="n">${pct(w[5])}</td><td class="n">0 元</td><td class="hide-sm"></td></tr></tbody>`;
    $('#c-first').textContent = money(first);
  }
  R.cost = () => {
    const d = S.d, t = d.tco, nav0 = meta.policy.nav0, end = d.nav.at(-1)[1];
    $('#c-amount').value = money(S.amount);
    const fees = t['內扣費用（元）'] + t['手續費（元）'] + t['交易稅（元）'];
    $('#c-facts').innerHTML = [
      ['本金', money(nav0)],
      ['市場漲跌與股利（扣費用前）', '+' + money(end - nav0 + fees)],
      ['ETF 內扣費用（依費用率估）', '−' + money(t['內扣費用（元）'])],
      ['買賣手續費', '−' + money(t['手續費（元）'])],
      ['證交稅（賣出 0.1%）', '−' + money(t['交易稅（元）'])],
    ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('') +
      `<dt class="total">${ymd(meta.oos_period[1])} 帳戶淨值</dt><dd class="total">${money(end)}</dd>`;
    if (!$('#c-first-row')) $('#c-year').insertAdjacentHTML('afterend', `<p class="foot" id="c-first-row" style="margin:0 0 12px">第一次買進手續費約 <b id="c-first"></b> 元（0.1425%，最低 1 元）。</p>`);
    $('#c-facts').parentElement.querySelector('h3').textContent = `示範帳本：100 萬放 ${(t['期間（年）']).toFixed(1)} 年實際花了多少`;
    renderCost();
  };

  // ---------- 顧問 ----------
  let dWho = 0;
  R.advisor = async () => {
    const adv = meta.advisor;
    const ds = await Promise.all(adv.map(a => loadP(a.key)));
    $('#d-clients').innerHTML = `<thead><tr><th>客戶</th><th>類型</th><th class="n">股票</th><th class="n hide-sm">年化報酬</th><th>燈號</th><th class="hide-sm">提醒</th><th></th></tr></thead><tbody>` +
      adv.map((a, i) => {
        const d = ds[i], dr = drift(d), top = dr.reduce((x, y) => (Math.abs(y.diff) > Math.abs(x.diff) ? y : x));
        const bad = a.lights.filter(l => l.燈號 !== '綠').map(l => `${l.項目}${l.燈號}`);
        const near = Math.abs(top.diff) >= d.rebal.band * 0.7 ? `${top.code} 偏離 ${ppt(top.diff)}，接近門檻` : '';
        return `<tr><td><b>${esc(short(a.name))}</b><small style="display:block;color:${MUTED};font-size:14px">${esc(a.name.split('（')[1].replace('）', ''))}</small></td><td>${a.type}</td>
          <td class="n">${pct(stockOf(d), 0)}</td><td class="n hide-sm">${pct(d.reconcile.帳本年化報酬)}</td>
          <td><span class="lt"><i class="lv-${a.overall}"></i>${a.overall}</span></td>
          <td class="hide-sm alert">${[near, ...bad].filter(Boolean).join('；') || '<span style="color:' + MUTED + '">—</span>'}</td>
          <td class="n"><button class="ghost" type="button" data-i="${i}">開啟</button></td></tr>`;
      }).join('') + '</tbody>';
    $('#d-who').innerHTML = adv.map((a, i) => `<button class="chip" type="button" data-i="${i}" aria-pressed="${i === dWho}">${esc(short(a.name))}</button>`).join('');
    renderBands();
    const d = S.d;
    $('#d-audit').innerHTML = [
      ['配置方法', `風險平價；上線時預期 Sharpe ${meta.rp.sr0.toFixed(2)}（只用 ${meta.rp.launch_year} 年以前的資料估）`],
      ['價格資料', `證交所官方收盤價與除權息，到 ${ymd(meta.price_asof)}`],
      ['ETF 持股', ymd(meta.holdings_asof.at(-1))],
      ['回測期間', `${ymd(meta.oos_period[0])} – ${ymd(meta.oos_period[1])}，每年只用當時以前的資料`],
      ['帳本 vs 回測', `每日報酬相關 ${d.reconcile.日報酬相關係數.toFixed(4)}，年化差 ${ppt(d.reconcile.年化差距, 2)} 個百分點`],
      ['版本', meta.model_version],
    ].map(([k, v]) => `<dt>${k}</dt><dd style="font-family:var(--txt);font-weight:500">${esc(v)}</dd>`).join('');
  };
  function renderBands() {
    const a = meta.advisor[dWho];
    $('#d-bands').innerHTML = `<thead><tr><th>門檻</th><th class="n">調整次數</th><th class="n">每年換手</th><th class="n">年化報酬</th><th class="n hide-sm">年化波動</th><th class="n">最大跌幅</th><th class="n">Sharpe</th></tr></thead><tbody>` +
      a.bands.map(b => `<tr class="${Math.abs(b.band - meta.policy.band) < 1e-9 ? 'you' : ''}"><td>±${Math.round(b.band * 100)} 個百分點${Math.abs(b.band - meta.policy.band) < 1e-9 ? '（目前）' : ''}</td>
        <td class="n">${b.n}</td><td class="n">${pct(b.turnover, 0)}</td><td class="n">${pct(b.ret)}</td><td class="n hide-sm">${pct(b.vol)}</td><td class="n">${pct(b.mdd)}</td><td class="n">${b.sharpe.toFixed(2)}</td></tr>`).join('') + '</tbody>';
  }
  $('#d-who').addEventListener('click', e => {
    const b = e.target.closest('.chip'); if (!b) return;
    dWho = Number(b.dataset.i);
    document.querySelectorAll('#d-who .chip').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    renderBands();
  });
  $('#d-clients').addEventListener('click', async e => {
    const b = e.target.closest('button[data-i]'); if (!b) return;
    const n = DEMOS.find(x => x === meta.advisor[Number(b.dataset.i)].name);
    await setProfile(meta.demo[n], n);
    location.hash = '#/overview';
  });

  // ---------- 其他 ----------
  $('#how-open').addEventListener('click', () => $('#how').showModal());
  $('#how').addEventListener('click', e => { if (e.target === $('#how')) $('#how').close(); });
  $('#footer').textContent = `課程作品示範，不構成投資建議。價格資料到 ${ymd(meta.price_asof)}；過去的績效不代表未來。`;
  let rz;
  window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (!$('#v-rebal').hidden) drawStack(); }, 150); });

  const saved = store.load();
  if (saved && saved.answers) {
    S.amount = saved.amount || S.amount;
    await setProfile(saved.answers, saved.name, saved.applied);
  }
  header();
  route();
})();
