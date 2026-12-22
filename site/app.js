/* Weather model leaderboard: the page script.
 * Reads data/manifest.json and the board files, the JSON contract in mlb/schema.py (dossier 7 and 8.4), and
 * draws the board table, the error-by-lead-time small multiples and the scorecard as plain HTML and hand-made
 * SVG. No libraries, no network beyond data/. Data strings go into the page only as text (textContent, text
 * nodes), never as HTML. Under node, the pure helpers are exported for tests/test_site_static.py. */
(function () {
  'use strict';

  const MINUS = '−';
  const DASH = '–';
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const METRICS = [
    { id: 'rmse', label: 'RMSE' },
    { id: 'mae', label: 'MAE' },
    { id: 'bias', label: 'Bias' },
  ];
  // 24 h rain: scores of events (a total of at least the threshold), higher is better except frequency bias.
  const RAIN_METRICS = [
    { id: 'ets1', label: 'ETS ≥ 1 mm' }, { id: 'ets10', label: 'ETS ≥ 10 mm' }, { id: 'ets50', label: 'ETS ≥ 50 mm' },
    { id: 'sedi10', label: 'SEDI ≥ 10 mm' }, { id: 'sedi50', label: 'SEDI ≥ 50 mm' },
    { id: 'fbi1', label: 'Freq. bias ≥ 1 mm' }, { id: 'fbi10', label: 'Freq. bias ≥ 10 mm' },
  ];
  const RAIN_QC = [['gross', 'Outside 0 to 1000 mm, or a code value'], ['inconsistent', 'Station totals disagree'],
    ['unsupported', '100 mm or more, no station or model near it'], ['contradicted', 'Dry, but stations near it and every model wet']];
  const SHORT = { t2m: 'Temperature', td2m: 'Dewpoint', wspd10: 'Wind speed', mslp: 'Pressure' };
  const KIND = { AI: 'AI', NWP: 'Physics' };
  // The ranking rule of mlb/export/json_export.build_board: config.MIN_RANKED_MODELS and MODEL_RUN_AVAILABILITY.
  const RANK_RULE = 'at least three models, the reference among them, with 90 % of their runs over all lead times';
  const QC_LABELS = [
    ['availability', 'Station has under 90 % of its reports'], ['no_height', 'Station or model height unknown'],
    ['height', 'Model terrain 500 m or more off'], ['blacklist', 'Station on the blacklist'],
    ['supersaturation', 'Dewpoint above temperature'], ['spike', 'Sudden jump or stuck value'],
    ['gross', 'Far from the median of all models'], ['range', 'Outside physical limits'],
    ['obs_flagged', 'Flagged by the data source'],
  ];
  const SVG_NS = 'http://www.w3.org/2000/svg';

  /* ---------------------------------------------------------------- pure helpers */

  /** A "nice" step (1, 2, 5 times a power of ten) near span / n (Heckbert's rounding). */
  function niceStep(span, n) {
    if (!(span > 0)) return 1;
    const raw = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = Number((raw / mag).toPrecision(10)); // 0.42 / 6 / 0.01 is 6.999... in floats
    const f = norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10;
    return f * mag;
  }

  function clean(x) { return Number(x.toPrecision(12)) || 0; }

  /** Tick values inside [lo, hi], about n of them, on a nice step. */
  function niceTicks(lo, hi, n) {
    const step = niceStep(hi - lo, n);
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(clean(v));
    return out;
  }

  /** One y span for every panel: [0, nice top] for RMSE and MAE, symmetric around 0 for bias. */
  function ySpan(seriesList, metric) {
    let max = 0;
    let min = 0;
    for (const s of seriesList) for (const v of s) {
      if (v === null || v === undefined || !isFinite(v)) continue;
      if (v > max) max = v;
      if (v < min) min = v;
    }
    if (metric === 'bias') {
      const m = Math.max(max, -min);
      if (m === 0) return [-1, 1];
      const step = niceStep(m, 6);
      const top = clean(Math.ceil(m / step - 1e-9) * step);
      return [-top, top];
    }
    if (max === 0 && min === 0) return [0, 1];
    const step = niceStep(Math.max(max, -min), 6);
    return [min < 0 ? clean(Math.floor(min / step) * step) : 0, clean(Math.ceil(max / step - 1e-9) * step)];
  }

  /** A number with nd decimals, a true minus sign, and an en dash for a missing value. */
  function fmtNum(v, nd) {
    if (v === null || v === undefined || !isFinite(v)) return DASH;
    let s = Number(v).toFixed(nd);
    if (Number(s) === 0) s = s.replace('-', '');
    return s.replace('-', MINUS);
  }

  function signed(v, nd) {
    const s = fmtNum(v, nd);
    return v > 0 && Number(Number(v).toFixed(nd)) !== 0 ? '+' + s : s;
  }

  function fmtPct(v) { return v === null || v === undefined ? DASH : signed(v, 1) + ' %'; }

  function fmtInterval(lo, hi) {
    if (lo === null || hi === null || lo === undefined || hi === undefined) return '';
    return signed(lo, 1) + ' to ' + signed(hi, 1);
  }

  function leadIndex(leads, h) { return leads.indexOf(Number(h)); }

  /** The next lead in direction dir (+1 or -1), held at the ends. */
  function stepLead(leads, cur, dir) {
    const i = leadIndex(leads, cur);
    const j = Math.min(leads.length - 1, Math.max(0, (i < 0 ? 0 : i) + dir));
    return leads[j];
  }

  function leadLabel(h) { return '+' + h + ' h' + (h % 24 === 0 ? ', day ' + h / 24 : ''); }

  /** A rain lead time is the end of a 24 h total: "+6 to +30 h". */
  function rainLeadLabel(h) { return '+' + (h - 24) + ' to +' + h + ' h'; }

  /** The lead time in ``list`` nearest to h (the earlier one on a tie). */
  function nearestLead(list, h) {
    let best = list[0];
    for (const x of list) if (Math.abs(x - h) < Math.abs(best - h)) best = x;
    return best;
  }

  /** Sort key of a rain score, smallest first: ETS and SEDI higher is better, frequency bias nearest 1. */
  function rainKey(id, v) {
    if (v === null || v === undefined || !isFinite(v)) return Infinity;
    return id.startsWith('fbi') ? Math.abs(v - 1) : -v;
  }

  /** "Day 3" for whole days, "+78 h" between them. */
  function dayLabel(h) { return h % 24 === 0 ? 'Day ' + h / 24 : '+' + h + ' h'; }

  function rankKey(r) {
    if (r === null || r === undefined) return Infinity;
    return parseInt(r, 10) + (String(r).endsWith('=') ? 0.5 : 0);
  }

  /** Ranked rows by rank ("1" before "1=" before "3"); unranked rows after, by score. */
  function orderRows(rows, metric) {
    const key = (r) => (r.score === null || r.score === undefined ? Infinity
      : metric === 'bias' ? Math.abs(r.score) : r.score);
    return rows.slice().sort((a, b) => rankKey(a.rank) - rankKey(b.rank) || key(a) - key(b));
  }

  /** Scorecard colour class of a % difference in error against the reference: b4..b1 smaller error (blue),
   *  n within 2 %, r1..r4 larger (red); edges 2, 5, 10, 20 %. */
  function heatClass(d) {
    if (d === null || d === undefined || !isFinite(d)) return 'na';
    const a = Math.abs(d);
    const k = a < 2 ? 0 : a < 5 ? 1 : a < 10 ? 2 : a < 20 ? 3 : 4;
    return k === 0 ? 'n' : (d < 0 ? 'b' : 'r') + k;
  }

  /** "just now", "12 min ago", "3 h ago", "2 days ago". */
  function ago(iso, nowMs) {
    const min = Math.round((nowMs - Date.parse(iso)) / 60000);
    if (!(min >= 1)) return 'just now';
    if (min < 60) return min + ' min ago';
    const h = Math.round(min / 60);
    return h < 48 ? h + ' h ago' : Math.round(h / 24) + ' days ago';
  }

  /** Is the model in the board's shared sample at lead index i? Board files from before 22 Dec 2026 have no
   *  in_sample: then the ranked models of a ranked board, or every model of an unranked one. */
  function inSample(b, m, i) {
    if (Array.isArray(m.in_sample)) return !!m.in_sample[i];
    return b.ranked ? !!m.ranked : true;
  }

  function parseHash(h) {
    const out = {};
    new URLSearchParams(String(h || '').replace(/^#/, '')).forEach((v, k) => { out[k] = v; });
    return out;
  }

  function pad2(n) { return String(n).padStart(2, '0'); }

  function parseUtc(iso) { return new Date(iso); }

  function fmtDate(d) { return d.getUTCDate() + ' ' + MONTHS[d.getUTCMonth()] + ' ' + d.getUTCFullYear(); }

  function fmtRunDate(iso) { const d = parseUtc(iso); return fmtDate(d) + ' ' + pad2(d.getUTCHours()) + ' UTC'; }

  function fmtUpdated(iso) {
    const d = parseUtc(iso);
    return fmtDate(d) + ', ' + pad2(d.getUTCHours()) + ':' + pad2(d.getUTCMinutes()) + ' UTC';
  }

  function fmtDay(ymd) { return ymd ? fmtDate(new Date(ymd + 'T00:00:00Z')) : DASH; }

  /** "A", "A and B", "A, B and C". */
  function andList(a) { return a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]; }

  function fmtCount(n) { return n === null || n === undefined ? DASH : Number(n).toLocaleString('en-GB'); }

  /** The notice above the table as [bold head, text]; ['', ''] on a ranked board. A 7-day window is never ranked,
   *  so it says so even while a preview (22 Dec 2026: a 7-day board said "Not ranked yet"). */
  function noticeParts(b, windowRanked, ref) {
    const share = ' The models above the line share one sample, so their numbers compare, but small differences may not be real.';
    const rule = ' A ranking needs ' + RANK_RULE.replace('the reference', ref);
    const n = b.runs_in_window || 0;
    if (!windowRanked) return ['Last ' + b.window_days + ' days only.', ' Too short to rank; shown for a quick look.' + (b.demo ? share : '')];
    if (b.demo) {
      return ['Not ranked yet.', (n < b.window_days ? ' The ' + b.window_days + '-day window holds ' + n + ' of ' +
        b.window_days + ' days so far.' : rule + '; long lead times fill last.') + share];
    }
    if (!(b.ranked && b.models.some((m) => m.ranked))) return ['Not ranked.', rule + '.'];
    return ['', ''];
  }

  const API = { niceStep, niceTicks, ySpan, fmtNum, fmtPct, fmtInterval, leadIndex, stepLead, leadLabel, dayLabel,
    orderRows, heatClass, ago, inSample, andList, parseHash, fmtRunDate, fmtUpdated, noticeParts, rainLeadLabel,
    nearestLead, rainKey };
  if (typeof module === 'object' && module.exports) { module.exports = API; return; }

  /* ---------------------------------------------------------------- DOM helpers */

  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const k in attrs || {}) {
      const v = attrs[k];
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k === 'text') n.textContent = v;
      else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? '' : v);
    }
    for (const c of kids) if (c !== null && c !== undefined && c !== false) n.append(c);
    return n;
  }

  function sv(tag, attrs) {
    const n = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  }

  const $ = (id) => document.getElementById(id);

  /* ---------------------------------------------------------------- state */

  let M = null; // manifest
  const S = { p: null, r: null, run: null, lead: null, w: null, m: 'rmse' };
  const KEYS = ['p', 'r', 'run', 'lead', 'w', 'm'];
  const SECTIONS = ['board', 'lead-time', 'scorecard'];
  const boards = new Map();
  let token = 0;
  let lastBoard = null;

  const byId = (list, id) => list.find((x) => x.id === id);
  const model = (id) => byId(M.models, id) || { id, name: id, ic_tag: '', ic_verified: true, kind: '', producer: '' };
  const param = (id) => byId(M.params, id || S.p);
  const windowSpec = () => byId(M.windows, S.w);
  const isRain = (p) => !!p && p.kind === 'rain';
  const metrics = () => (isRain(param()) ? RAIN_METRICS : METRICS);
  const metricSpec = () => byId(metrics(), S.m);
  // Lead times of the chosen parameter: rain has one per day, the end of each 24 h total, per run hour.
  const leadsNow = () => (isRain(param()) ? param().leads[pad2(S.run)] : M.leads);
  const lab = (h) => (isRain(param()) ? rainLeadLabel(h) : leadLabel(h));
  const kindClass = (id) => (model(id).kind === 'AI' ? 'ai' : 'nwp');
  const shortParam = (p) => SHORT[p.id] || p.label;
  const regionLabel = () => byId(M.regions, S.r).label;
  const refName = (b) => model(b.reference_model).name;

  function readState() {
    const h = parseHash(location.hash);
    const d = M.default;
    S.p = byId(M.params, h.p) ? h.p : d.param;
    S.r = byId(M.regions, h.r) ? h.r : d.region;
    S.run = M.run_hours.includes(Number(h.run)) && h.run !== '' ? Number(h.run) : d.run_hour;
    S.lead = isFinite(Number(h.lead)) && h.lead !== '' ? Number(h.lead) : d.lead_h;
    S.w = byId(M.windows, h.w) ? h.w : d.window;
    S.m = h.m || '';
    fixState();
  }

  /** Keep the lead time and score valid for the parameter and run (rain has its own of both). */
  function fixState() {
    const L = leadsNow();
    if (!L.includes(S.lead)) S.lead = nearestLead(L, S.lead);
    if (!byId(metrics(), S.m)) S.m = param().rank_metric || metrics()[0].id;
  }

  function writeState() {
    const q = new URLSearchParams({ p: S.p, r: S.r, run: S.run, lead: S.lead, w: S.w, m: S.m });
    history.replaceState(null, '', '#' + q.toString());
  }

  function set(changes) {
    Object.assign(S, changes);
    fixState();
    writeState();
    render();
  }

  /* ---------------------------------------------------------------- controls */

  function fill(id, items) {
    $(id).replaceChildren(...items.map(([v, t, title]) => el('option', { value: String(v), text: t, title })));
  }

  function buildControls() {
    fill('p', M.params.map((p) => [p.id, p.label]));
    fill('r', M.regions.map((r) => [r.id, r.label, r.rule]));
    fill('run', M.run_hours.map((h) => [h, pad2(h) + ' UTC']));
    fill('w', M.windows.map((w) => [w.id, w.days + ' days' + (w.ranked ? '' : ', not ranked')]));
    for (const k of KEYS) {
      $(k).addEventListener('change', (e) => set({ [k]: k === 'run' || k === 'lead' ? Number(e.target.value) : e.target.value }));
    }
    $('lead-prev').addEventListener('click', () => set({ lead: stepLead(leadsNow(), S.lead, -1) }));
    $('lead-next').addEventListener('click', () => set({ lead: stepLead(leadsNow(), S.lead, 1) }));
    const st = $('stations-link');
    if (M.stations_file) st.setAttribute('href', 'data/' + M.stations_file);
    else st.hidden = true;
    $('method-v').textContent = M.method_version;
    const ai = M.models.filter((m) => m.kind === 'AI').length;
    $('intro').textContent = M.models.length + ' global models, ' + ai + ' AI and ' + (M.models.length - ai) +
      ' physics-based, scored every day against SYNOP and METAR station reports, with the same stations, cases and rules for every model.';
  }

  function syncControls() {
    const L = leadsNow();
    fill('lead', L.map((h) => [h, lab(h)]));
    fill('m', metrics().map((m) => [m.id, m.label]));
    for (const k of KEYS) $(k).value = String(S[k]);
    const step = isRain(param()) ? '24 hours ' : '6 hours ';
    for (const [id, w, end] of [['lead-prev', 'earlier', L[0]], ['lead-next', 'later', L[L.length - 1]]]) {
      $(id).disabled = S.lead === end;
      $(id).title = step + w;
      $(id).setAttribute('aria-label', step + w);
    }
  }

  function renderStatus() {
    $('updated').textContent = 'Updated ' + fmtUpdated(M.generated_at) + ' (' + ago(M.generated_at, Date.now()) + ').';
    const st = M.latest_runs.find((x) => parseUtc(x.run_init).getUTCHours() === S.run);
    if (!st) { $('status').textContent = 'No ' + pad2(S.run) + ' UTC run yet.'; return; }
    const waiting = st.models_expected.filter((m) => !st.models_in.includes(m)).map((m) => model(m).name);
    $('status').textContent = 'Latest run ' + fmtRunDate(st.run_init) + ': ' + st.models_in.length + ' of ' +
      st.models_expected.length + ' models in' + (waiting.length ? ', waiting for ' + andList(waiting) : '') + '.';
  }

  /* ---------------------------------------------------------------- data */

  async function getJson(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
    return r.json();
  }

  const findBoard = (p) => M.boards.find((b) => b.param === p && b.region === S.r && b.run_hour === S.run && b.window === S.w);

  // A failed fetch is not cached, so the next view retries it. A 404 means the page outlived its
  // manifest (old board files are removed after the next export): fetch the manifest again and
  // retry once with the new file name (review C6, 20 Dec 2026).
  async function fetchBoard(file) {
    if (!boards.has(file)) {
      const p = getJson('data/' + file);
      boards.set(file, p);
      p.catch(() => { if (boards.get(file) === p) boards.delete(file); });
    }
    return boards.get(file);
  }

  async function loadBoard(p) {
    const e = findBoard(p);
    if (!e) return null;
    try {
      return await fetchBoard(e.file);
    } catch (err) {
      if (!/HTTP 404$/.test(err.message)) throw err;
      M = await getJson('data/manifest.json', { cache: 'no-cache' });
      const e2 = findBoard(p);
      if (!e2) return null;
      return fetchBoard(e2.file);
    }
  }

  /* ---------------------------------------------------------------- notice */

  const isRanked = (b) => b.ranked && b.models.some((m) => m.ranked);

  function renderNotice(b) {
    const [head, text] = noticeParts(b, !!windowSpec().ranked, refName(b));
    $('notice').hidden = !head;
    $('notice').replaceChildren(...(head ? [el('b', { text: head }), text] : []));
  }

  /* ---------------------------------------------------------------- board table */

  /** "ECMWF · starts from IFS", "NOAA NCEP · own analysis", "ECCC · starts from GDPS, unconfirmed". */
  function metaText(md) {
    const ic = md.ic_tag === 'own' ? 'own analysis' : md.ic_tag ? 'starts from ' + md.ic_tag + (md.ic_verified ? '' : ', unconfirmed') : '';
    return [md.producer, ic].filter(Boolean).join(' · ');
  }

  function vsCell(m, b, i) {
    if (m.model === b.reference_model) return el('td', { class: 'num u', text: 'ref.', title: refName(b) + ' is the reference model' });
    const s = m.skill_pct[i];
    if (s === null || s === undefined) return el('td', { class: 'num', text: DASH });
    const d = -s;
    const c = heatClass(d);
    // skill = 100 (1 - score / ref); the difference in score is its negative, the interval flips.
    const iv = fmtInterval(m.skill_hi[i] === null ? null : -m.skill_hi[i], m.skill_lo[i] === null ? null : -m.skill_lo[i]);
    return el('td', { class: 'num', title: (d < 0 ? 'Smaller' : 'Larger') + ' ' + b.rank_metric.toUpperCase() + ' than ' + refName(b) + (iv ? '; 95 % interval ' + iv : '') },
      el('span', { class: c === 'n' ? null : c[0] === 'b' ? 'better' : 'worse', text: signed(d, 1) }), iv ? el('span', { class: 'ci', text: '(' + iv + ')' }) : null);
  }

  function renderTable(b) {
    if (isRain(param())) return renderRainTable(b);
    const i = leadIndex(b.leads, S.lead);
    const p = param();
    const ranked = isRanked(b);
    const met = S.m;
    const u = b.unit;
    $('board-cap').textContent = p.label + ', ' + leadLabel(S.lead);
    const span = (Array.isArray(b.lead_runs) && b.lead_runs[i]) || [b.first_run, b.last_run];
    $('board-sub').textContent = regionLabel() + ' · ' + pad2(S.run) + ' UTC runs · ' + b.window_days + ' days, ' + fmtDay(span[0]) +
      ' to ' + fmtDay(span[1]) + ' · ' + (ranked ? 'ranked on ' + b.rank_metric.toUpperCase() : 'not ranked');

    const has = (m) => m.rmse[i] !== null && m.rmse[i] !== undefined;
    const present = b.models.filter(has);
    const rows = (list) => orderRows(list.map((m) => ({ m, rank: ranked && m.ranked ? m.rank[i] : null, score: m[met][i] })), met).map((r) => r.m);
    const group = rows(present.filter((m) => inSample(b, m, i)));
    const few = rows(present.filter((m) => !inSample(b, m, i)));
    const num = (id, nd) => (m) => el('td', { class: 'num' + (id === met ? ' key' : '') }, id === 'bias' ? signed(m[id][i], nd) : fmtNum(m[id][i], nd));
    const cols = [];
    const col = (head, unit, cls, cell, title) => cols.push({ head, unit, cls, cell, title });
    if (ranked) col('#', '', '', (m) => el('td', { text: m.ranked && m.rank[i] ? m.rank[i] : DASH }));
    col('Model', '', '', (m) => el('th', { scope: 'row' }, model(m.model).name,
      m.version_break ? el('a', { class: 'ci', href: 'methodology.html#breaks', title: 'A version change falls inside this period' }, 'new version') : null,
      el('span', { class: 'mmeta', text: metaText(model(m.model)) })));
    col('Type', '', '', (m) => el('td', {}, el('span', { class: 'sw ' + kindClass(m.model) }), KIND[model(m.model).kind] || model(m.model).kind));
    col(metricSpec().label, u, 'num', num(met, 2));
    col('vs ' + refName(b), '%', 'num', (m) => vsCell(m, b, i), 'Difference in ' + b.rank_metric.toUpperCase() + ' from the reference model, in %; negative is a smaller error');
    if (met !== 'bias') col('Bias', u, 'num opt2', (m) => { const c = num('bias', 2)(m); c.classList.add('opt2'); return c; });
    for (const id of ['rmse', 'mae']) {
      if (id !== met) col(id.toUpperCase(), u, 'num opt', (m) => { const c = num(id, 2)(m); c.classList.add('opt'); return c; });
    }
    if (p.shown.includes('activity')) {
      col('Activity', '', 'num opt', (m) => el('td', { class: 'num opt', text: fmtNum(m.activity[i], 2) }), 'Spread of the forecast over time divided by that of the observations, median over stations');
    }
    if (p.shown.includes('large_err_share') && p.large_error !== null) {
      col('Errors > ' + p.large_error + ' ' + u, '%', 'num opt', (m) => {
        const v = m.large_err_share[i];
        return el('td', { class: 'num opt', text: v === null || v === undefined ? DASH : fmtNum(100 * v, 1) });
      });
    }
    col('Runs', '', 'num', (m) => el('td', { class: 'num', text: m.runs[i] + '/' + b.runs_expected[i] }), 'Run dates scored in the window');
    drawRows(b, cols, group, few, ranked);
    renderAbsent(b, has, (md) => (md.params || []).includes(p.id));
    $('cases').textContent = (group.length ? 'Shared sample: ' + fmtCount(b.cases[i]) + ' station checks at ' + leadLabel(S.lead) + '. ' : '') +
      'The newest ' + b.provisional_runs[i] + ' days can still change as late reports come in.';
  }

  function drawRows(b, cols, group, few, ranked) {
    $('thead').replaceChildren(el('tr', {}, ...cols.map((c) => el('th', { scope: 'col', class: c.cls || null, title: c.title || null },
      c.head, c.unit ? el('span', { class: 'u', text: c.unit }) : null))));
    const tr = (m, isFew) => el('tr', { class: isFew ? 'few' : null }, ...cols.map((c) => c.cell(m)));
    const body = group.map((m) => tr(m, false));
    if (few.length) {
      body.push(el('tr', { class: 'split' }, el('td', { colspan: String(cols.length), text: (ranked
        ? 'Below the line: under 90 % of runs in this period, so not ranked. '
        : 'Below the line: fewer days so far. ') + 'Each is scored on its own days, "vs ' + refName(b) + '" included, so it is not comparable with the models above.' })));
      for (const m of few) body.push(tr(m, true));
    }
    $('tbody').replaceChildren(...body);
  }

  /** The line under the table: models with no forecast this far ahead, none scored yet, or none of this parameter. */
  function renderAbsent(b, has, forecasts) {
    const p = param();
    const ends = [];
    const none = [];
    for (const m of b.models.filter((x) => !has(x))) {
      const top = (model(m.model).max_lead_h || {})[pad2(S.run)];
      if (top && S.lead > top) ends.push(model(m.model).name + ' ends at +' + top + ' h');
      else none.push(model(m.model).name);
    }
    const parts = [];
    if (ends.length) parts.push('No forecast this far ahead: ' + andList(ends) + '.');
    if (none.length) parts.push('No scored days yet at ' + lab(S.lead) + ': ' + andList(none) + '.');
    const notFc = M.models.filter((md) => !forecasts(md)).map((md) => md.name);
    if (notFc.length) parts.push(andList(notFc) + (notFc.length > 1 ? ' do' : ' does') + ' not forecast ' + p.label.toLowerCase() + '.');
    $('absent').textContent = parts.join(' ');
  }

  function rainVsCell(m, b, i) {
    if (m.model === b.reference_model) return el('td', { class: 'num u', text: 'ref.', title: refName(b) + ' is the reference model' });
    const d = m.ets_diff[i];
    if (d === null || d === undefined) return el('td', { class: 'num', text: DASH });
    const lo = m.ets_diff_lo[i];
    const hi = m.ets_diff_hi[i];
    const iv = lo === null || hi === null || lo === undefined || hi === undefined ? '' : signed(lo, 2) + ' to ' + signed(hi, 2);
    return el('td', { class: 'num', title: 'ETS ≥ 1 mm minus that of ' + refName(b) + (iv ? '; 95 % interval ' + iv : '') },
      el('span', { class: Math.abs(d) < 0.01 ? null : d > 0 ? 'better' : 'worse', text: signed(d, 2) }), iv ? el('span', { class: 'ci', text: '(' + iv + ')' }) : null);
  }

  /** The rain board: scores of 24 h totals of at least 1, 10 and 50 mm, ranked on ETS at 1 mm. */
  function renderRainTable(b) {
    const i = leadIndex(b.leads, S.lead);
    const ranked = isRanked(b);
    const met = S.m;
    $('board-cap').textContent = param().label + ', ' + rainLeadLabel(S.lead);
    const span = b.lead_runs[i];
    $('board-sub').textContent = regionLabel() + ' · ' + pad2(S.run) + ' UTC runs · ' + b.window_days + ' days, ' + fmtDay(span[0]) +
      ' to ' + fmtDay(span[1]) + ' · ' + (ranked ? 'ranked on ETS ≥ 1 mm' : 'not ranked');
    const order = (list) => list.map((m) => ({ m, k: rankKey(ranked && m.ranked ? m.rank[i] : null), s: rainKey(met, m[met][i]) }))
      .sort((a, z) => a.k - z.k || a.s - z.s).map((r) => r.m);
    const present = b.models.filter((m) => m.runs[i] > 0);
    const group = order(present.filter((m) => inSample(b, m, i)));
    const few = order(present.filter((m) => !inSample(b, m, i)));
    const cols = [];
    const col = (head, cls, cell, title) => cols.push({ head, unit: '', cls, cell, title });
    const num = (id, cls) => (m) => el('td', { class: 'num' + (id === met ? ' key' : cls ? ' ' + cls : ''), text: fmtNum(m[id][i], id.startsWith('fbi') ? 2 : 3) });
    if (ranked) col('#', '', (m) => el('td', { text: m.ranked && m.rank[i] ? m.rank[i] : DASH }));
    col('Model', '', (m) => el('th', { scope: 'row' }, model(m.model).name, el('span', { class: 'mmeta', text: metaText(model(m.model)) })));
    col('Type', '', (m) => el('td', {}, el('span', { class: 'sw ' + kindClass(m.model) }), KIND[model(m.model).kind] || model(m.model).kind));
    col(metricSpec().label, 'num', num(met));
    if (met !== 'ets1') col(byId(RAIN_METRICS, 'ets1').label, 'num', num('ets1', ''));
    col('vs ' + refName(b), 'num', (m) => rainVsCell(m, b, i), 'ETS ≥ 1 mm minus that of the reference model; positive is better');
    for (const [id, cls] of [['ets10', 'opt'], ['sedi50', 'opt'], ['fbi1', 'opt2']]) {
      if (id !== met) col(byId(RAIN_METRICS, id).label, 'num ' + cls, num(id, cls));
    }
    col('Runs', 'num', (m) => el('td', { class: 'num', text: m.runs[i] + '/' + b.runs_expected[i] }), 'Run dates scored in the window');
    drawRows(b, cols, group, few, ranked);
    renderAbsent(b, (m) => m.runs[i] > 0, (md) => param().models.includes(md.id));
    const ev = (t) => fmtCount(b.events[t][i]) + ' of ' + t + ' mm or more';
    $('cases').textContent = (group.length ? 'Shared sample: ' + fmtCount(b.cases[i]) + ' station days at ' + rainLeadLabel(S.lead) + ', ' +
      ev('1') + ', ' + ev('10') + ' and ' + ev('50') + '; observed mean ' + fmtNum(b.mean_obs[i], 1) + ' mm. ' : '') +
      'The newest ' + b.provisional_runs[i] + ' days can still change as late reports come in.';
  }

  /* ---------------------------------------------------------------- small multiples */

  // Panel size in real pixels, measured from the grid cell, so text stays at its CSS size.
  let W = 260, H = 150;
  const PL = 30, PR = 10, PT = 26, PB = 20;

  function measurePanels() {
    const probe = el('div', { class: 'panel' });
    $('panels').replaceChildren(probe);
    W = Math.max(150, Math.floor(probe.clientWidth || 260));
    H = Math.round(Math.min(170, Math.max(124, W * 0.58)));
  }

  function renderPanels(b) {
    lastBoard = b;
    measurePanels();
    const i = leadIndex(b.leads, S.lead);
    const metric = S.m;
    const rain = isRain(param());
    const unit = rain ? '' : ' ' + b.unit;
    const [y0, y1] = ySpan(b.models.map((m) => m[metric]), metric);
    const yt = niceTicks(y0, y1, 4);
    const x = (h) => PL + (W - PL - PR) * h / 240;
    const y = (v) => PT + (H - PT - PB) * (1 - (v - y0) / (y1 - y0));
    const path = (vals) => {
      let d = '';
      let pen = false;
      b.leads.forEach((h, k) => {
        const v = vals[k];
        if (v === null || v === undefined) { pen = false; return; }
        d += (pen ? 'L' : 'M') + x(h).toFixed(1) + ' ' + y(Math.max(y0, Math.min(y1, v))).toFixed(1);
        pen = true;
      });
      return d;
    };
    $('lt-title').textContent = rain ? 'Scores by lead time' : 'Error by lead time';
    $('sm-cap').textContent = metricSpec().label + ' of ' + param().label.toLowerCase() + (rain ? ' against the end of the 24 hours, +30 h to +234 h' +
      (metric.startsWith('fbi') ? '; 1 is best. ' : '; higher is better. ') : ' (' + b.unit + ') against lead time, +6 h to +240 h. ') +
      regionLabel() + ', ' + pad2(S.run) + ' UTC runs, ' + b.window_days + ' days. Grey: the other models. Dashed line: ' +
      lab(S.lead) + '. Click a panel to choose the lead time.';

    const rows = rain
      ? b.models.map((m) => ({ m, k: inSample(b, m, i) ? 0 : 1, s: rainKey(metric, m[metric][i]) })).sort((a, z) => a.k - z.k || a.s - z.s)
      : orderRows(b.models.map((m) => ({ m, rank: inSample(b, m, i) ? 0 : 1, score: m[metric][i] })), metric);
    const paths = new Map(b.models.map((m) => [m.model, path(m[metric])]));
    const dec = Math.max(0, -Math.floor(Math.log10(niceStep(y1 - y0, 4)) + 1e-9));
    const out = [];
    for (const r of rows) {
      const m = r.m;
      const md = model(m.model);
      const k = kindClass(m.model);
      const vals = m[metric];
      const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img' });
      const t = sv('title', {});
      t.textContent = md.name + ', ' + metricSpec().label + ' at ' + lab(S.lead) + ': ' + fmtNum(vals[i], 2) + unit;
      svg.append(t);
      for (const v of yt) {
        svg.append(sv('line', { x1: PL, x2: W - PR, y1: y(v), y2: y(v), class: v === 0 && metric === 'bias' ? 'zero' : 'grid' }));
        const lab = sv('text', { x: PL - 4, y: y(v) + 3.5, class: 'tick', 'text-anchor': 'end' });
        lab.textContent = fmtNum(v, dec);
        svg.append(lab);
      }
      for (const h of [24, 120, 240]) {
        const lab = sv('text', { x: x(h), y: H - 5, class: 'tick', 'text-anchor': h === 240 ? 'end' : 'middle' });
        lab.textContent = 'day ' + h / 24;
        svg.append(lab);
      }
      for (const [id, d] of paths) if (id !== m.model && d) svg.append(sv('path', { d, class: 'ctx' }));
      svg.append(sv('line', { x1: x(S.lead), x2: x(S.lead), y1: PT - 4, y2: H - PB, class: 'event' }));
      const own = paths.get(m.model);
      if (own) svg.append(sv('path', { d: own, class: 'series ' + k }));
      if (vals[i] !== null && vals[i] !== undefined) svg.append(sv('circle', { cx: x(S.lead), cy: y(Math.max(y0, Math.min(y1, vals[i]))), r: 3.5, class: 'pt ' + k }));
      const name = sv('text', { x: 8, y: 17, class: 'name' });
      name.textContent = md.name;
      const num = sv('text', { x: W - PR, y: 17, class: 'val', 'text-anchor': 'end' });
      num.textContent = fmtNum(vals[i], 2);
      svg.append(name, num, sv('rect', { x: PL, y: 0, width: W - PL - PR, height: H, class: 'hit' }));
      hover(svg, b, vals, md.name, x, unit);
      const few = vals[i] !== null && vals[i] !== undefined && !inSample(b, m, i);
      out.push(el('div', { class: few ? 'panel few' : 'panel' }, svg));
    }
    $('panels').replaceChildren(...out);
    // A long name on a narrow panel: shrink it until it clears the number.
    for (const svg of $('panels').querySelectorAll('svg')) {
      const name = svg.querySelector('text.name');
      const num = svg.querySelector('text.val');
      let size = 12;
      while (size > 9 && name.getComputedTextLength() > W - PR - 8 - num.getComputedTextLength() - 8) {
        size -= 0.5;
        name.style.fontSize = size + 'px';
      }
    }
  }

  function leadAt(svg, ev, leads, x) {
    const box = svg.getBoundingClientRect();
    const px = (ev.clientX - box.left) * W / box.width;
    let best = leads[0];
    for (const h of leads) if (Math.abs(x(h) - px) < Math.abs(x(best) - px)) best = h;
    return best;
  }

  function hover(svg, b, vals, name, x, unit) {
    const tip = $('tip');
    svg.addEventListener('pointermove', (ev) => {
      const h = leadAt(svg, ev, b.leads, x);
      tip.textContent = name + ', ' + lab(h) + ': ' + fmtNum(vals[leadIndex(b.leads, h)], 2) + unit;
      tip.hidden = false;
      const tw = tip.offsetWidth;
      const left = Math.min(window.innerWidth - tw - 8, Math.max(8, ev.clientX + 12));
      tip.style.left = left + window.scrollX + 'px';
      tip.style.top = ev.clientY + window.scrollY - 34 + 'px';
    });
    svg.addEventListener('pointerleave', () => { tip.hidden = true; });
    svg.addEventListener('click', (ev) => { tip.hidden = true; set({ lead: leadAt(svg, ev, b.leads, x) }); });
  }

  /* ---------------------------------------------------------------- scorecard */

  async function renderScorecard(my, b0) {
    const PS = M.params.filter((p) => !isRain(p));
    const list = await Promise.all(PS.map((p) => loadBoard(p.id).catch(() => null)));
    if (my !== token) return;
    const days = M.headline_leads;
    const ref = refName(b0);
    const h1 = el('tr', {}, el('th', { rowspan: '2', scope: 'col', class: 'mcol' }, 'Model'));
    const h2 = el('tr', {});
    PS.forEach((p, k) => {
      if (k) h1.append(el('th', { class: 'gap', rowspan: '2' }));
      h1.append(el('th', { colspan: String(days.length), scope: 'colgroup', title: p.label }, shortParam(p)));
      for (const h of days) h2.append(el('th', { scope: 'col' }, dayLabel(h)));
    });
    let anyFew = false;
    const body = M.models.map((md) => {
      const row = el('tr', {}, el('th', { scope: 'row' }, md.name));
      list.forEach((b, k) => {
        if (k) row.append(el('td', { class: 'gap' }));
        const p = PS[k];
        const bm = b ? b.models.find((x) => x.model === md.id) : null;
        const fc = (md.params || []).includes(p.id);
        for (const h of days) {
          if (!fc) { row.append(el('td', { class: 'na', title: md.name + ' does not forecast ' + p.label.toLowerCase() }, el('span', { text: DASH }))); continue; }
          const i = b ? leadIndex(b.leads, h) : -1;
          const v = bm && i >= 0 ? bm.rmse[i] : null;
          if (v === null || v === undefined) { row.append(el('td', { class: 'na', title: md.name + ', ' + p.label + ', ' + dayLabel(h) + ': no scores' }, el('span', { text: '·' }))); continue; }
          if (md.id === b.reference_model) { row.append(el('td', { class: 'ref', title: md.name + ' is the reference: RMSE ' + fmtNum(v, 2) + ' ' + b.unit }, el('span', { text: 'ref' }))); continue; }
          const s = bm.skill_pct[i];
          const d = s === null || s === undefined ? null : -s;
          const few = !inSample(b, bm, i);
          anyFew = anyFew || few;
          row.append(el('td', { class: few ? 'few' : null, title: md.name + ', ' + p.label + ', ' + dayLabel(h) + ': RMSE ' + fmtNum(v, 2) + ' ' + b.unit + ', ' + fmtPct(d) + ' vs ' + ref + (few ? ', on its own fewer days' : '') },
            el('span', { class: heatClass(d), text: d === null ? DASH : signed(d, 0) })));
        }
      });
      return row;
    });
    $('heat').replaceChildren(el('thead', {}, h1, h2), el('tbody', {}, ...body));
    $('sc-cap').textContent = 'RMSE difference from ' + ref + ' in %, all four parameters at day 1, 3, 5, 7 and 10. ' + regionLabel() + ', ' + pad2(S.run) +
      ' UTC runs, ' + b0.window_days + ' days. Blue: smaller error than ' + ref + '; red: larger.';
    const steps = [['b4', '≤ −20', '20 % or more smaller'], ['b3', '−10', '10 to 20 % smaller'], ['b2', '−5', '5 to 10 % smaller'], ['b1', '−2', '2 to 5 % smaller'],
      ['n', '0', 'within 2 %'], ['r1', '+2', '2 to 5 % larger'], ['r2', '+5', '5 to 10 % larger'], ['r3', '+10', '10 to 20 % larger'], ['r4', '≥ +20', '20 % or more larger']];
    $('heat-legend').replaceChildren(el('em', { text: 'Smaller error' }), ...steps.map(([c, t, d]) => el('span', { class: c, text: t, title: 'Error ' + d + ' than ' + ref })), el('em', { text: 'Larger error' }));
    $('heat-note').textContent = (anyFew ? 'Faded: fewer days so far, compared with ' + ref + ' on their own days only. ' : '') +
      'Dash: the model does not forecast this. Dot: no forecast that far ahead, or no scores yet.' + (b0.demo ? ' Not ranked yet.' : '');
  }

  /* ---------------------------------------------------------------- notes */

  function renderDetails(b) {
    const q = b.qc_rejected || {};
    $('qc').replaceChildren(...(isRain(param()) ? RAIN_QC : QC_LABELS).map(([k, t]) => el('tr', { title: k }, el('td', { text: t }), el('td', { class: 'num', text: fmtCount(q[k] || 0) }))));
    $('notes').replaceChildren(...(b.notes || []).map((t) => el('li', {}, t)));
  }

  /* ---------------------------------------------------------------- render */

  async function render() {
    syncControls();
    renderStatus();
    const my = ++token;
    $('board-msg').textContent = '';
    let b;
    try {
      b = await loadBoard(S.p);
    } catch (err) {
      if (my === token) showEmpty('Could not load this board: ' + err.message);
      return;
    }
    if (my !== token) return;
    if (!b) { showEmpty('No scores yet for this choice.'); return; }
    for (const id of SECTIONS) $(id).hidden = false;
    renderNotice(b);
    renderTable(b);
    renderPanels(b);
    renderDetails(b);
    return renderScorecard(my, b);
  }

  function showEmpty(text) {
    $('notice').hidden = true;
    $('board-msg').textContent = text;
    for (const id of SECTIONS) $(id).hidden = true;
    lastBoard = null;
    for (const id of ['qc', 'notes', 'absent', 'cases']) $(id).replaceChildren();
  }

  // The menu and skip links point at sections (#board, #scorecard). The address hash holds the filters, so
  // these links scroll and keep the hash; following the hash would reset every filter to its default.
  function jump(id, smooth) {
    const t = id && document.getElementById(id);
    if (!t || t.hidden) return false;
    const calm = !smooth || matchMedia('(prefers-reduced-motion: reduce)').matches;
    t.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
    if (!t.hasAttribute('tabindex')) t.setAttribute('tabindex', '-1');
    t.focus({ preventScroll: true });
    return true;
  }

  async function init() {
    const first = location.hash.slice(1);
    const section = first && !first.includes('=') ? first : '';
    try {
      M = await getJson('data/manifest.json', { cache: 'no-cache' });
    } catch (err) {
      $('updated').textContent = 'Could not load the data: ' + err.message;
      return;
    }
    readState();
    buildControls();
    writeState();
    window.addEventListener('hashchange', () => {
      if (!location.hash.includes('=')) { if (jump(location.hash.slice(1), true)) writeState(); return; }
      readState();
      render();
    });
    document.addEventListener('click', (e) => {
      const a = e.target.closest && e.target.closest('a[href^="#"]');
      if (a && jump(a.getAttribute('href').slice(1), true)) e.preventDefault();
    });
    let rt = 0;
    window.addEventListener('resize', () => {
      clearTimeout(rt);
      rt = setTimeout(() => { if (lastBoard && !$('lead-time').hidden) renderPanels(lastBoard); }, 150);
    });
    await render();
    if (section) jump(section, false);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
