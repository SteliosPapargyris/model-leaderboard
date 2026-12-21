/* Weather model leaderboard: the page script.
 * Reads data/manifest.json and the board files, the JSON contract in mlb/schema.py (dossier 7 and 8.4), and
 * draws the headline cards, the board table, the error-by-day small multiples and the scorecard as plain HTML
 * and hand-made SVG. No libraries, no network beyond data/. Data strings go into the page only as text
 * (textContent, text nodes), never as HTML. Under node, the pure helpers are exported for
 * tests/test_site_static.py. */
(function () {
  'use strict';

  const MINUS = '−';
  const DASH = '–';
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const METRICS = [
    { id: 'rmse', label: 'RMSE', long: 'Typical error, RMSE' },
    { id: 'mae', label: 'MAE', long: 'Average error, MAE' },
    { id: 'bias', label: 'Bias', long: 'Bias, forecast minus measured' },
  ];
  const SHORT = { t2m: 'Temperature', td2m: 'Dew point', wspd10: 'Wind', mslp: 'Pressure' };
  const ICONS = {
    t2m: 'M10 14V5a2 2 0 1 1 4 0v9a4 4 0 1 1-4 0zM12 17.5v-6',
    td2m: 'M12 3.5c3 4.2 5.5 7.1 5.5 10.2a5.5 5.5 0 0 1-11 0c0-3.1 2.5-6 5.5-10.2z',
    wspd10: 'M3 8.5h10.5a2.5 2.5 0 1 0-2.5-2.5M3 15.5h14.5a2.5 2.5 0 1 1-2.5 2.5M3 12h7',
    mslp: 'M4.5 17a8.5 8.5 0 1 1 15 0M12 13.5l3.5-4',
  };
  const KIND = { AI: 'AI', NWP: 'Physics-based' };
  const HORIZONS = [[24, 'Short range'], [120, 'Medium range'], [240, 'Long range']];
  const QC_LABELS = [
    ['availability', 'Station has under 90 % of its reports'], ['no_height', 'Station or model height unknown'],
    ['height', 'Model terrain 500 m or more off'], ['blacklist', 'Station on the blacklist'],
    ['supersaturation', 'Dew point above temperature'], ['spike', 'Sudden jump or stuck value'],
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

  /** Is the model in the board's like-for-like group at lead index i? Board files from before 22 Dec 2026
   *  have no in_sample: then the ranked models of a ranked board, or every model of an unranked one. */
  function inSample(b, m, i) {
    if (Array.isArray(m.in_sample)) return !!m.in_sample[i];
    return b.ranked ? !!m.ranked : true;
  }

  /** Models of the like-for-like group with an RMSE at lead index i, best first (rank, then RMSE). */
  function leadersAt(b, i) {
    const rows = [];
    for (const m of b.models) {
      const v = m.rmse[i];
      if (v === null || v === undefined || !inSample(b, m, i)) continue;
      rows.push({ id: m.model, score: v, rank: b.ranked && m.ranked ? m.rank[i] : null, skill: m.skill_pct[i] });
    }
    return orderRows(rows, 'rmse');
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

  const API = { niceStep, niceTicks, ySpan, fmtNum, fmtPct, fmtInterval, leadIndex, stepLead, leadLabel, dayLabel,
    orderRows, heatClass, ago, inSample, leadersAt, andList, parseHash, fmtRunDate, fmtUpdated };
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

  function icon(d) {
    const s = sv('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' });
    s.append(sv('path', { d, fill: 'none', stroke: 'currentColor', 'stroke-width': '1.8', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
    return s;
  }

  const $ = (id) => document.getElementById(id);

  /* ---------------------------------------------------------------- state */

  let M = null; // manifest
  const S = { p: null, r: null, run: null, lead: null, w: null, m: 'rmse', more: false };
  const boards = new Map();
  let token = 0;
  let lastBoard = null;

  const byId = (list, id) => list.find((x) => x.id === id);
  const model = (id) => byId(M.models, id) || { id, name: id, ic_tag: '', ic_verified: true, kind: '', producer: '' };
  const param = (id) => byId(M.params, id || S.p);
  const windowSpec = () => byId(M.windows, S.w);
  const metricSpec = () => byId(METRICS, S.m);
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
    S.lead = M.leads.includes(Number(h.lead)) ? Number(h.lead) : d.lead_h;
    S.w = byId(M.windows, h.w) ? h.w : d.window;
    S.m = byId(METRICS, h.m) ? h.m : param().rank_metric || 'rmse';
  }

  function writeState() {
    const q = new URLSearchParams({ p: S.p, r: S.r, run: S.run, lead: S.lead, w: S.w, m: S.m });
    history.replaceState(null, '', '#' + q.toString());
  }

  function set(changes) {
    Object.assign(S, changes);
    writeState();
    render();
  }

  /* ---------------------------------------------------------------- controls */

  function segButtons(box, items, pick) {
    box.replaceChildren(...items.map(([id, label, title]) =>
      el('button', { type: 'button', 'data-id': String(id), title, onclick: () => pick(id) }, label)));
    arrowKeys(box);
  }

  function buildControls() {
    $('params').replaceChildren(...M.params.map((p) => el('button', { type: 'button', 'data-id': p.id, title: p.label,
      onclick: () => set({ p: p.id }) }, icon(ICONS[p.id] || ICONS.t2m), shortParam(p))));
    arrowKeys($('params'));
    segButtons($('regions'), M.regions.map((r) => [r.id, r.label, r.rule]), (id) => set({ r: id }));
    segButtons($('run'), M.run_hours.map((h) => [h, pad2(h) + ' UTC', 'Model runs that start at ' + pad2(h) + ' UTC']), (h) => set({ run: h }));
    segButtons($('window'), M.windows.map((w) => [w.id, w.days + ' days', w.label + (w.ranked ? '' : ', never ranked')]), (id) => set({ w: id }));
    segButtons($('metric'), METRICS.map((m) => [m.id, m.label, m.long]), (id) => set({ m: id }));
    segButtons($('chips'), M.headline_leads.map((h) => [h, dayLabel(h), leadLabel(h)]), (h) => set({ lead: h }));
    $('lead-prev').addEventListener('click', () => set({ lead: stepLead(M.leads, S.lead, -1) }));
    $('lead-next').addEventListener('click', () => set({ lead: stepLead(M.leads, S.lead, 1) }));
    const more = $('more-opts');
    const showOpts = (open) => { $('opts').hidden = !open; more.setAttribute('aria-expanded', String(open)); };
    more.addEventListener('click', () => showOpts($('opts').hidden));
    const d = M.default;
    showOpts(S.run !== d.run_hour || S.w !== d.window || S.m !== (param().rank_metric || 'rmse'));
    $('cols').addEventListener('click', () => { S.more = !S.more; render(); });
    $('theme').addEventListener('click', toggleTheme);
    const st = $('stations-link');
    if (M.stations_file) st.setAttribute('href', 'data/' + M.stations_file);
    else st.hidden = true;
    $('method-v').textContent = M.method_version;
  }

  /** Left and right arrows move between the buttons of a group. */
  function arrowKeys(group) {
    group.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      const bs = Array.from(group.querySelectorAll('button'));
      const i = bs.indexOf(document.activeElement);
      if (i < 0) return;
      const j = (i + (e.key === 'ArrowRight' ? 1 : -1) + bs.length) % bs.length;
      bs[j].focus();
      bs[j].click();
      e.preventDefault();
    });
  }

  function toggleTheme() {
    const root = document.documentElement;
    const cur = root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    root.dataset.theme = cur === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('mlb-theme', root.dataset.theme); } catch (e) { /* private mode */ }
  }

  function press(box, id) { for (const b of box.children) b.setAttribute('aria-pressed', String(b.dataset.id === String(id))); }

  function syncControls() {
    press($('params'), S.p);
    press($('regions'), S.r);
    press($('run'), S.run);
    press($('window'), S.w);
    press($('metric'), S.m);
    press($('chips'), S.lead);
    $('lead-out').textContent = leadLabel(S.lead);
    $('lead-prev').disabled = S.lead === M.leads[0];
    $('lead-next').disabled = S.lead === M.leads[M.leads.length - 1];
    $('cols').setAttribute('aria-pressed', String(S.more));
    $('cols').textContent = S.more ? 'Fewer columns' : 'More columns';
    $('table').classList.toggle('more', S.more);
  }

  /* ---------------------------------------------------------------- hero and status */

  function renderHero(b) {
    $('updated').textContent = 'Live · updated ' + ago(M.generated_at, Date.now()) + ', ' + fmtUpdated(M.generated_at);
    const ai = M.models.filter((m) => m.kind === 'AI').length;
    const stats = [
      [String(M.models.length), 'models: ' + ai + ' AI, ' + (M.models.length - ai) + ' physics-based'],
      [String(M.params.length), 'weather parameters'],
      [String(M.regions.length), 'regions: ' + M.regions.map((r) => r.label).join(', ')],
      [b && b.first_run ? fmtDay(b.first_run) : DASH, 'first day scored'],
    ];
    $('stats').replaceChildren(...stats.map(([v, t]) => el('li', {}, el('b', { text: v }), el('span', { text: t }))));
  }

  function renderStatus() {
    const st = M.latest_runs.find((x) => parseUtc(x.run_init).getUTCHours() === S.run);
    if (!st) { $('status').textContent = 'No ' + pad2(S.run) + ' UTC run yet.'; return; }
    const waiting = st.models_expected.filter((m) => !st.models_in.includes(m)).map((m) => model(m).name);
    $('status').textContent = 'Latest run: ' + fmtRunDate(st.run_init) + ', ' + st.models_in.length +
      ' of ' + st.models_expected.length + ' models in' + (waiting.length ? '; waiting for ' + waiting.join(', ') : '') + '.';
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

  /* ---------------------------------------------------------------- banner and cards */

  const isRanked = (b) => b.ranked && b.models.some((m) => m.ranked);

  function renderBanner(b) {
    let head = '';
    let text = '';
    const tail = ' The numbers compare like with like, but small differences may not be real.';
    if (b.demo) {
      head = 'Preview';
      text = (b.runs_in_window || 0) >= b.window_days
        ? 'Long forecast days are still filling up, so the models are not ranked yet.' + tail
        : 'This ' + b.window_days + '-day period holds ' + (b.runs_in_window || 0) + ' of ' + b.window_days +
          ' days so far, so the models are not ranked yet.' + tail;
    } else if (!windowSpec().ranked) {
      head = 'Recent form';
      text = 'The last ' + b.window_days + ' days only: too short to rank honestly, so the order is for a quick look.';
    } else if (b.ranked && !isRanked(b)) {
      head = 'Not ranked';
      text = 'No model yet has 90 % of its runs in this period.';
    }
    $('banner').hidden = !head;
    $('banner').replaceChildren(...(head ? [el('span', { class: 'pill warn', text: head }), el('span', { text })] : []));
  }

  function renderCards(b) {
    const ranked = isRanked(b);
    const tag = ranked ? 'Ranked' : b.demo ? 'Preview' : 'Not ranked';
    const out = HORIZONS.map(([h, name]) => {
      const i = leadIndex(b.leads, h);
      const top = i < 0 ? [] : leadersAt(b, i);
      const head = el('div', { class: 'top' }, el('span', { text: name + ' · ' + dayLabel(h) }), el('span', { class: 'pill', text: tag }));
      const card = (...kids) => el('button', { type: 'button', class: 'lcard', 'aria-pressed': String(S.lead === h),
        title: 'Show ' + dayLabel(h).toLowerCase() + ' in the table', onclick: () => set({ lead: h }) }, head, ...kids);
      if (!top.length) return card(el('div', { class: 'who', text: 'No scores yet' }), el('div', { class: 'what', text: 'Nothing to compare at ' + dayLabel(h).toLowerCase() + ' in this period.' }));
      const first = top[0];
      const tied = ranked ? top.filter((r) => r.rank === '1=') : [];
      const md = model(first.id);
      const label = ranked ? (tied.length ? 'Shared first place' : 'Rank 1')
        : windowSpec().ranked ? 'Lowest error so far' : 'Lowest error, last ' + b.window_days + ' days';
      const isRef = first.id === b.reference_model;
      const diff = isRef ? 'reference model' : first.skill === null || first.skill === undefined ? '' : fmtPct(-first.skill) + ' vs ' + refName(b);
      const rest = top.filter((r) => r !== first && !tied.includes(r)).slice(0, 2);
      return card(
        el('div', { class: 'who' }, el('span', { class: 'dot ' + kindClass(first.id) }), md.name + (tied.length ? ' and ' + tied.map((r) => model(r.id).name).join(', ') : '')),
        el('div', { class: 'what', text: label + ' · ' + (KIND[md.kind] || md.kind) + ', ' + md.producer }),
        el('div', { class: 'num' }, el('b', { text: fmtNum(first.score, 2) + ' ' + b.unit }), el('span', { class: 'what', text: 'typical error' }),
          diff ? el('span', { class: 'chip ' + (isRef ? 'n' : heatClass(-first.skill)), text: diff }) : null),
        el('div', { class: 'next', text: rest.length ? 'Next: ' + rest.map((r) => model(r.id).name + ' ' + fmtNum(r.score, 2)).join(' · ') : 'No other model in the comparison' }));
    });
    $('cards').replaceChildren(...out);
  }

  /* ---------------------------------------------------------------- board table */

  function metaText(md) {
    const ic = md.ic_tag === 'own' ? 'own analysis' : md.ic_tag ? 'starts from ' + md.ic_tag + (md.ic_verified ? '' : ', unconfirmed') : '';
    return [KIND[md.kind] || md.kind, md.producer, ic].filter(Boolean).join(' · ');
  }

  function bar(v, max, k, div) {
    const track = el('span', { class: 'track' + (div ? ' div' : '') });
    if (v !== null && v !== undefined && max > 0) {
      const w = Math.min(100, 100 * Math.abs(v) / max);
      const i = el('i', { class: k === 'ai' ? 'ai' : '' });
      i.style.width = (div ? w / 2 : w) + '%';
      i.style.left = div ? (v < 0 ? 50 - w / 2 : 50) + '%' : '0';
      track.append(i);
    }
    return el('div', { class: 'bar' }, track, el('b', { text: div ? signed(v, 2) : fmtNum(v, 2) }));
  }

  function vsCell(m, b, i) {
    if (m.model === b.reference_model) return el('td', { class: 'num' }, el('span', { class: 'ref-chip', text: 'reference' }));
    const s = m.skill_pct[i];
    if (s === null || s === undefined) return el('td', { class: 'num' }, DASH);
    const d = -s;
    // skill = 100 (1 - score / ref); the difference in score is its negative, the interval flips.
    const iv = fmtInterval(m.skill_hi[i] === null ? null : -m.skill_hi[i], m.skill_lo[i] === null ? null : -m.skill_lo[i]);
    return el('td', { class: 'num', title: (d < 0 ? 'Smaller' : 'Larger') + ' ' + b.rank_metric.toUpperCase() + ' than ' + refName(b) + (iv ? '; 95 % interval ' + iv : '') },
      el('span', { class: 'chip ' + heatClass(d), text: fmtPct(d) }), iv ? el('span', { class: 'ci', text: iv }) : null);
  }

  function renderTable(b) {
    const i = leadIndex(b.leads, S.lead);
    const p = param();
    const ranked = isRanked(b);
    const met = S.m;
    $('board-cap').textContent = p.label + ' · ' + dayLabel(S.lead) + (S.lead % 24 ? '' : ', ' + S.lead + ' h ahead');
    $('board-sub').textContent = regionLabel() + ' · ' + pad2(S.run) + ' UTC runs · last ' + b.window_days + ' days · ' +
      (ranked ? 'ranked on ' + b.rank_metric.toUpperCase() : b.demo ? 'preview, not ranked yet' : 'not ranked');

    const has = (m) => m.rmse[i] !== null && m.rmse[i] !== undefined;
    const present = b.models.filter(has);
    const rows = (list) => orderRows(list.map((m) => ({ m, rank: ranked && m.ranked ? m.rank[i] : null, score: m[met][i] })), met).map((r) => r.m);
    const group = rows(present.filter((m) => inSample(b, m, i)));
    const few = rows(present.filter((m) => !inSample(b, m, i)));
    const scale = Math.max(0, ...present.map((m) => Math.abs(m[met][i] || 0)));
    const extra = [];
    if (met !== 'rmse') extra.push(['rmse', 'RMSE', b.unit]);
    if (met !== 'mae') extra.push(['mae', 'MAE', b.unit]);
    if (p.shown.includes('activity')) extra.push(['activity', 'Activity', 'sd f / sd o']);
    if (p.shown.includes('large_err_share') && p.large_error !== null) extra.push(['large_err_share', 'Errors > ' + p.large_error + ' ' + b.unit, 'share']);

    const th = (t, sub, cls) => el('th', { scope: 'col', class: cls || null }, t, sub ? el('span', { class: 'ci', text: sub }) : null);
    const head = [];
    if (ranked) head.push(th('#'));
    head.push(th('Model'), th(metricSpec().long, b.unit, 'num'), th('vs ' + refName(b), '% ' + b.rank_metric.toUpperCase(), 'num'));
    if (met !== 'bias') head.push(th('Bias', b.unit, 'num opt'));
    head.push(th('Days', 'in period', 'num opt'));
    if (S.more) for (const [, t, u] of extra) head.push(th(t, u, 'num'));
    $('thead').replaceChildren(el('tr', {}, ...head));
    const ncol = head.length;

    const tr = (m, isFew) => {
      const md = model(m.model);
      const k = kindClass(m.model);
      const tds = [];
      if (ranked) tds.push(el('td', {}, m.rank[i] ? el('span', { class: 'rank' + (rankKey(m.rank[i]) < 2 ? ' top' : ''), text: m.rank[i] }) : DASH));
      tds.push(el('th', { scope: 'row' }, el('span', { class: 'mname' }, el('span', { class: 'dot ' + k }), md.name,
        isFew ? el('span', { class: 'tag', text: ranked ? 'below the line' : 'fewer days' }) : null), el('span', { class: 'mmeta', text: metaText(md) })));
      tds.push(el('td', { class: 'barcell' }, bar(m[met][i], scale, k, met === 'bias')));
      tds.push(vsCell(m, b, i));
      if (met !== 'bias') tds.push(el('td', { class: 'num opt' }, signed(m.bias[i], 2)));
      tds.push(el('td', { class: 'num opt' }, m.runs[i] + ' of ' + b.runs_expected[i],
        m.version_break ? el('a', { class: 'ci', href: 'methodology.html#breaks', title: 'A version change falls inside this period' }, 'new version') : null));
      if (S.more) {
        for (const [id] of extra) {
          const v = m[id][i];
          tds.push(el('td', { class: 'num' }, id === 'large_err_share' ? (v === null ? DASH : fmtNum(100 * v, 1) + ' %') : fmtNum(v, 2)));
        }
      }
      return el('tr', { class: isFew ? 'few' : null }, ...tds);
    };
    const groupRow = (text) => el('tr', { class: 'group' }, el('td', { colspan: String(ncol), text }));
    const body = [];
    if (few.length && group.length) body.push(groupRow(ranked ? 'Ranked: scored on the same stations, days and hours' : 'Compared like with like: the same stations, days and hours'));
    for (const m of group) body.push(tr(m, false));
    if (few.length) {
      body.push(groupRow(ranked ? 'Below the line: under 90 % of runs in this period, not ranked'
        : 'Fewer days so far: each scored on its own days, not comparable with the models above'));
      for (const m of few) body.push(tr(m, true));
    }
    $('tbody').replaceChildren(...body);

    const absent = b.models.filter((m) => !has(m));
    const ends = [];
    const none = [];
    for (const m of absent) {
      const top = (model(m.model).max_lead_h || {})[pad2(S.run)];
      if (top && S.lead > top) ends.push(model(m.model).name + ' ends at day ' + Math.round(top / 24 * 10) / 10);
      else none.push(model(m.model).name);
    }
    const parts = [];
    if (ends.length) parts.push('No forecast this far ahead: ' + ends.join('; ') + '.');
    if (none.length) parts.push('No scored days yet at ' + dayLabel(S.lead).toLowerCase() + ': ' + none.join(', ') + '.');
    const notFc = M.models.filter((md) => !(md.params || []).includes(p.id)).map((md) => md.name);
    if (notFc.length) parts.push(andList(notFc) + (notFc.length > 1 ? ' do' : ' does') + ' not forecast ' + p.label.toLowerCase() + '.');
    $('absent').textContent = parts.join(' ');
    $('cases').textContent = (group.length ? 'Every model in the comparison is scored on the same ' + fmtCount(b.cases[i]) + ' station checks at ' + dayLabel(S.lead).toLowerCase() + '. ' : '') +
      'Runs from ' + fmtDay(b.first_run) + ' to ' + fmtDay(b.last_run) + '; the newest ' + b.provisional_runs[i] + ' days can still change as late reports come in.';
  }

  /* ---------------------------------------------------------------- small multiples */

  // Panel size in real pixels, measured from the grid cell, so text stays at its CSS size.
  let W = 260, H = 150;
  const PL = 32, PR = 12, PT = 30, PB = 22;

  function measurePanels() {
    const probe = el('div', { class: 'panel' });
    $('panels').replaceChildren(probe);
    W = Math.max(150, Math.floor(probe.clientWidth || 260));
    H = Math.round(Math.min(180, Math.max(130, W * 0.6)));
  }

  function renderPanels(b) {
    lastBoard = b;
    measurePanels();
    const i = leadIndex(b.leads, S.lead);
    const metric = S.m;
    const lines = b.models.map((m) => m[metric]);
    const [y0, y1] = ySpan(lines, metric);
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
    $('sm-cap').textContent = metricSpec().long + ' of ' + param().label.toLowerCase() + ', in ' + b.unit + ', from day 0.25 to day 10 · ' +
      regionLabel() + ' · ' + pad2(S.run) + ' UTC runs · last ' + b.window_days + ' days. Grey lines: the other models. Dashed line: ' +
      dayLabel(S.lead).toLowerCase() + '. Click a panel to pick a day.';

    const rows = orderRows(b.models.map((m) => ({ m, rank: inSample(b, m, i) ? 0 : 1, score: m[metric][i] })), metric);
    const paths = new Map(b.models.map((m) => [m.model, path(m[metric])]));
    const out = [];
    for (const r of rows) {
      const m = r.m;
      const md = model(m.model);
      const k = kindClass(m.model);
      const vals = m[metric];
      const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img' });
      const t = sv('title', {});
      t.textContent = md.name + ', ' + metricSpec().label + ' at ' + leadLabel(S.lead) + ': ' + fmtNum(vals[i], 2) + ' ' + b.unit;
      svg.append(t);
      for (const v of yt) {
        svg.append(sv('line', { x1: PL, x2: W - PR, y1: y(v), y2: y(v), class: v === 0 && metric === 'bias' ? 'zero' : 'grid' }));
        const lab = sv('text', { x: PL - 5, y: y(v) + 3.5, class: 'tick', 'text-anchor': 'end' });
        lab.textContent = fmtNum(v, Math.max(0, -Math.floor(Math.log10(niceStep(y1 - y0, 4)) + 1e-9)));
        svg.append(lab);
      }
      for (const h of [24, 120, 240]) {
        const lab = sv('text', { x: x(h), y: H - 6, class: 'tick', 'text-anchor': h === 240 ? 'end' : 'middle' });
        lab.textContent = 'day ' + h / 24;
        svg.append(lab);
      }
      for (const [id, d] of paths) if (id !== m.model && d) svg.append(sv('path', { d, class: 'ctx' }));
      svg.append(sv('line', { x1: x(S.lead), x2: x(S.lead), y1: PT - 4, y2: H - PB, class: 'event' }));
      const own = paths.get(m.model);
      if (own) svg.append(sv('path', { d: own, class: 'series ' + k }));
      if (vals[i] !== null && vals[i] !== undefined) svg.append(sv('circle', { cx: x(S.lead), cy: y(Math.max(y0, Math.min(y1, vals[i]))), r: 4, class: 'pt ' + k }));
      const name = sv('text', { x: 10, y: 19, class: 'name' });
      name.textContent = md.name;
      const num = sv('text', { x: W - PR, y: 19, class: 'val', 'text-anchor': 'end' });
      num.textContent = fmtNum(vals[i], 2);
      svg.append(name, num, sv('rect', { x: PL, y: 0, width: W - PL - PR, height: H, class: 'hit' }));
      hover(svg, b, vals, md.name, x);
      const few = vals[i] !== null && vals[i] !== undefined && !inSample(b, m, i);
      out.push(el('div', { class: few ? 'panel few' : 'panel' }, svg));
    }
    $('panels').replaceChildren(...out);
    // A long name on a narrow panel: shrink it until it clears the number.
    for (const svg of $('panels').querySelectorAll('svg')) {
      const name = svg.querySelector('text.name');
      const num = svg.querySelector('text.val');
      let size = 13;
      while (size > 9 && name.getComputedTextLength() > W - PR - 10 - num.getComputedTextLength() - 8) {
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

  function hover(svg, b, vals, name, x) {
    const tip = $('tip');
    svg.addEventListener('pointermove', (ev) => {
      const h = leadAt(svg, ev, b.leads, x);
      tip.textContent = name + ', ' + leadLabel(h) + ': ' + fmtNum(vals[leadIndex(b.leads, h)], 2) + ' ' + b.unit;
      tip.hidden = false;
      const tw = tip.offsetWidth;
      const left = Math.min(window.innerWidth - tw - 8, Math.max(8, ev.clientX + 12));
      tip.style.left = left + window.scrollX + 'px';
      tip.style.top = ev.clientY + window.scrollY - 36 + 'px';
    });
    svg.addEventListener('pointerleave', () => { tip.hidden = true; });
    svg.addEventListener('click', (ev) => { tip.hidden = true; set({ lead: leadAt(svg, ev, b.leads, x) }); });
  }

  /* ---------------------------------------------------------------- scorecard */

  async function renderScorecard(my, b0) {
    const list = await Promise.all(M.params.map((p) => loadBoard(p.id).catch(() => null)));
    if (my !== token) return;
    const days = M.headline_leads;
    const ref = refName(b0);
    const h1 = el('tr', {}, el('th', { rowspan: '2', scope: 'col', class: 'mcol' }, 'Model'));
    const h2 = el('tr', {});
    M.params.forEach((p, k) => {
      if (k) h1.append(el('th', { class: 'gap', rowspan: '2' }));
      h1.append(el('th', { colspan: String(days.length), scope: 'colgroup', title: p.label }, shortParam(p)));
      for (const h of days) h2.append(el('th', { scope: 'col' }, dayLabel(h)));
    });
    let anyFew = false;
    const body = M.models.map((md) => {
      const row = el('tr', {}, el('th', { scope: 'row' }, el('span', { class: 'dot ' + kindClass(md.id) }), md.name));
      list.forEach((b, k) => {
        if (k) row.append(el('td', { class: 'gap' }));
        const p = M.params[k];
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
    $('sc-cap').textContent = 'Error (RMSE) against ' + ref + ', in %, at day 1, 3, 5, 7 and 10 · ' + regionLabel() + ' · ' + pad2(S.run) +
      ' UTC runs · last ' + b0.window_days + ' days. Blue: smaller error than ' + ref + '. Red: larger.';
    const steps = [['b4', '≤ −20', '20 % or more smaller'], ['b3', '−10', '10 to 20 % smaller'], ['b2', '−5', '5 to 10 % smaller'], ['b1', '−2', '2 to 5 % smaller'],
      ['n', '0', 'within 2 %'], ['r1', '+2', '2 to 5 % larger'], ['r2', '+5', '5 to 10 % larger'], ['r3', '+10', '10 to 20 % larger'], ['r4', '≥ +20', '20 % or more larger']];
    $('heat-legend').replaceChildren(el('em', { text: 'Smaller error' }), ...steps.map(([c, t, d]) => el('span', { class: c, text: t, title: 'Error ' + d + ' than ' + ref })), el('em', { text: 'Larger error' }));
    $('heat-note').textContent = (anyFew ? 'Faded: fewer days so far, compared with ' + ref + ' on their own days only. ' : '') +
      'A dash: the model does not forecast this. A dot: no forecast that far ahead, or no scores yet.' + (b0.demo ? ' Preview: not ranked yet.' : '');
  }

  /* ---------------------------------------------------------------- details */

  function renderDetails(b) {
    const q = b.qc_rejected || {};
    $('qc').replaceChildren(...QC_LABELS.map(([k, t]) => el('div', { title: k }, el('span', { text: t }), el('b', { text: fmtCount(q[k] || 0) }))));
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
    renderHero(b);
    if (!b) { showEmpty('No scores yet for this choice.'); return; }
    for (const id of ['board', 'leaders', 'growth', 'scorecard']) $(id).hidden = false;
    renderBanner(b);
    renderCards(b);
    renderTable(b);
    renderPanels(b);
    renderDetails(b);
    return renderScorecard(my, b);
  }

  function showEmpty(text) {
    $('banner').hidden = true;
    $('board-msg').textContent = text;
    for (const id of ['board', 'leaders', 'growth', 'scorecard']) $(id).hidden = true;
    lastBoard = null;
    for (const id of ['qc', 'notes', 'absent', 'cases']) $(id).replaceChildren();
  }

  // The menu and skip links point at sections (#board, #scorecard). The address hash holds the filters, so
  // these links scroll and keep the hash; following the hash would reset every filter to its default.
  function jump(id, smooth) {
    const t = id && document.getElementById(id);
    if (!t || t.hidden) return false;
    const bar = document.querySelector('.filters');
    const off = bar && getComputedStyle(bar).position === 'sticky' ? bar.offsetHeight : 0;
    const calm = !smooth || matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollTo({ top: t.getBoundingClientRect().top + window.scrollY - off - 12, behavior: calm ? 'auto' : 'smooth' });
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
      rt = setTimeout(() => { if (lastBoard && !$('growth').hidden) renderPanels(lastBoard); }, 150);
    });
    await render();
    if (section) jump(section, false);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
