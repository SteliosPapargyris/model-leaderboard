/* Weather model leaderboard: the page script.
 * Reads data/manifest.json and one board file per (parameter, region, run hour, window), the JSON
 * contract in mlb/schema.py (dossier 7 and 8.4). Draws the board table and the score-against-lead
 * small multiples (dossier 7.3, 7.4) as hand-made SVG. No libraries, no network beyond data/.
 * Data strings go into the page only as text (textContent, text nodes), never as HTML.
 * Under node, the pure helpers are exported for tests/test_site_static.py. */
(function () {
  'use strict';

  const MINUS = '−';
  const DASH = '–';
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const METRICS = [
    { id: 'rmse', label: 'RMSE', long: 'RMSE' },
    { id: 'mae', label: 'MAE', long: 'MAE' },
    { id: 'bias', label: 'Bias', long: 'Bias, forecast minus observed,' },
  ];
  // Phase 2 parameters, shown greyed out (dossier 7.2).
  const LATER_PARAMS = ['Precipitation, phase 2', 'Total cloud, phase 2'];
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

  function fmtCount(n) { return n === null || n === undefined ? DASH : Number(n).toLocaleString('en-GB'); }

  const API = { niceStep, niceTicks, ySpan, fmtNum, fmtPct, fmtInterval, leadIndex, stepLead, leadLabel,
    orderRows, parseHash, fmtRunDate, fmtUpdated };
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
  const boards = new Map();
  let token = 0;

  const byId = (list, id) => list.find((x) => x.id === id);
  const model = (id) => byId(M.models, id) || { id, name: id, ic_tag: '', ic_verified: true, kind: '' };
  const param = () => byId(M.params, S.p);
  const windowSpec = () => byId(M.windows, S.w);
  const metricSpec = () => byId(METRICS, S.m);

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

  function buildControls() {
    const ps = $('param');
    ps.replaceChildren();
    for (const p of M.params) ps.append(el('option', { value: p.id, text: p.label }));
    for (const t of LATER_PARAMS) ps.append(el('option', { disabled: true, text: t }));
    ps.addEventListener('change', () => set({ p: ps.value }));

    const ws = $('window');
    ws.replaceChildren();
    for (const w of M.windows) ws.append(el('option', { value: w.id, text: w.label + (w.ranked ? '' : ', not ranked') }));
    ws.addEventListener('change', () => set({ w: ws.value }));

    const ms = $('metric');
    ms.replaceChildren();
    for (const m of METRICS) ms.append(el('option', { value: m.id, text: m.label }));
    ms.addEventListener('change', () => set({ m: ms.value }));

    const rg = $('regions');
    rg.replaceChildren();
    for (const r of M.regions) rg.append(el('button', { type: 'button', 'data-id': r.id, title: r.rule, onclick: () => set({ r: r.id }) }, r.label));
    arrowKeys(rg);

    const run = $('run');
    run.replaceChildren();
    for (const h of M.run_hours) run.append(el('button', { type: 'button', 'data-id': String(h), onclick: () => set({ run: h }) }, pad2(h) + ' UTC'));
    arrowKeys(run);

    $('lead-prev').addEventListener('click', () => set({ lead: stepLead(M.leads, S.lead, -1) }));
    $('lead-next').addEventListener('click', () => set({ lead: stepLead(M.leads, S.lead, 1) }));
    const chips = $('chips');
    chips.replaceChildren();
    for (const h of M.headline_leads) chips.append(el('button', { type: 'button', 'data-id': String(h), 'aria-label': leadLabel(h), onclick: () => set({ lead: h }) }, 'Day ' + h / 24));

    const st = $('stations-link');
    if (M.stations_file) st.setAttribute('href', 'data/' + M.stations_file);
    else st.hidden = true;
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

  function syncControls() {
    $('param').value = S.p;
    $('window').value = S.w;
    $('metric').value = S.m;
    for (const b of $('regions').children) b.setAttribute('aria-pressed', String(b.dataset.id === S.r));
    for (const b of $('run').children) b.setAttribute('aria-pressed', String(Number(b.dataset.id) === S.run));
    for (const b of $('chips').children) b.setAttribute('aria-pressed', String(Number(b.dataset.id) === S.lead));
    $('lead-out').textContent = leadLabel(S.lead);
    $('lead-prev').disabled = S.lead === M.leads[0];
    $('lead-next').disabled = S.lead === M.leads[M.leads.length - 1];
    $('lead-prev').setAttribute('aria-label', 'Lead 6 h earlier');
    $('lead-next').setAttribute('aria-label', 'Lead 6 h later');
  }

  function renderStatus() {
    const st = M.latest_runs.find((x) => parseUtc(x.run_init).getUTCHours() === S.run);
    const parts = [];
    if (st) {
      const waiting = st.models_expected.filter((m) => !st.models_in.includes(m)).map((m) => model(m).name);
      parts.push('Runs in: ' + st.models_in.length + ' of ' + st.models_expected.length + ' for ' + fmtRunDate(st.run_init) +
        (waiting.length ? ' (waiting: ' + waiting.join(', ') + ')' : ''));
    } else {
      parts.push('Runs in: no ' + pad2(S.run) + ' UTC run yet');
    }
    parts.push('Updated ' + fmtUpdated(M.generated_at));
    $('status').textContent = parts.join(' · ');
  }

  /* ---------------------------------------------------------------- data */

  async function getJson(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
    return r.json();
  }

  const findBoard = () => M.boards.find((b) => b.param === S.p && b.region === S.r && b.run_hour === S.run && b.window === S.w);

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

  async function loadBoard() {
    const e = findBoard();
    if (!e) return null;
    try {
      return await fetchBoard(e.file);
    } catch (err) {
      if (!/HTTP 404$/.test(err.message)) throw err;
      M = await getJson('data/manifest.json', { cache: 'no-cache' });
      const e2 = findBoard();
      if (!e2) return null;
      return fetchBoard(e2.file);
    }
  }

  /* ---------------------------------------------------------------- board table */

  function unitOf(b) { return b.unit; }

  function columns(b) {
    const p = param();
    const cols = [{ id: S.m, head: metricSpec().label, sub: unitOf(b) }];
    cols.push({ id: 'diff', head: (b.rank_metric || 'rmse').toUpperCase() + ' vs ' + model(b.reference_model).name, sub: '% and 95 % interval' });
    if (S.m !== 'bias') cols.push({ id: 'bias', head: 'Bias', sub: unitOf(b) });
    if (S.m !== 'mae') cols.push({ id: 'mae', head: 'MAE', sub: unitOf(b) });
    if (S.m !== 'rmse') cols.push({ id: 'rmse', head: 'RMSE', sub: unitOf(b) });
    if (p.shown.includes('activity')) cols.push({ id: 'activity', head: 'Activity', sub: 'sd f / sd o' });
    if (p.shown.includes('large_err_share') && p.large_error !== null) {
      cols.push({ id: 'large_err_share', head: 'Errors > ' + p.large_error + ' ' + unitOf(b), sub: 'share' });
    }
    cols.push({ id: 'runs', head: 'Runs', sub: 'in window' });
    cols.push({ id: 'ic', head: 'Starts from', sub: 'analysis' });
    return cols;
  }

  function cell(col, m, i, b) {
    const nd = { rmse: 2, mae: 2, bias: 2, activity: 2 };
    if (col.id in nd) return el('td', { class: 'num' }, fmtNum(m[col.id][i], nd[col.id]));
    if (col.id === 'large_err_share') {
      const v = m.large_err_share[i];
      return el('td', { class: 'num' }, v === null ? DASH : fmtNum(100 * v, 1) + ' %');
    }
    if (col.id === 'diff') {
      if (m.model === b.reference_model) return el('td', { class: 'num ref' }, 'reference');
      const s = m.skill_pct[i];
      // skill = 100 (1 - score / ref); the difference in score is its negative, the interval flips.
      const d = s === null ? null : -s;
      const lo = m.skill_hi[i] === null ? null : -m.skill_hi[i];
      const hi = m.skill_lo[i] === null ? null : -m.skill_lo[i];
      return el('td', { class: 'num' }, fmtPct(d), el('span', { class: 'ci' }, fmtInterval(lo, hi)));
    }
    if (col.id === 'runs') {
      return el('td', { class: 'num' }, m.runs[i] + '/' + b.runs_expected[i],
        m.version_break ? el('a', { class: 'badge', href: 'methodology.html#breaks', title: 'A version change falls inside this window' }, 'new version') : null);
    }
    if (col.id === 'ic') {
      const md = model(m.model);
      return el('td', {}, md.ic_tag || DASH, md.ic_verified ? null : el('span', { class: 'muted' }, ', unconfirmed'));
    }
    return el('td', {}, DASH);
  }

  function row(cols, m, i, b, rankText) {
    const md = model(m.model);
    return el('tr', {},
      el('td', { class: 'rank' }, rankText),
      el('th', { scope: 'row', class: 'model' }, md.name, el('span', { class: 'kind' }, md.kind)),
      ...cols.map((c) => cell(c, m, i, b)));
  }

  function groupRow(n, text) {
    return el('tr', { class: 'group' }, el('th', { colspan: String(n), scope: 'rowgroup' }, text));
  }

  function renderTable(b) {
    const i = leadIndex(b.leads, S.lead);
    const cols = columns(b);
    const ncol = cols.length + 2;
    const anyRanked = b.models.some((m) => m.ranked);
    // A 7-day window is never ranked by design; "too few runs" is only true of a ranked window
    // (review C7). A ranked window with no model over the line says so (review C2).
    const why = b.demo ? '; demo, not ranked'
      : (b.ranked && anyRanked) ? '; ranked on ' + b.rank_metric.toUpperCase()
      : !windowSpec().ranked ? '; recent form, not ranked'
      : b.ranked ? '; not ranked: no model has 90 % of its runs in this window'
      : '; shown, not ranked: too few runs to rank';
    $('board-cap').textContent = param().label + ', ' + regionLabel() + ', ' + pad2(S.run) + ' UTC runs, ' +
      leadLabel(S.lead) + ', ' + windowSpec().label + why;

    const head = el('tr', {}, el('th', { scope: 'col' }, 'Rank'), el('th', { scope: 'col' }, 'Model'),
      ...cols.map((c) => el('th', { scope: 'col', class: c.id === 'ic' ? '' : 'num' }, c.head, el('span', { class: 'sub' }, c.sub))));
    $('board-head').replaceChildren(head);

    const has = (m) => m[S.m][i] !== null || m.rmse[i] !== null;
    const rows = b.models.map((m) => ({ m, id: m.model, rank: m.rank[i], score: m[S.m][i] }));
    const present = rows.filter((r) => has(r.m));
    const ranked = orderRows(present.filter((r) => r.m.ranked && r.rank !== null), S.m);
    const below = orderRows(present.filter((r) => !(r.m.ranked && r.rank !== null)), S.m);
    const absent = rows.filter((r) => !has(r.m));

    const isRanked = b.ranked && anyRanked;
    const top = $('board-ranked');
    top.replaceChildren(...(isRanked ? ranked : below).map((r) => row(cols, r.m, i, b, isRanked ? r.rank : DASH)));

    const low = $('board-below');
    low.replaceChildren();
    if (isRanked && below.length) {
      low.append(groupRow(ncol, 'Below the line: under 90 % of runs, not ranked'));
      for (const r of below) low.append(row(cols, r.m, i, b, DASH));
    }
    if (absent.length) {
      const ends = [], none = [];
      for (const r of absent) {
        const top = (model(r.id).max_lead_h || {})[pad2(S.run)];
        if (top && S.lead > top) ends.push(model(r.id).name + ', which ends at +' + top + ' h');
        else none.push(model(r.id).name);
      }
      const parts = [];
      if (ends.length) parts.push('No forecast at ' + leadLabel(S.lead) + ': ' + ends.join('; ') + '.');
      if (none.length) parts.push('No scored runs at ' + leadLabel(S.lead) + ' in this window: ' + none.join(', ') + '.');
      $('absent').textContent = parts.join(' ');
    } else {
      $('absent').textContent = '';
    }

    $('cases').textContent = 'Cases: ' + fmtCount(b.cases[i]) + ' station-times at ' + leadLabel(S.lead) +
      (isRanked ? ', the same for every ranked model' : '') + '. Runs ' + fmtDay(b.first_run) + ' to ' + fmtDay(b.last_run) +
      '; the newest ' + b.provisional_runs[i] + ' are provisional and can still change.';
    const qc = Object.entries(b.qc_rejected || {}).map(([k, v]) => k + ' ' + fmtCount(v));
    $('qc').replaceChildren('Rejected by QC in the window, all leads: ' + (qc.length ? qc.join(', ') : 'none') + '. ',
      el('a', { href: 'methodology.html#qc' }, 'QC rules'));
    $('notes').replaceChildren(...(b.notes || []).map((t) => el('li', {}, t)));
  }

  function regionLabel() { return byId(M.regions, S.r).label; }

  /* ---------------------------------------------------------------- small multiples */

  // Panel size in real pixels, measured from the grid cell, so text stays at its CSS size.
  let W = 240, H = 140;
  const PL = 32, PR = 10, PT = 30, PB = 20;
  let lastBoard = null;

  function measurePanels() {
    const probe = el('div', { class: 'panel' });
    $('panels').replaceChildren(probe);
    W = Math.max(150, Math.floor(probe.clientWidth || 240));
    H = Math.round(Math.min(170, Math.max(124, W * 0.58)));
  }

  function renderPanels(b) {
    lastBoard = b;
    measurePanels();
    const i = leadIndex(b.leads, S.lead);
    const metric = S.m;
    const p = param();
    const win = windowSpec();
    const lines = b.models.map((m) => m[metric]);
    const [y0, y1] = ySpan(lines, metric);
    const yt = niceTicks(y0, y1, 4);
    const x = (h) => PL + (W - PL - PR) * h / 240;
    const y = (v) => PT + (H - PT - PB) * (1 - (v - y0) / (y1 - y0));

    $('sm-cap').textContent = metricSpec().long + ' of ' + p.label.toLowerCase() + ', ' + b.unit +
      ', by lead 6 to 240 h, ' + pad2(S.run) + ' UTC runs, ' + regionLabel() + ', last ' + win.label +
      '; dashed line at the selected lead, ' + leadLabel(S.lead) + '. Click a panel to pick a lead.';

    const rows = orderRows(b.models.map((m) => ({ m, rank: b.ranked && m.ranked ? m.rank[i] : null,
      score: m[metric][i] })), metric);
    const out = [];
    for (const r of rows) {
      const m = r.m;
      const md = model(m.model);
      const vals = m[metric];
      const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img' });
      const t = sv('title', {});
      t.textContent = md.name + ', ' + metricSpec().label + ' at ' + leadLabel(S.lead) + ': ' + fmtNum(vals[i], 2) + ' ' + b.unit;
      svg.append(t);
      for (const v of yt) {
        svg.append(sv('line', { x1: PL, x2: W - PR, y1: y(v), y2: y(v), class: v === 0 && metric === 'bias' ? 'zero' : 'grid' }));
        const lab = sv('text', { x: PL - 4, y: y(v) + 3.5, class: 'tick', 'text-anchor': 'end' });
        lab.textContent = fmtNum(v, Math.max(0, -Math.floor(Math.log10(niceStep(y1 - y0, 4)) + 1e-9)));
        svg.append(lab);
      }
      for (const h of [24, 120, 240]) {
        const lab = sv('text', { x: x(h), y: H - 4, class: 'tick', 'text-anchor': h === 240 ? 'end' : 'middle' });
        lab.textContent = h === 240 ? '240 h' : String(h);
        svg.append(lab);
      }
      svg.append(sv('line', { x1: x(S.lead), x2: x(S.lead), y1: PT - 4, y2: H - PB, class: 'event' }));
      let d = '';
      let pen = false;
      b.leads.forEach((h, k) => {
        const v = vals[k];
        if (v === null) { pen = false; return; }
        d += (pen ? 'L' : 'M') + x(h).toFixed(1) + ' ' + y(Math.max(y0, Math.min(y1, v))).toFixed(1);
        pen = true;
      });
      if (d) svg.append(sv('path', { d, class: 'series' }));
      if (vals[i] !== null) svg.append(sv('circle', { cx: x(S.lead), cy: y(vals[i]), r: 3.5, class: 'dot' }));
      const name = sv('text', { x: 8, y: 18, class: 'name' });
      name.textContent = md.name;
      const num = sv('text', { x: W - PR, y: 18, class: 'name val', 'text-anchor': 'end' });
      num.textContent = fmtNum(vals[i], 2);
      svg.append(name, num);
      const hit = sv('rect', { x: PL, y: 0, width: W - PL - PR, height: H, class: 'hit' });
      svg.append(hit);
      hover(svg, b, vals, md.name, x);
      out.push(el('div', { class: m.ranked || !b.ranked ? 'panel' : 'panel unranked' }, svg));
    }
    $('panels').replaceChildren(...out);
    // A long name on a narrow panel: shrink it until it clears the number.
    for (const svg of $('panels').querySelectorAll('svg')) {
      const [name, num] = svg.querySelectorAll('text.name');
      let size = 13;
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

  function hover(svg, b, vals, name, x) {
    const tip = $('tip');
    svg.addEventListener('pointermove', (ev) => {
      const h = leadAt(svg, ev, b.leads, x);
      tip.textContent = name + ', ' + leadLabel(h) + ': ' + fmtNum(vals[leadIndex(b.leads, h)], 2) + ' ' + b.unit;
      tip.hidden = false;
      const tw = tip.offsetWidth;
      const left = Math.min(window.innerWidth - tw - 8, Math.max(8, ev.clientX + 12));
      tip.style.left = left + window.scrollX + 'px';
      tip.style.top = ev.clientY + window.scrollY - 34 + 'px';
    });
    svg.addEventListener('pointerleave', () => { tip.hidden = true; });
    svg.addEventListener('click', (ev) => { tip.hidden = true; set({ lead: leadAt(svg, ev, b.leads, x) }); });
  }

  /* ---------------------------------------------------------------- render */

  async function render() {
    syncControls();
    renderStatus();
    const my = ++token;
    $('board-msg').textContent = '';
    let b;
    try {
      b = await loadBoard();
    } catch (err) {
      if (my === token) showEmpty('Could not load this board: ' + err.message);
      return;
    }
    if (my !== token) return;
    if (!b) { showEmpty('No board yet for this choice.'); return; }
    $('board-wrap').hidden = false;
    renderDemo(b);
    renderTable(b);
    renderPanels(b);
  }

  /** Demo banner: shown while the window holds fewer runs than it should (board.demo, set by the export). */
  function renderDemo(b) {
    const d = $('demo');
    d.hidden = !b.demo;
    const full = (b.runs_in_window || 0) >= b.window_days;
    d.textContent = !b.demo ? '' : (full
      ? 'Demo, not ranked: the window is full at the short leads, but no model yet has 90 % of its runs over all leads (the long leads fill last).'
      : 'Demo, not ranked: this window holds ' + (b.runs_in_window || 0) + ' of ' + b.window_days + ' runs, too few to rank honestly.') +
      (b.demo ? ' The numbers show that the pipeline works, not which model is better.' : '');
  }

  function showEmpty(text) {
    $('demo').hidden = true;
    $('board-msg').textContent = text;
    $('board-wrap').hidden = true;
    lastBoard = null;
    $('panels').replaceChildren();
    $('sm-cap').textContent = '';
    for (const id of ['cases', 'qc', 'notes', 'absent']) $(id).replaceChildren();
  }

  async function init() {
    try {
      M = await getJson('data/manifest.json', { cache: 'no-cache' });
    } catch (err) {
      $('status').textContent = 'Could not load the data: ' + err.message;
      return;
    }
    readState();
    buildControls();
    writeState();
    window.addEventListener('hashchange', () => { readState(); render(); });
    let rt = 0;
    window.addEventListener('resize', () => {
      clearTimeout(rt);
      rt = setTimeout(() => { if (lastBoard && !$('board-wrap').hidden) renderPanels(lastBoard); }, 150);
    });
    render();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
