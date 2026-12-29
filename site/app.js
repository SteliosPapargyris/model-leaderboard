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
  // A no-break space: "1 mm" and "+72 h" never break before the unit (review, 23 Dec 2026).
  const NB = '\u00a0';
  const mm = (t) => '≥' + NB + t + NB + 'mm';
  // label: the name in headings and the table; menu: plain words first in the Score menu (review, 23 Dec 2026).
  // The bias menu words come from the ends of its axis (ENDS).
  const METRICS = [
    { id: 'rmse', label: 'RMSE', menu: 'Typical miss (RMSE)' },
    { id: 'mae', label: 'MAE', menu: 'Average miss (MAE)' },
    { id: 'bias', label: 'Bias', menu: '' },
  ];
  // 24 h rain: scores of events (a total of at least the threshold), higher is better except frequency bias.
  const RAIN_METRICS = [
    ...[1, 10, 50].map((t) => ({ id: 'ets' + t, label: 'ETS ' + mm(t), menu: 'How well ' + mm(t) + ' is forecast (ETS)' })),
    ...[10, 50].map((t) => ({ id: 'sedi' + t, label: 'SEDI ' + mm(t), menu: 'Rare totals ' + mm(t) + ' (SEDI)' })),
    ...[1, 10].map((t) => ({ id: 'fbi' + t, label: 'Frequency bias ' + mm(t), menu: 'How often ' + mm(t) + ' is forecast (frequency bias)' })),
  ];
  // Words at the two ends of an axis that runs both ways.
  const ENDS = { t2m: ['too cold', 'too warm'], td2m: ['too dry', 'too moist'], wspd10: ['too weak', 'too strong'],
    mslp: ['too low', 'too high'], fbi: ['too rarely', 'too often'], activity: ['smoother', 'livelier'] };
  const RAIN_QC = [['gross', 'Outside 0 to 1000 mm, or a code value'], ['inconsistent', 'Station totals disagree'],
    ['unsupported', '100 mm or more, no station or model near it']];
  const SHORT = { t2m: 'Temperature', td2m: 'Dewpoint', wspd10: 'Wind speed', mslp: 'Pressure' };
  const KIND = { AI: 'AI', NWP: 'Physics-based' };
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
  const DAYS_TITLE = 'Days scored at this lead time, of the days in the window: above the line, the days the models share; below it, the model\'s own.';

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

  /** Tick values inside [lo, hi], about n of them, on a nice step. Whole multiples of the step, not a running sum,
   *  so 0 is 0 and not 2e-19 (23 Dec 2026). */
  function niceTicks(lo, hi, n) {
    const step = niceStep(hi - lo, n);
    const out = [];
    for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) out.push(clean(k * step));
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

  function leadLabel(h) { return '+' + h + NB + 'h' + (h % 24 === 0 ? ', day' + NB + h / 24 : ''); }

  /** The day a 24 h rain total is named by: the day that holds 18 of its hours, day 3 being +48 to +72 h. The
   *  00 and 12 UTC runs then give the same day to the same 24 hours to 06 UTC (review, 23 Dec 2026). */
  function rainDay(h) { return Math.ceil((h - 12) / 24); }

  /** A rain lead time is the end of a 24 h total: "+54 to +78 h, day 3". */
  function rainLeadLabel(h) { return '+' + (h - 24) + ' to +' + h + NB + 'h, day' + NB + rainDay(h); }

  /** The rain lead time in list whose day is nearest day (the earlier one on a tie). */
  function rainLeadOf(list, day) {
    let best = list[0];
    for (const x of list) if (Math.abs(rainDay(x) - day) < Math.abs(rainDay(best) - day)) best = x;
    return best;
  }

  /** The lead time in ``list`` nearest to h (the earlier one on a tie). */
  function nearestLead(list, h) {
    let best = list[0];
    for (const x of list) if (Math.abs(x - h) < Math.abs(best - h)) best = x;
    return best;
  }

  /** Sort key of a rain score, smallest first: ETS and SEDI higher is better, frequency bias nearest 1. */
  function rainKey(id, v) {
    if (v === null || v === undefined || !isFinite(v)) return Infinity;
    return id.startsWith('fbi') ? (v > 0 ? Math.abs(Math.log2(v)) : Infinity) : -v;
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

  /** The view an address opens. Its own ``view`` first. An address from before the switch (24 Dec 2026) names a run, a
   *  window or a score and no view: the detailed view it was made on. Else the view last chosen in this tab, else first. */
  function viewOf(h, kept, first) {
    const ok = (v) => v === 'simple' || v === 'detailed';
    return ok(h.view) ? h.view : 'run' in h || 'w' in h || 'm' in h ? 'detailed' : ok(kept) ? kept : first;
  }

  function pad2(n) { return String(n).padStart(2, '0'); }

  const isRain = (p) => !!p && p.kind === 'rain';

  /** The lead times of a state's parameter: rain has one per day, the end of each 24 h total, per run hour. */
  function leadsOf(M, s) {
    const p = M.params.find((x) => x.id === s.p);
    return isRain(p) ? p.leads[pad2(s.run)] : M.leads;
  }

  /** The state with a window, run, lead time and score that go together. The simple view has whole days of the default
   *  window, rain from the default run only, and of the rain scores those of 1 and 10 mm. A rain lead time keeps its day:
   *  the nearest hour moved the 12 UTC run a day closer at every change of view (review, 24 Dec 2026). */
  function fixed(M, s) {
    const o = { ...s };
    const simple = o.view === 'simple';
    const p = M.params.find((x) => x.id === o.p);
    const rain = isRain(p);
    if (simple) o.w = M.default.window;
    if (simple && rain) o.run = M.default.run_hour;
    const L = leadsOf(M, o).filter((h) => !simple || rain || h % 24 === 0);
    if (!L.includes(o.lead)) o.lead = rain ? rainLeadOf(L, rainDay(o.lead)) : nearestLead(L, o.lead);
    if (simple && rain) o.m = thrOf(o.m) === '10' ? 'ets10' : 'ets1';
    const all = rain ? RAIN_METRICS : METRICS;
    if (!all.some((m) => m.id === o.m)) o.m = p.rank_metric || all[0].id;
    return o;
  }

  /** The detailed view of a simple state: as the reader left it (was) while the simple view still shows that choice,
   *  else this choice with the window, score and rain run it had. */
  function detailedOf(M, s, was) {
    if (!was) return fixed(M, { ...s, view: 'detailed' });
    const rain = isRain(M.params.find((x) => x.id === s.p));
    const from = fixed(M, { ...was, view: 'simple' });
    if (['p', 'r', 'run', 'lead'].every((k) => from[k] === s[k]) && (!rain || from.m === s.m)) return was;
    return fixed(M, { ...s, view: 'detailed', w: was.w, run: rain ? was.run : s.run, m: !rain || thrOf(was.m) === thrOf(s.m) ? was.m : s.m });
  }

  function parseUtc(iso) { return new Date(iso); }

  function fmtDate(d) { return d.getUTCDate() + ' ' + MONTHS[d.getUTCMonth()] + ' ' + d.getUTCFullYear(); }

  function fmtRunDate(iso) { const d = parseUtc(iso); return fmtDate(d) + ' ' + pad2(d.getUTCHours()) + ' UTC'; }

  function fmtUpdated(iso) {
    const d = parseUtc(iso);
    return fmtDate(d) + ', ' + pad2(d.getUTCHours()) + ':' + pad2(d.getUTCMinutes()) + ' UTC';
  }

  function fmtDay(ymd) { return ymd ? fmtDate(new Date(ymd + 'T00:00:00Z')) : DASH; }

  /** "21 Nov to 20 Dec 2026", "15 to 21 Dec 2026", "28 Dec 2026 to 3 Jan 2027". */
  function fmtSpan(a, z) {
    if (a === z) return fmtDay(a);
    const p = fmtDay(a).split(' ');
    const q = fmtDay(z).split(' ');
    return (p[2] !== q[2] ? p.join(' ') : p[1] !== q[1] ? p[0] + ' ' + p[1] : p[0]) + ' to ' + q.join(' ');
  }

  /** "A", "A and B", "A, B and C". */
  function andList(a) { return a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]; }

  function fmtCount(n) { return n === null || n === undefined ? DASH : Number(n).toLocaleString('en-GB'); }

  /** The first words over the chart, as [bold head, text]: whether the board is ranked and why not, then, when two or
   *  more models share a sample at this lead (n), the days they share (days; 0 where the board does not give them)
   *  and how far their order can be trusted. o.below: models are drawn under a line; o.drawn: rows that show the
   *  chosen score; o.events: rain, the totals of o.t mm or more seen in the shared sample. Since 23 Dec 2026 (review):
   *  no board-wide day count, which was wrong at most lead times; "shown" where no line is drawn; nothing about
   *  differences when fewer than two rows are drawn. 3 days or fewer are too few to tell models apart (the
   *  intervals need more than 3, methodology), and so are under 30 observed totals: one station's total moves ETS
   *  by about 1 / (1.5 x totals), 0.02 at 30 totals, the size of the differences between models. */
  function noticeParts(b, windowRanked, ref, n, days, o) {
    o = o || {};
    const few = o.events !== undefined && o.events < 30;
    let same = '';
    if (n > 1 && !(o.drawn < 2)) {
      same = 'The ' + n + ' models ' + (o.below ? 'above the line' : 'shown') + ' are compared on ' +
        (days === 1 ? 'one shared day only' : days ? 'the same ' + days + ' days' + (days <= 3 ? ' only' : '') : 'the same days') +
        (few ? ', with ' + (o.events === 1 ? 'one total' : o.events + ' totals') + ' of ' + o.t + NB + 'mm or more' : '') +
        (few || (days > 0 && days <= 3) ? ', too few to tell them apart.' : ', so small differences may not be real.');
    }
    const add = (s1) => ' ' + (same ? s1 + ' ' + same : s1);
    if (!windowRanked) return ['Only ' + b.window_days + ' days.', add('Too short to rank.')];
    if (b.demo) {
      return ['Not ranked yet.', add((b.runs_in_window || 0) < b.window_days ? 'The ' + b.window_days + '-day window is not full yet.'
        : 'Not enough models, ' + ref + ' among them, have 90 % of their runs over all lead times.')];
    }
    if (!(b.ranked && b.models.some((m) => m.ranked))) return ['Not ranked.', add('A ranking needs ' + RANK_RULE.replace('the reference', ref) + '.')];
    return ['', same];
  }

  /** The days the models above the line share at lead index i, as days with station checks; 0 where the board does
   *  not give them. Boards since 23 Dec 2026 give them (shared_days). Before, a preview gave them as each model's
   *  runs, and a count above the days with any check was not one of days scored (Greek pressure boards count run
   *  dates with no check, mlb/score/rank.py). */
  function sharedDays(b, group, i) {
    if (!group.length) return 0;
    if (Array.isArray(b.shared_days)) return b.shared_days[i] || 0;
    if (!b.demo) return 0;
    const d = group[0].runs[i];
    return group.every((m) => m.runs[i] === d) && d <= (b.runs_in_window || 0) ? d : 0;
  }

  /** The unit shown on the page: a difference of 1 K is a difference of 1 °C, the unit readers know. */
  function du(u) { return u === 'K' ? '°C' : u; }

  /** The threshold of a rain score in mm, as text: 'ets10' -> '10'; '' for the other scores. */
  function thrOf(id) { return /^(ets|sedi|fbi)\d/.test(id) ? id.replace(/\D+/, '') : ''; }

  /** A score of model m at lead index i, or null where there is none. A rain score is none where no total reached its
   *  threshold: hits and misses are 0, so ETS is 0 for any forecast and SEDI and frequency bias are undefined
   *  (23 Dec 2026: Greece showed ETS 0.000 from 0 observed totals). In the shared sample the board counts those
   *  totals (events); on a model's own days its frequency bias is undefined exactly then (mlb/score/rain.py). */
  function scoreAt(b, m, id, i) {
    const v = m[id] ? m[id][i] : null;
    if (v === null || v === undefined || !isFinite(v)) return null;
    const t = thrOf(id);
    if (!t) return v;
    if (inSample(b, m, i)) return b.events && b.events[t] && b.events[t][i] === 0 ? null : v;
    const f = m['fbi' + t];
    return !id.startsWith('fbi') && Array.isArray(f) && (f[i] === null || f[i] === undefined) ? null : v;
  }

  /** The columns of the bar chart: the chosen score first, then what keeps it honest. Bias beside RMSE and MAE, and
   *  activity where the parameter shows it and the board has it (act), because RMSE rewards a blurred forecast
   *  (methodology, the RMSE caveat; a 7-day window has none); RMSE beside bias; frequency bias beside ETS and SEDI
   *  at the same threshold, because forecasting rain too often can raise them; ETS beside frequency bias. */
  function barCols(met, rain, shown, act) {
    if (rain) return [met, (met.startsWith('fbi') ? 'ets' : 'fbi') + thrOf(met)];
    return [met, met === 'bias' ? 'rmse' : 'bias'].concat(shown.includes('activity') && act ? ['activity'] : []);
  }

  /** The name of a score in a sentence. */
  function colName(id) {
    const t = thrOf(id);
    const base = id.replace(/\d+$/, '');
    return { rmse: 'RMSE', mae: 'MAE', bias: 'Bias', activity: 'Activity', ets: 'ETS', sedi: 'SEDI', fbi: 'Frequency bias' }[base] +
      (t ? ' ' + mm(t) : '');
  }

  /** A score in the Score menu: plain words first, its name after. Bias takes the words at the ends of its axis. */
  function menuLabel(m, pid) {
    if (m.id !== 'bias') return m.menu;
    const e = ENDS[pid] || ['too low', 'too high'];
    return e[1][0].toUpperCase() + e[1].slice(1) + ' or ' + e[0] + ' (bias)';
  }

  /** The head of a chart column: the score with its unit, then what it is and which way is better. */
  function colHead(unit, id) {
    const u = ', ' + du(unit);
    const say = {
      rmse: [u, 'typical size of a miss; shorter is better'],
      mae: [u, 'average size of a miss; shorter is better'],
      bias: [u, 'the side it leans to; 0 is no lean'],
      activity: ['', 'its ups and downs; 1 is as measured'],
      ets: ['', '1 is perfect, 0 no better than chance; longer is better'],
      sedi: ['', 'for rare totals; 1 is perfect, 0 no better than chance; longer is better'],
      fbi: ['', 'how often it is forecast against how often it comes; 1 is best'],
    }[id.replace(/\d+$/, '')];
    return [colName(id) + say[0], say[1]];
  }

  /** A score as the page writes it: bias with its sign, ETS and SEDI to 3 decimals, the rest to 2. */
  function fmtVal(id, v) {
    if (id === 'bias') return signed(v, 2);
    return fmtNum(v, /^(ets|sedi)/.test(id) ? 3 : 2);
  }

  /** The axis of a chart column, in plotted units: RMSE, MAE, ETS and SEDI from 0 (below 0 only if a value is),
   *  bias symmetric around 0, activity symmetric around 1, frequency bias symmetric around 1 on a log2 scale (whole
   *  powers of 2, at least 1/2 to 2, at most 1/8 to 8). base is where the bars start. The axis spans at least
   *  0.9 to 1.1 for activity, -0.5 to +0.5 for bias and 0 to 0.1 for ETS and SEDI, so a value near its base draws a
   *  short bar: on 23 Dec 2026 the live boards had activity axes of 0.99 to 1.01, pressure bias axes of ±0.1 hPa
   *  and an ETS axis of -0.001 to 0, where a difference of nothing filled the column. */
  function barAxis(vals, metric) {
    const v = vals.filter((x) => x !== null && x !== undefined && isFinite(x));
    if (metric.startsWith('fbi')) {
      let m = 1;
      for (const x of v) if (x > 0) m = Math.max(m, Math.ceil(Math.abs(Math.log2(x)) - 1e-9));
      return { lo: -Math.min(m, 3), hi: Math.min(m, 3), log: true, base: 1 };
    }
    if (metric === 'activity') {
      const [lo, hi] = ySpan([v.map((x) => x - 1).concat([0.1])], 'bias');
      return { lo: clean(1 + lo), hi: clean(1 + hi), log: false, base: 1 };
    }
    const floor = metric === 'bias' ? [0.5] : /^(ets|sedi)/.test(metric) ? [0.1] : [];
    const [lo, hi] = ySpan([v.concat(floor)], metric === 'bias' ? 'bias' : 'rmse');
    return { lo, hi, log: false, base: 0 };
  }

  /** The decimals that print x exactly, at most 3. */
  function decOf(x) {
    for (let d = 0; d < 3; d++) if (Math.abs(Number(x.toFixed(d)) - x) < 1e-9) return d;
    return 3;
  }

  /** The ticks of a chart column as [value, text]: whole powers of 2 on a log axis (only the ends and 1 beside the
   *  chosen score); for an axis that runs both ways its two ends and base, each printed exactly; otherwise about 4
   *  (the chosen score) or 3 (a side column) on a nice step. 23 Dec 2026: the side ends were printed with the
   *  decimals of a coarse step, so an axis of -1.4 to +1.4 read -1 to +1; five bias ticks on a phone overlapped
   *  (reviews). fitTicks() in the page hides the labels that still touch. */
  function axisTicks(ax, id, k) {
    if (ax.log) {
      const pow = (e) => Math.pow(2, e);
      return (k ? [pow(ax.lo), 1, pow(ax.hi)] : Array.from({ length: ax.hi - ax.lo + 1 }, (_, j) => pow(ax.lo + j))).map((v) => [v, String(v)]);
    }
    let vs;
    let dec;
    if (ax.base > ax.lo) {
      vs = [ax.lo, ax.base, ax.hi];
      dec = Math.max(...vs.map(decOf));
    } else {
      vs = niceTicks(ax.lo, ax.hi, k ? 3 : 4);
      dec = Math.max(0, -Math.floor(Math.log10(niceStep(ax.hi - ax.lo, k ? 3 : 4)) + 1e-9));
    }
    return vs.map((v) => [v, v === 0 ? '0' : id === 'bias' ? signed(v, dec) : fmtNum(v, dec)]);
  }

  /** Does v lie past the axis (frequency bias beyond 1/8 or 8, or 0 on its log scale)? */
  function cutOf(ax, v) {
    if (v === null || v === undefined || !isFinite(v)) return false;
    const t = ax.log ? (v > 0 ? Math.log2(v) : -Infinity) : v;
    return t > ax.hi || t < ax.lo;
  }

  /** Where v sits on the axis, 0 to 100 (%), held at the ends. */
  function barPos(ax, v) {
    const t = ax.log ? Math.log2(Math.max(v, Math.pow(2, ax.lo))) : v;
    return 100 * Math.max(0, Math.min(1, (t - ax.lo) / (ax.hi - ax.lo)));
  }

  /** Models scored on their own days, most days first, then by name: not by score, which would invite the
   *  comparison the line under the shared sample forbids. Each is a board model row; its name comes from names. */
  function ownOrder(list, i, names) {
    const nm = (m) => (names ? names(m.model) : m.model);
    return list.slice().sort((a, z) => z.runs[i] - a.runs[i] || (nm(a) < nm(z) ? -1 : nm(a) > nm(z) ? 1 : 0));
  }

  const API = { barAxis, barPos, barCols, colHead, colName, fmtVal, du, thrOf, scoreAt, ownOrder, fmtSpan, niceStep, niceTicks,
    decOf, axisTicks, sharedDays, rainDay, rainLeadOf, menuLabel, cutOf,
    ySpan, fmtNum, fmtPct, fmtInterval, leadIndex, stepLead, leadLabel, dayLabel, orderRows, heatClass, ago, inSample,
    andList, parseHash, viewOf, fixed, detailedOf, fmtRunDate, fmtUpdated, noticeParts, rainLeadLabel, nearestLead, rainKey };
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
  // simple.js draws the simple view; without it the page has the detailed view only.
  const Simple = window.SimpleView || null;
  // The view a reader gets first (24 Dec 2026); 'detailed' here puts all the scores first again.
  const FIRST_VIEW = 'simple';
  const S = { view: FIRST_VIEW, p: null, r: null, run: null, lead: null, w: null, m: 'rmse' };
  const KEYS = ['p', 'r', 'run', 'lead', 'w', 'm'];
  let left = null; // the detailed view as the reader left it, for the simple view's link back
  const SECTIONS = ['board', 'lead-time', 'scorecard'];
  const boards = new Map();
  let token = 0;
  let lastBoard = null;
  // The scorecard needs all four continuous boards: fetch them when it comes within a screen of the view.
  let scorecardNear = typeof IntersectionObserver === 'undefined';

  const byId = (list, id) => list.find((x) => x.id === id);
  const model = (id) => byId(M.models, id) || { id, name: id, ic_tag: '', ic_verified: true, kind: '', producer: '' };
  const param = (id) => byId(M.params, id || S.p);
  const windowSpec = () => byId(M.windows, S.w);
  const metrics = () => (isRain(param()) ? RAIN_METRICS : METRICS);
  const metricSpec = () => byId(metrics(), S.m);
  const leadsNow = () => leadsOf(M, S);
  const lab = (h) => (isRain(param()) ? rainLeadLabel(h) : leadLabel(h));
  const kindClass = (id) => (model(id).kind === 'AI' ? 'ai' : 'nwp');
  const shortParam = (p) => SHORT[p.id] || p.label;
  const regionLabel = () => byId(M.regions, S.r).label;
  const refName = (b) => model(b.reference_model).name;

  /** The view last chosen in this tab, or none where the browser blocks storage; v stores a choice. */
  function tabView(v) {
    try {
      if (v) sessionStorage.setItem('mlb-view', v);
      return sessionStorage.getItem('mlb-view');
    } catch (err) { return null; }
  }

  function readState() {
    const h = parseHash(location.hash);
    const d = M.default;
    const at = $(location.hash.slice(1));
    S.view = !Simple || (at && at.closest('#detailed')) ? 'detailed' : viewOf(h, tabView(), FIRST_VIEW);
    S.p = byId(M.params, h.p) ? h.p : d.param;
    S.r = byId(M.regions, h.r) ? h.r : d.region;
    const run = h.run === undefined && S.view === 'simple' ? Simple.HOUR : h.run;
    S.run = M.run_hours.includes(Number(run)) && run !== '' ? Number(run) : d.run_hour;
    S.lead = isFinite(Number(h.lead)) && h.lead !== '' ? Number(h.lead) : d.lead_h;
    S.w = byId(M.windows, h.w) ? h.w : d.window;
    S.m = h.m || '';
    fixState();
  }

  function fixState() {
    Object.assign(S, fixed(M, S));
    if (S.view !== 'simple') left = { ...S };
  }

  const hashOf = (s) => '#' + new URLSearchParams({ view: s.view, p: s.p, r: s.r, run: s.run, lead: s.lead, w: s.w, m: s.m });

  /** The address holds every choice, and each view's link the same choice in that view, so Back returns to it. */
  function writeState() {
    history.replaceState(null, '', hashOf(S));
    $('v-simple').setAttribute('href', hashOf(fixed(M, { ...S, view: 'simple' })));
    for (const id of ['v-detailed', 's-more']) $(id).setAttribute('href', hashOf(S.view === 'simple' ? detailedOf(M, S, left) : S));
  }

  /** Change the state. Between rain and the other parameters the lead time keeps its day: rain +54 to +78 h (day 3)
   *  goes to +72 h and back (review, 23 Dec 2026: day 3 came back as +78 h). */
  function set(changes) {
    const wasRain = isRain(param());
    const day = wasRain ? rainDay(S.lead) : Math.max(1, Math.ceil(S.lead / 24));
    Object.assign(S, changes);
    if (!('lead' in changes)) {
      if (wasRain && !isRain(param())) S.lead = day * 24;
      else if (isRain(param()) && !leadsNow().includes(S.lead)) S.lead = rainLeadOf(leadsNow(), day);
    }
    fixState();
    writeState();
    render();
  }

  /* ---------------------------------------------------------------- controls */

  function fill(id, items) {
    $(id).replaceChildren(...items.map(([v, t, title]) => el('option', { value: String(v), text: t, title })));
  }

  /** Does this click follow its link in this tab? */
  const here = (e) => !(e.ctrlKey || e.metaKey || e.shiftKey || e.button);

  function buildControls() {
    fill('p', M.params.map((p) => [p.id, p.label]));
    fill('r', M.regions.map((r) => [r.id, r.label, r.rule]));
    fill('run', M.run_hours.map((h) => [h, pad2(h) + ' UTC']));
    fill('w', M.windows.map((w) => [w.id, 'Last ' + w.days + ' days' + (w.ranked ? '' : ', not ranked')]));
    for (const k of KEYS) {
      $(k).addEventListener('change', (e) => set({ [k]: k === 'run' || k === 'lead' ? Number(e.target.value) : e.target.value }));
    }
    // aria-disabled at the ends, not disabled, so a button keeps the keyboard focus (review, 23 Dec 2026)
    for (const [id, dir] of [['lead-prev', -1], ['lead-next', 1]]) {
      $(id).addEventListener('click', () => { const h = stepLead(leadsNow(), S.lead, dir); if (h !== S.lead) set({ lead: h }); });
    }
    // the link under the simple view: the detailed one starts at its top, once the address has changed, so that Back
    // returns to where the reader was
    $('s-more').addEventListener('click', (e) => { if (here(e)) window.addEventListener('hashchange', () => scrollTo(0, 0), { once: true }); });
    $('views').hidden = !Simple;
    const st = $('stations-link');
    if (M.stations_file) st.setAttribute('href', 'data/' + M.stations_file);
    else st.hidden = true;
    $('method-v').textContent = M.method_version;
    const ai = M.models.filter((m) => m.kind === 'AI').length;
    $('intro').textContent = 'Every day we compare the forecasts of ' + M.models.length + ' global weather models, ' + ai + ' AI and ' +
      (M.models.length - ai) + ' physics-based, with what weather stations around the world measured.';
  }

  /** Show the parts of the chosen view (style.css hides the others) and name it for eyes, ears and the browser tab. */
  function showView() {
    const v = S.view;
    if (document.body.dataset.view && document.body.dataset.view !== v) $('view-said').textContent = (v === 'simple' ? 'Simple' : 'Detailed') + ' view';
    document.body.dataset.view = v;
    document.title = 'Weather model leaderboard, ' + v + ' view';
    for (const x of ['simple', 'detailed']) {
      if (x === v) $('v-' + x).setAttribute('aria-current', 'true');
      else $('v-' + x).removeAttribute('aria-current');
    }
    $('skip').setAttribute('href', v === 'simple' ? '#s-now' : '#board');
  }

  function syncControls() {
    showView();
    const L = leadsNow();
    fill('lead', L.map((h) => [h, lab(h)]));
    fill('m', metrics().map((m) => [m.id, menuLabel(m, S.p)]));
    for (const k of KEYS) $(k).value = String(S[k]);
    const step = isRain(param()) ? '24 hours ' : '6 hours ';
    for (const [id, w, end] of [['lead-prev', 'earlier', L[0]], ['lead-next', 'later', L[L.length - 1]]]) {
      $(id).setAttribute('aria-disabled', String(S.lead === end));
      $(id).title = step + w;
      $(id).setAttribute('aria-label', step + w);
    }
  }

  function renderStatus() {
    $('updated').textContent = 'Updated ' + ago(M.generated_at, Date.now()) + (S.view === 'simple' ? '' : ' (' + fmtUpdated(M.generated_at) + ')') + '.';
    $('s-about').textContent = $('intro').textContent + ' ' + $('updated').textContent;
    const st = M.latest_runs.find((x) => parseUtc(x.run_init).getUTCHours() === S.run);
    if (!st) { $('status').textContent = 'No ' + pad2(S.run) + ' UTC run yet.'; return; }
    const waiting = st.models_expected.filter((m) => !st.models_in.includes(m)).map((m) => model(m).name);
    $('status').textContent = 'Newest forecasts, ' + fmtRunDate(st.run_init) + ' run: ' + st.models_in.length + ' of ' +
      st.models_expected.length + ' models have arrived' + (waiting.length ? '. Not here yet: ' + andList(waiting) : '') + '.';
  }

  /* ---------------------------------------------------------------- data */

  async function get(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
    return r;
  }
  const getJson = async (url, opts) => (await get(url, opts)).json();
  const renew = async () => { M = await getJson('data/manifest.json', { cache: 'no-cache' }); };

  const findBoard = (p, run) => M.boards.find((b) => b.param === p && b.region === S.r && b.run_hour === run && b.window === S.w);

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

  async function loadBoard(p, run = S.run) {
    const e = findBoard(p, run);
    if (!e) return null;
    try {
      return await fetchBoard(e.file);
    } catch (err) {
      if (!/HTTP 404$/.test(err.message)) throw err;
      await renew();
      const e2 = findBoard(p, run);
      if (!e2) return null;
      return fetchBoard(e2.file);
    }
  }

  /* ---------------------------------------------------------------- ranking */

  const isRanked = (b) => b.ranked && b.models.some((m) => m.ranked);
  const hasAct = (b) => b.models.some((m) => (m.activity || []).some((v) => v !== null && v !== undefined));
  /** Is the reference model above the line at lead index i? If not, the models above it are compared with it on
   *  other days than theirs, so the page shows no such difference (review, 23 Dec 2026: rain at +198 h). */
  const refIn = (b, i) => { const r = b.models.find((x) => x.model === b.reference_model); return !!r && inSample(b, r, i); };
  /** The days of a model's own record at lead index i, or null where the count is not one of days with a station
   *  check: Greek pressure boards count run dates with no check (mlb/score/rank.py), up to 20 against 4. */
  const ownDays = (b, m, i) => {
    // boards since the fix check of 23 Dec 2026 give each model's own days with a station check
    if (Array.isArray(m.days)) return m.days[i];
    const cap = b.runs_in_window;
    return cap === undefined || cap === null || m.runs[i] <= cap ? m.runs[i] : null;
  };
  /** The days scored of a row: above the line the days its models share, where the board gives them; else the
   *  model's own count, or null where that count holds run dates with no station check. */
  const daysOf = (b, m, i, few) => (!few && Array.isArray(b.shared_days) ? b.shared_days[i] : ownDays(b, m, i));

  /** The caption over the chart and table: the parameter and lead time, then the score in plain words. */
  function capText(p, met, h) {
    const t = thrOf(met);
    const tm = t + NB + 'mm';
    return p.label + ', ' + lab(h) + ': ' + { rmse: 'typical size of a miss (RMSE)', mae: 'average size of a miss (MAE)',
      bias: (ENDS[p.id] || ['too low', 'too high']).join(' or ') + ' on average (bias)', ets: 'how well ' + tm + ' or more is forecast (ETS)',
      sedi: 'how well rare totals of ' + tm + ' or more are forecast (SEDI)', fbi: 'how often ' + tm + ' or more is forecast (frequency bias)' }[met.replace(/\d+$/, '')];
  }

  /** The Days cell: run dates of the model in the window at this lead; a dash where the count holds run dates
   *  with no station check. Below the line on a full board, a model can have every day at this lead time and still
   *  miss 90 % over all lead times, so the cell says so. */
  function daysCell(b, m, i, few) {
    const n = daysOf(b, m, i, few);
    return el('td', { class: 'num', text: n === null ? DASH : n + '/' + b.runs_expected[i],
      title: n === null ? 'No day count: on this board it includes run dates with no station report'
        : !few && Array.isArray(b.shared_days) ? 'Days with station checks that the models above the line share at this lead time'
          : few && !b.demo && n >= b.runs_expected[i] ? 'Every day at this lead time, but under 90 % of runs over all lead times' : null });
  }

  /** The note under a table: late reports, and the dash under Days where a count is left out. */
  function casesNote(b, rows, i, few) {
    const dash = rows.some((m) => daysOf(b, m, i, few.includes(m)) === null);
    return 'The scores of the newest ' + b.provisional_runs[i] + ' days can still change, because some station reports come in late.' +
      (dash ? ' A dash under Days: on this board the count includes run dates with no station report.' : '');
  }

  /* ---------------------------------------------------------------- board table */

  /** "AI", "Physics-based", "Physics-based, guided by AI" (GEM GDPS since 26 May 2026, its maker's change log); kindText
   *  the same inside a line. */
  const typeText = (md) => (KIND[md.kind] || md.kind) + (md.kind_note ? ', ' + md.kind_note : '');
  const kindText = (md) => typeText(md).replace(/^P/, 'p');

  /** "ECMWF · starts from IFS", "NOAA NCEP · own analysis", "ECCC · starts from GDPS, unconfirmed". */
  function metaText(md) {
    const ic = md.ic_tag === 'own' ? 'own analysis' : md.ic_tag ? 'starts from ' + md.ic_tag + (md.ic_verified ? '' : ', unconfirmed') : '';
    return [md.producer, ic].filter(Boolean).join(' · ');
  }

  const noRef = (b) => el('td', { class: 'num', text: DASH, title: refName(b) + ' has fewer days at this lead time' });

  function vsCell(m, b, i) {
    if (m.model === b.reference_model) return el('td', { class: 'num u', text: 'ref.', title: refName(b) + ' is the reference model' });
    if (inSample(b, m, i) && !refIn(b, i)) return noRef(b);
    const s = m.skill_pct[i];
    if (s === null || s === undefined) return el('td', { class: 'num', text: DASH });
    const d = -s;
    const c = heatClass(d);
    // skill = 100 (1 - score / ref); the difference in score is its negative, the interval flips.
    const iv = fmtInterval(m.skill_hi[i] === null ? null : -m.skill_hi[i], m.skill_lo[i] === null ? null : -m.skill_lo[i]);
    // below the line: on its own days, so grey italics and no colour, as in the scorecard (fix check, 23 Dec 2026)
    const own = !inSample(b, m, i);
    return el('td', { class: own ? 'num own' : 'num', title: (d < 0 ? 'Smaller' : 'Larger') + ' ' + b.rank_metric.toUpperCase() + ' than ' + refName(b) + (own ? ', on its own days' : '') + (iv ? '; 95 % interval ' + iv : '') },
      el('span', { class: own || c === 'n' ? null : c[0] === 'b' ? 'better' : 'worse', text: signed(d, 1) }), iv ? el('span', { class: 'ci', text: '(' + iv + ')' }) : null);
  }

  /** A share as a % cell; the simple view's shares stand in the table too, so the views can be put side by side. */
  const pctCell = (id, i) => (m) => {
    const v = m[id] ? m[id][i] : null;
    return el('td', { class: 'num', text: v === null || v === undefined ? DASH : fmtNum(100 * v, 1) });
  };

  function renderTable(b) {
    if (isRain(param())) return renderRainTable(b);
    const i = leadIndex(b.leads, S.lead);
    const p = param();
    const ranked = isRanked(b);
    const met = S.m;
    const u = du(b.unit);
    $('board-cap').textContent = capText(p, met, S.lead);
    const span = (Array.isArray(b.lead_runs) && b.lead_runs[i]) || [b.first_run, b.last_run];

    const has = (m) => m.rmse[i] !== null && m.rmse[i] !== undefined;
    const present = b.models.filter(has);
    const rows = (list) => orderRows(list.map((m) => ({ m, rank: ranked && m.ranked ? m.rank[i] : null, score: m[met][i] })), met).map((r) => r.m);
    const group = rows(present.filter((m) => inSample(b, m, i)));
    const few = ownOrder(present.filter((m) => !inSample(b, m, i)), i, (id) => model(id).name);
    subLine(b, i, span, group);
    const num = (id, nd) => (m) => el('td', { class: 'num' + (id === met ? ' key' : '') }, id === 'bias' ? signed(m[id][i], nd) : fmtNum(m[id][i], nd));
    const cols = [];
    const col = (head, unit, cls, cell, title) => cols.push({ head, unit, cls, cell, title });
    if (ranked) col('#', '', '', (m) => el('td', { text: m.ranked && m.rank[i] ? m.rank[i] : DASH }));
    col('Model', '', '', (m) => el('th', { scope: 'row' }, model(m.model).name,
      m.version_break ? el('a', { class: 'ci', href: 'methodology.html#breaks', title: 'A version change falls inside this period' }, 'new version') : null,
      el('span', { class: 'mmeta', text: metaText(model(m.model)) })));
    col('Type', '', '', (m) => el('td', {}, el('span', { class: 'sw ' + kindClass(m.model) }), typeText(model(m.model))));
    col(metricSpec().label, u, 'num', num(met, 2));
    // the difference is in RMSE whatever the score shown, so its head says so beside MAE or bias (review, 23 Dec 2026)
    col((met === b.rank_metric ? '' : b.rank_metric.toUpperCase() + ' ') + 'vs ' + refName(b), '%', 'num', (m) => vsCell(m, b, i),
      'Difference in ' + b.rank_metric.toUpperCase() + ' from the reference model, in %; negative is a smaller error');
    if (met !== 'bias') col('Bias', u, 'num opt2', (m) => { const c = num('bias', 2)(m); c.classList.add('opt2'); return c; });
    for (const id of ['rmse', 'mae']) {
      if (id !== met) col(id.toUpperCase(), u, 'num opt', (m) => { const c = num(id, 2)(m); c.classList.add('opt'); return c; });
    }
    if (p.close) col('Within ' + p.close + NB + u, '%', 'num', pctCell('close_share', i), 'Share of station checks with an error of at most ' + p.close + ' ' + u + ', the number of the simple view');
    if (p.shown.includes('activity') && hasAct(b)) {
      col('Activity', '', 'num opt', (m) => el('td', { class: 'num opt', text: fmtNum(m.activity[i], 2) }), 'Spread of the forecast over time divided by that of the observations, median over stations');
    }
    if (p.shown.includes('large_err_share') && p.large_error !== null) {
      col('Errors > ' + p.large_error + NB + u, '%', 'num', pctCell('large_err_share', i), 'Share of station checks with an error above ' + p.large_error + ' ' + u);
    }
    col('Days', '', 'num', (m) => daysCell(b, m, i, few.includes(m)), DAYS_TITLE);
    drawRows(b, cols, group, few);
    renderAbsent(b, has, (md) => (md.params || []).includes(p.id));
    $('cases').textContent = casesNote(b, present, i, few);
  }

  /** The line under the caption: region, run, dates, and the station checks or totals the models above the line
   *  share at this lead. The days they share are in the words over the chart (noticeParts). */
  function subLine(b, i, span, group) {
    const t = thrOf(S.m) || '1';
    const sample = b.cases[i] > 0 && group.length ? fmtCount(b.cases[i]) + (isRain(param())
      ? ' station totals, ' + fmtCount(b.events[t][i]) + ' of them ' + t + NB + 'mm or more' : ' station checks') : '';
    // the lead's window cut to the board's first and last run with a score: rain boards printed "20 Nov to
    // 19 Dec 2026" for scores from 11 Dec on (fix check, 23 Dec 2026)
    const a = b.first_run && b.first_run > span[0] ? b.first_run : span[0];
    const z = b.last_run && b.last_run < span[1] ? b.last_run : span[1];
    $('board-sub').textContent = [regionLabel(), pad2(S.run) + ' UTC runs', a <= z ? fmtSpan(a, z) : fmtSpan(span[0], span[1]), sample].filter(Boolean).join(' · ');
  }

  function drawRows(b, cols, group, few) {
    $('thead').replaceChildren(el('tr', {}, ...cols.map((c) => el('th', { scope: 'col', class: c.cls || null, title: c.title || null },
      c.head, c.unit ? el('span', { class: 'u', text: c.unit }) : null))));
    const tr = (m, isFew) => el('tr', { class: isFew ? 'few' : null }, ...cols.map((c) => c.cell(m)));
    const body = group.map((m) => tr(m, false));
    if (few.length) {
      // the sentence in a span that stays in view while a phone scrolls the table sideways (review, 23 Dec 2026)
      body.push(el('tr', { class: 'split' }, el('td', { colspan: String(cols.length) }, el('span', { class: 'stick', text: (b.demo
        ? 'Below the line: fewer days so far. ' : 'Below the line: under 90 % of runs over all lead times. ') +
        'Each is scored on its own days, the difference from ' + refName(b) + ' included, so it cannot be compared with the models above.' }))));
      for (const m of few) body.push(tr(m, true));
    }
    $('tbody').replaceChildren(...body);
  }

  /** The line under the table: models with no forecast this far ahead, none scored yet, or none of this parameter. */
  function renderAbsent(b, has, forecasts) {
    const p = param();
    const ends = new Map();
    const none = [];
    for (const m of b.models.filter((x) => !has(x))) {
      const top = (model(m.model).max_lead_h || {})[pad2(S.run)];
      if (top && S.lead > top) ends.set(top, (ends.get(top) || []).concat(model(m.model).name));
      else none.push(model(m.model).name);
    }
    const parts = [];
    if (ends.size) parts.push('No forecast this far ahead: ' + [...ends].map(([h, n]) => andList(n) + (n.length > 1 ? ' end' : ' ends') + ' at +' + h + NB + 'h').join('; ') + '.');
    if (none.length) parts.push('No scored days yet at ' + lab(S.lead) + ': ' + andList(none) + '.');
    const notFc = M.models.filter((md) => !forecasts(md)).map((md) => md.name);
    if (notFc.length) parts.push(andList(notFc) + (notFc.length > 1 ? ' do' : ' does') + ' not forecast ' + p.label.toLowerCase() + '.');
    $('absent').textContent = parts.join(' ');
  }

  function rainVsCell(m, b, i) {
    if (m.model === b.reference_model) return el('td', { class: 'num u', text: 'ref.', title: refName(b) + ' is the reference model' });
    if (inSample(b, m, i) && !refIn(b, i)) return noRef(b);
    // no difference of a score the page calls undefined: no total of 1 mm shared, or none on the model's own days
    const d = scoreAt(b, m, 'ets1', i) === null ? null : m.ets_diff[i];
    if (d === null || d === undefined) return el('td', { class: 'num', text: DASH });
    const lo = m.ets_diff_lo[i];
    const hi = m.ets_diff_hi[i];
    const iv = lo === null || hi === null || lo === undefined || hi === undefined ? '' : signed(lo, 3) + ' to ' + signed(hi, 3);
    const own = !inSample(b, m, i);
    return el('td', { class: own ? 'num own' : 'num', title: 'ETS ≥ 1 mm minus that of ' + refName(b) + (own ? ', on its own days' : '') + (iv ? '; 95 % interval ' + iv : '') },
      el('span', { class: own || Math.abs(d) < 0.01 ? null : d > 0 ? 'better' : 'worse', text: signed(d, 3) }), iv ? el('span', { class: 'ci', text: '(' + iv + ')' }) : null);
  }

  /** The rain board: scores of 24 h totals of at least 1, 10 and 50 mm, ranked on ETS at 1 mm. */
  function renderRainTable(b) {
    const i = leadIndex(b.leads, S.lead);
    const ranked = isRanked(b);
    const met = S.m;
    $('board-cap').textContent = capText(param(), met, S.lead);
    const span = b.lead_runs[i];
    const order = (list) => list.map((m) => ({ m, k: rankKey(ranked && m.ranked ? m.rank[i] : null), s: rainKey(met, scoreAt(b, m, met, i)) }))
      .sort((a, z) => a.k - z.k || a.s - z.s).map((r) => r.m);
    const present = b.models.filter((m) => m.runs[i] > 0);
    const group = order(present.filter((m) => inSample(b, m, i)));
    const few = ownOrder(present.filter((m) => !inSample(b, m, i)), i, (id) => model(id).name);
    subLine(b, i, span, group);
    const cols = [];
    const col = (head, cls, cell, title) => cols.push({ head, unit: '', cls, cell, title });
    const num = (id, cls) => (m) => el('td', { class: 'num' + (id === met ? ' key' : cls ? ' ' + cls : ''), text: fmtVal(id, scoreAt(b, m, id, i)) });
    if (ranked) col('#', '', (m) => el('td', { text: m.ranked && m.rank[i] ? m.rank[i] : DASH }));
    col('Model', '', (m) => el('th', { scope: 'row' }, model(m.model).name, el('span', { class: 'mmeta', text: metaText(model(m.model)) })));
    col('Type', '', (m) => el('td', {}, el('span', { class: 'sw ' + kindClass(m.model) }), typeText(model(m.model))));
    col(metricSpec().label, 'num', num(met));
    // the chart's second column, frequency bias or ETS at the same threshold, where the columns below lack it
    const two = barCols(met, true, [])[1];
    if (!['ets1', 'ets10', 'sedi50', 'fbi1'].includes(two)) col(colName(two), 'num', num(two, ''));
    if (met !== 'ets1') col(byId(RAIN_METRICS, 'ets1').label, 'num', num('ets1', ''));
    // named by its score, which is ETS at 1 mm whatever the chart shows (review, 23 Dec 2026)
    col((met === 'ets1' ? '' : colName('ets1') + ' ') + 'vs ' + refName(b), 'num', (m) => rainVsCell(m, b, i),
      colName('ets1') + ' minus that of the reference model; positive is better');
    for (const [id, cls] of [['ets10', 'opt'], ['sedi50', 'opt'], ['fbi1', 'opt2']]) {
      if (id !== met) col(byId(RAIN_METRICS, id).label, 'num ' + cls, num(id, cls));
    }
    const pt = thrOf(met) === '10' ? '10' : '1';
    col('Caught ' + mm(pt) + ', %', 'num', pctCell('caught' + pt, i), 'Of the observed totals of at least ' + pt + ' mm, the share that was forecast (hit rate)');
    col('False alarms ' + mm(pt) + ', %', 'num', pctCell('false' + pt, i), 'Of the forecast totals of at least ' + pt + ' mm, the share that did not come (false alarm ratio)');
    col('Days', 'num', (m) => daysCell(b, m, i, few.includes(m)), DAYS_TITLE);
    drawRows(b, cols, group, few);
    renderAbsent(b, (m) => m.runs[i] > 0, (md) => param().models.includes(md.id));
    // the totals at the other thresholds, as the line under the title gives the chosen one; no list of zeros
    const t0 = thrOf(met) || '1';
    const ev = ['1', '10', '50'].filter((t) => t !== t0 && b.events[t][i] > 0).map((t) => fmtCount(b.events[t][i]) + ' of ' + t + NB + 'mm or more');
    // a table column with no value in any row says why (fix check, 23 Dec 2026: SEDI ≥ 50 mm was all dashes)
    const empty = [two, 'ets1', 'ets10', 'sedi50', 'fbi1'].filter((id, j, a) => a.indexOf(id) === j && id !== met && present.length &&
      present.every((m) => scoreAt(b, m, id, i) === null)).map((id) => 'No ' + colName(id) + ' for any model: ' +
      (id.startsWith('sedi') ? 'it needs at least one hit, one miss and one false alarm.' : 'no total of ' + thrOf(id) + NB + 'mm or more.'));
    $('cases').textContent = (group.length ? 'Station totals in the shared sample: ' + (ev.length ? andList(ev) + '; mean ' : 'mean ') +
      fmtNum(b.mean_obs[i], 1) + NB + 'mm a day. ' : '') + casesNote(b, present, i, few) + (empty.length ? ' ' + empty.join(' ') : '');
  }

  /* ---------------------------------------------------------------- bar chart, the first screen */

  /** The values of a score at lead index i that set its axis: those of the rows drawn as bars (the shared sample),
   *  so a model scored on its own days, drawn as a number only, cannot squeeze them; every model's when none
   *  shares a sample. */
  function sampleValues(b, id, i, drawn) {
    const vals = (list) => list.map((m) => scoreAt(b, m, id, i)).filter((v) => v !== null);
    const v = vals(drawn);
    return v.length ? v : vals(b.models);
  }

  /** The rows at lead index i: the shared sample in the order of the table (rank, then score, no score last), then
   *  the models scored on their own days, most days first. A rain model joins with any day at this lead; when the
   *  chosen score is undefined for the whole shared sample, it has no rows and the chart says why. */
  function groupsAt(b, i, met, rain) {
    const ranked = isRanked(b);
    const key = (v) => (v === null ? Infinity : rain ? rainKey(met, v) : met === 'bias' ? Math.abs(v) : v);
    const on = b.models.filter((m) => (rain ? m.runs[i] > 0 : scoreAt(b, m, met, i) !== null));
    let group = on.filter((m) => inSample(b, m, i));
    if (!group.some((m) => scoreAt(b, m, met, i) !== null)) group = [];
    group = group.map((m) => ({ m, k: rankKey(ranked && m.ranked ? m.rank[i] : null), s: key(scoreAt(b, m, met, i)) }))
      .sort((a, z) => a.k - z.k || a.s - z.s).map((r) => r.m);
    return [group, ownOrder(on.filter((m) => !inSample(b, m, i)), i, (id) => model(id).name)];
  }

  /** Tooltip lines of one row: the chosen score, the model, the difference from the reference, the other scores,
   *  and the days it is scored on. ctx: refIn (the reference is above the line here), days (shared days, or 0
   *  when the board does not say), explicit (the board marks the shared sample per lead). */
  function barTip(b, m, i, own, cols, ctx) {
    const md = model(m.model);
    const rain = isRain(param());
    const ref = refName(b);
    const unit = (k) => (rain || k === 'activity' ? '' : ' ' + du(b.unit));
    const val = (k) => { const x = scoreAt(b, m, k, i); return x === null ? 'no value' : fmtVal(k, x) + unit(k); };
    const v = scoreAt(b, m, S.m, i);
    const out = [colName(S.m) + ': ' + val(S.m), md.name + ', ' + kindText(md) + ', ' + md.producer];
    // The difference from the reference. Above the line only while the reference is above it too: at +198 h IFS
    // was below the line and the rain tooltips compared on other days (review, 23 Dec 2026). Below the line it is
    // paired on the model's own days and says so. Rain: the paired ETS difference at 1 mm; at other thresholds the
    // plain difference inside the shared sample; none for frequency bias.
    const rr = b.models.find((x) => x.model === b.reference_model);
    let d = null;
    if (m.model !== b.reference_model && (own || ctx.refIn)) {
      if (!rain) d = m.skill_pct[i];
      else if (S.m === 'ets1') d = v === null ? null : m.ets_diff[i];   // the table's guard (fix check, 23 Dec 2026)
      else if (!own && !S.m.startsWith('fbi') && v !== null && rr && scoreAt(b, rr, S.m, i) !== null) d = v - rr[S.m][i];
    }
    const on = own ? ', on its own days' : '';
    if (m.model === b.reference_model) out.push('The reference model');
    else if (d !== null && d !== undefined && rain) {
      // named by its score, as the table's column of ETS at 1 mm can show another (review, 23 Dec 2026)
      const t = fmtNum(Math.abs(d), 3);
      out.push((Number(t) === 0 ? 'The same ' + colName(S.m) + ' as ' + ref : colName(S.m) + ' ' + t + (d < 0 ? ' lower' : ' higher') + ' than ' + ref) + on);
    } else if (d !== null && d !== undefined) {
      const pc = (x) => fmtNum(Math.abs(x), 1) + ' %';
      const name = b.rank_metric.toUpperCase();
      const lo = m.skill_lo[i];
      const hi = m.skill_hi[i];
      out.push((Number(fmtNum(Math.abs(d), 1)) === 0 ? 'The same ' + name + ' as ' + ref : pc(d) + (d > 0 ? ' smaller ' : ' larger ') + name + ' than ' + ref) + on +
        (lo === null || hi === null || lo === undefined || hi === undefined ? ''
          : '; 95 % interval ' + (lo > 0 ? pc(lo) + ' to ' + pc(hi) + ' smaller' : hi < 0 ? pc(hi) + ' to ' + pc(lo) + ' larger' : pc(lo) + ' larger to ' + pc(hi) + ' smaller')));
    }
    const others = (rain ? [] : ['rmse', 'mae', 'bias']).concat(cols.map((c) => c.id)).filter((k, j, a) => k !== S.m && a.indexOf(k) === j);
    if (others.length) out.push(others.map((k) => colName(k) + ': ' + val(k)).join(' · '));
    const n = ownDays(b, m, i);
    const shared = ctx.below ? ' shared above the line' : ' the models shown share';
    out.push(!ctx.explicit ? 'Scored on ' + m.runs[i] + ' of ' + b.runs_expected[i] + ' days'
      : own ? (n === null ? 'Scored on its own days' : 'Scored on its own ' + n + ' of ' + b.runs_expected[i] + ' days')
        : ctx.days ? 'Scored on the ' + (ctx.days === 1 ? 'one day' : ctx.days + ' days') + shared : 'Scored on the days' + shared);
    return out;
  }

  /** The tooltip of a row at (x, y) in the window, under its anchor; above the anchor (top) where the window ends
   *  first (review, 23 Dec 2026: at 200 % zoom a focused row's tooltip fell below the window). */
  function showTip(lines, x, y, top) {
    const tip = $('tip');
    tip.className = 'tip wide';
    tip.replaceChildren(...lines.map((t, k) => el(k ? 'span' : 'b', { text: t })));
    tip.hidden = false;
    const h = tip.offsetHeight;
    const yy = y + h > innerHeight - 8 && top !== undefined && top - h - 6 >= 8 ? top - h - 6 : y;
    tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, Math.max(8, x)) + scrollX + 'px';
    tip.style.top = yy + scrollY + 'px';
  }

  /** One column of the chart at lead index i: its score, axis, ticks, head, and the words at the ends of an axis
   *  that runs both ways. The axis fits the lead time shown; the panels by lead time below keep one span. */
  function barColumn(b, id, k, i, drawn) {
    const ax = barAxis(sampleValues(b, id, i, drawn), id);
    const ticks = axisTicks(ax, id, k);
    const line = (v, c) => 'linear-gradient(var(' + c + '),var(' + c + ')) ' + barPos(ax, v) + '% 0/1px 100% no-repeat';
    return { id, k, ax, two: ax.base > ax.lo || ax.log, ticks, head: colHead(b.unit, id),
      ends: id === 'bias' ? ENDS[param().id] : ENDS[id.replace(/\d+$/, '')] || null,
      bg: [line(ax.base, '--ink-3')].concat(ticks.map((t) => t[0]).filter((v) => v !== ax.base).map((v) => line(v, '--grid'))).join(',') };
  }

  /** One cell of a row. Above the line: a bar from the base, the number at its end in the chosen column; a value
   *  past the axis (frequency bias beyond 1/8 or 8) runs to the end with a break mark and its number. Below the
   *  line: the number alone, no bar on the shared scale (review, 23 Dec 2026: hollow bars invited the comparison
   *  the line forbids). No value: says so, so an empty track does not read as the best value. */
  function barCell(c, v, m, isOwn, flat) {
    const tr = el('span', { class: 'btrack k' + c.k + (c.two && !flat ? ' two' : '') + (c.room ? ' room' : '') });
    const x0 = flat ? 0 : barPos(c.ax, c.ax.base);
    const at = (n, x) => { n.style.left = x + '%'; return n; };
    if (isOwn) {
      // the number alone, or "no value" as in the rows above (review, 23 Dec 2026: a bare dash was explained nowhere)
      const mid = c.two && !flat ? ' mid' : '';
      tr.classList.add('txt');
      tr.append(at(v === null ? el('span', { class: 'bnone' + mid, text: 'no value' }) : el('span', { class: 'bnum' + mid, text: fmtVal(c.id, v) }), x0));
      return tr;
    }
    tr.style.background = c.bg;
    if (v === null) {
      tr.append(at(el('span', { class: 'bnone', text: 'no value' }), x0));
      return tr;
    }
    const p = barPos(c.ax, v);
    const cut = cutOf(c.ax, v);
    const neg = p < x0;
    const bar = el('span', { class: 'bbar ' + kindClass(m.model) + (neg ? ' neg' : '') + (cut ? ' cut' : '') });
    bar.style.left = Math.min(p, x0) + '%';
    bar.style.width = Math.max(0.5, Math.abs(p - x0)) + '%';
    tr.append(bar);
    if (!c.k || cut) {
      // a side column's number goes past the end of the track, in the room its column keeps there (c.room), so it
      // hides neither the bar's length nor its break mark (review, 23 Dec 2026)
      const val = el('span', { class: 'bval' + (c.k ? ' end' : ''), text: fmtVal(c.id, v) });
      if (c.k) val.style[neg ? 'right' : 'left'] = '100%';
      else val.style[neg ? 'right' : 'left'] = (neg ? 100 - p : p) + '%';
      tr.append(val);
    }
    return tr;
  }

  /** Hide tick labels that would touch, after layout: every step-th label counted from the base, with the smallest
   *  step that fits, and the two ends. Where the ends and the base still touch, the base label goes when it sits
   *  midway (its line stays), else the end nearer to it; where the two ends touch, only the base stays (review,
   *  23 Dec 2026: on phones the ticks of the chosen column printed on top of each other). */
  function fitTicks() {
    for (const t of document.querySelectorAll('#bars-rows .bticks')) {
      const s = [...t.querySelectorAll('span')];
      s.forEach((x) => { x.style.visibility = ''; });
      if (s.length < 2) continue;
      const r = s.map((x) => x.getBoundingClientRect());
      const fits = (idx) => idx.every((a, j) => !j || r[idx[j - 1]].right + 4 <= r[a].left);
      const last = s.length - 1;
      const b0 = Math.max(0, s.findIndex((x) => x.classList.contains('base')));
      let keep = null;
      for (let step = 1; step <= last && !keep; step++) {
        const idx = s.map((_, j) => j).filter((j) => j === 0 || j === last || (j - b0) % step === 0);
        if (fits(idx)) keep = idx;
      }
      if (!keep && b0 > 0 && b0 < last) {
        const c = (r[b0].left + r[b0].right) / 2;
        const drop = Math.abs(c - (r[0].left + r[last].right) / 2) < 2 ? b0 : c - r[0].left < r[last].right - c ? 0 : last;
        keep = [0, b0, last].filter((j) => j !== drop);
      }
      if (!keep || !fits(keep)) keep = [b0];
      s.forEach((x, j) => { if (!keep.includes(j)) x.style.visibility = 'hidden'; });
    }
  }

  /** Put the two end words of a narrow axis on two lines, where they would touch on one. */
  function fitAxisWords() {
    for (const row of document.querySelectorAll('#bars-rows .baxis')) {
      row.classList.remove('stack');
      row.classList.toggle('stack', [...row.querySelectorAll('.bticks')].some((t) => {
        const lo = t.querySelector('em.lo');
        const hi = t.querySelector('em.hi');
        return !!lo && !!hi && lo.getBoundingClientRect().right + 8 > hi.getBoundingClientRect().left;
      }));
    }
  }

  /** The bar chart at the chosen lead time: one row per model and a column for the chosen score with one or two
   *  beside it (barCols). The scale and the words at its ends sit over the bars (review, 23 Dec 2026: they were
   *  below the last row, far from the first bar). The models scored on their own days sit under a rule, with their
   *  numbers only. */
  function renderBars(b) {
    const i = leadIndex(b.leads, S.lead);
    const met = S.m;
    const p = param();
    const rain = isRain(p);
    const ranked = isRanked(b);
    const [group, own0] = groupsAt(b, i, met, rain);
    const box = $('bars-rows');
    const tip = $('tip');
    const t = thrOf(met) || '1';
    tip.hidden = true;
    box.onkeydown = null;
    const explicit = b.models.some((m) => Array.isArray(m.in_sample));
    const rr = b.models.find((x) => x.model === b.reference_model);
    const act = hasAct(b);
    const ids = barCols(met, rain, p.shown || [], act);
    // A model below the line keeps its row while the shared sample is drawn, "no value" where it has none (review,
    // 23 Dec 2026: AIFS Single left the Greek rain chart without a word). With no shared sample drawn, a model with
    // no value at all is named under the chart instead.
    const has = (m) => ids.some((id) => scoreAt(b, m, id, i) !== null);
    const own = group.length ? own0 : own0.filter(has);
    const gone = group.length ? [] : own0.filter((m) => !has(m));
    const ctx = { refIn: refIn(b, i), days: explicit ? sharedDays(b, group, i) : 0, explicit, below: own.length > 0 };
    const drawn = group.filter((m) => scoreAt(b, m, met, i) !== null).length;
    const [head, text] = noticeParts(b, !!windowSpec().ranked, refName(b), explicit ? group.length : 0, ctx.days,
      { below: own.length > 0, drawn, events: rain && group.length ? b.events[t][i] : undefined, t });
    const ties = ranked && group.some((m) => /=$/.test(m.rank[i] || ''));
    const out = [el('div', { class: 'bgroup' }, el('span', { class: 'bcav' }, head ? el('b', { text: head }) : null, head ? text
      : (ranked ? 'Ranked on ' + (rain ? colName('ets1') : b.rank_metric.toUpperCase()) + '.' + (ties ? ' A rank with "=" is too close to tell from the rank above.' : '') + ' ' : '') + text),
    group.length ? el('span', { class: 'bkey', 'aria-hidden': 'true' }, el('span', { class: 'sw' }), 'Physics-based', el('span', { class: 'sw ai' }), 'AI') : null)];
    // the shared sample exists, but the score is undefined in it: no observed total at the threshold, or, for SEDI,
    // a hit rate or false-alarm rate of 0 or 1 for every model (mlb/score/rain.py)
    const undef = rain && b.cases[i] > 0 && !group.length;
    if (undef || !group.length && !own.length) {
      const e = undef ? b.events[t][i] : 0;
      out.push(el('p', { class: 'bempty', text: !undef ? 'No scores at ' + lab(S.lead) + ' yet.'
        : 'No ' + colName(met) + ' here: ' + (e ? 'the ' + fmtCount(b.cases[i]) + ' station totals shared hold ' + fmtCount(e) + ' of ' + t + NB + 'mm or more, too few to compute it.'
          : 'none of the ' + fmtCount(b.cases[i]) + ' station totals shared reached ' + t + NB + 'mm, so it cannot be computed.') }));
    }
    const notes = [];
    if (gone.length) {
      const pl = gone.length > 1;
      notes.push(andList(gone.map((m) => model(m.model).name)) + ', scored on ' + (pl ? 'their' : 'its') + ' own days, ' + (pl ? 'have' : 'has') + ' no value here either.');
    }
    if (!group.length && !own.length) {
      box.className = 'brows';
      box.replaceChildren(...out);
      $('bars-read').textContent = notes.join(' ');
      return;
    }
    const cols = ids.map((id, k) => barColumn(b, id, k, i, group));
    for (const c of cols) c.room = c.k > 0 && group.some((m) => cutOf(c.ax, scoreAt(b, m, c.id, i)));
    // every model below the line: their numbers only, with no scale to read them against (code review, 23 Dec 2026)
    const flat = !group.length;
    box.className = 'brows c' + cols.length + (ranked ? ' ranked' : '');
    out.push(el('div', { class: 'bhead', 'aria-hidden': 'true' }, el('span'), ...cols.map((c) => el('span', { class: 'bh k' + c.k },
      el('b', { text: c.head[0] }), el('span', { text: c.head[1] })))));
    if (!flat) {
      out.push(el('div', { class: 'brow baxis', 'aria-hidden': 'true' }, el('span'), ...cols.map((c) => {
        const a = el('span', { class: 'bticks k' + c.k + (c.two ? ' two' : '') + (c.room ? ' room' : '') });
        for (const [v, s] of c.ticks) {
          const x = barPos(c.ax, v);
          const n = el('span', { class: [x <= 0 ? 'a0' : x >= 100 ? 'a1' : '', v === c.ax.base ? 'base' : ''].join(' ').trim() || null, text: s });
          n.style.left = x + '%';
          a.append(n);
        }
        if (c.ends) a.append(el('em', { class: 'lo', text: '← ' + c.ends[0] }), el('em', { class: 'hi', text: c.ends[1] + ' →' }));
        return a;
      })));
    }
    const row = (m, isOwn) => {
      const lines = barTip(b, m, i, isOwn, cols, ctx);
      const rank = !isOwn && ranked && m.ranked && m.rank[i] ? m.rank[i] : '';
      const nd = isOwn ? ownDays(b, m, i) : null;
      const md = model(m.model);
      // the kind in words beside the name, so it is not told by the bar colour alone (review, 23 Dec 2026), and who
      // makes it (24 Dec 2026: two test readers asked who GEML, GDPS and CIRA are)
      const r = el('div', { class: 'brow' + (isOwn ? ' few' : ''), role: 'img', tabindex: '-1', 'aria-label': (rank ? 'Rank ' + rank + '. ' : '') + lines.join('. ') },
        el('span', { class: 'bname' }, rank ? el('span', { class: 'brank', text: rank }) : null, md.name,
          el('span', { class: 'bkind', text: md.producer + ' · ' + kindText(md) }),
          isOwn ? el('span', { class: 'bruns', text: nd !== null ? nd + ' of ' + b.runs_expected[i] + ' days' + (b.demo ? '' : ' at this lead') : 'days not counted' }) : null),
        ...cols.map((c) => barCell(c, scoreAt(b, m, c.id, i), m, isOwn, flat)));
      const show = () => { const c = r.querySelector('.bbar') || r; const q = c.getBoundingClientRect(); showTip(lines, q.left, q.bottom + 6, r.getBoundingClientRect().top); };
      r.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') showTip(lines, e.clientX + 12, e.clientY + 16, e.clientY - 8); });
      r.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') tip.hidden = true; });
      r.addEventListener('click', show);
      r.addEventListener('focus', show);
      r.addEventListener('blur', () => { tip.hidden = true; });
      return r;
    };
    out.push(...group.map((m) => row(m, false)));
    if (own.length) {
      const why = b.demo ? 'Fewer days so far' : 'Under 90 % of runs over all lead times';
      out.push(el('div', { class: 'bgroup below', text: why + ': scored on ' + (own.length > 1 ? 'their' : 'its') + ' own days, so not comparable with ' +
        (group.length ? 'the models above.' : own.length > 1 ? 'each other.' : 'other models.') }), ...own.map((m) => row(m, true)));
    }
    box.replaceChildren(...out);
    fitAxisWords();
    fitTicks();
    // one tab stop for the chart, on the row last focused; the arrow keys, Home and End move from row to row
    const rows = [...box.querySelectorAll('.brow[role="img"]')];
    const stop = (n) => rows.forEach((x) => { x.tabIndex = x === n ? 0 : -1; });
    if (rows.length) rows[0].tabIndex = 0;
    rows.forEach((r) => r.addEventListener('focus', () => stop(r)));
    box.onkeydown = (e) => {
      const k = rows.indexOf(document.activeElement);
      const to = k < 0 ? undefined : { ArrowDown: k + 1, ArrowUp: k - 1, Home: 0, End: rows.length - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      rows[Math.max(0, Math.min(rows.length - 1, to))].focus();
    };
    notes.push('Point at a row, tap it, or use the arrow keys for its numbers. More in the table below.');
    if (box.querySelector('.bbar.cut')) notes.push('A bar with a break runs past the scale; its number is beside it.');
    // why a mark says "no value", once per reason
    const why = new Set();
    for (const c of cols) {
      if (!group.concat(own).some((m) => scoreAt(b, m, c.id, i) === null)) continue;
      why.add(c.id === 'activity' ? 'No activity: it needs at least 10 runs at a station.'
        : c.id.startsWith('sedi') ? 'No SEDI: it needs at least one hit, one miss and one false alarm.'
          : rain ? 'No value below the line: no total of ' + thrOf(c.id) + NB + 'mm or more on that model\'s own days.'
            : 'No value: too few station checks to compute it.');
    }
    notes.push(...why);
    if (ids.includes('activity') && (met === 'rmse' || met === 'mae')) {
      notes.push('Activity is there because a forecast that plays safe, smoother than the weather, can have a smaller error without showing the ups and downs.');
    }
    if (!rain && (p.shown || []).includes('activity') && !act) {
      notes.push((b.window_days < 10 ? 'No activity in a ' + b.window_days + '-day window' : 'No activity yet') + ': it needs at least 10 runs at a station.');
    }
    if (!ctx.refIn && rr && group.length && rr.runs[i] > 0) notes.push(refName(b) + ' has fewer days at this lead time, so no model above the line is compared with it.');
    $('bars-read').textContent = notes.join(' ');
  }

  /* ---------------------------------------------------------------- small multiples */

  // Panel size in real pixels, measured from the grid cell, so text stays at its CSS size.
  let W = 260, H = 150, PT = 26;
  const PL = 34, PR = 10, PB = 20;

  function measurePanels() {
    const probe = el('div', { class: 'panel' });
    $('panels').replaceChildren(probe);
    W = Math.max(150, Math.floor(probe.clientWidth || 260));
    // a narrow panel puts its number under the name, so the name keeps 11 px or more (fix check, 23 Dec 2026)
    PT = W < 200 ? 40 : 26;
    H = Math.round(Math.min(170, Math.max(124, W * 0.58))) + PT - 26;
  }

  function renderPanels(b) {
    lastBoard = b;
    measurePanels();
    const i = leadIndex(b.leads, S.lead);
    const metric = S.m;
    const rain = isRain(param());
    const unit = rain ? '' : ' ' + du(b.unit);
    // the scores of each model at every lead time; a rain score where the shared sample saw no total is a gap
    const V = new Map(b.models.map((m) => [m.model, b.leads.map((_, k) => scoreAt(b, m, metric, k))]));
    const [y0, y1] = ySpan([...V.values()], metric);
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
    // a score with no score on either side draws no line, so it gets a dot (fix check, 23 Dec 2026)
    const ok = (v) => v !== null && v !== undefined;
    const solo = (vals) => b.leads.map((h, k) => (ok(vals[k]) && !ok(vals[k - 1]) && !ok(vals[k + 1])
      ? [x(h), y(Math.max(y0, Math.min(y1, vals[k])))] : null)).filter(Boolean);
    $('lt-title').textContent = rain ? 'Scores by lead time' : 'Error by lead time';
    const cap = colName(metric) + ' of ' + param().label.toLowerCase() + (rain ? ' against the end of the 24 hours, +' + b.leads[0] + NB + 'h to +' + b.leads[b.leads.length - 1] + NB + 'h' +
      (metric.startsWith('fbi') ? '; 1 is best. ' : '; higher is better. ') : ' in ' + du(b.unit) + ' against lead time, +6 h to +240 h. ') +
      regionLabel() + ', ' + pad2(S.run) + ' UTC runs, ' + b.window_days + '-day window. ';

    // the shared sample by score, then the models on their own days by days and name, never by score (review,
    // 23 Dec 2026: faded panels were ordered by a score that cannot be compared)
    const inS = b.models.filter((m) => inSample(b, m, i));
    const rows = (rain ? inS.map((m) => ({ m, s: rainKey(metric, V.get(m.model)[i]) })).sort((a, z) => a.s - z.s)
      : orderRows(inS.map((m) => ({ m, rank: null, score: V.get(m.model)[i] })), metric))
      .concat(ownOrder(b.models.filter((m) => !inSample(b, m, i)), i, (id) => model(id).name).map((m) => ({ m })));
    const paths = new Map(b.models.map((m) => [m.model, path(V.get(m.model))]));
    const solos = new Map(b.models.map((m) => [m.model, solo(V.get(m.model))]));
    // rain: the first, middle and last 24 hours, named by their day (fix check, 23 Dec 2026: "day 10" stood
    // beside the last total, which is day 9 of a 00 UTC run)
    const xt = rain ? [b.leads[0], b.leads[Math.floor(b.leads.length / 2)], b.leads[b.leads.length - 1]] : [24, 120, 240];
    const dec = Math.max(0, -Math.floor(Math.log10(niceStep(y1 - y0, 4)) + 1e-9));
    const out = [];
    let anyFew = false;
    for (const r of rows) {
      const m = r.m;
      const md = model(m.model);
      const k = kindClass(m.model);
      const vals = V.get(m.model);
      if (!vals.some((v) => v !== null)) continue;
      const few = vals[i] !== null && vals[i] !== undefined && !inSample(b, m, i);
      const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img' });
      const t = sv('title', {});
      // read aloud: "no value", not a dash, and the own days that the fading shows (review, 23 Dec 2026)
      t.textContent = md.name + ', ' + kindText(md) + ', ' + colName(metric) + ' at ' + lab(S.lead) + ': ' + (vals[i] === null ? 'no value' : fmtVal(metric, vals[i]) + unit) +
        (few ? ', on its own days at this lead time' : '');
      svg.append(t);
      for (const v of yt) {
        svg.append(sv('line', { x1: PL, x2: W - PR, y1: y(v), y2: y(v), class: v === 0 && metric === 'bias' ? 'zero' : 'grid' }));
        const lab = sv('text', { x: PL - 4, y: y(v) + 3.5, class: 'tick', 'text-anchor': 'end' });
        lab.textContent = fmtNum(v, dec);
        svg.append(lab);
      }
      for (const h of xt) {
        const lab = sv('text', { x: x(h), y: H - 5, class: 'tick', 'text-anchor': h >= 234 ? 'end' : 'middle' });
        lab.textContent = 'day ' + (rain ? rainDay(h) : h / 24);
        svg.append(lab);
      }
      for (const [id, d] of paths) {
        if (id === m.model) continue;
        if (d) svg.append(sv('path', { d, class: 'ctx' }));
        for (const [cx, cy] of solos.get(id)) svg.append(sv('circle', { cx, cy, r: 1.5, class: 'ctxdot' }));
      }
      svg.append(sv('line', { x1: x(S.lead), x2: x(S.lead), y1: PT - 4, y2: H - PB, class: 'event' }));
      const own = paths.get(m.model);
      if (own) svg.append(sv('path', { d: own, class: 'series ' + k }));
      for (const [cx, cy] of solos.get(m.model)) svg.append(sv('circle', { cx, cy, r: 2.5, class: 'dot ' + k }));
      if (vals[i] !== null && vals[i] !== undefined) svg.append(sv('circle', { cx: x(S.lead), cy: y(Math.max(y0, Math.min(y1, vals[i]))), r: 3.5, class: 'pt ' + k }));
      const name = sv('text', { x: 8, y: 17, class: 'name' });
      name.textContent = md.name;
      const num = sv('text', PT > 26 ? { x: 8, y: 31, class: 'val' } : { x: W - PR, y: 17, class: 'val', 'text-anchor': 'end' });
      num.textContent = vals[i] === null ? 'no value' : fmtVal(metric, vals[i]);
      svg.append(name, num, sv('rect', { x: PL, y: 0, width: W - PL - PR, height: H, class: 'hit' }));
      hover(svg, b, vals, md.name, x, unit, metric);
      anyFew = anyFew || few;
      out.push(el('div', { class: few ? 'panel few' : 'panel' }, svg));
    }
    $('panels').replaceChildren(...out);
    $('sm-cap').textContent = cap + (!out.length ? 'No scores to draw yet.' : 'Grey: the other models. Dashed line: ' +
      (rain ? 'the chosen 24 hours, ending at +' + S.lead + NB + 'h.' : lab(S.lead) + '.') +
      (anyFew ? ' Faded: scored on its own days at this lead time, so not comparable with the others.' : '') + ' Tap or click a panel to choose the lead time.');
    // rain: why lines break (fix check, 23 Dec 2026: the Greek panels broke at day 3, 4 and 7 with no word)
    const thr = thrOf(metric);
    const dry = rain && thr ? b.leads.filter((h, k) => b.events[thr][k] === 0).map((h) => String(rainDay(h))) : [];
    $('sm-note').textContent = !rain ? 'Each 6-hour step is another time of day, so the lines can zig-zag.'
      : (dry.length ? 'No lines at day ' + andList(dry) + ': no station total of ' + thr + NB + 'mm or more in those 24 hours. ' : '') +
        'A line breaks where there is no score.';
    // A long name on a narrow panel: shrink it until it clears the number.
    for (const svg of $('panels').querySelectorAll('svg')) {
      const name = svg.querySelector('text.name');
      const num = svg.querySelector('text.val');
      let size = 12;
      const room = PT > 26 ? W - 16 : W - PR - 8 - num.getComputedTextLength() - 8;
      while (size > 11 && name.getComputedTextLength() > room) {
        size -= 0.5;
        name.style.fontSize = size + 'px';
      }
    }
  }

  /** The numbers behind the panels: one row per lead time, one column per model; italics where a model is scored on its own days. */
  function renderLeadTable(b) {
    const met = S.m;
    const rain = isRain(param());
    const ms = b.models.filter((m) => b.leads.some((_, k) => scoreAt(b, m, met, k) !== null));
    const own = ms.some((m) => b.leads.some((_, k) => !inSample(b, m, k) && scoreAt(b, m, met, k) !== null));
    $('lt-table').replaceChildren(el('caption', { text: colName(met) + (rain ? '' : ', ' + du(b.unit)) + (own ? '. Italics: scored on its own days.' : '') }),
      el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: rain ? '24 hours' : 'Lead time' }), ...ms.map((m) => el('th', { scope: 'col', class: 'num', text: model(m.model).name })))),
      el('tbody', {}, ...b.leads.map((h, k) => el('tr', {}, el('th', { scope: 'row', text: lab(h) }),
        ...ms.map((m) => {
          const v = scoreAt(b, m, met, k);
          const own = !inSample(b, m, k) && v !== null;
          // the italics in words for a screen reader (review, 23 Dec 2026)
          return el('td', { class: 'num' + (own ? ' own' : '') }, fmtVal(met, v), own ? el('span', { class: 'vh', text: ', own days' }) : null);
        })))));
  }

  function leadAt(svg, ev, leads, x) {
    const box = svg.getBoundingClientRect();
    const px = (ev.clientX - box.left) * W / box.width;
    let best = leads[0];
    for (const h of leads) if (Math.abs(x(h) - px) < Math.abs(x(best) - px)) best = h;
    return best;
  }

  function hover(svg, b, vals, name, x, unit, metric) {
    const tip = $('tip');
    svg.addEventListener('pointermove', (ev) => {
      tip.className = 'tip';
      const h = leadAt(svg, ev, b.leads, x);
      const v = vals[leadIndex(b.leads, h)];
      tip.textContent = name + ', ' + lab(h) + ': ' + (v === null || v === undefined ? 'no value' : fmtVal(metric, v) + unit);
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
      if (k) h1.append(el('td', { class: 'gap', rowspan: '2' }));
      h1.append(el('th', { colspan: String(days.length), scope: 'colgroup', title: p.label }, shortParam(p)));
      for (const h of days) h2.append(el('th', { scope: 'col' }, dayLabel(h)));
    });
    let anyFew = false;
    let anyNoRef = false;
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
          if (md.id === b.reference_model) { row.append(el('td', { class: 'ref', title: md.name + ' is the reference: RMSE ' + fmtNum(v, 2) + ' ' + du(b.unit) }, el('span', { text: 'ref' }))); continue; }
          // above the line while the reference is not: compared on other days, so no colour (code review, 23 Dec 2026)
          if (inSample(b, bm, i) && !refIn(b, i)) {
            anyNoRef = true;
            row.append(el('td', { class: 'na', title: md.name + ', ' + p.label + ', ' + dayLabel(h) + ': ' + ref + ' has fewer days at this lead time' }, el('span', { text: '·' })));
            continue;
          }
          const s = bm.skill_pct[i];
          const d = s === null || s === undefined ? null : -s;
          const few = !inSample(b, bm, i);
          anyFew = anyFew || few;
          // coloured by the number printed: −1.5 printed as −2 was grey beside a blue −2 (fix check, 23 Dec 2026)
          row.append(el('td', { title: md.name + ', ' + p.label + ', ' + dayLabel(h) + ': RMSE ' + fmtNum(v, 2) + ' ' + du(b.unit) + ', ' + fmtPct(d) + ' vs ' + ref + (few ? ', on its own days' : '') },
            el('span', { class: few ? 'own' : heatClass(d === null ? null : Number(d.toFixed(0))), text: d === null ? DASH : signed(d, 0) })));
        }
      });
      return row;
    });
    $('heat').replaceChildren(el('thead', {}, h1, h2), el('tbody', {}, ...body));
    swipeHint();
    $('sc-cap').textContent = 'How much smaller or larger the typical miss (RMSE) of each model is than that of ' + ref + ', in %, ' +
      andList(days.map((h) => String(h / 24))) + ' days ahead. Blue: smaller, so closer to the stations; red: larger. The colours do not mean cold and warm. ' +
      regionLabel() + ', ' + pad2(S.run) + ' UTC runs, last ' + b0.window_days + ' days.';
    const steps = [['b4', '≤ −20', '20 % or more smaller'], ['b3', '−10', '10 to 20 % smaller'], ['b2', '−5', '5 to 10 % smaller'], ['b1', '−2', '2 to 5 % smaller'],
      ['n', '0', 'within 2 %'], ['r1', '+2', '2 to 5 % larger'], ['r2', '+5', '5 to 10 % larger'], ['r3', '+10', '10 to 20 % larger'], ['r4', '≥ +20', '20 % or more larger']];
    // the nine steps in one unbroken strip, so a phone does not wrap the scale in its middle (review, 23 Dec 2026)
    $('heat-legend').replaceChildren(el('em', { text: 'Smaller error' }), el('span', { class: 'scale' },
      ...steps.map(([c, t, d]) => el('span', { class: c, text: t, title: 'Error ' + d + (c === 'n' ? ' of ' : ' than ') + ref }))), el('em', { text: 'Larger error' }));
    // one reason that holds on every board: a scorecard can mix previews and full boards (review, 23 Dec 2026)
    $('heat-note').textContent = (anyFew ? 'Grey italics: scored on its own days only, so compared with ' + ref + ' on those days and not coloured. ' : '') +
      'Dash: the model does not forecast this. Dot: no forecast that far ahead, no scores yet' + (anyNoRef ? ', or ' + ref + ' has fewer days at that lead time' : '') + '.' +
      (b0.demo && windowSpec().ranked ? ' Not ranked yet.' : '');
  }

  /** The line that says the scorecard scrolls sideways, shown only while it does (fix check, 23 Dec 2026: on a phone
   *  only the temperature block showed, cut at its last column). */
  function swipeHint() {
    const box = $('heat').parentElement;
    $('sc-swipe').hidden = !$('heat').rows.length || box.scrollWidth <= box.clientWidth + 1;
  }

  /* ---------------------------------------------------------------- notes */

  function renderDetails(b) {
    const q = b.qc_rejected || {};
    $('qc-title').textContent = (isRain(param()) ? 'Station totals' : 'Station checks') + ' removed by quality control in this period, summed over all lead times';
    $('qc').replaceChildren(...(isRain(param()) ? RAIN_QC : QC_LABELS).map(([k, t]) => el('tr', {}, el('td', { text: t }), el('td', { class: 'num', text: fmtCount(q[k] || 0) }))));
    // The board-wide preview note names "shorter record" models that do share the sample at some lead times; the
    // chart and table say it per lead time (23 Dec 2026), so that note is left out here.
    $('notes').replaceChildren(...(b.notes || []).filter((t) => !t.startsWith('Demo, not ranked')).map((t) => el('li', {}, t)));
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
    if (S.view === 'simple') { lastBoard = null; Simple.draw(b); return; }
    for (const id of SECTIONS) $(id).hidden = false;
    renderTable(b);
    renderBars(b);
    renderPanels(b);
    renderLeadTable(b);
    renderDetails(b);
    if (scorecardNear) return renderScorecard(my, b);
  }

  function showEmpty(text) {
    $('board-msg').textContent = text;
    $('tip').hidden = true;
    for (const id of SECTIONS) $(id).hidden = true;
    lastBoard = null;
    for (const id of ['qc', 'notes', 'absent', 'cases', 'bars-rows', 'bars-read']) $(id).replaceChildren();
    if (Simple) Simple.draw(null);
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

  /** Follow a link to a part of the page. A part of the detailed view opens that view first, as a step Back undoes;
   *  typed: the address already is that step. */
  async function goTo(id, typed) {
    if (S.view === 'simple' && $(id) && $(id).closest('#detailed')) {
      tabView('detailed');
      history[typed ? 'replaceState' : 'pushState'](null, '', $('v-detailed').getAttribute('href'));
      readState();
      await render();
    }
    if (jump(id, true) && typed) writeState();
  }

  async function init() {
    const first = location.hash.slice(1);
    const section = first && !first.includes('=') ? first : '';
    try {
      await renew();
    } catch (err) {
      $('updated').textContent = 'Could not load the data: ' + err.message;
      return;
    }
    readState();
    buildControls();
    if (Simple) Simple.init({ el, sv, S, set, M: () => M, model, param, board: loadBoard, here, getJson, getText: async (url) => (await get(url)).text(), renew, hash: (changes) => hashOf({ ...S, ...changes }) });
    writeState();
    window.addEventListener('hashchange', () => {
      if (!location.hash.includes('=')) { goTo(location.hash.slice(1), true); return; }
      readState();
      tabView(S.view); // Back changes the view of the tab too
      writeState();
      render();
    });
    document.addEventListener('click', (e) => {
      const a = e.target.closest && e.target.closest('a[href^="#"]');
      const id = a && a.getAttribute('href').slice(1);
      if (id && $(id)) { e.preventDefault(); goTo(id); }
    });
    let rt = 0;
    window.addEventListener('resize', () => {
      clearTimeout(rt);
      rt = setTimeout(() => {
        if (S.view === 'simple') Simple.resize();
        else if (lastBoard && !$('lead-time').hidden) { renderPanels(lastBoard); fitAxisWords(); fitTicks(); swipeHint(); }
      }, 150);
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('tip').hidden = true; });
    // On a phone the menus fold under one line, so the chart is on the first screen (review, 23 Dec 2026: only
    // one or two bars showed under six menus); wider screens always show them.
    // Up to 500 px (fix check, 23 Dec 2026: at 450 px two bars showed under the open menus; at 520 px, four).
    const narrow = matchMedia('(max-width: 500px)');
    const fold = () => { $('menus').open = !narrow.matches; };
    fold();
    narrow.addEventListener('change', fold);
    // printing: the folded tables open, then close again (fix check, 23 Dec 2026)
    let shut = [];
    window.addEventListener('beforeprint', () => { shut = [...document.querySelectorAll('details.tview:not([open])')]; for (const d of shut) d.open = true; });
    window.addEventListener('afterprint', () => { for (const d of shut) d.open = false; shut = []; });
    try {
      await render();
    } finally {
      if (!scorecardNear) {
        const io = new IntersectionObserver((es) => {
          if (!es.some((e) => e.isIntersecting)) return;
          io.disconnect();
          scorecardNear = true;
          if (lastBoard) renderScorecard(token, lastBoard);
        }, { rootMargin: '200px 0px' });
        io.observe($('scorecard'));
      }
    }
    if (section) jump(section, false);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
