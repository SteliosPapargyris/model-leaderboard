/* The simple view: the scores of the detailed view in plain words, for readers who follow the weather and know no
 * score (24 Dec 2026). One list for a weather, a place and a day: of 100 forecasts, how many came close; for rain, how
 * many rainy days were forecast and how many rain forecasts came true. Then, for each model, how many days ahead that
 * still beats having no forecast. app.js holds the state and the data and calls init, draw and resize.
 * Test readers and reviewers went through it the same day; most of the words and limits below come from what they did
 * not understand or could refute.
 * The functions above the DOM part are pure; tests/test_site_static.py runs them in node against hand-made boards. */
(function () {
  'use strict';

  const NB = '\u00a0';
  // The name readers look for, and who makes the model. Two test readers looked for ECMWF and did not find "IFS 0.25"
  // (24 Dec 2026). The list keeps this order where no score orders it.
  const NAMES = {
    ifs025: ['ECMWF IFS', 'ECMWF, Europe'], aifs_single: ['ECMWF AIFS', 'ECMWF, Europe'],
    gfs025: ['GFS', 'NOAA, United States'], aigfs: ['AIGFS', 'NOAA, United States'],
    icon: ['ICON', 'DWD, Germany'], aicon: ['AICON', 'DWD, Germany'],
    gdps: ['GEM', 'ECCC, Canada'], geml: ['GEML', 'ECCC, Canada'],
    cira_graphcast_gfs: ['GraphCast', 'Google DeepMind'],
  };
  const ORDER = Object.keys(NAMES);
  // test readers did not know who is behind GEML, AIGFS or ECCC, or which one "the European model" is (24 Dec 2026)
  const PAIRS = 'Four centres run one of each: Europe (ECMWF) IFS and AIFS, the United States (NOAA) GFS and AIGFS, Germany (DWD) ICON and AICON, Canada (ECCC) GEM and GEML.';
  const KNOWN = ['ifs025', 'gfs025']; // the two models readers ask about first: the answer always gives their numbers
  const MARGIN = 3; // of 100: less than this over the line without a forecast is hardly better than no forecast
  const MIN_RAINY = 25; // on fewer station days with that much rain, no numbers
  // config.GROUP_MIN_DAYS: on fewer days with checks no model is called closest, and a day does not count for the days ahead
  const MIN_DAYS = 10;
  const NAMED = 4; // more models than this in front are counted, not named
  // The hour the view opens with, of the two: early afternoon in Europe. 00 UTC is the night there, and a test reader who
  // sails asked for the day (24 Dec 2026). Rain has the default run only.
  const HOUR = 12;

  /* What a reader can choose. p: the parameter of the board; f: from its unit to the one shown. For rain, t: the
   * millimetres that count as rain. menu: a shorter name for the menu of a phone. */
  const WEATHER = [
    { p: 't2m', label: 'Temperature', it: 'temperature', unit: '°C', f: 1, ends: ['too cold', 'too warm'] },
    { p: 'precip24', t: '1', label: 'Rain', it: 'rain' },
    { p: 'precip24', t: '10', label: 'Rain of 10' + NB + 'mm or more', menu: 'Rain, 10+' + NB + 'mm', it: '10' + NB + 'mm or more' },
    { p: 'wspd10', label: 'Wind', it: 'wind speed', unit: 'km/h', f: 3.6, ends: ['too weak', 'too strong'] },
    { p: 'mslp', label: 'Air pressure', it: 'pressure', unit: 'hPa', f: 1, ends: ['too low', 'too high'] },
    { p: 'td2m', label: 'Dewpoint', it: 'dewpoint', unit: '°C', f: 1, ends: ['too dry', 'too moist'] },
  ];
  // in the menu, and in a sentence
  const PLACES = { global: ['Whole world', 'worldwide'], europe: ['Europe', 'in Europe'], greece: ['Greece', 'in Greece'] };

  /* ---------------------------------------------------------------- numbers, all as counts of 100 */

  const of100 = (v) => (v === null || v === undefined ? null : Math.round(100 * v));
  const at = (list, i) => (Array.isArray(list) && list[i] !== undefined ? list[i] : null);

  /** The weather of the state: the parameter, and for rain the millimetres of the score (ets1 or ets10). */
  function weatherOf(p, m) {
    return WEATHER.find((w) => w.p === p && (!w.t || w.t === (/10$/.test(m) ? '10' : '1'))) || null;
  }

  /** The day a 24 h rain total belongs to: the one that holds 18 of its hours, as in app.js. */
  const rainDay = (h) => Math.ceil((h - 12) / 24);

  /** The whole days on a board, as [day, index into its lists]. */
  function daysOn(b, W) {
    return b.leads.map((h, i) => [W.t ? rainDay(h) : h / 24, i]).filter(([d]) => Number.isInteger(d) && d > 0);
  }

  /** The numbers of a model at index i. [close] of 100 forecasts; for rain [came true, were forecast]: of 100 rain
   *  forecasts the ones that came true, of 100 rainy days the ones that were forecast. The first is held against the line. */
  function numbers(W, m, i) {
    if (!W.t) return [of100(at(m.close_share, i))];
    const f = at(m['false' + W.t], i);
    return [f === null ? null : 100 - of100(f), of100(at(m['caught' + W.t], i))];
  }

  /** The line without a forecast at index i, of 100. Each station's average of these weeks; for rain, how often it
   *  rained, which is how often a forecast of rain on every day comes true. Null where the board gives none. */
  function lineAt(b, W, i) {
    if (!W.t) return of100(at((b.usual || {}).close_share, i));
    const n = at((b.events || {})[W.t], i);
    const all = at(b.cases, i);
    return n === null || !all ? null : of100(n / all);
  }

  /** The score that orders a model at index i, higher first. */
  const scoreOf = (W, m, i) => at(W.t ? m['ets' + W.t] : m.close_share, i);
  const daysAt = (b, i) => at(b.shared_days, i) || 0;
  /** Its group on the board: models with one number are not clearly apart. Null where the board cannot tell: too few days,
   *  or a board from before 24 Dec 2026. */
  const groupOf = (b, W, m, i) => (daysAt(b, i) < MIN_DAYS ? null : at(W.t ? m['ets' + W.t + '_group'] : m.close_group, i));

  const rankOf = (id) => (ORDER.includes(id) ? ORDER.indexOf(id) : ORDER.length);
  const inSample = (b, m, i) => (Array.isArray(m.in_sample) ? !!m.in_sample[i] : b.ranked ? !!m.ranked : true);

  /** The models at index i. shown: compared on the same days, by group and then by the printed score; early: fewer days
   *  so far, no numbers; none: no forecast of this weather or not this far ahead. */
  function rowsAt(b, W, i, ids) {
    const by = new Map(b.models.map((m) => [m.model, m]));
    const out = { shown: [], early: [], none: [] };
    for (const id of ids.slice().sort((a, z) => rankOf(a) - rankOf(z))) {
      const m = by.get(id);
      if (!m) out.none.push(id);
      else if (m.runs[i] > 0 && inSample(b, m, i) && scoreOf(W, m, i) !== null && !numbers(W, m, i).includes(null)) out.shown.push(m);
      else out.early.push(id);
    }
    const g = (m) => (groupOf(b, W, m, i) === null ? Infinity : groupOf(b, W, m, i));
    out.shown.sort((a, z) => (g(a) === g(z) ? 0 : g(a) - g(z)) || scoreOf(W, z, i) - scoreOf(W, a, i));
    return out;
  }

  /** The group of each row. A model that prints the same number as the one above it goes with that one, as a reader
   *  cannot see what sets them apart; not for rain, which is ordered by a score that the list does not print. */
  function groupsOf(b, W, shown, i) {
    const g = [];
    shown.forEach((m, k) => {
      const own = groupOf(b, W, m, i);
      g.push(k && own !== null && !W.t && numbers(W, m, i)[0] === numbers(W, shown[k - 1], i)[0] ? g[k - 1] : own);
    });
    return g;
  }

  /** How many days ahead a model still beats having no forecast: the last day with a share at least MARGIN over the line,
   *  before two days in a row without one. One weak day does not end it: on 24 Dec 2026 it made "no day" of GEM's wind in
   *  Greece, 2, 9 and 6 over the line on days 1 to 3. of: the last day with both numbers and MIN_DAYS days of checks.
   *  Null where there is none. */
  function reach(b, W, m) {
    let last = 0;
    let of = 0;
    let weak = 0;
    for (const [d, i] of daysOn(b, W)) {
      const n = daysAt(b, i) >= MIN_DAYS && m.runs[i] > 0 && inSample(b, m, i) ? numbers(W, m, i)[0] : null;
      const line = lineAt(b, W, i);
      if (n === null || line === null) continue;
      of = d;
      if (weak > 1) continue;
      weak = n - line >= MARGIN ? 0 : weak + 1;
      if (!weak) last = d;
    }
    return of ? { last, of } : null;
  }

  /* ---------------------------------------------------------------- words */

  const list = (a) => (a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);
  const days = (n) => n + NB + (n === 1 ? 'day' : 'days');
  /** "7", "79 and 74" for two in their order, "62 to 64" for more. */
  const span = (a) => (Math.min(...a) === Math.max(...a) ? String(a[0]) : a.length === 2 ? a.join(' and ') : Math.min(...a) + ' to ' + Math.max(...a));

  /** "within 2 °C", "within 9 km/h": the limit of the manifest, in the unit shown. */
  const within = (W, close) => 'within ' + Math.round(close * W.f * 10) / 10 + NB + W.unit;

  /** A size in the unit shown, with one decimal and halves up: 1.65 is 1.7, though a computer holds a little less. */
  const size = (W, v) => (Math.round(Number((Math.abs(v) * W.f * 10).toFixed(6))) / 10).toFixed(1);
  const offWords = (W, v) => size(W, v) + NB + W.unit + ' off on average';

  /** "1.4 °C off on average", "0.5 °C too warm": the average miss, and the side it is on; '' where there is none. */
  function missWords(W, m, i) {
    const mae = at(m.mae, i);
    const bias = at(m.bias, i);
    if (mae === null || bias === null) return ['', ''];
    return [offWords(W, mae), size(W, bias) === '0.0' ? 'neither ' + W.ends[0] + ' nor ' + W.ends[1] : size(W, bias) + NB + W.unit + ' ' + W.ends[bias > 0 ? 1 : 0]];
  }

  const nameOf = (id) => (NAMES[id] ? NAMES[id][0] : id);

  /** What the board allows to say at index i, once for the answer over the list and for the list by kind of weather.
   *  state: 'dry' too few rainy days; 'none' no model has enough days; 'one' only one model; 'early' no groups yet;
   *  'line' no model clearly over the line without a forecast; 'few' only some of those in front; 'same' all in one
   *  group; 'top' some came closest. A model is named as closest only where the board can tell it from the next one (its
   *  group number). top: the group in front; over: the models clearly over the line; tied: how many rows, from the first
   *  on, the bracket holds. Those are the models the answer names: a test reader saw GEM in the bracket and not in the
   *  answer, and could not make the two agree (24 Dec 2026). */
  function verdict(b, W, i, ids) {
    const R = rowsAt(b, W, i, ids);
    const { shown } = R;
    const line = lineAt(b, W, i);
    const rainy = W.t ? at((b.events || {})[W.t], i) : null;
    const N = shown.map((m) => numbers(W, m, i));
    const g = groupsOf(b, W, shown, i);
    const top = shown.filter((m, k) => g[k] !== null && g[k] === g[0]);
    const over = line === null ? shown : shown.filter((m, k) => N[k][0] - line >= MARGIN);
    const state = W.t && rainy < MIN_RAINY ? 'dry' : !shown.length ? 'none' : shown.length === 1 ? 'one' : !top.length ? 'early'
      : !over.length ? 'line' : !W.t && over.length < top.length ? 'few' : top.length === shown.length ? 'same' : 'top';
    const named = { few: over.length, top: top.length, same: top.length }[state] || 0;
    return { ...R, state, line, rainy, N, g, top, over, tied: named > 1 ? named : 0, days: daysAt(b, i) };
  }

  /** Names of up to NAMED models, or how many there are: "GFS and GEM", "5 of the 6 models". */
  const who = (names, all) => (names.length > NAMED ? names.length + ' of the ' + all + ' models' : list(names));

  /** The answer over the list, as parts of one text; {b} is bold. o: b, W, i, close (the limit) and what verdict() gives. */
  function answer(o) {
    const { b, W, i, shown, state, line, N, top, over } = o;
    const say = (t, ...rest) => [{ b: t }, ...rest];
    if (state === 'dry') {
      return say('Too few rainy days to say.', ' Only ' + o.rainy + ' station days so far had ' + W.t + NB + 'mm or more. ' +
        (W.t === '1' ? 'Europe has more.' : 'Rain from 1' + NB + 'mm on, or Europe, has more.'));
    }
    if (state === 'none') return say('Too early to say:', ' no model has enough days yet.');
    // the numbers of the first n models, as a range where they differ
    const said = (n) => {
      const [a, z] = [0, 1].map((c) => span(N.slice(0, n).map((x) => x[c])));
      return W.t ? 'of 100 ' + rainForecasts(W) + ', ' + a + ' came true, and of 100 ' + rainyDays(W) + ', ' + z + ' were forecast'
        : 'of 100 forecasts, ' + a + ' were ' + within(W, o.close) + ' of the measured ' + W.it;
    };
    const all = shown.length;
    const best = W.t ? 'did best' : 'came closest';
    const named = (a) => ({ b: who(a.map((m) => nameOf(m.model)), all) });
    // the rain list gives the line beside its bars, so its sentence does not
    const without = W.t || line === null ? '' : ' Without a forecast it would be ' + line + '.';
    // the two models readers ask about first, where they come after the first n; not always the next in the list
    const known = (n) => {
      const r = W.t ? [] : shown.map((m, k) => [m, k]).filter(([m, k]) => k >= n && KNOWN.includes(m.model));
      return r.length ? ' For comparison, ' + list(r.map(([m, k], j) => nameOf(m.model) + (j ? ' ' : ' had ') + N[k][0])) + '.' : '';
    };
    if (state === 'one') return ['Only ', { b: nameOf(shown[0].model) }, ' has enough days so far: ' + said(1) + '.' + without];
    if (state === 'early') return say('Too early to say which model ' + best, ': ' + soFar(b, W, i) + '. ' + cap(said(all)) + '.' + without);
    // Where no model is clearly over the line, or only some of those in front, that is the answer. It comes before who was
    // closest: a test reader found GEM named as closest in Europe, and under it that it hardly beats having no forecast.
    const than = ' better than simply taking the average ' + W.it + ' of these weeks';
    if (state === 'line') {
      if (W.t) return say('No model was clearly better than a guess', ': ' + said(all) + '. Always saying ' + W.it + ' gets ' + line + '.');
      const under = line - Math.max(...N.map((n) => n[0])) >= MARGIN;
      return say('No model did' + (under ? '' : ' clearly') + than, ': ' + said(all) + '. The average gets ' + line + '.');
    }
    if (state === 'few') return ['Only ', named(over), ' did clearly' + than + ': ' + said(over.length) + '. The average gets ' + line + '.' + known(over.length)];
    if (state === 'same') return say('No clear difference between the ' + all + ' models yet:', ' ' + said(all) + '.' + without);
    return [named(top), ' ' + best + (top.length > 1 ? ', with no clear difference between them' : '') + ': ' + said(top.length) + '.' + known(top.length) + without];
  }

  /** The same answer in a few words, for the list by kind of weather: the ids of up to NAMED models, or a text. */
  function brief(v) {
    const first = { top: v.top, few: v.over }[v.state];
    if (first) return first.length > NAMED ? { text: first.length + ' of the ' + v.shown.length + ' models, with no clear difference' } : { ids: first.map((m) => m.model) };
    return { text: { dry: 'too few rainy days to say', line: 'no model clearly better than having no forecast',
      same: 'no clear difference between the ' + v.shown.length + ' models' }[v.state] || 'too early to say' };
  }

  const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
  /** "rainy days", "days with 10 mm or more"; "rain forecasts", "forecasts of 10 mm or more". */
  const rainyDays = (W) => (W.t === '1' ? 'rainy days' : 'days with ' + W.it);
  const rainForecasts = (W) => (W.t === '1' ? 'rain forecasts' : 'forecasts of ' + W.it);

  /** "19 days so far", "only 4 days and 58 station checks so far": the checks where they are few. */
  function soFar(b, W, i) {
    const n = daysAt(b, i);
    const c = at(b.cases, i);
    return (n < MIN_DAYS ? 'only ' : '') + days(n) + (!W.t && c !== null && c < 200 ? ' and ' + c + ' station checks' : '') + ' so far';
  }

  /** The line under the answer: how much it rests on, where the answer does not say it. */
  function basis(b, W, i, state) {
    if (state === 'early' || state === 'none') return '';
    if (b.ranked) return 'From the last ' + b.window_days + ' days.';
    return 'From ' + soFar(b, W, i) + (state === 'dry' || state === 'one' ? '.' : ', so the order can still change.');
  }

  /** How many days ahead the models beat having no forecast, as the end of a sentence. r: [name, reach] of each model.
   *  "all" is for models that last to the last day any model is checked on: ICON ends after 7 days, others after 10. */
  function reachText(b, W, r) {
    const got = r.filter(([, x]) => x);
    if (!got.length) {
      const n = daysOn(b, W).map(([, i]) => daysAt(b, i));
      const [lo, hi] = [Math.min(...n), Math.max(...n)];
      return 'too early to say' + (hi < MIN_DAYS ? ', only ' + (lo === hi ? '' : lo + ' to ') + days(hi) + ' so far.' : '. The stations do not have enough days yet to know what no forecast would get.');
    }
    const names = (f) => who(got.filter(([, x]) => f(x)).map(([n]) => n), got.length);
    const top = Math.max(...got.map(([, x]) => x.of));
    const ends = got.filter(([, x]) => x.last === top);
    const rest = got.filter(([, x]) => x.last < top).map(([, x]) => x.last);
    if (!rest.length) return (top > 1 ? 'all ' : 'the ') + days(top) + ' we check, for every model.';
    const [lo, hi] = [Math.min(...rest), Math.max(...rest)];
    if (!ends.length && lo === hi) return lo ? days(lo) + ' for every model.' : 'not even one day, for any model.';
    const first = ends.length ? 'all ' + days(top) + ' for ' + names((x) => x.last === top) : days(hi) + ' for ' + names((x) => x.last === hi);
    const between = rest.some((n) => n > lo && (ends.length || n < hi));
    const low = rest.filter((n) => n === lo).length;
    return first + ', and ' + (lo ? days(lo) : 'not even one') + ' for ' + (low > NAMED && !between ? 'the other ' + low : names((x) => x.last === lo)) +
      (between ? '; the others lie in between.' : '.');
  }

  const API = { WEATHER, NAMES, MIN_DAYS, of100, weatherOf, daysOn, numbers, lineAt, rowsAt, groupsOf, reach, reachText, list, days, span, within, missWords, verdict, answer, brief, basis, HOUR };
  if (typeof module === 'object' && module.exports) { module.exports = API; return; }

  /* ---------------------------------------------------------------- the page */

  let X = null; // from app.js: el, sv, S (the state), set, hash, board, M (the manifest), model, param
  let drawn = null; // what stands on the page: the o of the answer and the place
  let width = 0; // of the small charts
  let turn = 0; // of the list by kind of weather, which waits for more boards
  let go = false; // a link of that list was followed: to the new title, once it stands there
  let hour = HOUR; // the hour last chosen, which rain does not have
  const $ = (id) => document.getElementById(id);
  const key = (w) => w.p + (w.t ? '-' + w.t : '');
  const kind = (id) => (X.model(id).kind === 'AI' ? 'ai' : 'nwp');
  /** "AI", "physics", "physics, guided by AI", with the maker: the second line of a name. */
  const kindWords = (id) => (kind(id) === 'ai' ? 'AI' : 'physics') + (X.model(id).kind_note ? ', ' + X.model(id).kind_note : '');
  const maker = (id) => (NAMES[id] ? NAMES[id][1] : X.model(id).producer);

  function init(ctx) {
    X = ctx;
    const M = X.M();
    options('s-w', WEATHER.filter((w) => M.params.some((p) => p.id === w.p)).map((w) => [key(w), w.menu || w.label]));
    options('s-r', M.regions.map((r) => [r.id, PLACES[r.id] ? PLACES[r.id][0] : r.label]));
    $('s-w').addEventListener('change', (e) => { const w = WEATHER.find((x) => key(x) === e.target.value); X.set({ p: w.p, run: runOf(w), ...(w.t ? { m: 'ets' + w.t } : {}) }); });
    $('s-r').addEventListener('change', (e) => X.set({ r: e.target.value }));
    $('s-d').addEventListener('change', (e) => X.set({ lead: Number(e.target.value) }));
    $('s-other').addEventListener('click', otherHour);
  }

  /** The link to the other of the two hours. Like the links by kind of weather it takes the choice of the moment it is
   *  clicked: while a slow board loads, the page still shows the one before (code review, 24 Dec 2026). */
  function otherHour() {
    const other = X.M().run_hours.find((h) => h !== X.S.run);
    $('s-other').textContent = 'See ' + clock(other) + ' instead';
    $('s-other').setAttribute('href', X.hash({ run: other }));
  }

  /** The run of a kind of weather. By whole days it is the hour of its checks too; a rain total takes 24 hours. The hour
   *  is that of the state, not of the last board drawn, which can be older while a slow one loads. */
  function runOf(w) {
    const now = weatherOf(X.S.p, X.S.m);
    if (now && !now.t) hour = X.S.run;
    return w.t ? X.M().default.run_hour : hour;
  }

  function options(id, pairs) {
    $(id).replaceChildren(...pairs.map(([v, t]) => X.el('option', { value: String(v), text: t })));
  }

  /** Draw the view for the state, from its board; b null: there is none, and app.js says why over the view. */
  function draw(b) {
    const { S, el } = X;
    const W = weatherOf(S.p, S.m);
    const [first, follow] = [!drawn, go];
    [go, drawn] = [false, null];
    $('s-w').value = W ? key(W) : '';
    $('s-r').value = S.r;
    for (const id of ['s-now', 's-ahead']) $(id).hidden = !b || !W;
    turn++;
    if (!b || !W) { $('s-kinds').hidden = true; return; }
    const D = daysOn(b, W);
    options('s-d', D.map(([d, i]) => [b.leads[i], d]));
    $('s-d').value = String(S.lead);
    const i = b.leads.indexOf(S.lead);
    const day = D.find((x) => x[1] === i)[0];
    const place = PLACES[S.r] ? PLACES[S.r][1] : 'in ' + S.r;
    const o = { b, W, i, day, close: X.param().close, ...verdict(b, W, i, X.M().models.map((m) => m.id)) };
    const dry = o.state === 'dry';
    const title = W.label + ' ' + place + ', ' + days(day) + ' ahead';
    // a change in the menus is said aloud too; a followed link takes the focus to the title instead
    if (!first && !follow && title !== $('s-title').textContent) $('view-said').textContent = title;
    $('s-title').textContent = title;
    $('s-answer').replaceChildren(...answer(o).map((x) => (typeof x === 'string' ? x : el('strong', { text: x.b }))));
    // the hour of the checks, and the other one: they can have another order (temperature in Greece on 24 Dec 2026)
    $('s-hour').hidden = !!W.t;
    $('s-at').textContent = onClock(S.run);
    otherHour();
    $('s-basis').textContent = basis(b, W, i, o.state);
    $('s-list').replaceChildren(...(dry ? [] : listRows(o)));
    $('s-not').textContent = dry ? '' : left(o);
    $('s-how').replaceChildren(...(dry ? [] : how(o)));
    $('s-read').hidden = dry;
    drawn = [o, place];
    drawAhead(o, place);
    drawKinds(W, day, place, turn);
    if (follow) { $('s-title').focus({ preventScroll: true }); $('s-now').scrollIntoView(); }
  }

  /** Only the small charts depend on the width, and only on that: a redraw of the rest would drop the keyboard focus. */
  function resize() {
    if (drawn && $('s-panels').clientWidth !== width) drawAhead(...drawn);
  }

  /* ---------------------------------------------------------------- the list */

  function listRows(o) {
    const { el } = X;
    const { W, i, line, tied } = o;
    const guess = 'always saying ' + W.it;
    const longer = el('small', { text: 'Longer is better.' });
    const head = W.t ? ['Of 100 ' + rainForecasts(W) + ', how many came true', 'Of 100 ' + rainyDays(W) + ', how many were forecast']
      : ['Of 100 forecasts, how many were ' + within(W, o.close)];
    const cls = 'srow' + (W.t ? ' two' : '');
    const out = [el('div', { class: cls + ' shead', role: 'row' }, el('span', { role: 'columnheader', text: 'Model' }),
      ...head.map((t, k) => el('span', { role: 'columnheader' }, el('b', { text: t }), ' ', k ? null : longer)),
      W.t ? null : el('span', { role: 'columnheader', class: 'smiss' }, el('b', { text: 'How far off' })))];
    // what the bracket means, where it starts
    if (tied) out.push(el('div', { class: cls + ' skey', 'aria-hidden': 'true' }, 'no clear difference', el('i', {})));
    const label = (name, sub) => el('span', { class: 'sname', role: 'rowheader' }, el('b', { text: name }), ' ', sub ? el('small', { text: sub }) : null);
    // a bar on its track of 100, the line without a forecast through it, and the number
    const bar = (n, k, l, says, more) => el('span', { class: 'sbar', role: 'cell' }, el('span', { class: 'strack', 'aria-hidden': 'true' },
      k ? el('i', { class: 'sfill ' + k, style: 'width:' + n + '%' }) : null, l === null ? null : el('i', { class: 'sline', style: 'left:' + l + '%' }),
      // the dashed line says what it is where a reader meets it first
      l === null || !says ? null : el('small', { class: 'ssays', style: l > 60 ? 'right:' + (100 - l) + '%' : 'left:' + l + '%', text: W.t ? guess : 'without a forecast' })), el('b', { class: 'sn', text: n }), more || null);
    const miss = (a, more) => el('span', { class: 'smiss', role: 'cell' }, ...(a[0] ? [a[0], a[1] ? el('small', { text: a[1] }) : null] : []), more || null);
    o.shown.forEach((m, k) => {
      const n = numbers(W, m, i);
      const alike = k && k < tied ? el('span', { class: 'vh', text: ', no clear difference from ' + nameOf(o.shown[0].model) }) : null;
      out.push(el('div', { class: cls + (k || line === null ? '' : ' s1') + (k < tied ? (!k ? ' ta' : k === tied - 1 ? ' tz' : ' tm') : ''), role: 'row' },
        label(nameOf(m.model), kindWords(m.model) + ' · ' + maker(m.model)), bar(n[0], kind(m.model), line, !k),
        W.t ? bar(n[1], kind(m.model), null, false, alike) : miss(missWords(W, m, i), alike)));
    });
    if (line !== null && o.shown.length) {
      const mae = W.t ? null : at((o.b.usual || {}).mae, i);
      out.push(el('div', { class: cls + ' snone', role: 'row' }, W.t ? label(cap(guess)) : label('Without a forecast', 'always the average of these weeks'),
        bar(line, '', line), W.t ? bar(100, '', null) : miss([mae === null ? '' : offWords(W, mae), ''])));
    }
    return out;
  }

  const pad = (n) => String(n).padStart(2, '0');
  /** "02:00": an hour of UTC on the clock of the reader. */
  function clock(h) {
    const t = new Date();
    t.setUTCHours(h, 0, 0, 0);
    return pad(t.getHours()) + ':' + pad(t.getMinutes());
  }
  /** "02:00 on your clock (00 UTC)", for readers who do not live by UTC. */
  const onClock = (h) => (new Date().getTimezoneOffset() ? clock(h) + ' on your clock (' + pad(h) + NB + 'UTC)' : pad(h) + ':00 UTC');

  /** The models without a bar here, by reason, in one line. */
  function left(o) {
    const why = (id) => {
      const ends = X.model(id).max_lead_h;
      const last = ends ? Math.min(...Object.values(ends)) : Infinity;
      if (!X.param().models.includes(id)) return 'no ' + (o.W.t ? 'rain' : o.W.it) + ' in the data';
      if (o.b.leads[o.i] > last) return 'forecasts only ' + Math.floor(last / 24) + ' days ahead';
      return 'too few forecasts so far';
    };
    const by = new Map();
    for (const id of [...o.early, ...o.none]) by.set(why(id), [...(by.get(why(id)) || []), nameOf(id)]);
    return by.size ? 'Not in the list: ' + [...by].map(([t, names]) => list(names) + ' (' + t + ')').join('; ') + '.' : '';
  }

  /** How to read the list, in the words that stand on it. */
  function how(o) {
    const { el } = X;
    const { W } = o;
    const item = (b, t) => el('li', {}, el('b', { text: b }), ' ' + t);
    const out = [];
    if (W.t) {
      out.push(item('Look at both bars.', 'A model that always says ' + W.it + ' misses none of it, but is often wrong. The order counts both mistakes: ' + W.it + ' that was forecast and did not come, and ' + W.it + ' that came without a forecast.'));
      out.push(item('A day', 'is 24 hours at one station, from ' + onClock(6) + ' to the same hour of the next day.' + (W.t === '1' ? ' Rain means 1' + NB + 'mm or more.' : '')));
    } else {
      const c = o.close * W.f;
      const [x, off] = { t2m: [8, c], td2m: [5, c], wspd10: [20, c], mslp: [1015, c] }[W.p];
      if (W.p === 'td2m') out.push(item('Dewpoint', 'shows how moist the air is: the closer to the temperature, the more humid.'));
      out.push(item(cap(within(W, o.close)) + ':', 'a forecast of ' + x + NB + W.unit + ' counts when the station measured ' + (x - off) + ' to ' + (x + off) + NB + W.unit + '.'));
    }
    if (o.line !== null) {
      out.push(item('Dashed line:', W.t ? 'what you get by saying ' + W.it + ' every day, which is no better than a guess.' : 'what you get without a forecast, by always giving the station\u2019s own average of these weeks.'));
    }
    // two test readers asked what the bracket compares, and whether GEM is an AI model (24 Dec 2026)
    if (o.tied) out.push(item('Bracket:', 'the gap to the first model may be chance.' + (o.tied < o.shown.length ? ' Small gaps further down can be chance too.' : '')));
    const guided = o.shown.map((m) => X.model(m.model)).filter((m) => m.kind_note);
    const sw = (k) => el('i', { class: 'sw ' + k });
    out.push(el('li', {}, sw('nwp'), el('b', { text: 'Physics models' }), ' calculate the weather' + (guided.length ? '; ' + list(guided.map((m) => nameOf(m.id))) + (guided.length > 1 ? ' do' : ' does') + ' so ' + guided[0].kind_note : '') + '. ', sw('ai'), el('b', { text: 'AI models' }), ' learned it from many years of past weather. ' + PAIRS));
    return out;
  }

  /* ---------------------------------------------------------------- by kind of weather */

  /** Which model came closest for each kind of weather, at the same place and day; a kind is a link that puts it in the
   *  list on top. It needs the boards of the other kinds, so it comes after the rest of the view. */
  async function drawKinds(W, day, place, my) {
    const { el } = X;
    const kinds = WEATHER.filter((w) => X.M().params.some((p) => p.id === w.p));
    const runs = kinds.map(runOf);
    // one board that does not load leaves its own line without an answer
    const B = await Promise.all(kinds.map((w, k) => X.board(w.p, runs[k]).catch(() => undefined)));
    if (my !== turn) return;
    $('s-kinds').hidden = false;
    const ids = X.M().models.map((m) => m.id);
    const seen = []; // the days behind each line that names models
    let more = false; // does a line name more than one?
    const rows = kinds.map((w, k) => {
      const b = B[k];
      const D = b ? daysOn(b, w) : [];
      const x = D.find(([d]) => d === day);
      const v = x ? verdict(b, w, x[1], ids) : null;
      const s = v ? brief(v) : { text: D.length ? 'checked up to ' + days(D[D.length - 1][0]) + ' ahead' : b === null ? 'no data yet' : 'could not be loaded' };
      if (s.ids && !b.ranked) seen.push(v.days);
      if (s.ids && s.ids.length > 1) more = true;
      const name = w.menu || w.label;
      const goal = () => X.hash({ p: w.p, run: runOf(w), m: w.t ? 'ets' + w.t : 'rmse', lead: x ? b.leads[x[1]] : X.S.lead });
      const to = el('a', { href: goal(), text: name });
      to.addEventListener('click', (e) => { to.setAttribute('href', goal()); go = X.here(e); });
      return el('tr', {}, el('th', { scope: 'row' }, w === W ? el('b', { 'aria-current': 'true', text: name }) : to), s.ids
        ? el('td', {}, ...s.ids.flatMap((id, j) => [j ? (j === s.ids.length - 1 ? ' and ' : ', ') : null, el('span', { class: 'nw' }, el('i', { class: 'sw ' + kind(id) }), nameOf(id))]))
        : el('td', { class: 'none', text: s.text }));
    });
    const [lo, hi] = [Math.min(...seen), Math.max(...seen)];
    $('s-kinds-note').textContent = cap(place) + ', ' + days(day) + ' ahead, at ' + onClock(runs[0]) + '; rain over 24 hours.' + (seen.length ? ' The names rest on ' + (lo === hi ? days(lo) : lo + ' to ' + days(hi)) + ' so far, so they can still change.' : '') +
      (more ? ' More than one name: no clear difference between them.' : '');
    $('s-kinds-rows').replaceChildren(...rows);
  }

  /* ---------------------------------------------------------------- how many days ahead */

  function drawAhead(o, place) {
    const { el } = X;
    const { b, W } = o;
    // the days with enough checks, or all of them where none has: then the charts stand without a verdict
    const every = daysOn(b, W);
    const enough = every.filter(([, i]) => daysAt(b, i) >= MIN_DAYS);
    const D = enough.length ? enough : every;
    const line = D.map(([, i]) => lineAt(b, W, i));
    const models = X.M().models.map((m) => m.id).sort((a, z) => rankOf(a) - rankOf(z)).map((id) => b.models.find((m) => m.model === id)).filter(Boolean)
      .map((m) => ({ m, v: D.map(([, i]) => (m.runs[i] > 0 && inSample(b, m, i) ? numbers(W, m, i)[0] : null)), r: reach(b, W, m) })).filter((x) => x.v.some((n) => n !== null));
    const dry = W.t && every.some(([, i]) => b.events[W.t][i] < MIN_RAINY);
    $('s-ahead').hidden = dry || !models.length;
    if ($('s-ahead').hidden) return;
    $('s-ahead-title').textContent = 'How many days ahead is a ' + (W.t === '1' ? 'rain forecast' : W.t ? 'forecast of ' + W.it : 'forecast') + ' better than ' + (W.t ? 'a guess?' : 'none?');
    $('s-ahead-answer').textContent = W.label + ' ' + place + (W.t ? '' : ' at ' + clock(X.S.run)) + ': ' + reachText(b, W, models.map((x) => [nameOf(x.m.model), x.r]));
    $('s-ahead-note').textContent = 'The line: of 100 ' + (W.t ? rainForecasts(W) + ', how many came true' : 'forecasts, how many were ' + within(W, o.close)) + '.' +
      (line.some((n) => n !== null) ? ' Dashed: ' + (W.t ? 'always saying ' + W.it : 'without a forecast') + '.' : '') + (models.some((x) => x.r && x.r.last) ? ' Dot: the last day that is reliably better.' : '');
    const box = $('s-panels');
    width = box.clientWidth;
    box.replaceChildren(el('div', { class: 'panel' }));
    const w = Math.max(140, Math.floor(box.firstChild.clientWidth || 180));
    box.replaceChildren(...models.map((x) => el('div', { class: 'panel' }, panel(x, D, line, w, W.t ? 'a guess' : 'having no forecast'))));
  }

  /** One small chart: the share of a model from day 1 to the last day, 0 to 100 on every panel. */
  function panel(x, D, line, w, than) {
    const { sv } = X;
    const [L, R, T, B, H] = [30, 12, 30, 20, 132];
    const px = (d) => L + (w - L - R) * (d - D[0][0]) / Math.max(1, D[D.length - 1][0] - D[0][0]);
    const py = (n) => T + (H - T - B) * (1 - n / 100);
    const svg = sv('svg', { viewBox: '0 0 ' + w + ' ' + H, width: w, height: H, role: 'img' });
    const text = (t, a) => { const n = sv('text', a); n.textContent = t; svg.append(n); };
    const path = (v, from, to) => {
      if (D.length < 2) return v[0] === null ? '' : 'M' + L + ' ' + py(v[0]).toFixed(1) + 'H' + (w - R);
      let pen = false;
      return D.map(([d], k) => {
        if (v[k] === null || d < from || d > to) { pen = false; return ''; }
        const p = (pen ? 'L' : 'M') + px(d).toFixed(1) + ' ' + py(v[k]).toFixed(1);
        pen = true;
        return p;
      }).join('');
    };
    // on the narrowest phones the name needs the room of "all"
    const says = !x.r ? '' : x.r.last === x.r.of ? (w < 165 || x.r.of < 2 ? '' : 'all ') + days(x.r.of) : x.r.last ? days(x.r.last) : 'no day';
    const title = sv('title', {});
    title.textContent = nameOf(x.m.model) + (says ? ', better than ' + than + ': ' + says : '') + '. ' + D.map(([d], k) => (x.v[k] === null ? '' : 'Day ' + d + ': ' + x.v[k])).filter(Boolean).join(', ') + ' of 100.';
    svg.append(title);
    for (const n of [0, 50, 100]) {
      svg.append(sv('line', { x1: L, x2: w - R, y1: py(n), y2: py(n), class: 'grid' }));
      text(n, { x: L - 5, y: py(n) + 3.5, class: 'tick', 'text-anchor': 'end' });
    }
    const last = D[D.length - 1][0];
    for (const d of new Set([1, last > 6 ? 5 : 1, last])) text(d === 1 ? 'day 1' : d, { x: px(d), y: H - 5, class: 'tick', 'text-anchor': d > 1 && d === last ? 'end' : 'middle' });
    const end = x.r ? x.r.last : last;
    svg.append(sv('path', { d: path(x.v, end || 1, last), class: 'series off' }));
    if (end) svg.append(sv('path', { d: path(x.v, 1, end), class: 'series ' + kind(x.m.model) }));
    svg.append(sv('path', { d: path(line, 1, last), class: 'event' }));
    // a dot on the last day that counts: with one day only there is no coloured line to see
    if (x.r && end) svg.append(sv('circle', { cx: px(end), cy: py(x.v[D.findIndex(([d]) => d === end)]), r: 3.5, class: 'dot ' + kind(x.m.model) }));
    text(nameOf(x.m.model), { x: 8, y: 17, class: 'name' });
    text(says, { x: w - R, y: 17, class: 'val', 'text-anchor': 'end' });
    return svg;
  }

  window.SimpleView = { init, draw, resize, HOUR };
})();
