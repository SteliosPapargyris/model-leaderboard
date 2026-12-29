/* One day at the weather stations, for the simple view (25 Dec 2026): the newest day whose measurements are in, and what a
 * model had forecast for it 1, 2 ... 10 days before. It stands on the globe (graphics.js); under it the same day as a
 * bundle of lines, one per station, and a table of every model at one town. One day is an example: the ranking beside it
 * rests on all the days.
 * Since 29 Dec 2026 the globe can show the best model of every region instead, over all days (mlb/export/regions.py).
 * The files are in data/<folder of the manifest>/ (mlb/export/graphics.py). simple.js says which weather, place, model and
 * day. The functions above "the page" are pure; tests/test_page_graphics.py runs them in node. */
(function () {
  'use strict';

  const NB = '\u00a0';
  /* The towns named on the globe and in the menu, in the order in which they get their room: latitude, longitude. A town
   * stands for the nearest station within NEAR km that has a measurement. Checked on 25 Dec 2026 against the names of the
   * stations: London is St James's Park, Athens the airport, New York Downtown. */
  const TOWNS = [['London', 51.5, -0.13], ['New York', 40.71, -74.01], ['Tokyo', 35.68, 139.69], ['Cairo', 30.04, 31.24],
    ['Sydney', -33.87, 151.21], ['Moscow', 55.75, 37.62], ['Delhi', 28.61, 77.21], ['Sao Paulo', -23.55, -46.63],
    ['Los Angeles', 34.05, -118.24], ['Madrid', 40.42, -3.7], ['Athens', 37.98, 23.73], ['Beijing', 39.9, 116.41],
    ['Lagos', 6.52, 3.38], ['Johannesburg', -26.2, 28.05], ['Chicago', 41.88, -87.63], ['Reykjavik', 64.15, -21.94],
    ['Nairobi', -1.29, 36.82], ['Buenos Aires', -34.6, -58.38], ['Mexico City', 19.43, -99.13], ['Singapore', 1.35, 103.82],
    ['Stockholm', 59.33, 18.07], ['Rome', 41.9, 12.5], ['Berlin', 52.52, 13.4], ['Kyiv', 50.45, 30.52], ['Paris', 48.86, 2.35],
    ['Istanbul', 41.01, 28.98], ['Dakar', 14.72, -17.47], ['Tehran', 35.69, 51.39], ['Karachi', 24.86, 67.01],
    ['Mumbai', 19.08, 72.88], ['Bangkok', 13.76, 100.5], ['Hong Kong', 22.32, 114.17], ['Seoul', 37.57, 126.98],
    ['Yakutsk', 62.03, 129.73], ['Novosibirsk', 55.03, 82.92], ['Jakarta', -6.21, 106.85], ['Manila', 14.6, 120.98],
    ['Perth', -31.95, 115.86], ['Melbourne', -37.81, 144.96], ['Auckland', -36.85, 174.76], ['Honolulu', 21.31, -157.86],
    ['Anchorage', 61.22, -149.9], ['Vancouver', 49.28, -123.12], ['Denver', 39.74, -104.99], ['Houston', 29.76, -95.37],
    ['Miami', 25.76, -80.19], ['Toronto', 43.65, -79.38], ['Bogota', 4.71, -74.07], ['Lima', -12.05, -77.04],
    ['Santiago', -33.45, -70.67], ['Manaus', -3.12, -60.02], ['Cape Town', -33.92, 18.42], ['Casablanca', 33.57, -7.59],
    ['Dubai', 25.2, 55.27], ['Shanghai', 31.23, 121.47], ['Nuuk', 64.18, -51.72], ['Oslo', 59.91, 10.75],
    ['Helsinki', 60.17, 24.94], ['Warsaw', 52.23, 21.01], ['Vienna', 48.21, 16.37], ['Bucharest', 44.43, 26.1],
    ['Dublin', 53.35, -6.26], ['Lisbon', 38.72, -9.14]];
  // the same for the view of Greece, where there is room for them (checked the same day)
  const GREEK = [['Athens', 37.98, 23.73], ['Thessaloniki', 40.64, 22.94], ['Heraklion', 35.34, 25.13], ['Ioannina', 39.66, 20.85],
    ['Rhodes', 36.43, 28.22], ['Larissa', 39.64, 22.42], ['Alexandroupoli', 40.85, 25.87], ['Kalamata', 37.04, 22.11], ['Corfu', 39.62, 19.92],
    ['Mytilene', 39.11, 26.55], ['Santorini', 36.42, 25.43], ['Chania', 35.51, 24.02], ['Kozani', 40.3, 21.79], ['Zakynthos', 37.79, 20.9],
    ['Skyros', 38.91, 24.56], ['Kythira', 36.15, 23], ['Samos', 37.75, 26.98], ['Limnos', 39.87, 25.06], ['Milos', 36.74, 24.43],
    ['Preveza', 38.96, 20.75], ['Patras', 38.25, 21.73], ['Kavala', 40.94, 24.41], ['Volos', 39.36, 22.94], ['Kastoria', 40.52, 21.27],
    ['Chios', 38.37, 26.14], ['Kos', 36.89, 27.29], ['Mykonos', 37.45, 25.33], ['Naxos', 37.1, 25.38], ['Paros', 37.08, 25.15],
    ['Argostoli', 38.18, 20.49], ['Karpathos', 35.51, 27.21]];
  const NEAR = 30;
  const EARTH = 6371;
  // where the globe stands for each place of the menu; the whole world is turned to the reader's side of it. high: the
  // height of the picture for its width
  const VIEWS = { global: { lat: 12, tilt: 0, k: 1, high: 1 }, europe: { lon: 14, lat: 54.5, tilt: 42, k: 3.1, high: 0.88 },
    greece: { lon: 24.3, lat: 38.4, tilt: 42, k: 17, high: 0.82 } };
  // how close a reader can come, and how far a picture of a part of the Earth can be moved
  const REACH = { global: { max: 16 }, europe: { max: 16, lat: [32, 74], lon: [-28, 50] }, greece: { max: 70, lat: [33.5, 42.5], lon: [18.5, 30.5], zone: 'greece' } };
  // The models that were in front in most regions in a test on one day of late December 2026 (103 of 113, temperature 3 days
  // ahead) have a colour each, always the same one; the others share a dark grey, as a map holds no more colours that all readers can
  // tell apart. Their names stand on the regions and in the key.
  const HUES = { aifs_single: 'm1', geml: 'm2', ifs025: 'm3', cira_graphcast_gfs: 'm4' };

  /** The towns with a station among ids: [place, name]. A station stands for one town only. */
  function townsOf(V, ids, onSphere, towns = TOWNS) {
    const out = [];
    for (const [name, lat, lon] of towns) {
      const q = onSphere(lon, lat);
      let [best, near] = [-1, NEAR / EARTH];
      for (const i of ids) {
        const d = Math.hypot(V[3 * i] - q[0], V[3 * i + 1] - q[1], V[3 * i + 2] - q[2]);
        if (d < near) [best, near] = [i, d];
      }
      if (best >= 0 && !out.some(([i]) => i === best)) out.push([best, name]);
    }
    return out;
  }

  /** Counts as parts of 100 that add up to 100: rounded down, and the rest to the largest remainders. */
  function ofHundred(n) {
    const all = n.reduce((a, b) => a + b, 0);
    if (!all) return null;
    const exact = n.map((x) => 100 * x / all);
    const out = exact.map(Math.floor);
    const rest = exact.map((x, k) => [x - out[k], k]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    for (let k = 0, left = 100 - out.reduce((a, b) => a + b, 0); k < left; k++) out[rest[k][1]] += 1;
    return out;
  }

  /** Rain at one station, forecast f and measured o in mm, for a day with t mm or more: how far the spike goes, in limits.
   *  0 where the forecast was right, too much (+) where rain was forecast and did not come, too little (-) where it came
   *  without a forecast. The length grows with the root of the difference: 5 mm is half as much again as 1 mm. */
  function rainMiss(f, o, t) {
    if (!(f >= 0 && o >= 0)) return NaN;
    if ((f >= t) === (o >= t)) return 0;
    return Math.sign(f - o) * Math.min(5, 1.05 + Math.sqrt(Math.abs(f - o)) / 2.5);
  }

  /** From how many days before on a model was right without a break. kinds: [day, kind] of its forecasts, from 1 day before
   *  on; low and high are wrong, a day without a forecast breaks nothing. */
  function rightFrom(kinds) {
    let n = 0;
    for (const [day, k] of kinds) {
      if (k === 'low' || k === 'high') break;
      if (k !== 'none') n = day;
    }
    return n;
  }

  /** The side of a miss against the limit. All values are tenths, so the miss is rounded to one: 1023.8 - 1025.8 is a hair
   *  more than 2 in the computer, and 2.0 counts as within, on the map and in the scores (checked 25 Dec 2026). */
  function sideOf(miss, close) {
    const e = Math.round(10 * miss);
    return Math.abs(e) <= Math.round(10 * close) ? 'near' : e < 0 ? 'low' : 'high';
  }

  /** The regions of one grid and lead time (regions_*.json, k its number) as [model or '', stations, {model: of 100}] per
   *  region of cells.json, null where too few stations are; null altogether on too few days. */
  function readRegions(f, grid, k, digit, tenths) {
    const g = f.grids[grid];
    if (!g || !g.stations[k]) return null;
    const n = tenths(g.stations[k], 0);
    const shares = f.models.filter((m) => g.share[m][k]).map((m) => [m, tenths(g.share[m][k], 0)]);
    return Array.from(n, (x, i) => (x !== x ? null : [g.best[k][i] === ' ' ? '' : f.models[digit(g.best[k].charCodeAt(i))], Math.round(10 * x),
      Object.fromEntries(shares.map(([m, v]) => [m, Math.round(v[i])]))]));
  }

  const API = { TOWNS, GREEK, townsOf, ofHundred, rainMiss, rightFrom, sideOf, readRegions };
  if (typeof module === 'object' && module.exports) { module.exports = API; return; }

  /* ---------------------------------------------------------------- the page */

  const G = window.Graphics;
  const $ = (id) => document.getElementById(id);
  const DAY = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
  const MONTH = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  let X = null; // from simple.js: el, sv, M (the manifest), getJson, getText, renew, name (of a model), pick (a model was chosen)
  let globe = null;
  let folder = { dir: null, files: new Map() };
  let spots = null; // of the folder: places on the sphere and their region
  let turn = 0; // of show(), which waits for files
  let D = null; // what stands on the globe: see show()
  let place = -1; // the town of the chart
  let picked = null; // a station the reader tapped: { dir, i }
  let lands = null;
  let lines = null; // the day as lines
  let best = false; // the reader wants the best model of every region
  let R = null; // the regions of the weather on the globe: { key, f, cells, held } or null
  let shown = null; // those of the day that stands there: { far, near }, each { cells, rows, fill, name }
  let area = null; // the region the reader chose: { near, i }
  let flat = false; // the globe was last seen with regions, from above

  function init(ctx) {
    X = ctx;
    globe = G.Globe($('m-globe'), { pick: tap, hover, area: tapArea, moved });
    $('m-in').addEventListener('click', () => { coast(true); globe.step(1.8); });
    $('m-out').addEventListener('click', () => globe.step(1 / 1.8));
    $('m-hand').textContent = matchMedia('(pointer: coarse)').matches ? 'Pinch to zoom, drag to turn.' : 'Swipe or scroll to zoom, drag to turn.';
    for (const r of document.querySelectorAll('[name="m-mode"]')) r.addEventListener('change', () => mode(r.value === 'best'));
    $('m-model').addEventListener('change', (e) => X.pick(e.target.value));
    $('t-place').addEventListener('change', (e) => { const i = Number(e.target.value); choose(i, true); turnTo(i); });
    lines = G.Lines($('t-lines'), { day: X.day });
    const cell = (e) => { const c = e.target.closest('[data-t]'); tip(c && e.pointerType === 'mouse' ? c.dataset.t : null, e); };
    for (const t of ['pointermove', 'pointerleave']) $('w-grid').addEventListener(t, cell);
    $('w-grid').addEventListener('click', (e) => { const r = e.target.closest('[data-m]'); if (r) X.pick(r.dataset.m); });
    $('m-whole').addEventListener('click', () => { home(true); $('m-globe').focus({ preventScroll: true }); });
  }

  /** A file of the newest day. */
  function read(name) {
    const { dir } = X.M().graphics;
    if (folder.dir !== dir) { folder = { dir, files: new Map() }; spots = null; }
    const { files } = folder;
    if (!files.has(name)) {
      const p = X.getJson('data/' + dir + '/' + name);
      files.set(name, p);
      p.catch(() => { if (files.get(name) === p) files.delete(name); }); // the next look tries again
    }
    return files.get(name);
  }

  /** The coastline of the whole globe; the finer ones once the picture comes closer. */
  function coast(fine) {
    const get = (file, from, zone) => X.getText(file).then((t) => { globe.land(G.readLand(t), from, zone); });
    if (!lands) lands = { whole: get('land.txt', 0) };
    if (fine && !lands.fine) lands.fine = Promise.all([get('land-near.txt', 1.8), get('land-greece.txt', 9, 'greece')]);
    return Promise.all(Object.values(lands)).catch(() => { lands = null; }); // no coast is no reason for no stations
  }

  const mine = () => {
    let zone = '';
    try { zone = Intl.DateTimeFormat().resolvedOptions().timeZone.split('/').pop().replace(/_/g, ' '); } catch (err) { /* no name */ }
    const y = new Date().getFullYear();
    // the offset of the winter: with that of today a town would move 15 degrees when the clocks change
    const off = Math.max(new Date(y, 0, 1).getTimezoneOffset(), new Date(y, 6, 1).getTimezoneOffset());
    const lon = Math.max(-180, Math.min(180, -off / 4));
    return { zone, lon };
  };

  /** The town the page opens with: the one the reader's clock is named after, else the nearest one by the clock's hour.
   *  Read in the browser; nothing is asked or sent. */
  function ownTown(towns) {
    const { zone, lon } = mine();
    const own = towns.find(([, name]) => name === zone);
    return (own || towns.slice().sort((a, b) => Math.abs(lonOf(a[0]) - lon) - Math.abs(lonOf(b[0]) - lon))[0] || [-1])[0];
  }

  /** Show a weather W (simple.js) at a run hour in a region, for one model. o: W, run, region, model, close, day (days
   *  ahead), dayOf (from a lead time to days). Resolves to true once it stands there. */
  async function show(o, again) {
    const my = ++turn;
    const g = X.M().graphics;
    const e = g && g.days.find((x) => x.param === o.W.p && x.run_hour === o.run);
    $('s-map').hidden = $('s-town').hidden = !e;
    document.body.classList.toggle('mapped', !!e);
    if (!e) return false;
    if (!globe.on) { globe.on = true; globe.size(); coast(false); }
    // what is known before the files are here
    $('m-when').textContent = when(e.valid, o.W);
    if (!$('m-model').value) $('m-model').replaceChildren(X.el('option', { value: o.model, text: X.name(o.model) }));
    if (!D) $('m-day').textContent = ahead(o.day);
    const stem = o.W.p + '_' + String(o.run).padStart(2, '0');
    let files;
    try {
      const head = await read(stem + '.json');
      // a model without this weather, or not in the files of this day: the first one that is
      const model = head.models.includes(o.model) ? o.model : head.models[0];
      files = [head, model, ...await Promise.all([read('places.json'), read(stem + '_' + model + '.json')])];
    } catch (err) {
      if (my !== turn) return false;
      // the folder goes some time after a newer one: the manifest knows where that is
      if (!again && /HTTP 404$/.test(err.message)) { await X.renew().catch(() => {}); return my === turn && show(o, true); }
      $('m-said').textContent = 'The stations of this day could not be loaded.';
      return false;
    }
    if (my !== turn) return false;
    const [head, model, P, F] = files;
    if (!spots) spots = { V: sphere(P), region: P.region, n: P.n };
    const held = { global: () => true, europe: (r) => r !== '0', greece: (r) => r === '3' }[o.region] || (() => true);
    const key = [folder.dir, stem, o.region].join(' ');
    const fresh = !D || D.key !== key;
    const obs = fresh ? G.tenths(head.obs, head.zero) : D.obs;
    const ids = fresh ? [...obs.keys()].filter((i) => obs[i] === obs[i] && held(spots.region[i])) : D.ids;
    if (!ids.length) { // no station of this region measured this on that day
      $('s-map').hidden = $('s-town').hidden = true;
      document.body.classList.remove('mapped');
      D = null;
      return false;
    }
    const towns = fresh ? townsOf(spots.V, ids, G.onSphere, o.region === 'greece' ? GREEK : TOWNS) : D.towns;
    const days = head.leads.map(o.dayOf);
    const text = F.miss || F.fc;
    const t = Number(o.W.t);
    const marks = [];
    const values = text.map((x, k) => {
      if (!x) return null;
      const f = G.steps(x, head.levels);
      if (!o.W.t) return f.map((v) => v / o.close);
      marks[k] = Uint8Array.from(f, (v, i) => (v >= t && obs[i] >= t ? 1 : 0));
      return f.map((v, i) => rainMiss(v, obs[i], t));
    });
    const old = D;
    D = { ...o, key, stem, head, model, obs, ids, towns, days, values, marks, at: -1, when: when(e.valid, o.W) };
    if (!o.W.t) {
      D.loose = text.map((x) => (x ? G.loose(x, head.levels, o.close) : null));
      D.share = values.map((v, k) => { const n = v && ofHundred(tally(k).slice(0, 3)); return n ? n[1] : null; }); // null: no forecast at any of them
    }
    $('t-title').textContent = (o.W.t ? 'One day' : dayName(e.valid)) + ', forecast ' + (['seven', 'eight', 'nine', 'ten'][days.length - 7] || days.length) + ' times';
    $('t-day').hidden = !!o.W.t;
    $('s-town').hidden = false; // the lines need their width
    lines.size();
    if (fresh) {
      const own = ownTown(towns);
      globe.places(spots.V, ids, towns.map(([i]) => i));
      // the reader's own town gets its room first
      globe.text(towns.slice().sort((a, b) => (b[0] === own) - (a[0] === own)), said);
      if (!old || old.region !== o.region || old.key.split(' ')[0] !== folder.dir) {
        if (old || picked) picked = null;
        home(!!old);
      }
      menuOfTowns(own);
    }
    menuOfModels();
    await regions(my);
    if (my !== turn) return false;
    keys();
    return true;
  }

  function sphere(P) {
    const [lat, lon] = [G.coordinates(P.lat), G.coordinates(P.lon)];
    const V = new Float32Array(3 * P.n);
    for (let i = 0; i < P.n; i++) V.set(G.onSphere(lon[i], lat[i]), 3 * i);
    return V;
  }

  /** The view of the chosen region. Stations are seen from the side when the picture is close, so that the spikes stand; the
   *  regions from above. */
  const tilt = (k) => (onAreas() ? 0 : D.region === 'global' ? 42 * Math.min(1, Math.log(k) / Math.log(3.5)) : 42);
  const start = () => { const { high, ...v } = VIEWS[D.region] || VIEWS.global; return { lon: mine().lon, ...v, tilt: tilt(v.k) }; };
  function home(move) {
    const { high } = VIEWS[D.region] || VIEWS.global;
    const v = start();
    $('m-globe').style.aspectRatio = String(1 / high);
    globe.size();
    coast(v.k > 1);
    globe.limits({ min: v.k, tilt, ...REACH[D.region] });
    globe.fly(v, move ? 1200 : 0);
  }

  /** The reader zoomed or moved the picture, or it stands after a flight. */
  function moved() {
    if (!D) return;
    const v = globe.view;
    const h = start();
    if (v.k > 1.5) coast(true);
    $('m-whole').hidden = v.k < h.k * 1.05 && Math.abs(v.lat - h.lat) < 6 && (D.region === 'global' || Math.abs(v.lon - h.lon) < 6);
    $('m-whole').textContent = { europe: 'Back to all of Europe', greece: 'Back to all of Greece' }[D.region] || 'Back to the whole Earth';
    $('m-in').disabled = v.k >= (REACH[D.region] || REACH.global).max * 0.999;
    $('m-out').disabled = v.k <= h.k * 1.001;
    if (onAreas()) {
      if (area && area.near !== globe.close()) { area = null; globe.area(-1); }
      wordsOfAreas();
    }
  }

  /* ---------------------------------------------------------------- the best model of every region */

  const onAreas = () => best && !!R;

  /** The regions of the weather in D, read once the reader wants them. */
  async function regions(my) {
    const list = X.M().graphics.regions || [];
    const have = list.some((x) => D.stem === x.param + '_' + String(x.run_hour).padStart(2, '0'));
    $('m-mode').hidden = !have;
    const key = D.key;
    if (!have || !best) R = null;
    else if (!R || R.key !== key) {
      R = null;
      const got = await Promise.all([read('cells.json'), read('regions_' + D.stem + '.json')]).catch(() => null);
      if (my !== turn) return;
      if (got) R = { key, f: got[1], ...inPlace(got[0]) };
      else { best = false; document.querySelector('[name="m-mode"][value="misses"]').checked = true; }
      area = null;
      globe.area(-1);
    }
    if (!onAreas()) { globe.areas(null); shown = null; area = null; $('m-area').textContent = ''; }
    $('s-map').classList.toggle('areas', onAreas());
    if (flat !== onAreas()) globe.fly({ ...globe.view, tilt: tilt(globe.view.k) }, 0);
    flat = onAreas();
  }

  /** The regions of both grids, and which of them hold a station of the place in the menu. */
  function inPlace(C) {
    const out = { cells: {}, held: {} };
    for (const g of ['far', 'near']) {
      out.cells[g] = G.readCells(C.grids[g]);
      if (D.region === 'global') { out.held[g] = null; continue; }
      out.held[g] = new Set(D.ids.map((i) => G.cellOf(out.cells[g], spots.V[3 * i], spots.V[3 * i + 1], spots.V[3 * i + 2])));
    }
    return out;
  }

  async function mode(on) {
    best = on;
    const my = turn;
    if (!D) return;
    await regions(my);
    if (my !== turn) return;
    keys();
    day(D.at, 0);
    moved();
    X.mark();
  }

  /** The regions as they stand d days ahead. */
  function drawAreas(d) {
    const k = R.f.leads.indexOf(24 * d);
    shown = {};
    for (const g of ['far', 'near']) {
      const all = k < 0 ? null : readRegions(R.f, g, k, G.digit, G.tenths);
      const rows = R.cells[g].map((c, i) => (all && all[i] && (!R.held[g] || R.held[g].has(i)) ? all[i] : null));
      shown[g] = { cells: R.cells[g], rows, fill: rows.map((r) => r && (r[0] ? HUES[r[0]] || 'm0' : 'mid')), name: rows.map((r) => (r && r[0] ? X.name(r[0]) : '')) };
    }
    shown.days = k < 0 ? 0 : R.f.days[k];
    globe.areas(shown);
    $('m-day').textContent = 'Best model, ' + ahead(d);
    $('m-when').textContent = shown.days ? 'Over the last ' + shown.days + ' days, measured at ' + clockOf(R.f.run_hour) + '.' : '';
    wordsOfAreas();
  }

  const clockOf = (h) => { const t = new Date(); t.setUTCHours(h, 0, 0, 0); return String(t.getHours()).padStart(2, '0') + ':' + String(t.getMinutes()).padStart(2, '0') + (t.getTimezoneOffset() ? ' on your clock' : ' UTC'); };

  /** What the regions say together, and the one the reader chose. */
  function wordsOfAreas() {
    if (!shown) return;
    const { rows } = shown[globe.close() ? 'near' : 'far'];
    const all = rows.filter(Boolean);
    const won = new Map();
    for (const [m] of all) if (m) won.set(m, (won.get(m) || 0) + 1);
    const n = [...won.values()].reduce((a, b) => a + b, 0);
    const names = [...won].sort((a, b) => b[1] - a[1]).map(([m, c]) => X.name(m) + ' in ' + c);
    $('m-said').textContent = !all.length ? 'Too early to say: this needs checks on 10 days.'
      : 'Of ' + all.length + (globe.close() ? ' smaller' : '') + ' regions with enough stations, ' + (n ? n + (n === 1 ? ' has' : ' have') + ' a clear winner: ' + names.join(', ') + '.' : 'none has a clear winner yet.') + ' Tap one for its numbers.';
    const r = area && rows[area.i];
    $('m-area').replaceChildren(...(r ? [X.el('b', { text: (area.name ? 'Around ' + area.name : 'This region') + ': ' }), areaWords(r) + ' (' + r[1] + ' stations)'] : []));
  }

  /** "ECMWF AIFS is clearly ahead. Of 100 forecasts within 2 °C: ECMWF AIFS 81, GEML 76, ECMWF IFS 74." */
  function areaWords([m, , share]) {
    const order = Object.entries(share).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([id, n]) => X.name(id) + ' ' + n);
    return (m ? X.name(m) + ' is clearly ahead.' : 'too close to call.') + ' Of 100 forecasts within ' + limit() + ': ' + order.join(', ') + '.';
  }

  async function tapArea(i, near) {
    if (i < 0) { area = null; globe.area(-1); wordsOfAreas(); return; }
    const me = area = { i, near, name: '' };
    globe.area(i);
    const cells = R.cells[near ? 'near' : 'far'];
    const { c } = cells[i];
    const away = (j) => Math.hypot(spots.V[3 * j] - c[0], spots.V[3 * j + 1] - c[1], spots.V[3 * j + 2] - c[2]);
    const here = (j) => G.cellOf(cells, spots.V[3 * j], spots.V[3 * j + 1], spots.V[3 * j + 2]) === i;
    const town = D.towns.filter(([j]) => here(j)).sort((a, b) => away(a[0]) - away(b[0]))[0];
    if (town) me.name = town[1];
    wordsOfAreas();
    if (!town) {
      const N = await read('names.json').catch(() => null);
      const j = D.ids.filter((x) => away(x) < 0.12 && N && N.names[x]).sort((a, b) => away(a) - away(b))[0];
      if (j !== undefined) me.name = stationName(N, j);
    }
    if (area === me) wordsOfAreas();
  }

  const latOf = (i) => Math.asin(spots.V[3 * i + 2]) * 180 / Math.PI;
  const lonOf = (i) => Math.atan2(spots.V[3 * i + 1], spots.V[3 * i]) * 180 / Math.PI;

  /** A tap on the globe: the station under the finger gets the chart, and the globe comes closer to it. */
  function tap(i) {
    const go = globe.view.k < 4 && D.region !== 'greece';
    if (go) {
      coast(true);
      globe.fly({ lon: lonOf(i), lat: latOf(i), tilt: 42, k: 6 });
    }
    choose(i, true);
    return go;
  }

  /** The globe turns to a town chosen in the menu, at the height it has: the way round the Earth without a hand on it. */
  function turnTo(i) {
    const { k, tilt, lat } = globe.view;
    if (k === 1) globe.fly({ lon: lonOf(i), lat, tilt, k });
    else if (D.region === 'global' || k > start().k * 1.05) globe.fly({ lon: lonOf(i), lat: latOf(i), tilt, k });
  }

  /** The sizes and sides of a miss at place i, in words: "3 °C too cold", or '' where it came close. */
  function said(i) {
    const v = globe.value(i);
    if (!(Math.abs(v) > 1)) return '';
    if (D.W.t) return v > 0 ? 'no rain came' : 'rain not forecast';
    const n = Math.round(Math.abs(v) * D.close * D.W.f);
    // 2.2 °C is not "2 °C": that would be within the limit
    return (n > D.close * D.W.f ? n : limit(1) + '+') + NB + D.W.unit + ' ' + D.W.ends[v < 0 ? 0 : 1];
  }

  /** Let the globe go to d days ahead in ms; the lines under it say what it shows. */
  function day(d, ms) {
    if (!D) return;
    const k = D.days.indexOf(d);
    const v = k < 0 ? null : D.values[k];
    D.at = d;
    if (onAreas()) { drawAreas(d); lines.day(d, ms); if (place >= 0) drawTown(); return; }
    globe.marks(k < 0 ? null : D.marks[k] || null);
    globe.to(v || new Float32Array(spots.n).fill(NaN), ms);
    $('m-day').textContent = ahead(d);
    // a run that is missing in the data, or a model that ends before this day
    $('m-when').textContent = v ? D.when : 'No ' + X.name(D.model) + ' forecast from ' + d + NB + 'days before' + (D.values.slice(k + 1).some(Boolean) ? ' in the data' : '') + '.';
    $('m-said').textContent = v ? count(k) : '';
    lines.day(d, ms);
    if (place >= 0) drawTown();
  }

  /** Day number k, counted over all stations of the region, not only those drawn: too low, close, too high, rain that
   *  came as forecast. */
  function tally(k) {
    const n = [0, 0, 0, 0];
    const v = D.values[k];
    for (const i of D.ids) if (v[i] === v[i]) n[v[i] < -1 ? 0 : v[i] > 1 ? 2 : D.marks[k] && D.marks[k][i] ? 3 : 1]++;
    return n;
  }

  /** What the globe holds, in a sentence. */
  function count(k) {
    const n = tally(k);
    const all = n[0] + n[1] + n[2] + n[3];
    if (D.W.t) {
      return 'That day, at ' + all.toLocaleString('en') + ' stations: ' + D.W.it + ' that came as forecast at ' + n[3] + ', ' + D.W.it + ' without a forecast at ' + n[0] +
        ', a forecast of ' + D.W.it + ' and none came at ' + n[2] + '.';
    }
    // few stations are counted one by one
    const few = all < 200;
    const [low, near, high] = few ? n : ofHundred(n.slice(0, 3));
    if (few && near === all) return 'That day, all ' + all + ' stations were within ' + limit() + '.';
    return 'That day, of ' + (few ? all : 100) + ' stations, ' + near + (near === 1 ? ' was' : ' were') + ' within ' + limit() + ', ' + low + ' ' + D.W.ends[0] + ' and ' + high + ' ' + D.W.ends[1] + '.' +
      (few ? '' : ' All ' + all.toLocaleString('en') + ' stations count; the globe draws as many as fit.');
  }

  /** The limit in the unit of the page: "2 °C"; bare: "2". */
  const limit = (bare) => Math.round(D.close * D.W.f * 10) / 10 + (bare ? '' : NB + D.W.unit);

  const ahead = (d) => d + NB + (d === 1 ? 'day' : 'days') + ' ahead';

  const dayName = (valid) => { const t = new Date(valid); return DAY[t.getDay()] + ' ' + t.getDate() + ' ' + MONTH[t.getMonth()]; };

  /** "Forecast for Thursday 24 December, 14:00 on your clock"; for rain the 24 hours that ended then. */
  function when(valid, W) {
    const t = new Date(valid);
    const clock = String(t.getHours()).padStart(2, '0') + ':' + String(t.getMinutes()).padStart(2, '0');
    return 'Forecast for ' + (W.t ? 'the 24 hours to ' : '') + dayName(valid) + ', ' + clock + (t.getTimezoneOffset() ? ' on your clock' : ' UTC');
  }

  /** What the marks mean, in a sentence that carries them. */
  function keys() {
    const { sv, el } = X;
    const { W } = D;
    const mark = (k) => {
      const m = sv('svg', { width: 9, height: 17, viewBox: '0 0 9 17', 'aria-hidden': 'true' });
      m.append(k === 'ink' || k === 'near' ? sv('circle', { cx: 4.5, cy: 11, r: k === 'ink' ? 3.4 : 2.6, class: 'fill-' + k }) : sv('path', { d: 'M1.6 13.5A3 3 0 0 0 7.4 13.5L4.5 0Z', class: 'fill-' + k }));
      return m;
    };
    const part = (k, t) => el('span', { class: 'nw' }, mark(k), t);
    const sq = (k, t) => el('span', { class: 'nw' }, el('i', { class: 'sq ' + k }), t);
    if (onAreas()) {
      const own = Object.keys(HUES).filter((id) => R.f.models.includes(id));
      $('m-key').replaceChildren('The colour is the model with the most forecasts within ' + limit() + ' there, if it is clearly ahead: ', ...own.flatMap((id) => [sq(HUES[id], X.name(id)), ', ']),
        sq('m0', 'another model'), ', ', sq('mid', 'too close to call'), '. No colour: too few stations.');
    } else $('m-key').replaceChildren(...(W.t ? ['A spike is a weather station where the forecast was wrong: ', part('high', W.it + ' was forecast and did not come'), ', ', part('low', W.it + ' came without a forecast'), '. The longer, the bigger the difference. ', part('ink', W.it + ', as forecast'), ', ', part('near', 'none, as forecast'), '.']
      : ['A spike is a weather station where the forecast was more than ' + limit() + ' off: ', part('low', W.ends[0]), ' or ', part('high', W.ends[1]), '. The longer, the farther off. ', part('near', 'within ' + limit()), '.']));
    if (W.t) return;
    const dot = (k) => el('i', { class: 'mark ' + k });
    $('t-ends').replaceChildren(el('span', {}, dot('low'), W.ends[0]), el('span', { text: 'within ' + limit() }), el('span', {}, W.ends[1], dot('high')));
    $('t-key').textContent = 'Each line is a weather station: how far off ' + X.name(D.model) + ' was, from ' + Math.max(...D.days) + ' days before down to the day itself. On the right: of 100 stations, how many were within ' + limit() + '. Tap a day to choose it.' +
      (D.ids.length > lines.most ? ' Drawn are ' + lines.most.toLocaleString('en') + ' of the ' + D.ids.length.toLocaleString('en') + ' stations.' : '');
    $('t-lines').setAttribute('aria-label', 'Lines that narrow from top to bottom. ' + D.days.map((d, k) => [d, D.share[k]]).filter(([, n]) => n !== null).sort((a, b) => b[0] - a[0]).map(([d, n]) => ahead(d) + ': ' + n).join(', ') + ' of 100 stations within ' + limit() + '.');
  }

  function menuOfModels() {
    const m = $('m-model');
    m.replaceChildren(...X.order(D.head.models).map((id) => X.el('option', { value: id, text: X.name(id) })));
    m.value = D.model;
  }

  /* ---------------------------------------------------------------- one town */

  function menuOfTowns(own) {
    const at = place;
    const still = at >= 0 && D.ids.includes(at) && (picked || D.towns.some(([i]) => i === at));
    fillTowns();
    choose(still ? at : own, false);
  }

  /** The towns of the region by name, and the station the reader tapped if it is none of them. */
  function fillTowns() {
    const list = D.towns.map(([i, name]) => [i, name]).sort((a, b) => a[1].localeCompare(b[1], 'en'));
    if (picked && !list.some(([i]) => i === picked.i)) list.unshift([picked.i, picked.name || 'the station you tapped']);
    $('t-place').replaceChildren(...list.map(([i, name]) => X.el('option', { value: String(i), text: name })));
  }

  async function choose(i, byHand) {
    if (i < 0) { $('s-town').hidden = true; return; }
    $('s-town').hidden = false;
    place = i;
    const town = D.towns.find(([j]) => j === i);
    if (byHand && !town) {
      picked = { i, name: '' };
      const N = await read('names.json').catch(() => null);
      if (N && picked && picked.i === i) picked.name = stationName(N, i);
      if (place !== i) return;
    }
    fillTowns();
    $('t-place').value = String(i);
    globe.choose(byHand || picked ? i : -1);
    drawTown(byHand);
  }

  function stationName(N, i) {
    let land = N.country[i] || '';
    try { land = land ? new Intl.DisplayNames(['en'], { type: 'region' }).of(land) : ''; } catch (err) { /* the code */ }
    return (N.names[i] || 'a station without a name') + (land ? ', ' + land : '');
  }

  /** One town: what was measured and forecast there, the lines of the day with the town in ink, and which model had it
   *  right how early. */
  async function drawTown(aloud) {
    const d = D;
    const i = place;
    const T = await read(d.stem + '_t' + Math.floor(i / 128) + '.json').catch(() => null);
    if (d !== D || i !== place) return;
    const at = T ? T.at.indexOf(i) : -1;
    const f = d.W.f || 1;
    const o = d.obs[i] * f;
    const all = at < 0 ? [] : X.order(Object.keys(T.fc)).map((id) => ({ id, v: T.fc[id].map((x) => (x ? G.tenths(x.slice(2 * at, 2 * at + 2), d.head.zero)[0] * f : NaN)) }));
    const own = all.find((x) => x.id === d.model);
    const name = $('t-place').selectedOptions[0].textContent;
    $('t-said').replaceChildren(...(at < 0 ? ['No numbers for this place.'] : townWords(o, own ? own.v[d.days.indexOf(d.at)] : NaN)).map((x) => (typeof x === 'string' ? x : X.el('b', { text: x.b }))));
    // said aloud only for a town the reader chose, not on every day of a countdown
    if (aloud) $('view-said').textContent = name + ': ' + $('t-said').textContent;
    if (!d.W.t) {
      lines.set({ key: d.key + ' ' + d.model, days: d.days, loose: d.loose, ids: d.ids, share: d.share, town: own ? { name, v: own.v.map((v) => (v - o) / f / d.close),
        said: own.v.map((v) => num(v) + (d.W.unit === '\u00b0C' ? '\u00b0' : '')), measured: num(o) + NB + d.W.unit } : null });
    }
    $('t-who').hidden = !all.length;
    if (all.length) grid(all, o, d, name);
  }

  const num = (v) => (Math.round(v * 10) / 10).toFixed(1).replace(/^-(?=0\.0$)/, '');

  function townWords(o, v) {
    const { W } = D;
    const u = NB + (W.t ? 'mm' : W.unit);
    const before = D.at + NB + (D.at === 1 ? 'day' : 'days') + ' before';
    const out = [{ b: num(o) + u }, ' was measured' + (W.t ? ' in 24 hours. ' : '. ')];
    if (v !== v) return [...out, X.name(D.model) + ' has no forecast ' + before + '.'];
    const e = Math.round((v - o) * 10) / 10;
    const off = W.t ? ((v >= Number(W.t)) === (o >= Number(W.t)) ? '' : v > o ? ': rain that did not come' : ': the rain came without a forecast')
      : e === 0 ? ', exactly right' : ', ' + num(Math.abs(e)) + u + ' ' + W.ends[e < 0 ? 0 : 1];
    return [...out, X.name(D.model) + ' said ', { b: num(v) + u }, ' ' + before + off + '.'];
  }

  /** Was forecast v right for what was measured, o? near or ink (rain, as forecast): yes; low and high: how it was off. */
  function kindOf(v, o, d) {
    if (v !== v) return 'none';
    if (d.W.t) {
      const t = Number(d.W.t);
      return v >= t ? (o >= t ? 'ink' : 'high') : o >= t ? 'low' : 'near';
    }
    return sideOf((v - o) / d.W.f, d.close);
  }

  /** The words of a cell or mark. */
  function kindWords(k) {
    const { W } = D;
    return { none: 'no forecast', near: W.t ? 'none, as forecast' : 'within ' + limit(), ink: W.it + ', as forecast',
      low: W.t ? W.it + ' came without a forecast' : W.ends[0], high: W.t ? W.it + ' was forecast and did not come' : W.ends[1] }[k];
  }

  /** Every model for this town: a row each, from the first forecast on the left to the measurement on the right, the one
   *  that was right the earliest on top. Colours, and numbers for the model on the map only. */
  function grid(all, o, d, name) {
    const { el } = X;
    const u = d.W.t ? 'mm' : d.W.unit;
    const K = [...d.days.entries()].sort((a, b) => b[1] - a[1]);
    $('w-title').textContent = 'Which model had ' + name + ' right first?';
    const from = new Map(all.map(({ id, v }) => [id, rightFrom(K.slice().reverse().map(([k, day]) => [day, kindOf(v[k], o, d)]))]));
    const order = all.slice().sort((a, b) => from.get(b.id) - from.get(a.id));
    const rows = order.map(({ id, v }, r) => el('tr', { 'data-m': id, class: id === d.model ? 'on' : '' }, el('th', { scope: 'row', text: X.name(id) }),
      ...K.map(([k, day]) => {
        const c = kindOf(v[k], o, d);
        const says = v[k] === v[k] ? num(v[k]) + NB + u + ', ' + kindWords(c) : kindWords(c);
        return el('td', { class: day === d.at ? 'now' : '', 'data-t': X.name(id) + ', ' + ahead(day) + ': ' + says },
          el('span', { class: 'c ' + c }, id === d.model && v[k] === v[k] ? el('span', { class: 'nums', 'aria-hidden': 'true', text: d.W.t && v[k] < 9.95 ? num(v[k]) : Math.round(v[k]) }) : null, el('span', { class: 'vh', text: says })));
      }),
      r ? null : el('td', { rowspan: all.length, class: 'was' }, el('b', { text: num(o) }), el('span', { text: u }))));
    $('w-grid').replaceChildren(el('thead', {}, el('tr', {}, el('td', { class: 'meta', text: 'days before' }), ...K.map(([, day]) => el('th', { scope: 'col', class: day === d.at ? 'now' : '', text: day })), el('th', { scope: 'col', text: 'measured' }))),
      el('tbody', {}, ...rows));
    $('w-grid').classList.toggle('long', o >= 1000); // pressure: no room for its numbers on a phone
    const part = (k) => el('span', { class: 'nw' }, el('i', { class: 'c ' + k }), kindWords(k));
    $('w-key').replaceChildren(...[...(d.W.t ? ['ink'] : []), 'near', 'low', 'high', 'none'].flatMap((k, j) => [j ? ', ' : '', part(k)]), '. On top, the model that was right the earliest. ', el('span', { class: 'nums', text: 'Numbers: ' + X.name(d.model) + '. ' }), 'One town on one day is also luck; the ranking counts all days.');
  }

  /* what lies under the mouse, in a few words */

  function tip(t, e) {
    const n = $('tip');
    n.hidden = !t;
    if (!t) return;
    n.textContent = t;
    const w = n.offsetWidth;
    n.style.left = Math.max(4, Math.min(document.documentElement.clientWidth - w - 4, e.pageX + 12)) + 'px';
    n.style.top = e.pageY - 34 + 'px';
  }

  async function hover(i, e, near) {
    if (i < 0 || !D) { tip(null); return; }
    if (onAreas()) { const r = shown && shown[near ? 'near' : 'far'].rows[i]; tip(r ? areaWords(r) : null, e); return; }
    const town = D.towns.find(([j]) => j === i);
    const N = town ? null : await read('names.json').catch(() => null);
    const v = said(i);
    tip((town ? town[1] : N ? stationName(N, i) : 'Station') + ': ' + (v || (D.W.t ? 'as forecast' : 'within ' + limit())), e);
  }

  function resize() {
    if (!D) return;
    globe.size();
    lines.size();
  }

  /** The whole Earth turns to the reader's side, in ms: once, when the page opens. */
  function arrive(ms) {
    if (!D || D.region !== 'global') return;
    globe.view.lon -= 60;
    globe.fly({ ...globe.view, lon: mine().lon }, ms, true);
  }

  /** Is there a forecast from d days before on the globe? */
  const has = (d) => !!D && !!D.values[D.days.indexOf(d)];

  /** Back to the misses of one model: the reader chose one. */
  function misses() {
    if (!best) return;
    best = false;
    document.querySelector('[name="m-mode"][value="misses"]').checked = true;
  }

  window.StationDay = { init, show, day, has: (d) => onAreas() || has(d), arrive, resize, misses, limit: () => (D ? limit() : ''), model: () => (D && !onAreas() ? D.model : null) };
})();
