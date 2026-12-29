/* The drawings of the simple view (25 Dec 2026), made by hand on canvas, no library.
 * The globe: the Earth and its weather stations on the newest checked day. A spike stands on a station where the forecast
 * was off by more than the limit, the longer the farther off: red for too high, blue for too low. A grey dot is a station
 * where the forecast came close. From 10 days ahead to 1 the spikes go down.
 * Or, since 29 Dec 2026, the best model of every region: six-sided regions in the colour of the model that is clearly ahead
 * there, grey where none is. The globe zooms with the wheel or a swipe, two fingers, a double click, buttons and keys.
 * The pile: a hundred typical forecasts of a model as dots, side by side by how far off they were; those within the limit
 * lie in the box in the middle, and they are as many as the number beside it.
 * The lines: the same day once more, a line per station from 10 days before down to the measurement, where all meet.
 * Blue is too low and red too high in all of them; the regions have four colours of their own, which are neither.
 * Files: stations from data/graphics (mlb/export/graphics.py), coastlines from land*.txt (tools/coastline.py; Natural
 * Earth, public domain). stations.js and simple.js say what to show. The functions above "the globe on a canvas" are
 * pure; tests/test_site_static.py runs them in node against files the exporter made. */
(function () {
  'use strict';

  const RAD = Math.PI / 180;

  /* ---------------------------------------------------------------- the files */

  /** The value of a character: ASCII 35 to 126 without the backslash. */
  const digit = (c) => (c > 92 ? c - 36 : c - 35);

  /** Degrees from places.json: hundredths, each as the difference from the place before; all high bytes, then the low. */
  function coordinates(text) {
    const b = atob(text);
    const n = b.length / 2;
    const out = new Float32Array(n);
    for (let i = 0, a = 0; i < n; i++) {
      a = (a + b.charCodeAt(i) * 256 + b.charCodeAt(n + i)) & 65535;
      out[i] = (a > 32767 ? a - 65536 : a) / 100;
    }
    return out;
  }

  /** One character per place, a step of the list (tenths): the value in the unit, NaN where there is none. */
  function steps(text, levels) {
    const out = new Float32Array(text.length);
    for (let i = 0; i < out.length; i++) {
      const c = text.charCodeAt(i);
      out[i] = c === 32 ? NaN : levels[digit(c)] / 10;
    }
    return out;
  }

  /** Two characters per place, tenths above zero. */
  function tenths(text, zero) {
    const out = new Float32Array(text.length / 2);
    for (let i = 0; i < out.length; i++) {
      const c = text.charCodeAt(2 * i);
      out[i] = c === 32 ? NaN : (digit(c) * 91 + digit(text.charCodeAt(2 * i + 1)) + zero) / 10;
    }
    return out;
  }

  /** A place on the unit sphere. */
  function onSphere(lon, lat) {
    const c = Math.cos(lat * RAD);
    return [c * Math.cos(lon * RAD), c * Math.sin(lon * RAD), Math.sin(lat * RAD)];
  }

  /** Is the line between two points of a coastline an edge of the file's box, where the land is only cut off? */
  const isCut = (ax, ay, bx, by, [w, s, e, n]) => (ax === bx && (ax === w || ax === e)) || (ay === by && (ay === s || ay === n));

  /** More points on those edges, one every 2 degrees: a meridian is a curve on the globe. */
  function bend(ll, box) {
    for (let i = 0; i < ll.length; i += 2) {
      const h = i ? i - 2 : ll.length - 2;
      const [ax, ay, bx, by] = [ll[h], ll[h + 1], ll[i], ll[i + 1]];
      const n = Math.ceil(Math.max(Math.abs(bx - ax), Math.abs(by - ay)) / 2);
      if (n < 2 || !isCut(ax, ay, bx, by, box)) continue;
      const more = [];
      for (let k = 1; k < n; k++) more.push(ax + (bx - ax) * k / n, ay + (by - ay) * k / n);
      ll.splice(i, 0, ...more);
      i += more.length;
    }
  }

  /** A coastline file as rings. A ring has its points on the sphere (p) and in degrees (ll), a circle that holds them
   *  (c, r in radians) and, per point, whether the line to it from the one before is only a cut. */
  function readLand(text) {
    const words = text.split(' ');
    const [milli, ...box] = words[0].split(',').map(Number);
    return words.slice(1).map((w) => {
      const ll = [];
      const at = [0, 0];
      for (let i = 0, z = 0, m = 1; i < w.length; i++) {
        const d = digit(w.charCodeAt(i));
        z += (d % 45) * m;
        m *= 45;
        if (d > 44) continue;
        const k = ll.length % 2;
        at[k] += z % 2 ? -(z + 1) / 2 : z / 2;
        ll.push(Math.round(at[k] * milli) / 1000);
        z = 0;
        m = 1;
      }
      bend(ll, box);
      const n = ll.length / 2;
      const p = new Float32Array(3 * n);
      const cut = new Uint8Array(n);
      const c = [0, 0, 0];
      for (let i = 0, h = n - 1; i < n; h = i++) {
        const v = onSphere(ll[2 * i], ll[2 * i + 1]);
        p.set(v, 3 * i);
        for (let k = 0; k < 3; k++) c[k] += v[k] / n;
        cut[i] = isCut(ll[2 * h], ll[2 * h + 1], ll[2 * i], ll[2 * i + 1], box) ? 1 : 0;
      }
      const l = Math.hypot(...c) || 1;
      let r = 1;
      for (let i = 0; i < n; i++) r = Math.min(r, (p[3 * i] * c[0] + p[3 * i + 1] * c[1] + p[3 * i + 2] * c[2]) / l);
      return { p, ll, cut, c: c.map((x) => x / l), r: Math.acos(Math.max(-1, r)) };
    });
  }

  /** Is a place inside a ring? By the even-odd rule, in degrees. */
  function inside(ll, lon, lat) {
    let odd = false;
    for (let i = 0, j = ll.length - 2; i < ll.length; j = i, i += 2) {
      if ((ll[i + 1] > lat) !== (ll[j + 1] > lat) && lon < (ll[j] - ll[i]) * (lat - ll[i + 1]) / (ll[j + 1] - ll[i + 1]) + ll[i]) odd = !odd;
    }
    return odd;
  }

  /** A number for a place, from 0 to 2^32, without a plan and always the same. */
  const shuffled = (i, by = 2654435761) => Math.imul(i + 1, by) >>> 0;

  /** For each place of ids, the distance on the sphere to the nearest place that comes before it in a fixed order without
   *  a plan: `first`, then as if shuffled. Drawing the places with a distance of at least r leaves the others out where
   *  they would touch, and the share of misses among those drawn is that of all. Distances over `most` count as 9. */
  function spacing(V, ids, first, most) {
    const out = new Float32Array(V.length / 3);
    const lead = new Set(first);
    const order = ids.map((i) => [lead.has(i) ? -1 : shuffled(i), i]).sort((a, b) => a[0] - b[0]);
    const cells = new Map();
    const side = Math.ceil(2 / most) + 3;
    const cell = (v) => Math.floor((v + 1) / most) + 1;
    for (const [, i] of order) {
      const [x, y, z] = [V[3 * i], V[3 * i + 1], V[3 * i + 2]];
      const [a, b, c] = [cell(x), cell(y), cell(z)];
      let near = most * most;
      for (let k = 0; k < 27; k++) {
        const list = cells.get(((a + k % 3 - 1) * side + b + Math.floor(k / 3) % 3 - 1) * side + c + Math.floor(k / 9) - 1);
        if (!list) continue;
        for (const j of list) near = Math.min(near, (V[3 * j] - x) ** 2 + (V[3 * j + 1] - y) ** 2 + (V[3 * j + 2] - z) ** 2);
      }
      out[i] = near < most * most ? Math.sqrt(near) : 9;
      const id = (a * side + b) * side + c;
      if (cells.has(id)) cells.get(id).push(i);
      else cells.set(id, [i]);
    }
    return out;
  }

  /* ---------------------------------------------------------------- the globe on the screen */

  /** The globe seen from above (lon, lat) with radius R and its middle at (cx, cy): turns places on the sphere into
   *  points, and rings into paths. */
  function Look(lon, lat, R, cx, cy) {
    const [c0, s0, cp, sp] = [Math.cos(lon * RAD), Math.sin(lon * RAD), Math.cos(lat * RAD), Math.sin(lat * RAD)];
    /** x, y and the height over the plane of the edge: below 0 a place is on the far side. */
    const at = (X, Y, Z) => {
      const u = X * c0 + Y * s0;
      return [cx + R * (Y * c0 - X * s0), cy - R * (cp * Z - sp * u), sp * Z + cp * u];
    };
    const behind = (g) => g.r < Math.PI / 2 && at(g.c[0], g.c[1], g.c[2])[2] < -Math.sin(g.r);

    /** The land as one path to fill with the even-odd rule. Where a ring goes behind the globe the path follows the edge. */
    function area(ctx, rings) {
      ctx.beginPath();
      let holds = false; // does the land hold the point opposite the viewer? Then the path has to be turned inside out
      for (const g of rings) {
        if (behind(g)) continue;
        const n = g.p.length / 3;
        let last = null;
        let angle = 0;
        let pen = false;
        const edge = (a, b) => {
          let d = b - a;
          if (d > Math.PI) d -= 2 * Math.PI;
          if (d < -Math.PI) d += 2 * Math.PI;
          if (Math.abs(d) > 1e-6) ctx.arc(cx, cy, R, a, a + d, d < 0);
        };
        for (let i = 0; i <= n; i++) {
          const j = 3 * (i % n);
          const q = at(g.p[j], g.p[j + 1], g.p[j + 2]);
          // the angle at which the line from the last point crosses the edge
          const cross = () => { const t = last[2] / (last[2] - q[2]); return Math.atan2(last[1] + t * (q[1] - last[1]) - cy, last[0] + t * (q[0] - last[0]) - cx); };
          if (q[2] >= 0) {
            if (last && last[2] < 0) edge(angle, cross());
            if (pen) ctx.lineTo(q[0], q[1]);
            else ctx.moveTo(q[0], q[1]);
          } else {
            const a = Math.atan2(q[1] - cy, q[0] - cx);
            if (last && last[2] >= 0) { const b = cross(); ctx.lineTo(cx + R * Math.cos(b), cy + R * Math.sin(b)); edge(b, a); }
            else if (last) edge(angle, a);
            else ctx.moveTo(cx + R * Math.cos(a), cy + R * Math.sin(a));
            angle = a;
          }
          pen = true;
          last = q;
        }
        ctx.closePath();
        if (g.r > 0.7 && inside(g.ll, lon > 0 ? lon - 180 : lon + 180, -lat)) holds = !holds;
      }
      if (holds) { ctx.moveTo(cx + R, cy); ctx.arc(cx, cy, R, 0, 2 * Math.PI); }
    }

    /** The coast as one path to stroke: no line along the edge of the globe or of the file's box. */
    function coast(ctx, rings) {
      ctx.beginPath();
      for (const g of rings) {
        if (behind(g)) continue;
        const n = g.p.length / 3;
        let pen = false;
        for (let i = 0; i <= n; i++) {
          const j = i % n;
          const q = at(g.p[3 * j], g.p[3 * j + 1], g.p[3 * j + 2]);
          if (q[2] < 0) { pen = false; continue; }
          if (pen && !g.cut[j]) ctx.lineTo(q[0], q[1]);
          else ctx.moveTo(q[0], q[1]);
          pen = true;
        }
      }
    }
    /** The place on the sphere that is seen at a point, or null beside the globe. */
    const from = (x, y) => {
      const [a, b] = [(x - cx) / R, (cy - y) / R];
      const c = 1 - a * a - b * b;
      if (c < 0) return null;
      const z = Math.sqrt(c);
      const u = cp * z - sp * b;
      return [u * c0 - a * s0, u * s0 + a * c0, sp * z + cp * b];
    };
    /** A small region as a path: its corners in order. What lies behind the globe is drawn along the edge. */
    const patch = (ctx, p) => {
      for (let i = 0; i < p.length; i += 3) {
        let [x, y, z] = at(p[i], p[i + 1], p[i + 2]);
        if (z < 0) { const q = R / (Math.hypot(x - cx, y - cy) || 1); [x, y] = [cx + (x - cx) * q, cy + (y - cy) * q]; }
        if (i) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
      }
      ctx.closePath();
    };
    return { at, from, area, coast, patch, lon, lat, R, cx, cy };
  }

  /** The visible part of a spike of height h (in radii) on a point (x, y, z) of the globe: [x1, y1, x2, y2], or null. On
   *  the far side only the part that stands out over the edge. */
  function spike(look, x, y, z, h) {
    const [dx, dy] = [x - look.cx, y - look.cy];
    let from = 1;
    if (z < 0) {
      const q = Math.hypot(dx, dy) / look.R;
      if (q * (1 + h) <= 1) return null;
      from = 1 / q;
    }
    return [look.cx + dx * from, look.cy + dy * from, look.cx + dx * (1 + h), look.cy + dy * (1 + h)];
  }

  /** The regions of cells.json (mlb/export/regions.py): for each its middle (c), its corners (p), and how near to the middle
   *  a point must be to lie in it (dot, the cosine of the way to the farthest corner). */
  function readCells(g) {
    const [lat, lon, clat, clon] = [g.lat, g.lon, g.clat, g.clon].map(coordinates);
    let at = 0;
    return Array.from({ length: g.n }, (_, i) => {
      const c = onSphere(lon[i], lat[i]);
      const n = Number(g.corners[i]);
      const p = new Float32Array(3 * n);
      let dot = 1;
      for (let k = 0; k < n; k++, at++) {
        const v = onSphere(clon[at], clat[at]);
        p.set(v, 3 * k);
        dot = Math.min(dot, v[0] * c[0] + v[1] * c[1] + v[2] * c[2]);
      }
      return { c, p, dot };
    });
  }

  /** The region that holds a place: the one with the nearest middle, -1 where that is none of these. */
  function cellOf(cells, x, y, z) {
    let [best, most] = [-1, -1];
    cells.forEach(({ c }, i) => { const d = x * c[0] + y * c[1] + z * c[2]; if (d > most) [best, most] = [i, d]; });
    return best >= 0 && most >= cells[best].dot ? best : -1;
  }

  /** How much of a swipe or a turn of the wheel zooms: the logarithm of the factor. Up is closer, as on other maps. Wheels
   *  count in points or in lines; a pinch on a trackpad comes as a wheel with Ctrl and small numbers. */
  function pull(dy, mode, ctrl) {
    const d = dy * (mode === 1 ? 16 : mode === 2 ? 300 : 1);
    return -Math.max(-60, Math.min(60, d)) * (ctrl ? 0.012 : 0.0035);
  }

  /* ---------------------------------------------------------------- the pile */

  const IN = 6; // columns of the box on each side of its middle one: 13 in all
  const TOP = 8; // dots on each other, so the box has room for 104
  const OUT = 20; // columns on each side of the box
  /** How far outside the box a miss of u limits beyond the limit lies, in limits: at the edge the scale of the box, then
   *  closer and closer, so that 15 °C for a limit of 2 °C (the last step of the files) still has a column of its own. */
  const beyond = (u) => Math.log(1 + 0.44 * u) / 0.44;
  /** The same scale from the middle on: how many limits aside a miss of u limits lies. */
  const aside = (u) => (Math.abs(u) <= 1 ? u : Math.sign(u) * (1 + beyond(Math.abs(u) - 1)));

  /** From where to where the misses of each step of the files reach, in limits. A miss half way between two steps was given
   *  to the one nearer zero, and none to a step on the other side of the limit (graphics.py, miss_steps): the last step
   *  within reaches up to the limit, and the first one outside begins there. */
  function reaches(levels, close) {
    const lim = 10 * close;
    const edge = (a, b) => { const m = (a + b) / 2; return Number.isInteger(m) ? m + Math.sign(m) / 2 : m; };
    return levels.map((v, k) => {
      let lo = k ? edge(levels[k - 1], v) : v;
      let hi = k + 1 < levels.length ? edge(v, levels[k + 1]) : v;
      const near = (k2) => Math.abs(levels[k2]) <= lim;
      if (near(k)) {
        if (k && !near(k - 1)) lo = -lim;
        if (k + 1 < levels.length && !near(k + 1)) hi = lim;
      } else if (v > 0 && near(k - 1)) lo = lim;
      else if (v < 0 && near(k + 1)) hi = -lim;
      return [lo / lim, hi / lim];
    });
  }

  /** The hundred misses of a board's text (steps of 0.2, then 0.5) in limits, sorted. Equal ones are spread evenly over
   *  their step: columns that hold two steps would else stand beside columns that hold one. */
  function dots(text, levels, close) {
    const R = reaches(levels, close);
    const out = [];
    for (let a = 0, b = 0; a < text.length; a = b) {
      while (text[b] === text[a]) b++;
      const [lo, hi] = R[digit(text.charCodeAt(a))];
      for (let j = a; j < b; j++) out.push(lo + (hi - lo) * (j - a + 0.5) / (b - a));
    }
    return out;
  }

  /** The hundred misses as counts: too low, within the limit, too high. */
  function sides(text, levels, close) {
    const n = [0, 0, 0];
    for (let k = 0; k < text.length; k++) {
      const v = levels[digit(text.charCodeAt(k))];
      n[v < -10 * close ? 0 : v > 10 * close ? 2 : 1]++;
    }
    return n;
  }

  /** The misses at all places in limits, each at a place of its own within its step, always the same for a station: the
   *  lines of the day would else all run through the same few points. NaN where there is none. */
  function loose(text, levels, close) {
    const R = reaches(levels, close);
    const out = new Float32Array(text.length);
    for (let i = 0; i < out.length; i++) {
      const c = text.charCodeAt(i);
      const [lo, hi] = c === 32 ? [NaN, NaN] : R[digit(c)];
      out[i] = lo + (hi - lo) * shuffled(i) / 4294967296;
    }
    return out;
  }

  /** The place of each dot, [column, height]; column 0 is the middle of the box, IN its last one. miss: sorted, in limits.
   *  A dot whose column is full lies in the nearest one with room, on its side of the limit, so the box holds exactly
   *  the dots within the limit. The last column outside takes everything farther off. */
  function pile(miss) {
    const wide = 2 / (2 * IN + 1);
    const heights = new Map();
    const room = (c) => (heights.get(c) || 0) < TOP;
    const out = [];
    const order = miss.map((v, k) => k).sort((a, b) => Math.abs(miss[a]) - Math.abs(miss[b]) || a - b);
    for (const k of order) {
      const v = miss[k];
      const near = Math.abs(v) <= 1;
      const side = v < 0 ? -1 : 1;
      const [from, to] = near ? [-IN, IN] : side < 0 ? [-IN - OUT, -IN - 1] : [IN + 1, IN + OUT];
      const at = near ? Math.round(v / wide) : side * (IN + 1 + Math.floor(beyond(Math.abs(v) - 1) / wide));
      let c = Math.max(from, Math.min(to, at));
      for (let d = 1; !room(c) && d <= to - from; d++) {
        for (const x of [c - side * d, c + side * d]) if (x >= from && x <= to && room(x)) { c = x; d = 99; break; }
      }
      out[k] = [c, heights.get(c) || 0];
      heights.set(c, out[k][1] + 1);
    }
    return out;
  }

  const API = { digit, coordinates, steps, tenths, onSphere, readLand, inside, spacing, Look, readCells, cellOf, pull, spike, reaches, dots, sides, loose, aside, pile, IN, TOP, OUT };
  if (typeof module === 'object' && module.exports) { module.exports = API; return; }

  /* ---------------------------------------------------------------- the globe on a canvas */

  const FAR = 5; // a spike grows up to this many limits (10 °C for a limit of 2 °C); longer ones would leave the picture
  const TALL = 0.04; // its height per limit, in radii of the whole globe
  const ROOM = 1.2; // the picture is this much larger than the globe, for the spikes on its edge
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (2 - 2 * t) ** 3 / 2);
  const mix = (a, b, t) => a + (b - a) * t;
  const round = (lon) => ((lon % 360) + 540) % 360 - 180;

  /** The points of the screen per point of the page; more than 2 cannot be seen in these pictures and costs time. */
  const fine = () => Math.min(window.devicePixelRatio || 1, 2);

  /** A canvas as sharp as the screen, or with d points per point of the page: its size on the page and its pencil. */
  function sharp(cv, d = fine()) {
    const [w, h] = [cv.clientWidth, cv.clientHeight];
    for (const [k, v] of [['width', w], ['height', h]]) if (cv[k] !== Math.round(v * d)) cv[k] = Math.round(v * d); // to set it clears it: see empty()
    const ctx = cv.getContext('2d');
    ctx.setTransform(d, 0, 0, d, 0, 0);
    return [w, h, ctx];
  }

  /** Is any of it on the screen? */
  const onScreen = (n) => { const r = n.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; };

  /** The page's colours, light or dark, from style.css. */
  function colours(el) {
    const css = getComputedStyle(el);
    const col = { font: css.fontFamily };
    for (const k of ['bg', 'land', 'coast', 'low', 'high', 'near', 'ink', 'ink-2', 'mid', 'm0', 'm1', 'm2', 'm3', 'm4']) col[k] = css.getPropertyValue('--' + k).trim();
    return col;
  }

  /** A canvas keeps the colours it was drawn with: draw again when the reader's system goes light or dark, and for paper,
   *  which is always light. */
  function onColours(f) {
    for (const m of ['(prefers-color-scheme: dark)', '(forced-colors: active)', 'print']) matchMedia(m).addEventListener('change', f);
  }

  /** An empty canvas. On paper it is painted, not cleared: in a PDF Chrome puts a mask over the whole page for every
   *  clearing, and with seven canvases on a page the names beside them were gone (25 Dec 2026). */
  function empty(ctx, W, H, col) {
    if (!matchMedia('print').matches) { ctx.clearRect(0, 0, W, H); return; }
    ctx.fillStyle = col.bg;
    ctx.fillRect(0, 0, W, H);
  }

  const CLOSER = 2.6; // from this zoom on the small regions show

  /** A globe on a canvas. on.pick(i): a place was tapped (true: the globe goes there); on.area(i, near): a region was;
   *  on.moved(): the reader zoomed or moved it, or it stands after a flight. */
  function Globe(cv, on) {
    const ctx = cv.getContext('2d');
    let W = 0;
    let H = 0;
    let col = {};
    const lands = []; // coastlines, each for the zooms from .from on
    let V = null; // the places on the sphere
    let gap = null; // from spacing()
    let ids = [];
    let now = null; // the value drawn at each place, in limits; NaN: none
    let then = null; // where the values are going
    let mark = null; // per place 1 for a station that stands out though the forecast was right (rain that came)
    let names = []; // [place, name] of the towns written on the picture
    let words = () => '';
    let chosen = -1;
    let called = ''; // its name
    let whole = 1; // the radius of the whole globe
    const view = { lon: 0, lat: 12, tilt: 0, k: 1 };
    let rules = { min: 1, max: 14, tilt: () => 0, lat: [-85, 85], lon: null, zone: '' }; // see limits()
    let areas = null; // the regions: { far, near }, each { cells, fill, name }, instead of the stations
    let area = -1; // the region the reader chose, of the grid that shows
    let frame = 0;
    let motions = []; // functions of the time that return true while they move
    let shown = []; // what the last picture holds: [x1, y1, x2, y2, place]

    let dense = fine(); // points of the screen per point of the page
    let pace = 16; // the time between two pictures while something moves, smoothed
    let before = 0; // the time of the last picture

    function size() {
      dense = fine();
      [W, H] = sharp(cv, dense);
      whole = W / 2 / ROOM;
      col = colours(cv);
      ask();
    }

    const ask = () => { if (!frame) frame = requestAnimationFrame(tick); };
    function tick(t) {
      frame = 0;
      const moved = motions.length > 0;
      motions = motions.filter((f) => f(t));
      // a slow device: coarser while something moves, sharp again when it stands
      pace = moved && t - before < 400 ? pace * 0.7 + (t - before) * 0.3 : 16;
      before = t;
      const want = motions.length && (pace > 30 || dense < fine()) ? Math.min(1, fine()) : fine();
      if (W && want !== dense) { dense = want; sharp(cv, dense); }
      if (W) draw();
      if (motions.length) ask();
    }

    /** Where the globe stands for a view: the place (lon, lat) in the middle, seen at an angle of tilt from above. */
    function look(v) {
      const lat = Math.max(-90, v.lat - v.tilt);
      const R = whole * v.k;
      const a = Look(v.lon, lat, R, 0, 0).at(...onSphere(v.lon, v.lat));
      return Look(v.lon, lat, R, W / 2 - a[0], H * (0.5 + 0.05 * Math.min(1, v.tilt / 42)) - a[1]);
    }

    function draw() {
      const L = look(view);
      empty(ctx, W, H, col);
      ground(L);
      if (areas) { shown = []; patches(L); return; }
      if (!V || !now) return;
      const tall = TALL * whole * view.k ** 0.35 / L.R;
      const wide = Math.max(1.3, 0.0075 * whole) * view.k ** 0.2;
      const spot = Math.max(1, 0.0052 * whole) * view.k ** 0.25;
      const far = 0.026 * Math.max(1, 200 / whole) / view.k ** 0.93; // the room between two places
      const list = [];
      ctx.fillStyle = col.near;
      ctx.beginPath();
      const strong = [];
      for (const i of ids) {
        const v = now[i];
        if (v !== v || (gap[i] < far && i !== chosen)) continue;
        const [x, y, z] = L.at(V[3 * i], V[3 * i + 1], V[3 * i + 2]);
        if (x < -80 || x > W + 80 || y < -80 || y > H + 80) continue;
        const a = Math.abs(v);
        if (a <= 1) {
          if (z <= 0.02) continue;
          if (mark && mark[i]) { strong.push(x, y); } else { ctx.moveTo(x + spot, y); ctx.arc(x, y, spot, 0, 7); }
          list.push([x, y, x, y, i, z]);
        } else {
          const s = spike(L, x, y, z, Math.min(a, FAR) * tall);
          if (s) list.push([...s, i, z]);
        }
      }
      ctx.fill();
      ctx.fillStyle = col.ink;
      ctx.beginPath();
      for (let k = 0; k < strong.length; k += 2) { ctx.moveTo(strong[k] + spot * 1.5, strong[k + 1]); ctx.arc(strong[k], strong[k + 1], spot * 1.5, 0, 7); }
      ctx.fill();
      // the far ones first, so a spike stands in front of those behind it; a hairline of ground sets them apart
      list.sort((a, b) => a[5] - b[5]);
      ctx.strokeStyle = col.bg;
      ctx.lineWidth = 1 / dense; // one point of the screen: browsers draw that many times faster than a wider line
      for (const [x1, y1, x2, y2, i, z] of list) {
        if (Math.abs(now[i]) <= 1) continue;
        thorn(x1, y1, x2, y2, z < 0 ? wide * 0.7 : wide, z >= 0);
        ctx.stroke();
        ctx.fillStyle = now[i] < 0 ? col.low : col.high;
        ctx.fill();
      }
      shown = list;
      if (!away) write(L);
    }

    /** A spike: a round foot of half width b, and a point. */
    function thorn(x1, y1, x2, y2, b, foot) {
      const a = Math.atan2(y2 - y1, x2 - x1);
      ctx.beginPath();
      if (foot) ctx.arc(x1, y1, b, a + Math.PI / 2, a - Math.PI / 2);
      else { ctx.moveTo(x1 - b * Math.sin(a), y1 + b * Math.cos(a)); ctx.lineTo(x1 + b * Math.sin(a), y1 - b * Math.cos(a)); }
      ctx.lineTo(x2, y2);
      ctx.closePath();
    }

    function ground(L) {
      // the coastline for this zoom, or the coarser one while it is on its way
      const land = lands.filter((x) => x.from <= view.k && (!x.zone || x.zone === rules.zone)).pop();
      base = land;
      ctx.lineJoin = 'round';
      if (land) {
        const rings = land.rings.filter((g) => inPicture(L, g));
        L.area(ctx, rings);
        ctx.fillStyle = col.land;
        ctx.fill('evenodd');
        L.coast(ctx, rings);
        ctx.strokeStyle = col.coast;
        ctx.lineWidth = 1 / dense;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(L.cx, L.cy, L.R, 0, 2 * Math.PI);
      ctx.strokeStyle = col.coast;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    let base = null; // the coastline of the last picture
    const grid = () => (areas ? areas[view.k < CLOSER ? 'far' : 'near'] : null);

    /** The regions: full colour on land, thin over the sea, and the name of the model on it where it has room. */
    function patches(L) {
      const { cells, fill, name } = grid();
      const seen = [];
      cells.forEach((g, i) => {
        if (!fill[i]) return;
        const [x, y, z] = L.at(g.c[0], g.c[1], g.c[2]);
        const r = L.R * Math.sqrt(1 - g.dot * g.dot);
        if (z > -0.05 && x + r > 0 && x - r < W && y + r > 0 && y - r < H) seen.push([i, x, y, z, r]);
      });
      const paint = () => {
        for (const [i] of seen) { ctx.beginPath(); L.patch(ctx, cells[i].p); ctx.fillStyle = col[fill[i]]; ctx.fill(); }
      };
      ctx.globalAlpha = 0.28;
      paint();
      ctx.globalAlpha = 1;
      if (base) {
        const rings = base.rings.filter((g) => inPicture(L, g));
        ctx.save();
        L.area(ctx, rings);
        ctx.clip('evenodd');
        paint();
        ctx.restore();
      }
      ctx.strokeStyle = col.bg;
      ctx.lineWidth = Math.min(2, 1 + view.k / 8);
      ctx.beginPath();
      for (const [i] of seen) L.patch(ctx, cells[i].p);
      ctx.stroke();
      if (base) {
        L.coast(ctx, base.rings.filter((g) => inPicture(L, g)));
        ctx.strokeStyle = col['ink-2'];
        ctx.lineWidth = 0.5;
        ctx.stroke();
      }
      if (area >= 0 && cells[area]) {
        ctx.beginPath();
        L.patch(ctx, cells[area].p);
        ctx.strokeStyle = col.ink;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      if (away) return;
      const px = W < 420 ? 11 : 12;
      const taken = [];
      ctx.font = '600 ' + px + 'px ' + col.font;
      ctx.textBaseline = 'middle';
      for (const [i, x, y, z, r] of seen) {
        if (!name[i] || z < 0.45) continue;
        const w = ctx.measureText(name[i]).width;
        if (w > 1.62 * r) continue;
        halo(name[i], x - w / 2, y);
        taken.push([x - w / 2 - 3, y - px, x + w / 2 + 3, y + px, -1]);
      }
      if (V) towns(L, taken, px);
    }

    function halo(t, x, y) {
      ctx.lineJoin = 'round';
      ctx.strokeStyle = col.bg;
      ctx.lineWidth = 3.5;
      ctx.fillStyle = col.ink;
      ctx.strokeText(t, x, y);
      ctx.fillText(t, x, y);
    }

    /** The towns over the regions, small: to find one's way. */
    function towns(L, taken, px) {
      ctx.font = px + 'px ' + col.font;
      for (const [i, name] of names) {
        const [x, y, z] = L.at(V[3 * i], V[3 * i + 1], V[3 * i + 2]);
        const w = ctx.measureText(name).width;
        const b = [x - 4, y - px * 0.7, x + 7 + w, y + px * 0.7];
        if (z < 0.3 || b[0] < 0 || b[2] > W || b[1] < 0 || b[3] > H || taken.some((a) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3])) continue;
        taken.push(b);
        ctx.beginPath();
        ctx.arc(x, y, 1.8, 0, 7);
        ctx.fillStyle = col.ink;
        ctx.fill();
        halo(name, x + 6, y);
      }
    }

    /** Could a ring show in the picture? By the circle around it. */
    function inPicture(L, g) {
      if (g.r > 0.7) return true;
      const [x, y] = L.at(g.c[0], g.c[1], g.c[2]);
      const r = g.r * L.R + 2;
      return x + r > 0 && x - r < W && y + r > 0 && y - r < H;
    }

    /** The names of a few towns, and under a name how far off the forecast was there: what a spike means, said on the
     *  picture. A name stands beside the foot of its spike, on the side to which the spike does not point. Towns near the
     *  edge have none: there a name would lie on another country. */
    function write(L) {
      const px = W < 420 ? 12 : 13;
      const line = px * 1.2;
      ctx.textBaseline = 'middle';
      ctx.lineJoin = 'round';
      const seen = new Map(shown.map((s) => [s[4], s]));
      // few stations (Greece): a name keeps clear of the other ones and of the spikes that can stand on them
      const few = ids.length < 60 ? shown.map((s) => [s[0] - 4, s[1] - 26, s[0] + 4, s[1] + 4, s[4]]) : [];
      const taken = [];
      const hits = (box, i) => (b) => b[4] !== i && b[0] < box[2] && box[0] < b[2] && b[1] < box[3] && box[1] < b[3];
      const one = (i, name, must) => {
        const s = seen.get(i);
        if (!s || (s[5] < 0.3 && !must)) return;
        const text = [[name, '600 '], [words(i), '']];
        const wide = text.map(([t, bold]) => { ctx.font = bold + px + 'px ' + col.font; return ctx.measureText(t).width; });
        const w = Math.max(...wide);
        const [x, y] = [s[0], Math.min(H - 1.7 * line, Math.max(line, s[1]))];
        for (const d of x > L.cx + 0.25 * L.R ? [-1, 1] : [1, -1]) {
          const from = d > 0 ? x + 8 : x - 8 - w;
          // the ring and the text; room for two lines even where there is one, so that names do not come and go
          const box = [d > 0 ? x - 5 : from - 3, y - 0.6 * line, d > 0 ? from + w + 3 : x + 5, y + 1.6 * line];
          if (box[0] < 0 || box[2] > W || taken.some(hits(box, i)) || (!must && few.some(hits(box, i)))) continue;
          taken.push([...box, -1]);
          ctx.beginPath();
          ctx.arc(x, s[1], 3.6, 0, 7);
          ctx.strokeStyle = col.ink;
          ctx.lineWidth = 1.3;
          ctx.stroke();
          ctx.strokeStyle = col.bg;
          ctx.lineWidth = 4;
          ctx.fillStyle = col.ink;
          for (const f of ['strokeText', 'fillText']) {
            text.forEach(([t, bold], k) => { ctx.font = bold + px + 'px ' + col.font; ctx[f](t, d > 0 ? from : from + w - wide[k], y + k * line); });
          }
          return;
        }
      };
      if (chosen >= 0) {
        const s = seen.get(chosen);
        if (s) {
          ctx.beginPath();
          ctx.arc(s[0], s[1], 7, 0, 7);
          ctx.strokeStyle = col.ink;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        one(chosen, called, true);
      }
      names.forEach(([i, name], k) => { if (i !== chosen) one(i, name, few.length && k < 3); });
    }

    /* what moves */

    let going = 0;
    /** Let the values go to `next`, in ms; at once where the reader wants no motion. */
    function to(next, ms) {
      const my = ++going;
      then = next;
      if (!now || calm.matches || !ms) { now = Float32Array.from(next); ask(); return Promise.resolve(true); }
      const from = Float32Array.from(now, (v) => (v === v ? v : 0));
      return new Promise((done) => {
        let t0 = 0;
        motions.push((t) => {
          if (my !== going) { done(false); return false; }
          t0 = t0 || t;
          const u = Math.min(1, (t - t0) / ms);
          const e = ease(u);
          for (const i of ids) now[i] = u === 1 || next[i] !== next[i] ? next[i] : mix(from[i], next[i], e);
          if (u === 1) done(true);
          return u < 1;
        });
        ask();
      });
    }

    let flying = 0;
    let away = false; // on the way to a view: the names wait until it stands
    /** Go to a view: the shorter way round, and nearer or farther by equal steps of size. soft: at once, then slower. */
    function fly(v, ms = 1100, soft = false) {
      const my = ++flying;
      const from = { ...view };
      const turn = round(v.lon - from.lon);
      const set = (e) => {
        view.lon = round(from.lon + turn * e);
        view.lat = mix(from.lat, v.lat, e);
        view.tilt = mix(from.tilt, v.tilt, e);
        view.k = Math.exp(mix(Math.log(from.k), Math.log(v.k), e));
      };
      away = !(calm.matches || !ms);
      if (!away) { set(1); ask(); settled(); return; }
      let t0 = 0;
      motions.push((t) => {
        if (my !== flying) return false;
        t0 = t0 || t;
        const u = Math.min(1, (t - t0) / ms);
        set(soft ? 1 - (1 - u) ** 2 : ease(u));
        away = u < 1;
        if (!away) settled();
        return away;
      });
      ask();
    }

    /* the hand. Sideways turns the globe. Up and down scrolls the page, as everywhere else, until the reader has zoomed in;
     * then a finger moves the picture every way, and beside it the page still scrolls. A mouse moves it every way. */

    const near = () => view.k > rules.min * 1.01;
    /** After the view has changed by hand: a finger may move the picture up and down only once it is closer. */
    function settled() {
      cv.style.touchAction = near() ? 'none' : 'pan-y';
      if (on.moved) on.moved();
    }
    const clamp = (v, [lo, hi]) => Math.max(lo, Math.min(hi, v));
    function place(lon, lat) {
      view.lat = clamp(lat, rules.lat);
      view.lon = rules.lon ? clamp(round(lon), rules.lon) : round(lon);
    }
    /** Move the picture by dx, dy points. */
    function shift(dx, dy) {
      const R = whole * view.k;
      place(view.lon - dx / R / RAD / Math.max(0.3, Math.cos(view.lat * RAD)), view.lat + dy / R / RAD);
    }
    /** The view k times as large, with what is seen at (x, y) still there. */
    function zoomed(k, x = W / 2, y = H / 2) {
      const to = clamp(k, [rules.min, rules.max]);
      const P = look(view).from(x, y);
      view.k = to;
      view.tilt = rules.tilt(to);
      for (let n = 0; P && n < 4; n++) { const q = look(view).at(...P); if (q[2] > 0) shift(x - q[0], y - q[1]); }
    }
    const byHand = () => { flying++; away = false; };
    /** A step closer (by > 1) or back, for buttons, keys and double clicks. */
    function step(by, x, y) {
      const was = { ...view };
      zoomed(view.k * by, x, y);
      const goal = { ...view };
      Object.assign(view, was);
      fly(goal, 350);
    }

    const at = (e) => { const b = cv.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
    const fingers = new Map();
    let pinch = null; // two fingers: their distance and middle
    let hold = null;
    let last = [0, 0, 0]; // time and point of the last tap
    const spread = () => { const [a, b] = [...fingers.values()]; return [Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; };
    cv.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'touch') {
        fingers.set(e.pointerId, at(e));
        if (fingers.size === 2) { hold = null; pinch = spread(); byHand(); return; }
      }
      if (!e.isPrimary || e.button) return;
      hold = { id: e.pointerId, x: e.clientX, y: e.clientY, touch: e.pointerType !== 'mouse', turns: false };
      if (!hold.touch) cv.setPointerCapture(e.pointerId);
    });
    cv.addEventListener('pointermove', (e) => {
      if (fingers.has(e.pointerId)) fingers.set(e.pointerId, at(e));
      if (pinch && fingers.size === 2) {
        const [d, x, y] = spread();
        shift(x - pinch[1], y - pinch[2]);
        zoomed(view.k * d / pinch[0], x, y);
        pinch = [d, x, y];
        ask();
        return;
      }
      if (!hold || e.pointerId !== hold.id) { hover(e); return; }
      const [dx, dy] = [e.clientX - hold.x, e.clientY - hold.y];
      const every = !hold.touch || near();
      if (!hold.turns) {
        if (Math.hypot(dx, dy) < (hold.touch ? 8 : 4)) return;
        if (!every && Math.abs(dy) >= Math.abs(dx)) { hold = null; return; }
        hold.turns = true;
        byHand();
      }
      shift(dx, every ? dy : 0);
      [hold.x, hold.y] = [e.clientX, e.clientY];
      ask();
    });
    const free = (e) => {
      fingers.delete(e.pointerId);
      if (pinch) { if (fingers.size < 2) { pinch = null; settled(); } return; }
      if (!hold || e.pointerId !== hold.id) return;
      const tap = !hold.turns && e.type === 'pointerup';
      hold = null;
      if (!tap) { settled(); return; }
      const [x, y] = at(e);
      const twice = e.timeStamp - last[0] < 350 && Math.hypot(x - last[1], y - last[2]) < 24;
      last = twice ? [0, 0, 0] : [e.timeStamp, x, y];
      if (twice) { step(2, x, y); return; }
      if (areas) { on.area(cellAt(x, y), view.k >= CLOSER); return; }
      const i = nearest(e);
      if (i >= 0 && on.pick(i)) last = [0, 0, 0]; // it goes there: a second click of the same hand adds nothing
    };
    cv.addEventListener('pointerup', free);
    cv.addEventListener('pointercancel', free);
    // Safari on phones can give a drag back to the page when the finger drifts up: once turning, and with two fingers, keep it
    for (const t of ['touchstart', 'touchmove']) cv.addEventListener(t, (e) => { if ((e.touches.length > 1 || (hold && hold.turns)) && e.cancelable) e.preventDefault(); }, { passive: false });
    cv.addEventListener('pointerleave', () => { if (on.hover) on.hover(-1); });

    /* The wheel, or a swipe on a mouse or trackpad (Stelios, 29 Dec 2026). A swipe belongs to the globe or to the page as a
     * whole, decided when it begins: a page that scrolls past does not zoom the globe under the mouse, a swipe that ends with
     * the whole globe does not throw the page on, and down on the whole globe scrolls the page as ever. */
    let wheel = 0; // the time of the last turn of it, anywhere on the page
    let ours = false;
    let rest = 0; // what is still to zoom, so that it glides
    let spot = [0, 0];
    window.addEventListener('wheel', (e) => { if (e.target !== cv) { wheel = e.timeStamp; ours = false; } }, { passive: true });
    cv.addEventListener('wheel', (e) => {
      const [x, y] = at(e);
      const side = !e.ctrlKey && Math.abs(e.deltaX) > Math.abs(e.deltaY);
      const by = pull(e.deltaY, e.deltaMode, e.ctrlKey);
      if (e.timeStamp - wheel > 180) ours = side || (by > 0 ? view.k < rules.max * 0.999 : near());
      wheel = e.timeStamp;
      if (!ours && !e.ctrlKey) return;
      e.preventDefault();
      if (!by && !side) return;
      byHand();
      if (side) { shift(-e.deltaX, 0); ask(); settled(); return; }
      spot = [x, y];
      const still = Math.abs(rest) < 1e-3;
      rest += by;
      if (!still) return;
      const my = flying;
      motions.push(() => {
        if (hold || pinch || (my !== flying && !ours)) { rest = 0; return false; }
        const part = calm.matches || Math.abs(rest) < 0.004 ? rest : rest * 0.3;
        zoomed(view.k * Math.exp(part), ...spot);
        rest -= part;
        if (Math.abs(rest) < 1e-3) { rest = 0; settled(); return false; }
        return true;
      });
      ask();
    }, { passive: false });
    // two fingers on a trackpad in Safari
    let before2 = 1;
    cv.addEventListener('gesturestart', (e) => { e.preventDefault(); before2 = 1; });
    cv.addEventListener('gesturechange', (e) => {
      e.preventDefault();
      if (fingers.size) return; // on a phone the fingers themselves are counted
      byHand();
      zoomed(view.k * e.scale / before2, ...at(e));
      before2 = e.scale;
      ask();
      settled();
    });

    cv.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (['+', '=', '-'].includes(e.key)) { e.preventDefault(); step(e.key === '-' ? 1 / 1.6 : 1.6); return; }
      const d = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ...(near() ? { ArrowUp: [0, 1], ArrowDown: [0, -1] } : {}) }[e.key];
      if (!d) return;
      e.preventDefault();
      byHand();
      shift(d[0] * W / 5, d[1] * W / 5);
      ask();
      settled();
    });
    function hover(e) {
      if (e.pointerType !== 'mouse' || !on.hover) return;
      on.hover(areas ? cellAt(...at(e)) : nearest(e, 14), e, view.k >= CLOSER);
    }
    /** The region at a point of the picture, -1 where there is none with a colour. */
    function cellAt(x, y) {
      const { cells, fill } = grid();
      const P = look(view).from(x, y);
      const i = P ? cellOf(cells, ...P) : -1;
      return i >= 0 && fill[i] ? i : -1;
    }
    /** The place whose spike or dot is nearest to a pointer, -1 where none is near. */
    function nearest(e, most = 26) {
      const b = cv.getBoundingClientRect();
      const [px, py] = [e.clientX - b.left, e.clientY - b.top];
      let [best, d2] = [-1, most * most];
      for (const [x1, y1, x2, y2, i] of shown) {
        const [dx, dy] = [x2 - x1, y2 - y1];
        const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy || 1)));
        const d = (x1 + t * dx - px) ** 2 + (y1 + t * dy - py) ** 2;
        if (d < d2) [best, d2] = [i, d];
      }
      return best;
    }

    onColours(() => { if (W) { col = colours(cv); draw(); } });

    return {
      size,
      ask,
      to,
      fly,
      view,
      /** The places, and those of them this picture is about. */
      places(v, list, first) { V = v; ids = list; gap = spacing(v, list, first, 0.05); now = null; },
      /** A coastline (readLand) for the zooms from `from` on; zone: only where the limits name it, as the file ends there. */
      land(rings, from, zone = '') { lands.push({ rings, from, zone }); lands.sort((a, b) => a.from - b.from); ask(); },
      text(list, say) { names = list; words = say; ask(); },
      marks(m) { mark = m; },
      choose(i, name = '') { chosen = i; called = name; ask(); },
      /** How far the reader can go: min and max of the zoom, lat and lon from where to where, tilt the angle for a zoom, zone see land(). */
      limits(r) { rules = { lat: [-85, 85], lon: null, zone: '', ...r }; },
      step,
      /** The regions instead of the stations, or null: { far, near }, each { cells, fill, name }. */
      areas(a) { areas = a; ask(); },
      area(i) { area = i; ask(); },
      close: () => view.k >= CLOSER,
      value: (i) => (now ? now[i] : NaN),
      count: () => shown.length,
    };
  }

  /* ---------------------------------------------------------------- the pile on a canvas */

  /** A pile on a canvas of its own. to(miss, ms): the dots go to the places of these misses (in limits), each to the one
   *  of the same rank, from too low to too high. */
  function Pile(cv) {
    let [W, H, ctx] = [0, 0, null];
    let col = {};
    let now = null; // column and height of each dot
    let going = 0;
    let kind = null; // -1 too low, 0 close, 1 too high

    function draw() {
      if (!W) return;
      const d = Math.min(W / (2 * (IN + OUT) + 3), H / (TOP + 0.4)); // the size of a dot
      const mid = W / 2;
      const gap = 0.35 * d; // between the box and what lies outside
      empty(ctx, W, H, col);
      ctx.fillStyle = col.land;
      ctx.fillRect(mid - (IN + 0.5) * d - gap / 2, 0, (2 * IN + 1) * d + gap, H);
      if (!now) return;
      for (const k of [0, -1, 1]) {
        ctx.fillStyle = [col.low, col.near, col.high][k + 1];
        ctx.beginPath();
        now.forEach(([c, h], j) => {
          if (kind[j] !== k) return;
          const x = mid + c * d + Math.sign(c) * Math.min(1, Math.max(0, Math.abs(c) - IN)) * gap;
          const y = H - (h + 0.5) * d;
          ctx.moveTo(x + d * 0.42, y);
          ctx.arc(x, y, d * 0.42, 0, 7);
        });
        ctx.fill();
      }
    }

    function size() {
      [W, H, ctx] = sharp(cv);
      col = colours(cv);
      draw();
    }

    function to(miss, ms) {
      const my = ++going;
      const goal = pile(miss);
      const from = now;
      const set = (e) => {
        now = goal.map(([c, h], j) => (from ? [mix(from[j][0], c, e), mix(from[j][1], h, e)] : [c, h]));
        // a dot takes its colour where it is: it changes on the line
        kind = now.map(([c], j) => (Math.abs(c) <= IN + 0.5 ? (e < 1 || Math.abs(miss[j]) <= 1 ? 0 : Math.sign(miss[j])) : Math.sign(c)));
        draw();
      };
      if (!from || calm.matches || !ms) { set(1); return; }
      let t0 = 0;
      if (!onScreen(cv)) { set(1); return; } // out of sight there is nothing to move
      const step = (t) => {
        if (my !== going) return;
        t0 = t0 || t;
        const u = Math.min(1, (t - t0) / ms);
        set(u < 1 ? ease(u) : 1);
        if (u < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    onColours(size);
    return { cv, size, to };
  }

  /** A hundred dots in a block, for counts that have no size (rain): `right` grey ones, then the wrong ones in the colour
   *  of their side. */
  function Tally(cv) {
    let [W, H, ctx] = [0, 0, null];
    let col = {};
    let is = null;
    function draw() {
      if (!W || !is) return;
      const d = Math.min(W / 20, H / 5);
      empty(ctx, W, H, col);
      for (const wrong of [false, true]) {
        ctx.fillStyle = wrong ? col[is.side] : col.near;
        ctx.beginPath();
        for (let k = wrong ? is.right : 0; k < (wrong ? 100 : is.right); k++) {
          const [x, y] = [(Math.floor(k / 5) + 0.5) * d, (k % 5 + 0.5) * d];
          ctx.moveTo(x + d * 0.42, y);
          ctx.arc(x, y, d * 0.42, 0, 7);
        }
        ctx.fill();
      }
    }
    function size() { [W, H, ctx] = sharp(cv); col = colours(cv); draw(); }
    onColours(size);
    return { cv, size, to(right, side) { is = { right, side }; draw(); } };
  }

  /* ---------------------------------------------------------------- the lines on a canvas */

  /** One day as lines, one per station: at the top how far off the forecast was 10 days before, then 9, 8 ... 1, and at the
   *  bottom the day itself, where all of them meet in what was measured. Sideways the scale is that of the pile. One place
   *  stands out in ink. set(o): what it shows; day(d, ms): the day that is chosen. on.day(d): a row was tapped. */
  function Lines(cv, on) {
    const MOST = 1600; // lines: more cannot be told apart, and cost time
    const WIDE = 4.15; // limits from the middle to the edge of the picture: the last step of the files lies just inside
    const [T, B] = [30, 30]; // room over the first row, and under the point where the lines meet
    let [W, H, ctx] = [0, 0, null];
    let col = {};
    let o = null; // days, loose and ids; share: of 100, per day; town: name, v (in limits), said, measured
    let back = null; // the lines of the stations, on a canvas of their own: drawn once, shown often
    let old = null; // those of the model before, while they go
    let at = 0; // where the line of the chosen day stands
    let down = 0; // how far the lines have come, from the top (0) to the measurement (1)
    let blend = 1;
    let going = 0;

    const last = () => Math.max(...o.days);
    const x = (u) => W / 2 + Math.max(-1, Math.min(1, aside(u) / WIDE)) * (W / 2 - 2); // farther off: on the edge
    const y = (d) => T + (last() - d) * (H - T - B) / last();

    function size() {
      [W, H, ctx] = sharp(cv);
      col = colours(cv);
      back = null;
      if (o && down) draw();
    }

    /** The lines of the stations: blue, grey and red meet at the edges of the box. */
    function weave() {
      const c = document.createElement('canvas');
      [c.width, c.height] = [cv.width, cv.height];
      const p = c.getContext('2d');
      p.setTransform(cv.width / W, 0, 0, cv.width / W, 0, 0);
      const some = o.ids.slice().sort((a, b) => shuffled(a, 3266489917) - shuffled(b, 3266489917)).slice(0, MOST);
      const g = p.createLinearGradient(0, 0, W, 0);
      const [l, r] = [x(-1) / W, x(1) / W];
      [[0, 'low'], [l, 'low'], [l, 'near'], [r, 'near'], [r, 'high'], [1, 'high']].forEach(([s, k]) => g.addColorStop(s, col[k]));
      p.strokeStyle = g;
      p.lineJoin = 'round';
      p.lineWidth = some.length < 100 ? 1.2 : 0.6;
      p.globalAlpha = Math.max(0.05, Math.min(0.75, 170 / some.length));
      const rows = [...o.days.entries()].sort((a, b) => b[1] - a[1]);
      for (const i of some) {
        p.beginPath();
        let pen = false;
        for (const [k, d] of rows) {
          const v = o.loose[k] ? o.loose[k][i] : NaN;
          if (v !== v) continue; // a run that is missing: straight on to the next one, and the row says so
          if (pen) p.lineTo(x(v), y(d));
          else p.moveTo(x(v), y(d));
          pen = true;
        }
        if (pen) p.lineTo(W / 2, y(0));
        p.stroke();
      }
      return c;
    }

    function note(t, px, py, { size: s = 13, bold = false, to = 'left', pale = false } = {}) {
      ctx.font = (bold ? '650 ' : '') + s + 'px ' + col.font;
      ctx.textAlign = to;
      ctx.strokeStyle = col.bg;
      ctx.lineWidth = 4;
      ctx.fillStyle = pale ? col['ink-2'] : col.ink;
      ctx.strokeText(t, px, py);
      ctx.fillText(t, px, py);
    }

    function draw() {
      if (!W || !o) return;
      back = back || weave();
      const front = mix(T - 1, y(0) + 1, down); // the lines have come down to here
      empty(ctx, W, H, col);
      ctx.fillStyle = col.land;
      ctx.fillRect(x(-1), T - 8, x(1) - x(-1), y(0) - T + 8);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, W, front);
      ctx.clip();
      for (const [c, a] of [[old, 1 - blend], [back, blend]]) if (c && a) { ctx.globalAlpha = a; ctx.drawImage(c, 0, 0, W, H); }
      ctx.globalAlpha = 1;
      const rows = [...o.days.entries()].sort((a, b) => b[1] - a[1]);
      const { town } = o;
      if (town) {
        ctx.lineJoin = 'round';
        for (const [c, w] of [[col.bg, 5.5], [col.ink, 2.2]]) {
          let pen = false;
          ctx.beginPath();
          for (const [k, d] of rows) {
            if (town.v[k] !== town.v[k]) continue;
            if (pen) ctx.lineTo(x(town.v[k]), y(d));
            else ctx.moveTo(x(town.v[k]), y(d));
            pen = true;
          }
          if (pen) ctx.lineTo(W / 2, y(0));
          ctx.strokeStyle = c;
          ctx.lineWidth = w;
          ctx.stroke();
        }
      }
      ctx.restore();
      ctx.textBaseline = 'middle';
      ctx.lineJoin = 'round';
      if (y(at) <= front) {
        ctx.strokeStyle = col.ink;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, Math.round(y(at)) + 0.5);
        ctx.lineTo(W, Math.round(y(at)) + 0.5);
        ctx.stroke();
      }
      const top = rows[0][1];
      for (const [k, d] of rows) {
        if (y(d) > front) break;
        const is = Math.abs(d - at) < 0.5;
        note(d === 1 ? '1 day before' : d + (d === top || is ? ' days before' : ''), 0, y(d) - (is ? 10 : 0), { bold: is, pale: !is });
        note(o.share[k] === null ? 'no forecast' : o.share[k] + (d === top ? ' of 100' : ''), W, y(d) - (is ? (o.share[k] === null ? 10 : 12) : 0), { size: o.share[k] === null ? 13 : is ? 19 : 14, bold: o.share[k] !== null, to: 'right', pale: o.share[k] === null });
      }
      if (!town) return;
      ctx.fillStyle = col.ink;
      ctx.beginPath();
      for (const [k, d] of rows) if (y(d) <= front && town.v[k] === town.v[k]) { ctx.moveTo(x(town.v[k]) + 3, y(d)); ctx.arc(x(town.v[k]), y(d), 3, 0, 7); }
      if (down === 1) { ctx.moveTo(W / 2 + 4, y(0)); ctx.arc(W / 2, y(0), 4, 0, 7); }
      ctx.fill();
      // what was forecast there: on the first day, where it was farthest off, and on the chosen day
      const has = rows.filter(([k]) => town.v[k] === town.v[k]);
      const far = has.reduce((a, b) => (a && Math.abs(town.v[a[0]]) >= Math.abs(town.v[b[0]]) ? a : b), null);
      const off = far && Math.abs(town.v[far[0]]) > 1 && (Math.abs(far[1] - at) < 0.5 || Math.abs(far[1] - at) > 1.4); // beside the chosen day there is no room
      for (const r of new Set([has[0], off ? far : null, has.find(([, d]) => Math.abs(d - at) < 0.5)])) {
        if (!r || y(r[1]) > front) continue;
        const [k, d] = r;
        const right = town.v[k] >= 0;
        const t = (r === has[0] ? town.name + ' ' : '') + town.said[k];
        ctx.font = '650 13px ' + col.font;
        const w = ctx.measureText(t).width;
        if (r === has[0]) note(t, Math.max(w / 2 + 2, Math.min(W - w / 2 - 2, x(town.v[k]))), y(d) - 17, { bold: true, to: 'center' });
        else note(t, x(town.v[k]) + (right ? 8 : -8), y(d) + (Math.abs(d - at) < 0.5 ? 12 : -10), { bold: true, to: right ? 'left' : 'right' });
      }
      if (down === 1) note(town.measured + ' measured', W / 2, y(0) + 17, { bold: true, to: 'center' });
    }

    /** f(0 to 1) in ms, unless something newer moves. */
    function move(ms, f) {
      const my = ++going;
      if (calm.matches || !ms || !onScreen(cv)) { f(1); draw(); return; }
      let t0 = 0;
      const step = (t) => {
        if (my !== going) return;
        t0 = t0 || t;
        const u = Math.min(1, (t - t0) / ms);
        f(u);
        draw();
        if (u < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    // the first time it comes into sight the lines run down to the measurement; before that nothing is drawn, except for a
    // print and for readers who want no motion
    let seen = false;
    let near = false; // a good part of it is in sight
    const begin = () => { if (seen || !near || !o || !W) return; seen = true; move(1800, (u) => { down = u; }); };
    const stand = () => { if (seen || !o || !W) return; seen = true; down = 1; draw(); };
    addEventListener('beforeprint', stand);
    new IntersectionObserver((es) => { near = es[es.length - 1].intersectionRatio > 0.3; begin(); }, { threshold: [0, 0.35, 0.7] }).observe(cv);

    cv.addEventListener('click', (e) => {
      if (!o) return;
      const d = Math.round(last() - (e.clientY - cv.getBoundingClientRect().top - T) * last() / (H - T - B));
      if (o.days.includes(d)) on.day(d);
    });
    onColours(size);

    return {
      cv,
      size,
      most: MOST,
      /** next.key names the stations and the model: with another one the lines of the old one go. */
      set(next) {
        const other = !o || o.key !== next.key;
        const same = o && next.days.length === o.days.length;
        o = next;
        if (!W) return;
        if (other) { old = same && down === 1 ? back : null; back = null; }
        if (!seen) { if (calm.matches) stand(); else begin(); return; }
        if (other && old) move(450, (u) => { blend = u; if (u === 1) old = null; });
        else if (down === 1) { blend = 1; draw(); }
      },
      day(d, ms) {
        const from = at || d;
        if (!seen || down < 1) { at = d; return; }
        move(ms, (u) => { at = mix(from, d, ease(u)); blend = 1; old = null; });
      },
    };
  }

  window.Graphics = { ...API, Globe, Pile, Tally, Lines, calm };
})();
