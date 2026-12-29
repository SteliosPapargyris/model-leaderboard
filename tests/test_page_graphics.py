"""The drawings of the simple view (site/graphics.js and site/stations.js, 25 Dec 2026): their pure functions, run in node
against texts the exporter makes (mlb/export/graphics.py) and against a second way to the same answer."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mlb import config
from mlb.export import graphics as g

SITE = Path(__file__).resolve().parents[1] / "site"
NODE = shutil.which("node")
SCRIPTS = ("app.js", "simple.js", "graphics.js", "stations.js")
LAND = ("land.txt", "land-near.txt", "land-greece.txt")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def run(body: str, data: object = None) -> object:
    """The value of a JavaScript function body. G: graphics.js, S: stations.js, D: the data, land(f): a coastline file."""
    js = (f"const fs = require('fs'), site = {json.dumps(str(SITE) + '/')}, G = require(site + 'graphics.js'), S = require(site + 'stations.js'), "
          "D = JSON.parse(fs.readFileSync(0, 'utf8')), land = (f) => fs.readFileSync(site + f, 'utf8');"
          "const f = (v) => (typeof v === 'number' && !Number.isFinite(v) ? null : ArrayBuffer.isView(v) ? Array.from(v) : v);"
          f"process.stdout.write(JSON.stringify((() => {{ {body} }})(), (k, v) => f(v)));")
    res = subprocess.run([NODE, "-e", js], input=json.dumps(data), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    return json.loads(res.stdout)


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_parses(script):
    subprocess.run([NODE, "--check", str(SITE / script)], check=True, capture_output=True)


# ---------------------------------------------------------------- the files of the exporter


def test_the_page_reads_what_the_exporter_writes():
    """Every step of the list, every kind of number with one decimal, and places all over the Earth."""
    levels = list(g.MISS_LEVELS)
    text = g.encode_levels(np.r_[np.arange(len(levels)), 0], np.r_[np.ones(len(levels), dtype=bool), False])
    v10 = np.array([-1000, -999, -1, 0, 138, 7280, 9999])
    pairs = g.encode_tenths(v10, np.array([True] * 6 + [False]), -1000)
    rng = np.random.default_rng(25)
    lat, lon = np.round(rng.uniform(-90, 90, 500), 2), np.round(rng.uniform(-180, 180, 500), 2)
    out = run("return [G.steps(D.text, D.levels), G.tenths(D.pairs, -1000), G.coordinates(D.lat), G.coordinates(D.lon)];",
              {"text": text, "levels": levels, "pairs": pairs, "lat": g._coordinates(lat), "lon": g._coordinates(lon)})
    assert np.allclose(out[0][:-1], np.array(levels) / 10, atol=1e-5) and out[0][-1] is None
    assert np.allclose(out[1][:-1], v10[:-1] / 10, atol=1e-4) and out[1][-1] is None
    assert np.allclose(out[2], lat, atol=1e-4) and np.allclose(out[3], lon, atol=1e-4)


@pytest.mark.parametrize("close", sorted({p.close for p in config.PARAMS.values() if p.close}))
def test_a_step_reaches_over_the_misses_it_was_given(close):
    """Every miss of a whole tenth lies in the reach of its step, and the reaches follow on each other without a gap."""
    limit = round(10 * close)
    reach = run("return G.reaches(D[0], D[1]);", [list(g.MISS_LEVELS), close])
    e = np.arange(-150, 151)
    for v, k in zip(e.tolist(), g.miss_steps(e, limit).tolist()):
        lo, hi = (x * limit for x in reach[k])
        half = 0 if abs(v) in (limit, limit + 1, 150) else 0.5              # with its half tenth on both sides, but for the limit and the ends
        assert lo - 1e-6 <= v - half and v + half <= hi + 1e-6, (v, g.MISS_LEVELS[k], lo, hi)
    assert all(abs(a[1] - b[0]) < 1e-9 for a, b in zip(reach, reach[1:]))
    assert {round(x, 6) for r in reach for x in r} >= {-1.0, 1.0}       # a step ends on the limit, on both sides


# ---------------------------------------------------------------- the pile


def test_the_box_holds_as_many_dots_as_the_number_says():
    """300 made-up models: the dots in the box are the printed number, each dot is on its side, no two are in one place."""
    rng = np.random.default_rng(7)
    cases, want = [], []
    for k in range(300):
        close = (2.0, 2.5)[k % 2]
        miss = np.clip(np.rint(10 * (rng.normal(rng.uniform(-4, 4), rng.uniform(0.3, 7), 4000))), -g.CLIP, g.CLIP).astype(int)
        counts = np.bincount(miss + g.CLIP, minlength=2 * g.CLIP + 1)
        share = float((np.abs(miss) <= 10 * close).mean())
        text = g.spread_text(counts, share, close)
        assert text is not None
        cases.append([text, close])
        want.append(math.floor(100 * share + 0.5))                          # halves up, as the page prints them
    out = run("return D.cases.map(([t, close]) => { const m = G.dots(t, D.levels, close); return [m, G.pile(m)]; });",
              {"cases": cases, "levels": list(g.MISS_LEVELS)})
    for (miss, at), n in zip(out, want):
        assert len(miss) == len(at) == 100 and miss == sorted(miss)
        box = [abs(c) <= 6 for c, _ in at]
        assert sum(box) == n == sum(abs(v) <= 1 for v in miss)
        assert len({tuple(p) for p in at}) == 100
        assert all(0 <= h < 8 and abs(c) <= 26 and (inside or (c < 0) == (v < 0)) for (c, h), v, inside in zip(at, miss, box))
        # no dot hangs in the air: under it there is one
        assert all(h == 0 or (c, h - 1) in {tuple(p) for p in at} for c, h in at)


def test_the_scale_of_the_pile():
    """Inside the box it is even, at its edge it goes on without a jump, and 15 °C for a limit of 2 °C has a column of its own."""
    u = [-7.5, -2, -1, -0.5, 0, 0.5, 1, 1.0001, 2, 4, 7.5]
    a = run("return D.map(G.aside);", u)
    assert a[1:4] == [-a[8], -1, -0.5] and a[4:7] == [0, 0.5, 1] and abs(a[7] - 1.0001) < 1e-4
    assert all(x < y for x, y in zip(a, a[1:])) and a[0] == -a[-1]
    columns = [c for c, _ in run("return G.pile(D);", [1.05, 2, 4, 7.5])]
    assert columns == sorted(set(columns)) and columns[0] == 7 and columns[-1] == 26


def test_the_lines_keep_to_their_step():
    """The line of a station has its own fixed place within the step it was given, and none where there is no forecast."""
    rng = np.random.default_rng(3)
    step = rng.integers(0, 91, 5000)
    held = rng.random(5000) > 0.1
    text = g.encode_levels(step, held)
    one, two, reach = run("return [G.loose(D[0], D[1], 2), G.loose(D[0], D[1], 2), G.reaches(D[1], 2)];", [text, list(g.MISS_LEVELS)])
    assert one == two and [v is None for v in one] == [not h for h in held]
    assert all(reach[k][0] - 1e-6 <= v <= reach[k][1] + 1e-6 for v, k in zip(one, step) if v is not None)
    part = [(v - reach[k][0]) / (reach[k][1] - reach[k][0]) for v, k in zip(one, step) if v is not None and 0 < k < 90]
    assert 0.47 < np.mean(part) < 0.53 and np.std(part) > 0.27              # spread evenly over it


# ---------------------------------------------------------------- the globe


def test_the_globe_by_hand():
    """Seen from over 0° N 0° E with a radius of 100: where places lie, which are behind, and what shows of a spike."""
    out = run("""const L = G.Look(0, 0, 100, 500, 300), at = (lon, lat) => L.at(...G.onSphere(lon, lat)).map((v) => Math.round(v * 1000) / 1000 + 0);
      const N = G.Look(0, 90, 100, 0, 0), up = N.at(...G.onSphere(90, 0)).map((v) => Math.round(v * 1000) / 1000 + 0);
      return [at(0, 0), at(90, 0), at(0, 90), at(-30, 0), at(180, 0), up, G.spike(L, 550, 300, 0.8, 0.2), G.spike(L, 595, 300, -0.3, 0.2),
        G.spike(L, 580, 300, -0.6, 0.2)];""")
    assert out[:5] == [[500, 300, 1], [600, 300, 0], [500, 200, 0], [450, 300, 0.866], [500, 300, -1]]
    assert out[5] == [100, 0, 0]                                            # from over the pole: 90° E is on the right
    assert np.allclose(out[6], [550, 300, 560, 300])                        # half way out, a fifth longer
    assert np.allclose(out[7], [600, 300, 614, 300])                        # behind the edge: only what stands out over it
    assert out[8] is None                                                   # 0.8 of the way and 0.96 with the spike: hidden


def test_the_places_drawn_first_and_their_room():
    """The distance to the nearest place earlier in the order, against all pairs. The first ones have all the room."""
    rng = np.random.default_rng(11)
    p = rng.normal(size=(1200, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    p[600] = p[7]                                                           # two stations in one place
    ids = [i for i in range(1200) if i % 5]
    first = [44, 7, 1001]
    gap, order = run("""const V = Float32Array.from(D.p.flat()), lead = new Set(D.first);
      const h = (i) => Math.imul(i + 1, 2654435761) >>> 0;
      return [G.spacing(V, D.ids, D.first, 0.15), D.ids.map((i) => [lead.has(i) ? -1 : h(i), i]).sort((a, b) => a[0] - b[0]).map((x) => x[1])];""",
                     {"p": p.tolist(), "ids": ids, "first": first})
    assert set(order[:3]) == set(first) and sorted(order) == ids
    q = p.astype("float32").astype(float)
    for n, i in enumerate(order):
        d = np.linalg.norm(q[order[:n]] - q[i], axis=1).min() if n else 9
        assert gap[i] == pytest.approx(d if d < 0.15 else 9, abs=1e-5), i
    assert min(gap[7], gap[600]) == 0                                       # of two in one place one is left out


def encode_ring(points: list[tuple[int, int]]) -> str:
    """A ring as the format says (tools/coastline.py): differences, zigzag, base 45 from the low digit up."""
    out, last = [], (0, 0)
    for p in points:
        for a, b in zip(p, last):
            d = a - b
            z = 2 * d if d >= 0 else -2 * d - 1
            digits = [z % 45]
            while z := z // 45:
                digits.append(z % 45)
            out += [k + 45 for k in digits[:-1]] + [digits[-1]]
        last = p
    return "".join(chr(k + 35 if k < 57 else k + 36) for k in out)


def test_a_coastline_comes_back():
    """Two rings by hand, in steps of 0.05 degrees; along the edge of the box the land is only cut off, and curves there."""
    a = [(200, 100), (2400, 100), (2400, -1000), (200, -1000)]              # 10° to 120° E: its long sides are coasts
    b = [(-3600, 1200), (-3500, 1200), (-3500, 1400), (-3600, 1400)]        # on the edge of the map at 180° W
    rings = run("return G.readLand(D).map((r) => [r.ll, r.cut, r.c, r.r]);", " ".join(["50,-180,-90,180,90", encode_ring(a), encode_ring(b)]))
    assert rings[0][0] == [10, 5, 120, 5, 120, -50, 10, -50] and rings[0][1] == [0, 0, 0, 0]
    ll = rings[1][0]
    assert ll[:8] == [-180, 60, -175, 60, -175, 70, -180, 70] or -180 in ll[::2]
    edge = [y for x, y in zip(ll[::2], ll[1::2]) if x == -180]
    assert len(edge) == 6 and sum(rings[1][1]) == 5                         # 10 degrees of meridian: a point every 2
    for ll, _, c, r in rings:                                               # the circle holds every point
        for lon, lat in zip(ll[::2], ll[1::2]):
            v = [math.cos(math.radians(lat)) * math.cos(math.radians(lon)), math.cos(math.radians(lat)) * math.sin(math.radians(lon)), math.sin(math.radians(lat))]
            assert math.acos(min(1, sum(x * y for x, y in zip(v, c)))) <= r + 1e-3


FILL = r"""
// the path the page fills, as polygons, and the even-odd rule for a point in it
const mock = () => { const subs = []; let cur = null; return { subs, beginPath() { subs.length = 0; }, moveTo(x, y) { cur = [[x, y]]; subs.push(cur); }, lineTo(x, y) { cur.push([x, y]); }, closePath() {},
  arc(cx, cy, R, a, b, ccw) { let d = b - a; if (!ccw && d < 0) d += 2 * Math.PI; if (ccw && d > 0) d -= 2 * Math.PI; const n = Math.max(2, Math.ceil(Math.abs(d) / 0.01)); for (let i = 0; i <= n; i++) cur.push([cx + R * Math.cos(a + d * i / n), cy + R * Math.sin(a + d * i / n)]); } }; };
const odd = (subs, x, y) => { let o = false; for (const p of subs) for (let i = 0, j = p.length - 1; i < p.length; j = i++) { const [ax, ay] = p[i], [bx, by] = p[j]; if ((ay > y) !== (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax) o = !o; } return o; };
// is a line of a coast within 0.6 degrees? in the plane that touches the Earth at the place
const near = (rings, lon, lat) => rings.some(({ ll }) => {
  const c = Math.cos(lat * Math.PI / 180), at = (i) => [((ll[i] - lon + 540) % 360 + 360) % 360 * c - 180 * c, ll[i + 1] - lat];
  for (let i = 0, j = ll.length - 2; i < ll.length; j = i, i += 2) {
    const [ax, ay] = at(j), [bx, by] = at(i), [dx, dy] = [bx - ax, by - ay], u = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / (dx * dx + dy * dy || 1)));
    if (Math.hypot(ax + u * dx, ay + u * dy) < 0.6 && Math.abs(dx) < 90) return true;
  }
  return false;
});
return D.map(([file, looks]) => {
  const rings = G.readLand(land(file)), bad = []; let [n, on] = [0, 0];
  for (const [lon, lat, points] of looks) {
    const L = G.Look(lon, lat, 1000, 0, 0), c = mock(), t = Math.PI / 180, [sp, cp] = [Math.sin(lat * t), Math.cos(lat * t)];
    L.area(c, rings);
    for (const [x, y] of points) {
      const u = x / 1000, w = -y / 1000, z = Math.sqrt(1 - u * u - w * w), la = Math.asin(cp * w + sp * z) / t, lo = ((lon + Math.atan2(u, cp * z - sp * w) / t) % 360 + 540) % 360 - 180;
      if (file === 'land-greece.txt' && (lo < 6.2 || lo > 43.8 || la < 26.2 || la > 51.8)) continue;
      const truth = rings.reduce((o, g) => o !== G.inside(g.ll, lo, la), false);
      n++; if (truth) on++;
      if (truth !== odd(c.subs, x, y) && !near(rings, lo, la)) bad.push([lon, lat, lo, la, truth]);
    }
  }
  return [n, on, bad];
});"""


def test_the_land_is_filled_where_there_is_land():
    """From any side of the Earth: a point of the picture is filled when its place is inside the coastline. Points within
    0.6 degrees of a coast are left out: there a straight line on the picture is not one on the map."""
    rng = np.random.default_rng(1)
    looks = []
    for file, n in zip(LAND, (90, 25, 40)):
        some = []
        for _ in range(n):
            lon, lat, r = rng.uniform(-180, 180), math.degrees(math.asin(rng.uniform(-1, 1))), 985 * np.sqrt(rng.random(40))
            if file == "land-greece.txt":                                   # a small piece of the Earth: looks at it, and slanting ones
                lon, lat, r = rng.uniform(15, 35), rng.uniform(20, 50), 300 * np.sqrt(rng.random(40))
            a = rng.uniform(0, 2 * math.pi, 40)
            some.append([lon, lat, np.c_[r * np.cos(a), r * np.sin(a)].tolist()])
        looks.append([file, some])
    # and the poles, the date line and straight from below, where a wrong turn of the path would show
    looks[0][1] += [[lon, lat, np.c_[rng.uniform(-690, 690, 40), rng.uniform(-690, 690, 40)].tolist()] for lon, lat in ((0, 90), (0, -90), (180, 0), (-180, 40), (24, 38))]
    for (file, _), (n, on, bad) in zip(looks, run(FILL, looks)):
        assert not bad, (file, bad[:5])
        assert n > 600 and 0.1 * n < on < 0.9 * n, file


def test_known_places_on_the_coastlines():
    """Towns on land, and seas and lakes, by their coordinates."""
    dry = [[23.7, 38.1], [2.35, 48.86], [37.6, 55.75], [-99.1, 19.4], [134, -25], [25, 0], [-60, -10], [100, 60], [0, -80]]
    wet = [[25, 37.6], [-30, 40], [90, -20], [-150, 0], [18, 34.5], [5, 40.5], [0, 90 - 1]]
    lands = run("""return D.files.map((f) => { const R = G.readLand(land(f)); return [D.dry, D.wet].map((L) => L.map(([x, y]) => R.reduce((o, g) => o !== G.inside(g.ll, x, y), false))); });""",
                {"files": LAND[:2], "dry": dry, "wet": wet})
    for on, off in lands:
        assert all(on) and not any(off)
    assert run("const R = G.readLand(land('land-greece.txt')); return D.map(([x, y]) => R.reduce((o, g) => o !== G.inside(g.ll, x, y), false));",
               [[23.7, 38.1], [25.1, 35.25], [28.1, 36.2], [22.4, 39.6], [25, 37.7], [25.5, 38.8]]) == [True, True, True, True, False, False]


# ---------------------------------------------------------------- the day at the stations


def test_towns_take_the_nearest_station():
    """Within 30 km, and a station stands for one town only: the one that comes first in the list."""
    out = run("""const V = Float32Array.from(D.at.flatMap(([lon, lat]) => G.onSphere(lon, lat)));
      return [S.townsOf(V, D.at.map((x, i) => i), G.onSphere, D.towns), S.townsOf(V, [0, 3], G.onSphere, D.towns)];""",
              {"at": [[23.9445, 37.9364], [23.73, 37.98], [22.97, 40.52], [24.3, 37.98]],
               "towns": [["Athens", 37.98, 23.73], ["Piraeus", 37.94, 23.65], ["Thessaloniki", 40.64, 22.94], ["Patras", 38.25, 21.73]]})
    assert out == [[[1, "Athens"], [2, "Thessaloniki"]], [[0, "Athens"]]]   # without the station in town: the airport, 19 km away


def test_the_towns_lie_where_they_are_said_to():
    """No name twice, coordinates on the Earth, and the Greek ones in Greece; a reader's clock names the town as we do."""
    towns, greek = run("return [S.TOWNS, S.GREEK];")
    for names in ([t[0] for t in towns], [t[0] for t in greek]):
        assert len(names) == len(set(names))
    assert all(-60 < lat < 75 and -180 < lon < 180 for _, lat, lon in towns)
    assert all(34.5 < lat < 42 and 19 < lon < 29.7 for _, lat, lon in greek)
    zones = {z.split("/")[-1].replace("_", " ") for z in __import__("zoneinfo").available_timezones() if "/" in z}
    assert {"Athens", "London", "New York", "Berlin", "Tokyo", "Sao Paulo", "Mexico City"} <= zones & {t[0] for t in towns}


def test_counts_of_a_hundred():
    """They add up to 100 and none is off by one or more; nothing gives no counts."""
    rng = np.random.default_rng(5)
    many = [[int(x) for x in rng.integers(0, 4000, 3)] for _ in range(500)] + [[1, 1, 1], [0, 0, 7], [2, 1, 0]]
    out = run("return D.map((n) => S.ofHundred(n));", many)
    for n, h in zip(many, out):
        assert sum(h) == 100 and all(abs(a - 100 * b / sum(n)) < 1 for a, b in zip(h, n))
    assert out[-3:] == [[34, 33, 33], [0, 0, 100], [67, 33, 0]]
    assert run("return [S.ofHundred([0, 0, 0])];") == [None]


def test_rain_that_was_wrong_and_by_how_much():
    """Right on both sides of the threshold is no spike, whatever the amount. Wrong is outside the limit at once, on the
    side of too much (+) or too little (-), longer for more, and never longer than the longest."""
    right = [[0, 0], [0.9, 0], [1, 30], [12, 1], [0.4, 0.9]]
    wrong = [[1, 0.9], [5, 0], [40, 0], [500, 0], [0, 1], [0, 25]]
    out = run("return [D[0].map(([f, o]) => S.rainMiss(f, o, 1)), D[1].map(([f, o]) => S.rainMiss(f, o, 1)), [S.rainMiss(NaN, 1, 1), S.rainMiss(12, 9, 10), S.rainMiss(12, 9, 1)]];",
              [right, wrong])
    assert out[0] == [0] * 5
    assert out[1][:4] == sorted(out[1][:4]) and 1 < out[1][0] and out[1][3] == 5
    assert out[1][4] < -1 and out[1][5] == pytest.approx(-(1.05 + 5 / 2.5))
    assert out[2][0] is None and out[2][1] > 1 and out[2][2] == 0


def test_who_was_right_first():
    """From how many days before on without a break; a day without a forecast breaks nothing and does not count."""
    k = "near near near low near", "ink ink", "low near near", "near none near high", "none near near", "none none", "near near none none"
    days = [[[d + 1, w] for d, w in enumerate(x.split())] for x in k]
    assert run("return D.map(S.rightFrom);", days) == [3, 2, 0, 3, 3, 0, 2]


def test_a_miss_of_exactly_the_limit_is_within_it():
    """Every measured pressure from 950.0 to 1050.0 hPa and wind to 30.0 m/s with a miss of the limit and a tenth more, in
    the 32-bit numbers of the page: 1023.8 against 1025.8 hPa was "too low" in the table of the town (25 Dec 2026)."""
    bad = run("""
      const f = Math.fround, bad = [];
      for (const [from, to, close, unit] of [[9500, 10500, 2, 1], [0, 300, 2.5, 3.6], [-400, 400, 2, 1]]) {
        for (let o = from; o <= to; o++) for (const [d, want] of [[-10 * close - 1, 'low'], [-10 * close, 'near'], [0, 'near'], [10 * close, 'near'], [10 * close + 1, 'high']]) {
          const miss = (f((o + d) / 10) * unit - f(o / 10) * unit) / unit;
          if (S.sideOf(miss, close) !== want) bad.push([o, d]);
        }
      }
      return bad.slice(0, 5);""", None)
    assert bad == []


# ---------------------------------------------------------------- zooming, and the best model of every region (29 Dec 2026)


def test_the_place_under_a_point_is_the_place_drawn_there():
    """Look.from undoes Look.at for every place on the near side, turned and zoomed; beside the globe there is none."""
    out = run("""const bad = []; let n = 0;
      for (const v of [{ lon: 0, lat: 12, tilt: 0, k: 1 }, { lon: 170, lat: 60, tilt: 42, k: 5 }, { lon: -75, lat: -40, tilt: 20, k: 2 }]) {
        const L = G.Look(v.lon, v.lat - v.tilt, 150 * v.k, 400, 300);
        for (let lon = -180; lon < 180; lon += 13) for (let lat = -85; lat <= 85; lat += 10) {
          const p = G.onSphere(lon, lat), [x, y, z] = L.at(...p);
          if (!(z >= 0.05)) continue;
          n++;
          const q = L.from(x, y);
          if (!(Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) < 1e-6)) bad.push([lon, lat]);
        }
      }
      return [n, bad, G.Look(0, 0, 100, 400, 300).from(5, 5)];""")
    assert 300 < out[0] < 1200 and out[1] == [] and out[2] is None


def test_a_swipe_up_comes_closer_and_none_is_too_wild():
    out = run("return [G.pull(-10, 0, false), G.pull(10, 0, false), G.pull(-1, 1, false), G.pull(-5000, 0, false), G.pull(-5, 0, true), G.pull(0, 0, false)];")
    assert out[0] > 0 > out[1] and out[0] == -out[1]
    assert out[2] == pytest.approx(1.6 * out[0]) and out[3] < 0.25
    assert out[4] > out[0] / 2 and out[5] == 0


def test_the_page_finds_the_region_the_exporter_counted_a_station_in():
    from mlb.export import regions as r
    import pandas as pd
    rng = np.random.default_rng(29)
    st = pd.DataFrame({"station_id": [str(i) for i in range(900)], "lat": np.round(np.degrees(np.arcsin(rng.uniform(-1, 1, 900))), 2),
                       "lon": np.round(rng.uniform(-180, 180, 900), 2)})
    places = r.places(st)
    for name, n in r.GRIDS.items():
        middle, corners = r.grid(n)
        def deg(p):
            p = np.asarray(p)
            return g._coordinates(np.degrees(np.arcsin(p[:, 2]))), g._coordinates(np.degrees(np.arctan2(p[:, 1], p[:, 0])))
        (lat, lon), (clat, clon) = deg(middle), deg(np.concatenate(corners))
        got = run("const c = G.readCells(D.cells); return D.at.map(([x, y]) => G.cellOf(c, ...G.onSphere(x, y)));",
                  {"cells": {"n": len(middle), "lat": lat, "lon": lon, "clat": clat, "clon": clon, "corners": "".join(str(len(c)) for c in corners)},
                   "at": st[["lon", "lat"]].to_numpy().tolist()})
        assert np.mean(np.array(got) == np.asarray(places[name])) > 0.995  # the text rounds the middles to 0.01 degrees


def test_the_page_reads_the_winners_and_the_shares():
    f = {"models": ["a", "b"], "grids": {"far": {"stations": [None, g.encode_tenths(np.array([7, 12, 0]), np.array([True, True, False]), 0)],
         "best": [None, g.encode_levels(np.array([1, 0, 0]), np.array([True, False, False]))],
         "share": {"a": [None, g.encode_tenths(np.array([704, 650, 0]), np.array([True, True, False]), 0)],
                   "b": [None, g.encode_tenths(np.array([816, 655, 0]), np.array([True, True, False]), 0)]}}}}
    out = run("return [0, 1].map((k) => S.readRegions(D, 'far', k, G.digit, G.tenths));", f)
    assert out[0] is None
    assert out[1][0] == ["b", 7, {"a": 70, "b": 82}] and out[1][1][:2] == ["", 12] and out[1][2] is None
