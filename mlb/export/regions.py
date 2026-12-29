"""The best model of every region, for the globe of the simple view (29 Dec 2026).

The Earth is cut into regions of equal kind, six-sided but for twelve with five sides: every point belongs to the
nearest corner of an icosahedron whose faces are divided (GRIDS). For each region, parameter, run hour and whole-day lead
time, over all days of the 30-day window that the models of the worldwide board share: how many of each model's
forecasts were within the limit (config.PARAMS[p].close), the number the page prints everywhere else.

A region has a winner only when one model is clearly ahead of every other one there: the moving-block interval of each
paired difference of the daily counts (the test of the boards, config.BOOTSTRAP) leaves out zero, on at least
config.GROUP_MIN_DAYS days and MIN_STATIONS stations. One day alone says little: on 28 and 29 Dec 2026 the best model of
a day was the same twelve hours later in 36 of 109 regions, where luck alone gives about 26.

Files, in the folder of mlb.export.graphics:

- cells.json                    the regions of both grids that hold stations: middle and corners
- regions_<param>_<hh>.json     per grid and lead time: stations, winner and shares of every region of cells.json
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import config
from mlb.score import bootstrap

log = logging.getLogger("mlb.export.regions")

#: grid -> parts of an icosahedron's edge: 10 n^2 + 2 regions, about 1,100 km across for the whole globe and 380 km for a
#: picture that comes closer.
GRIDS: Mapping[str, int] = {"far": 7, "near": 20}
#: Stations with checks that a region needs before it shows anything (a proposal).
MIN_STATIONS = 5
#: The window and the board whose common sample the regions share.
WINDOW = config.WINDOWS[0]
REGION = config.REGION_IDS[0]


@dataclass(frozen=True)
class Sample:
    """One lead time of the worldwide board: its models, the run dates they share, its cases and close shares."""

    models: Sequence[str]
    dates: Sequence[date]
    cases: int
    shares: Mapping[str, float | None]


# --------------------------------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------------------------------


def _icosahedron() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    g = (1 + 5 ** 0.5) / 2
    v = np.array([(0, a, b * g) for a in (-1, 1) for b in (-1, 1)] + [(a, b * g, 0) for a in (-1, 1) for b in (-1, 1)] +
                 [(b * g, 0, a) for a in (-1, 1) for b in (-1, 1)], dtype="float64")
    d = np.linalg.norm(v[:, None] - v[None], axis=-1)
    near = np.isclose(d, 2.0)
    faces = [(i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12) if near[i, j] and near[j, k] and near[i, k]]
    return v / np.linalg.norm(v, axis=1, keepdims=True), faces


def grid(n: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """(middles, corners): 10 n^2 + 2 points on the unit sphere, and round each the corners of its region, in order."""
    v, faces = _icosahedron()
    points: dict[tuple[int, int, int], int] = {}
    mid: list[np.ndarray] = []

    def at(p: np.ndarray) -> int:
        p = p / np.linalg.norm(p)
        key = tuple(int(x) for x in np.rint(p * 1e6))
        for near in [(a, b, c) for a in (0, -1, 1) for b in (0, -1, 1) for c in (0, -1, 1)]:
            k = (key[0] + near[0], key[1] + near[1], key[2] + near[2])
            if k in points:
                return points[k]
        points[key] = len(mid)
        mid.append(p)
        return len(mid) - 1

    small: list[tuple[int, int, int]] = []
    for a, b, c in faces:
        ids = {(i, j): at(v[a] * (n - i - j) + v[b] * i + v[c] * j) for i in range(n + 1) for j in range(n + 1 - i)}
        for (i, j) in ids:
            if i + j < n:
                small.append((ids[i, j], ids[i + 1, j], ids[i, j + 1]))
            if i + j < n - 1:
                small.append((ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]))
    middle = np.array(mid)
    # a corner is the point at the same distance from three neighbouring middles
    round_: list[list[np.ndarray]] = [[] for _ in mid]
    for t in small:
        p = middle[list(t)]
        q = np.cross(p[1] - p[0], p[2] - p[0])
        q = q / np.linalg.norm(q)
        q = q if q @ p[0] > 0 else -q
        for i in t:
            round_[i].append(q)
    corners = []
    for m, qs in zip(middle, round_):
        q = np.array(qs)
        east = np.cross([0.0, 0.0, 1.0] if abs(m[2]) < 0.9 else [1.0, 0.0, 0.0], m)
        corners.append(q[np.argsort(np.arctan2(q @ np.cross(m, east), q @ east))])
    return middle, corners


def sphere(lat: Any, lon: Any) -> np.ndarray:
    a, o = np.radians(np.asarray(lat, dtype="float64")), np.radians(np.asarray(lon, dtype="float64"))
    return np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], axis=-1)


def degrees(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1))), np.degrees(np.arctan2(p[:, 1], p[:, 0]))


def places(stations: pd.DataFrame) -> pd.DataFrame:
    """station_id and, per grid, the number of its region."""
    st = stations.dropna(subset=["lat", "lon"]).drop_duplicates("station_id")
    p = sphere(st["lat"], st["lon"])
    out = {"station_id": st["station_id"].astype(str).to_numpy()}
    for name, n in GRIDS.items():
        out[name] = np.argmax(p @ grid(n)[0].T, axis=1).astype("int32") if len(p) else np.zeros(0, dtype="int32")
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------------------
# The counts
# --------------------------------------------------------------------------------------------------


class RegionCounts:
    """Forecasts and close ones per region and run date, for every model, collected by json_export.pairs_numbers."""

    COLUMNS = {"grid": "int8", "model": "int8", "cell": "int16", "d": "int32", "n": "int32", "k": "int32", "st": "int32"}

    def __init__(self, stations: pd.DataFrame) -> None:
        self.places = places(stations)
        # a small region without enough stations on the list can never be shown (the large ones stay, for check())
        few = self.places["near"].map(self.places["near"].value_counts()) < MIN_STATIONS
        self.places.loc[few, "near"] = -1
        self._c: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}

    def add(self, rows: pd.DataFrame, *, variable: str, run_hour: int) -> None:
        """``rows``: grid, cell, lead_h, model, d (run date), n, k (close ones), st (stations with a case that day)."""
        if not len(rows):
            return
        # Small whole numbers, not a table with a Python object per date (29 Dec 2026: those took over 1 GB beside DuckDB's
        # 3 GB, the server slowed the job down at its memory limit, and two exports ran out of their hour).
        c = {"grid": rows["grid"].map({g: i for i, g in enumerate(GRIDS)}), "model": rows["model"].map({m: i for i, m in enumerate(config.MODEL_IDS)}),
             "d": pd.to_datetime(rows["d"]).to_numpy().astype("datetime64[D]").astype("int64")}
        c = {x: np.asarray(c.get(x, rows[x])).astype(t) for x, t in self.COLUMNS.items()}
        leads = rows["lead_h"].to_numpy()
        for lead in np.unique(leads):
            self._c[variable, run_hour, int(lead)] = {x: v[leads == lead] for x, v in c.items()}

    def of(self, variable: str, run_hour: int, lead: int, models: Sequence[str], dates: Sequence[date], where: str
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(cells, stations, n, k) of one grid: the numbers of the regions, the most stations with a case on one day, the
        cases per region and day, and the close ones per model, region and day. Only ``dates``, only ``models``."""
        r = self._c.get((variable, run_hour, lead))
        # the place of each model and date in the answer, by their numbers; -1: not asked for
        of_model = np.full(len(config.MODEL_IDS), -1)
        of_model[[config.MODEL_IDS.index(m) for m in models]] = range(len(models))
        asked = np.array(dates, dtype="datetime64[D]").astype("int64")
        if r is not None and len(asked):
            put = np.argsort(asked)
            i = np.minimum(np.searchsorted(asked[put], r["d"]), len(asked) - 1)
            r = {**r, "day": np.where(asked[put][i] == r["d"], put[i], -1), "m": of_model[r["model"]]}
            keep = (r["grid"] == list(GRIDS).index(where)) & (r["m"] >= 0) & (r["day"] >= 0)
            r = {x: v[keep] for x, v in r.items()}
        if r is None or not len(asked) or not len(r["cell"]):
            z = np.zeros((0, len(dates)))
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int), z, np.zeros((len(models), 0, len(dates)))
        cells, c = np.unique(r["cell"], return_inverse=True)
        day, m = r["day"], r["m"]
        n = np.zeros((len(models), len(cells), len(dates)))
        k = np.zeros_like(n)
        st = np.zeros(len(cells), dtype=int)
        n[m, c, day] = r["n"]
        k[m, c, day] = r["k"]
        np.maximum.at(st, c, r["st"])
        if not (n == n[:1]).all():
            raise ValueError(f"{variable} {run_hour:02d} +{lead}: the models do not share their cases")
        return cells, st, n[0], k


def winners(n: np.ndarray, k: np.ndarray, *, key: Sequence[object], level: float = config.BOOTSTRAP.level) -> np.ndarray:
    """The model clearly ahead in each region, or -1. ``n``: cases per region and day; ``k``: close ones per model, region
    and day. Ahead of every other model, not only of the second: a model with few points less but very uneven days could
    still be as good. The same resampled days for all regions, so a region's result does not depend on the others."""
    models, cells, days = k.shape
    out = np.full(cells, -1)
    if models < 2 or not cells or not days:
        return out
    idx = bootstrap.block_indices(days, rng=bootstrap.rng_for(*key, days))
    # how often each day is drawn, per resample: sums over resampled days become one matrix product
    drawn = np.zeros((len(idx), days))
    np.add.at(drawn, (np.arange(len(idx))[:, None], idx), 1.0)
    enough = np.count_nonzero(n > 0, axis=1) >= config.GROUP_MIN_DAYS
    total = k.sum(axis=2)
    best = total.argmax(axis=0)
    a = (1.0 - level) / 2.0
    # The end of the interval lies between two of the sorted resamples, below and below + 1. Only its sign matters, and the
    # cases are above zero, so counting the resamples without a lead settles nearly every region; the quantile itself, far
    # slower, is worked out for the rest.
    below = int(np.floor(a * (len(idx) - 1)))
    times = drawn.T.astype("float32")                                    # whole numbers under 2^24: exact
    todo = np.flatnonzero(enough)
    for part in np.array_split(todo, max(1, len(todo) // 64)):
        if not len(part):
            continue
        ahead = np.take_along_axis(k[:, part], best[None, part, None], axis=0) - k[:, part]
        behind = np.count_nonzero(ahead.astype("float32") @ times <= 0, axis=2)  # models x regions
        behind[best[part], np.arange(len(part))] = 0
        empty = ((n[part].astype("float32") @ times) <= 0).any(axis=1)
        sure = (behind <= below).all(axis=0) & ~empty
        out[part[sure]] = best[part[sure]]
        for c in part[~sure & (empty | (behind <= below + 1).all(axis=0))]:
            share = drawn @ n[c]
            with np.errstate(invalid="ignore", divide="ignore"):
                lo = np.nanquantile((k[best[c], c] - k[:, c]) @ drawn.T / share, a, axis=1)
            if (np.delete(lo, best[c]) > 0).all():
                out[c] = best[c]
    return out


def halves(n: np.ndarray, k: np.ndarray, won: np.ndarray) -> tuple[int, int, int, int]:
    """Does the best model of the first half of the days hold in the second? (same, regions) for those with a winner,
    then for all: a figure for the log, not for the page."""
    d = n.shape[1] // 2
    ok = (n[:, :d].sum(axis=1) > 0) & (n[:, d:].sum(axis=1) > 0)
    if not d or not ok.any():
        return 0, 0, 0, 0
    same = (k[:, :, :d].sum(axis=2).argmax(axis=0) == k[:, :, d:].sum(axis=2).argmax(axis=0)) & ok
    clear = (won >= 0) & ok
    return int(same[clear].sum()), int(clear.sum()), int(same.sum()), int(ok.sum())


# --------------------------------------------------------------------------------------------------
# The files
# --------------------------------------------------------------------------------------------------


def build(counts: RegionCounts, samples: Mapping[tuple[str, int], Mapping[int, Sample]],
          encode_coordinates: Any, encode_tenths: Any, encode_steps: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(files by name, manifest entries). ``samples``: per parameter and run hour, per lead time, the
    worldwide board's common sample. The three encoders are those of mlb.export.graphics."""
    raw: dict[tuple[str, int], dict[str, Any]] = {}
    used: dict[str, set[int]] = {g: set() for g in GRIDS}
    for (param, hour), by_lead in samples.items():
        leads = sorted(by_lead)
        grids: dict[str, list[Any]] = {g: [] for g in GRIDS}
        for lead in leads:
            models, dates = by_lead[lead].models, by_lead[lead].dates
            wrong = check(counts, by_lead[lead], variable=param, run_hour=hour, lead=lead)
            if wrong:
                log.warning("regions: %s %02d +%d h: the regions together do not give the numbers of the board: %s", param, hour, lead, wrong)
            for g in GRIDS:
                if len(dates) < config.GROUP_MIN_DAYS or len(models) < 2:
                    grids[g].append(None)
                    continue
                cells, st, n, k = counts.of(param, hour, lead, models, dates, g)
                keep = st >= MIN_STATIONS
                cells, st, n, k = cells[keep], st[keep], n[keep], k[:, keep]
                won = winners(n, k, key=(param, hour, lead, "regions"))
                used[g] |= set(cells.tolist())
                grids[g].append((models, cells, st, n, k, won))
                a, b, c, d = halves(n, k, won)
                log.info("regions: %s %02d +%d h %s: %d days, %d regions, %d with a winner; the best of the first half is the best "
                         "of the second in %d of %d of those, in %d of all %d", param, hour, lead, g, len(dates), len(cells),
                         int((won >= 0).sum()), a, b, c, d)
        raw[param, hour] = {"leads": leads, "days": [len(by_lead[x].dates) for x in leads], "grids": grids}
    order = {g: {c: i for i, c in enumerate(sorted(s))} for g, s in used.items()}
    files: dict[str, Any] = {"cells.json": {"schema_version": 1, "grids": {}}}
    for g, n_parts in GRIDS.items():
        middle, corners = grid(n_parts)
        ids = list(order[g])
        lat, lon = degrees(middle[ids]) if ids else (np.zeros(0), np.zeros(0))
        q = [corners[i] for i in ids]
        clat, clon = degrees(np.concatenate(q)) if ids else (np.zeros(0), np.zeros(0))
        files["cells.json"]["grids"][g] = {"n": len(ids), "lat": encode_coordinates(lat), "lon": encode_coordinates(lon),
                                           "corners": "".join(str(len(x)) for x in q),
                                           "clat": encode_coordinates(clat), "clon": encode_coordinates(clon)}
    entries = []
    for (param, hour), r in raw.items():
        everyone = [m for m in config.MODEL_IDS if any(m in by.models for by in samples[param, hour].values())]
        out: dict[str, Any] = {"schema_version": 1, "param": param, "run_hour": hour, "window": WINDOW.id, "leads": r["leads"],
                               "days": r["days"], "models": everyone, "min_stations": MIN_STATIONS, "grids": {}}
        for g, per_lead in r["grids"].items():
            size = len(order[g])
            stations, best, share = [], [], {m: [] for m in everyone}
            for x in per_lead:
                if x is None:
                    stations.append(None)
                    best.append(None)
                    for m in everyone:
                        share[m].append(None)
                    continue
                models, cells, st, n, k, won = x
                at = np.array([order[g][c] for c in cells.tolist()], dtype=int)
                held = np.zeros(size, dtype=bool)
                held[at] = True

                def full(v: np.ndarray) -> np.ndarray:
                    f = np.zeros(size, dtype="int64")
                    f[at] = v
                    return f

                stations.append(encode_tenths(full(st), held, 0))
                w = np.zeros(size, dtype=bool)
                w[at] = won >= 0
                names = np.array([everyone.index(m) for m in models])
                best.append(encode_steps(full(np.where(won >= 0, names[won], 0)), w))
                for m in everyone:
                    share[m].append(encode_tenths(full(np.floor(1000 * k[list(models).index(m)].sum(axis=1) / n.sum(axis=1) + 0.5)), held, 0)
                                    if m in models else None)
            out["grids"][g] = {"stations": stations, "best": best, "share": share}
        if any(x is not None for v in r["grids"].values() for x in v):
            files[f"regions_{param}_{hour:02d}.json"] = out
            entries.append({"param": param, "run_hour": hour})
    return (files, entries) if entries else ({}, [])


def check(counts: RegionCounts, sample: Sample, *, variable: str, run_hour: int, lead: int) -> str:
    """Empty when all regions together give the board's number of cases and its share of each model, else what differs
    (a station that has left the list is in no region, so up to one case in a hundred may be missing)."""
    if not sample.models or not sample.dates or not sample.cases:
        return ""
    _, _, n, k = counts.of(variable, run_hour, lead, sample.models, sample.dates, "far")
    total = n.sum()
    if not sample.cases * 0.99 <= total <= sample.cases:
        return f"{total:.0f} cases of {sample.cases}"
    off = {m: k[i].sum() / total - s for i, m in enumerate(sample.models) if (s := sample.shares[m]) is not None}
    m = max(off, key=lambda x: abs(off[x]), default=None)
    return "" if m is None or abs(off[m]) < 0.002 else f"share of {m} off by {off[m]:+.4f}"
