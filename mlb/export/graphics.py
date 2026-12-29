"""Station data for the graphics of the simple view (25 Dec 2026).

Two things the boards do not hold:

1. The day. The newest day whose reports are in, for each parameter and run hour: what every station measured and how
   far off every model was there 1, 2 ... 10 days before. The page draws it as a map of the stations. One day is an
   example and never a ranking.
2. The spread. A hundred typical misses of each model on each board, for the page's rows of dots. They come from the
   same cases as the board's share within the limit, and as many of them lie within the limit as the board prints.

The day is written as one folder per export, ``graphics/<digest>``, named in the manifest (schema.GRAPHICS_DIR_TEMPLATE;
the digest covers every file in it, so a name never changes its content):

- places.json                 where the stations are, for all files of the folder: place i is the same station everywhere
- names.json                  their names and countries, read only when somebody looks for a town
- <param>_<hh>.json           the day: its time, lead times, models, and what each station measured
- <param>_<hh>_<model>.json   how far off the model was at each place, one text per lead time (rain: the forecast total)
- <param>_<hh>_t<k>.json      every model's forecast at the places of block k, read when a town is opened
- cells.json, regions_<param>_<hh>.json   the best model of every region (mlb.export.regions, 29 Dec 2026)

Numbers travel as text, which the web servers compress well: one character per place for a step of the file's list
``levels`` (LEVELS, tenths of the unit), or two characters for exact tenths; a space is no value (encode_levels,
encode_tenths). A miss of the day keeps its side of the limit (config.PARAMS[p].close) when it is rounded to a step, so
the page counts exactly the cases the scores count.

Cases are the boards' cases: QC passed and held by every model present at that run, parameter and lead time
(json_export._HOMOGENEOUS; for rain mlb.score.rain has done the same).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import config, io, schema
from mlb.export import regions
from mlb.score import aggregate

log = logging.getLogger("mlb.export.graphics")

#: Days before the measurement that the page counts down, and their lead times.
DAYS_AHEAD: tuple[int, ...] = tuple(range(1, 11))
#: A day counts as in when its +24 h run has at least this share of the stations of the best of the CANDIDATE_DAYS newest
#: days, so an hour when a feed is late does not show a half-empty map (rain has the same rule, RAIN_WINDOW_MIN_SHARE).
DAY_MIN_SHARE = 0.8
CANDIDATE_DAYS = 3
#: Places per town file: one file is about 14 KB as sent.
BLOCK = 128
#: Misses are counted in tenths up to this size; larger ones count as this size.
CLIP = 200

_SPACE = 32
#: The 91 characters of the code: ASCII 35 to 126 without the backslash, so JSON needs no escapes ('"' is 34).
_CODES = np.array([35 + i if i < 57 else 36 + i for i in range(91)], dtype=np.uint8)

#: Steps of a miss, in tenths: every 0.2 to 5, then every 0.5 to 15; the last one means that much or more.
_SIDE = tuple(range(2, 51, 2)) + tuple(range(55, 151, 5))
MISS_LEVELS: tuple[int, ...] = tuple(-x for x in reversed(_SIDE)) + (0,) + _SIDE
#: Steps of a 24 h rain total, in tenths of a mm, rounded down, so 1, 10 and 50 mm stay on their side.
RAIN_LEVELS: tuple[int, ...] = (*range(0, 21), *range(22, 51, 2), *range(55, 101, 5), *range(110, 201, 10),
                                *range(220, 501, 20), *range(550, 1001, 50), 1200, 1500, 2000, 2500, 3000, 4000, 5000,
                                6000, 8000, 9999)
assert len(MISS_LEVELS) == len(RAIN_LEVELS) == len(_CODES) == 91

#: Value of the pair of characters "##" in tenths (encode_tenths): -100.0 in degC, m/s and mm, 800.0 hPa for pressure.
ZERO: Mapping[str, int] = {p: (8000 if p == "mslp" else -1000) for p in config.PARAM_IDS} | {config.RAIN_ID: 0}
#: Largest tenths above ZERO that two characters hold.
MAX_TENTHS = 91 * 91 - 1


# --------------------------------------------------------------------------------------------------
# Text code
# --------------------------------------------------------------------------------------------------


def tenths(x: Any) -> np.ndarray:
    """Values quantised to 0.1 as whole tenths (schema.round01 first, as the scores do)."""
    return np.rint(schema.round01(np.asarray(x, dtype="float64")) * 10).astype("int64")


def miss_steps(e10: np.ndarray, limit: int) -> np.ndarray:
    """Index into MISS_LEVELS of the nearest step on the same side of ``limit`` (tenths): |e| <= limit stays within,
    |e| > limit stays outside, with its sign."""
    levels = np.array(MISS_LEVELS)
    e = np.clip(np.asarray(e10, dtype="int64"), -CLIP, CLIP)
    table = np.empty(2 * CLIP + 1, dtype="int64")
    for v in range(-CLIP, CLIP + 1):
        ok = np.abs(levels) <= limit if abs(v) <= limit else (np.abs(levels) > limit) & (np.sign(levels) == np.sign(v))
        dist = np.where(ok, np.abs(levels - v), 10 ** 6)
        near = np.flatnonzero(dist == dist.min())
        table[v + CLIP] = near[np.argmin(np.abs(levels[near]))]  # halfway: the step nearer zero
    return table[e + CLIP]


def rain_steps(mm10: np.ndarray) -> np.ndarray:
    """Index into RAIN_LEVELS of the largest step not above each total."""
    return np.searchsorted(np.array(RAIN_LEVELS), np.maximum(np.asarray(mm10, dtype="int64"), 0), side="right") - 1


def encode_levels(steps: np.ndarray, held: np.ndarray) -> str:
    """One character per entry: the code of its step, or a space where ``held`` is False."""
    out = np.full(len(steps), _SPACE, dtype=np.uint8)
    out[held] = _CODES[np.asarray(steps)[held]]
    return out.tobytes().decode("ascii")


def decode_levels(text: str, levels: Sequence[int]) -> list[int | None]:
    """The inverse, as the page does it: c = 32 is no value, else levels[c - 36 if c > 92 else c - 35]."""
    return [None if c == _SPACE else levels[c - 36 if c > 92 else c - 35] for c in text.encode("ascii")]


def encode_tenths(v10: np.ndarray, held: np.ndarray, zero: int) -> str:
    """Two characters per entry: tenths above ``zero`` in base 91, high digit first; two spaces for no value."""
    v = np.clip(np.where(held, np.asarray(v10, dtype="int64") - zero, 0), 0, MAX_TENTHS)
    out = np.full((len(v), 2), _SPACE, dtype=np.uint8)
    out[held, 0], out[held, 1] = _CODES[v[held] // 91], _CODES[v[held] % 91]
    return out.tobytes().decode("ascii")


def decode_tenths(text: str, zero: int) -> list[int | None]:
    c = [None if x == _SPACE else (x - 36 if x > 92 else x - 35) for x in text.encode("ascii")]
    return [None if hi is None else hi * 91 + lo + zero for hi, lo in zip(c[::2], c[1::2])]


# --------------------------------------------------------------------------------------------------
# The spread: a hundred typical misses per model and board
# --------------------------------------------------------------------------------------------------


class MissCounts:
    """How many misses of each size every model had, per parameter, run hour, whole-day lead time and run date, for the
    three regions. ``model`` "usual" with a window id is the yardstick without a forecast (config.USUAL_MIN_SHARE)."""

    def __init__(self) -> None:
        self._c: dict[tuple, dict[date, np.ndarray]] = {}

    def add(self, rows: pd.DataFrame, *, variable: str, run_hour: int, window: str | None = None) -> None:
        """``rows``: lead_h, model, d (run date), e (tenths), n, ne, ng: cases, those in Europe, those in Greece."""
        if not len(rows):
            return
        e = np.clip(rows["e"].to_numpy(dtype="int64"), -CLIP, CLIP) + CLIP
        n = np.stack([rows[c].to_numpy(dtype="int64") for c in ("n", "ne", "ng")])
        days = pd.to_datetime(rows["d"]).dt.date
        for (lead, model, d), i in rows.groupby(["lead_h", "model", days], sort=False).indices.items():
            a = np.zeros((len(config.REGION_IDS), 2 * CLIP + 1), dtype="int32")
            for r in range(len(a)):
                np.add.at(a[r], e[i], n[r, i])
            self._c.setdefault((window, variable, run_hour, int(lead), model), {})[d] = a

    def total(self, *, variable: str, run_hour: int, lead_h: int, model: str, region: str, dates: Iterable[date],
              window: str | None = None) -> np.ndarray:
        """Cases per size (index 0 = -CLIP tenths) over the run dates ``dates``."""
        have = self._c.get((window, variable, run_hour, lead_h, model), {})
        out = np.zeros(2 * CLIP + 1, dtype="int64")
        r = config.REGION_IDS.index(region)
        for d in set(dates):
            if d in have:
                out += have[d][r]
        return out


def hundred(counts: np.ndarray, inside: int, limit: int) -> list[int]:
    """A hundred misses, in tenths and sorted, that stand for the cases in ``counts`` (cases per size, index 0 = -CLIP).
    ``inside`` of them lie within ``limit``, the whole number the page prints; the others are shared between too low and
    too high like the cases outside. In each of the three groups they are its evenly spaced quantiles, (j + 0.5) / k."""
    size = np.arange(-CLIP, CLIP + 1)
    groups = [np.where(size < -limit, counts, 0), np.where(np.abs(size) <= limit, counts, 0), np.where(size > limit, counts, 0)]
    low, high = int(groups[0].sum()), int(groups[2].sum())
    rest = 100 - inside
    n_low = int(rest * low / (low + high) + 0.5) if low + high else 0
    out: list[int] = []
    for k, c in zip((n_low, inside, rest - n_low), groups):
        total = int(c.sum())
        if not k or not total:
            continue
        at = np.searchsorted(np.cumsum(c), (np.arange(k) + 0.5) / k * total, side="left")
        out += [int(x) for x in size[at]]
    return out


def spread_text(counts: np.ndarray, share: float | None, limit: float) -> str | None:
    """The hundred misses as text (MISS_LEVELS); None without a share or cases. ``share``: the board's close share, as
    written there, so that the dots within the limit are the number the page prints."""
    if share is None or not int(counts.sum()):
        return None
    lim = round(10 * limit)
    dots = hundred(counts, int(100 * share + 0.5), lim)
    if len(dots) != 100:  # a share that its cases cannot give (daily sums and pairs of different versions)
        return None
    return encode_levels(miss_steps(np.array(dots), lim), np.ones(100, dtype=bool))


# --------------------------------------------------------------------------------------------------
# The day
# --------------------------------------------------------------------------------------------------


@dataclass
class Day:
    """One parameter at one run hour on the newest day with reports. Station ids index every frame."""

    param: str
    run_hour: int
    valid: datetime
    leads: tuple[int, ...]
    fc: dict[tuple[str, int], pd.Series] = field(default_factory=dict)   # (model, lead_h) -> tenths by station_id
    miss: dict[tuple[str, int], pd.Series] = field(default_factory=dict)
    obs: pd.Series = field(default_factory=lambda: pd.Series(dtype="int64"))

    def models(self) -> list[str]:
        have = {m for m, _ in self.fc}
        return [m for m in config.MODEL_IDS if m in have]

    def add_obs(self, cases: pd.DataFrame) -> None:
        """What was measured (column o, tenths), the same for every model and lead time: the shortest lead time that has
        the station gives it (lead times come in order)."""
        o = cases.drop_duplicates("station_id").set_index("station_id")["o"]
        self.obs = self.obs.combine_first(o).astype("int64") if len(self.obs) else o


def newest_day(counts: Mapping[datetime, int]) -> datetime | None:
    """The newest valid time whose station count is at least DAY_MIN_SHARE of the largest; None when all are empty."""
    best = max(counts.values(), default=0)
    return max((v for v, n in counts.items() if n and n >= DAY_MIN_SHARE * best), default=None)


def _candidates(run_hour: int, lead_h: int, now: datetime) -> list[datetime]:
    return [aggregate.run_time(d, run_hour) + timedelta(hours=lead_h)
            for d in aggregate.lead_window(run_hour, lead_h, CANDIDATE_DAYS, now)]


def day_boards(now: datetime, data_dir: Path | None = None) -> list[Day]:
    """The day of each board parameter and run hour, from PAIRS. The day is chosen per run hour by the temperature
    stations at +24 h, so the four parameters show the same day."""
    import duckdb

    from mlb.export.json_export import _HOMOGENEOUS

    con = duckdb.connect(config={"memory_limit": config.DUCKDB_MEMORY_LIMIT, "threads": int(config.DUCKDB_THREADS)})
    out: list[Day] = []

    def cases(run: datetime, lead: int, where: str = "") -> pd.DataFrame:
        path = io.pairs_path(run, data_dir)
        if not path.exists():
            return pd.DataFrame()
        sql = _HOMOGENEOUS.format(piece=f"WHERE lead_h = {int(lead)}{where}") + " SELECT model, variable, station_id, f, o FROM ok"
        return con.execute(sql, [[str(path)]]).df()

    try:
        con.execute("SET TimeZone='UTC'")
        for h in config.RUN_HOURS:
            seen = {v: cases(v - timedelta(hours=24), 24, " AND variable = 't2m'") for v in _candidates(h, 24, now)}
            valid = newest_day({v: df["station_id"].nunique() if len(df) else 0 for v, df in seen.items()})
            if valid is None:
                continue
            leads = tuple(24 * d for d in DAYS_AHEAD)
            days = {p: Day(p, h, valid, leads) for p in config.PARAM_IDS}
            for lead in leads:
                df = cases(valid - timedelta(hours=lead), lead)
                if not len(df):
                    continue
                df = df.assign(f=tenths(df["f"]), o=tenths(df["o"]))
                for p, by_param in df.groupby("variable", sort=False):
                    for m, g in by_param.groupby("model", sort=False):
                        s = g.set_index("station_id")
                        days[p].fc[m, lead] = s["f"]
                        days[p].miss[m, lead] = s["f"] - s["o"]
                    days[p].add_obs(by_param)
            out += [d for d in days.values() if d.fc]
    finally:
        con.close()
    return out


def day_rain(now: datetime, data_dir: Path | None = None) -> Day | None:
    """The newest 24 h of rain, from the 00 UTC runs that the simple view shows; ``miss`` stays empty."""
    from mlb.score import rain as srain

    h, leads = 0, config.rain_leads(0)

    def cases(run: datetime, lead: int) -> pd.DataFrame:
        path = srain.pairs_rain_path(run, data_dir)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path, columns=["model", "station_id", "fc", "obs"],
                               filters=[("lead_h", "==", int(lead)), ("qc", "==", 0)])

    seen = {v: cases(v - timedelta(hours=leads[0]), leads[0]) for v in _candidates(h, leads[0], now)}
    valid = newest_day({v: df["station_id"].nunique() if len(df) else 0 for v, df in seen.items()})
    if valid is None:
        return None
    day = Day(config.RAIN_ID, h, valid, leads)
    for lead in leads:
        df = cases(valid - timedelta(hours=lead), lead)
        if not len(df):
            continue
        # 0.1 mm like the reports; a total counts from the threshold on (mlb.score.rain: value >= threshold - 1e-6), so
        # 0.97 mm must not become 1.0: rounded down
        df = df.assign(f=np.floor(df["fc"].astype("float64") * 10 + 1e-4).astype("int64"), o=tenths(df["obs"]))
        for m, g in df.groupby("model", sort=False):
            day.fc[m, lead] = g.set_index("station_id")["f"]
        day.add_obs(df)
    return day if day.fc else None


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------

_SMALL_WORDS = {"de", "del", "della", "di", "do", "dos", "da", "du", "des", "la", "le", "les", "el", "am", "an", "der", "im",
                "of", "and", "y", "sur", "en", "auf"}
_KEEP_UPPER = {"AWS", "AFB", "AAF", "RAF", "NAS", "ARB", "AP", "NW", "NE", "SW", "SE", "II", "III", "IV"}


def plain_name(name: Any) -> str | None:
    """A station's name for the page. SYNOP names come in capitals and cut at 20 characters: "THESSALONIKI (AIRPOR"
    -> "Thessaloniki". A name with small letters is left as it is."""
    if not isinstance(name, str) or not name.strip():
        return None
    s = re.sub(r"\s+", " ", name).strip()
    if s.count("(") > s.count(")"):
        s = s[: s.rfind("(")].strip() or s
    if s != s.upper():
        return s
    words = []
    for i, w in enumerate(s.split(" ")):
        bare = w.strip("().,")
        if bare in _KEEP_UPPER:
            words.append(w)
        elif i and bare.lower() in _SMALL_WORDS:
            words.append(w.lower())
        else:  # a capital after every sign inside the word: "ATHINAI/HELLINIKON" -> "Athinai/Hellinikon"
            words.append(re.sub(r"[^\W\d_]+(?:'[^\W\d_]+)?", lambda m: m.group(0)[0] + m.group(0)[1:].lower(), w))
    return " ".join(words)


def _coordinates(v: np.ndarray) -> str:
    """Hundredths of a degree as text: the difference from the place before, all high bytes then all low bytes, base64.
    Neighbours in the list lie near each other, so the high bytes repeat and compress."""
    import base64

    x = np.rint(np.asarray(v, dtype="float64") * 100).astype("int64")
    d = np.diff(x, prepend=0).astype("uint16")      # modulo 65536; the page adds up modulo 65536 too
    return base64.b64encode((d >> 8).astype("uint8").tobytes() + (d & 255).astype("uint8").tobytes()).decode("ascii")


def decode_coordinates(text: str) -> np.ndarray:
    import base64

    b = np.frombuffer(base64.b64decode(text), dtype="uint8").astype("int64")
    n = len(b) // 2
    return np.cumsum(b[:n] * 256 + b[n:]).astype("uint16").astype("int16").astype("float64") / 100


def day_files(days: Sequence[Day], stations: pd.DataFrame) -> dict[str, bytes]:
    """Every file of the folder, by name. Stations without a position in ``stations`` are left out."""
    known = stations.drop_duplicates("station_id").set_index("station_id")
    ids = sorted(set().union(*(set(d.obs.index) for d in days)) & set(known.index)) if days else []
    if not ids:
        return {}
    st = known.loc[ids]
    n = len(ids)
    v = schema.SCHEMA_VERSION
    files: dict[str, Any] = {
        "places.json": {"schema_version": v, "n": n, "block": BLOCK, "lat": _coordinates(st["lat"]), "lon": _coordinates(st["lon"]),
                        # 0 elsewhere, 1 Europe, 3 Greece (part of Europe)
                        "region": "".join(str(int(e) + 2 * int(g)) for e, g in zip(st["is_europe"], st["is_greece"]))},
        "names.json": {"schema_version": v, "names": [plain_name(x) for x in st["name"]],
                       "country": [x if isinstance(x, str) else None for x in st["country"]]},
    }

    def on(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        r = s.reindex(ids)
        held = r.notna().to_numpy()
        return r.fillna(0).to_numpy(dtype="int64"), held

    for d in days:
        rain = d.param == config.RAIN_ID
        stem = f"{d.param}_{d.run_hour:02d}"
        limit = None if rain else round(10 * config.PARAMS[d.param].close)
        zero = ZERO[d.param]
        models = d.models()
        obs, held = on(d.obs)
        files[f"{stem}.json"] = {
            "schema_version": v, "param": d.param, "run_hour": d.run_hour, "valid": schema.iso_utc(d.valid),
            "leads": list(d.leads), "models": models, "limit": limit, "levels": list(RAIN_LEVELS if rain else MISS_LEVELS),
            "zero": zero, "obs": encode_tenths(obs, held, zero)}
        fc: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {k: on(s) for k, s in d.fc.items()}
        for m in models:
            texts: list[str | None] = []
            for lead in d.leads:
                if (m, lead) not in d.fc:
                    texts.append(None)
                elif rain:
                    x, h = fc[m, lead]
                    texts.append(encode_levels(rain_steps(x), h))
                else:
                    x, h = on(d.miss[m, lead])
                    texts.append(encode_levels(miss_steps(x, limit), h))
            files[f"{stem}_{m}.json"] = {"schema_version": v, "model": m, "valid": schema.iso_utc(d.valid),
                                         "fc" if rain else "miss": texts}
        for k in range(0, (n + BLOCK - 1) // BLOCK):
            at = np.arange(k * BLOCK, min(n, (k + 1) * BLOCK))
            at = at[held[at]]
            if not len(at):
                continue
            files[f"{stem}_t{k}.json"] = {
                "schema_version": v, "at": at.tolist(),
                "fc": {m: [encode_tenths(fc[m, lead][0][at], fc[m, lead][1][at], zero) if (m, lead) in fc else None
                           for lead in d.leads] for m in models}}
    return {name: json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            for name, obj in files.items()}


def folder_digest(files: Mapping[str, bytes]) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).hexdigest().encode() + b"\n")
    return h.hexdigest()[: schema.DIGEST_CHARS]


def write_folder(files: Mapping[str, bytes], out: Path, *, file_mode: int = 0o644) -> str:
    """Write ``files`` as out/graphics/<digest>, whole or not at all; returns the path relative to ``out``."""
    rel = schema.GRAPHICS_DIR_TEMPLATE.format(digest=folder_digest(files))
    final = out / rel
    if final.is_dir():
        return rel
    final.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(final.parent, 0o755)
    tmp = Path(tempfile.mkdtemp(prefix=".new.", dir=final.parent))
    try:
        for name, data in files.items():
            p = tmp / name
            p.write_bytes(data)
            os.chmod(p, file_mode)
        os.chmod(tmp, 0o755)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return rel


def check_day(day: Day, sums: pd.DataFrame) -> tuple[int, int]:
    """(counts compared, counts that differ) between the day's cases and the DAILY_SUMS rows of the same runs: the
    number of cases and of close ones, per model, lead time and region with a row. Another code path made those."""
    if not len(sums) or day.param == config.RAIN_ID:
        return 0, 0
    limit = round(10 * config.PARAMS[day.param].close)
    s = sums.loc[(sums["variable"] == day.param) & (sums["run_hour"].astype(int) == day.run_hour) & (sums["region"] == "global")]
    have = {(r.model, int(r.lead_h), r.date): (r.n, r.n_close)
            for r in s[["model", "lead_h", "date", "n", "n_close"]].itertuples(index=False)}
    seen = bad = 0
    for (m, lead), e in day.miss.items():
        row = have.get((m, lead, (day.valid - timedelta(hours=lead)).date()))
        if row is None:
            continue
        seen += 1  # n_close is missing in sums made before 24 Dec 2026
        bad += int(row[0]) != len(e) or (not pd.isna(row[1]) and int(row[1]) != int((e.abs() <= limit).sum()))
    return seen, bad


def region_files(areas: regions.RegionCounts | None, samples: Mapping[tuple[str, int], Mapping[int, regions.Sample]] | None
                 ) -> tuple[dict[str, bytes], list[dict[str, Any]]]:
    """The files of mlb.export.regions as bytes and what they hold; nothing, and an error in the log, where they fail."""
    if areas is None or not samples:
        return {}, []
    try:
        files, held = regions.build(areas, samples, _coordinates, encode_tenths, encode_levels)
    except Exception:  # noqa: BLE001 - the stations of the day do not wait for them
        log.exception("regions: the best model of every region could not be made")
        return {}, []
    return {k: json.dumps(v, separators=(",", ":"), allow_nan=False).encode("utf-8") for k, v in files.items()}, held


def build(out: Path, *, now: datetime, sums: pd.DataFrame, stations: pd.DataFrame,
          areas: regions.RegionCounts | None = None, samples: Mapping[tuple[str, int], Mapping[int, regions.Sample]] | None = None,
          data_dir: Path | None = None) -> schema.ManifestGraphics | None:
    """Write the folder of the day; its manifest entry, or None with no station list or no day."""
    if not len(stations):
        return None
    days = day_boards(now, data_dir)
    if config.RAIN_BOARDS:
        rain = day_rain(now, data_dir)
        days += [rain] if rain else []
    files = day_files(days, stations)
    if not files:
        return None
    more, held = region_files(areas, samples)
    files.update(more)
    seen = bad = 0
    for d in days:
        s, b = check_day(d, sums)
        seen, bad = seen + s, bad + b
    (log.warning if bad else log.info)("graphics: %d of %d counts of the day differ from the daily sums", bad, seen)
    rel = write_folder(files, out)
    log.info("graphics: %d files, %.1f MB in %s; days %s", len(files), sum(map(len, files.values())) / 1e6, rel,
             ", ".join(f"{d.param} {d.run_hour:02d}: {d.valid:%d %b %H} UTC, {len(d.obs)} stations" for d in days))
    entry: schema.ManifestGraphics = {"dir": rel, "days": [{"param": d.param, "run_hour": d.run_hour, "valid": schema.iso_utc(d.valid)} for d in days]}
    if held:
        entry["regions"] = held  # type: ignore[typeddict-item]
    return entry
