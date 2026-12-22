"""ECMWF open-data fetcher for IFS 0.25 (``ifs025``) and AIFS Single (``aifs_single``).

Route (dossier 3.1, 3.3, 5.2): one GRIB2 file per run and step with a JSON ``.index`` beside it,
``{YYYYMMDD}/{HH}z/{ifs|aifs-single}/0p25/oper/{YYYYMMDDHH}0000-{step}h-oper-fc.grib2`` under either
mirror [ai-1, ingest-20, nwp-4, nwp-6]. The AWS mirror (bucket ``ecmwf-forecasts``, eu-central-1)
comes first, data.ecmwf.int second (task brief, 18 Dec 2026). Only the surface fields a model's boards
need are read, by grouped byte ranges taken from the index: 2t, 2d, 10u, 10v and msl, plus surface
geopotential z at step 0 for the cell height [ai-38].

Facts probed on 20 Dec 2026 (run 2026-12-19 00 UTC):

- The S3 ``ListObjectsV2`` answer for one run folder is one request (IFS: 59 KB, 173 keys, 85 steps x 2
  files plus LICENCE.txt and README.txt, 0.3 s; AIFS: 44 KB, 125 keys, 61 steps 0 to 360 h).
- data.ecmwf.int lists the same folder as a 430 KB HTML page with ``href="/forecasts/...-oper-fc.grib2"``
  links; from this Mac it took 10 to 15 s a request and timed out on some.
- The AWS mirror answered 503 ``SlowDown`` (no Retry-After) to 3 of 5 index requests sent 1 s apart.
- IFS 0.25 step 0 holds surface z (levtype sfc, 896,851 bytes) as AIFS does (802,648 bytes); IFS's
  step-0 index also holds 2 records with step "3", so selection always filters on step and levtype.
- Per-step download for the 5 fields: IFS 2.63 MB, AIFS 2.26 MB (step 6); z at step 0 adds 0.90 MB
  (IFS) or 0.80 MB (AIFS).

Steps on the feed: IFS 0.25 has 0 to 144 h every 3 h, then every 6 h to 360 h at 00 and 12 UTC
(144 h at 06 and 18 UTC) [nwp-3, nwp-8]; AIFS Single has 0 to 360 h every 6 h [ai-3]. Both listings
above match this (IFS 00z: 49 + 36 = 85 steps; AIFS: 61 steps).
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb.fc.base import Fetcher, PointLookup, fc_rows_from_points, to_archive_units, wind_speed
from mlb.util.grib import GribMessage, IndexRecord, parse_ecmwf_index, read_messages, select_ecmwf, step_hours
from mlb.util.grid import RegularGrid
from mlb.util.http import HttpError, NotFound, PoliteSession

log = logging.getLogger("mlb.fc.ecmwf")

#: Mirrors in order of preference (task brief 18 Dec 2026; dossier [ai-1, ingest-20, nwp-6]).
MIRRORS: tuple[str, ...] = (
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://data.ecmwf.int/forecasts",
)
#: Folder of each model under a run (probed 18 and 20 Dec 2026).
STREAM_DIR: Mapping[str, str] = {"ifs025": "ifs", "aifs_single": "aifs-single"}
RESOLUTION_DIR = "0p25"
#: Surface shortNames read (units decoded on 20 Dec 2026: 2t and 2d K, 10u and 10v m s**-1, msl Pa,
#: z m**2 s**-2); to_archive_units raises on any other unit.
SHORT_NAMES = ("2t", "2d", "10u", "10v", "msl", "z")
#: Our field id of the orography (config.ModelSpec.orography is the shortName "z").
OROG = "orog"

_FILE_RE = re.compile(r"(\d{8})(\d{2})0000-(\d+)h-oper-fc\.(grib2|index)$")


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


def _utc(when: datetime) -> datetime:
    if when.tzinfo is None:
        raise ValueError(f"naive datetime {when!r}; use timezone-aware UTC")
    return when.astimezone(timezone.utc)


def run_prefix(model_id: str, run: datetime) -> str:
    """Folder of one run below a mirror root, with a trailing slash."""
    run = _utc(run)
    return f"{run:%Y%m%d}/{run:%H}z/{STREAM_DIR[model_id]}/{RESOLUTION_DIR}/oper/"


def file_url(base: str, model_id: str, run: datetime, step: int, ext: str = "grib2") -> str:
    """URL of the GRIB2 file (ext 'grib2') or its index (ext 'index') of one step."""
    run = _utc(run)
    return f"{base.rstrip('/')}/{run_prefix(model_id, run)}{run:%Y%m%d%H}0000-{int(step)}h-oper-fc.{ext}"


def steps_on_feed(model_id: str, cycle: int) -> tuple[int, ...]:
    """Every step the feed publishes for a cycle (module docstring; [nwp-3, nwp-8], [ai-3])."""
    if model_id == "ifs025":
        top = 360 if cycle in (0, 12) else 144
        return tuple(range(0, 145, 3)) + tuple(range(150, top + 1, 6))
    if model_id == "aifs_single":
        return tuple(range(0, 361, 6))
    raise ValueError(f"not an ECMWF open-data model: {model_id!r}")


def needed_fields(native: Mapping[str, str], derived: Mapping[str, Sequence[str]],
                  variables: Sequence[str]) -> dict[str, str]:
    """Our native field ids (t2m, u10, ...) -> feed names that the board variables need."""
    out: dict[str, str] = {}
    for var in variables:
        inputs = (var,) if var in native else tuple(derived.get(var, ()))
        if not inputs:
            raise ValueError(f"variable {var!r} is neither native nor derived")
        for fid in inputs:
            if fid not in native:
                raise ValueError(f"{var!r} needs {fid!r}, which the feed does not have")
            out[fid] = native[fid]
    return out


def parse_s3_listing(xml_text: str) -> tuple[list[tuple[str, int]], str | None]:
    """(key, size) pairs of an S3 ListObjectsV2 answer, and the continuation token when truncated."""
    root = ET.fromstring(xml_text)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"
    if root.tag != f"{ns}ListBucketResult":
        raise ValueError(f"not an S3 listing: <{root.tag}>")
    keys = []
    for c in root.iter(f"{ns}Contents"):
        key = c.findtext(f"{ns}Key")
        size = c.findtext(f"{ns}Size")
        if key is not None:
            keys.append((key, int(size or 0)))
    truncated = (root.findtext(f"{ns}IsTruncated") or "false").strip().lower() == "true"
    token = root.findtext(f"{ns}NextContinuationToken") if truncated else None
    if truncated and not token:
        raise ValueError("truncated S3 listing without a continuation token")
    return keys, token


def list_s3(session: PoliteSession, bucket_url: str, prefix: str, *, max_pages: int = 20) -> list[tuple[str, int]]:
    """All (key, size) under ``prefix`` in a public S3 bucket (ListObjectsV2, 1000 keys a page)."""
    out: list[tuple[str, int]] = []
    token: str | None = None
    for _ in range(max_pages):
        params: dict[str, Any] = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        keys, token = parse_s3_listing(session.get_text(bucket_url.rstrip("/") + "/", params=params))
        out.extend(keys)
        if not token:
            return out
    raise RuntimeError(f"S3 listing of {prefix!r} needs more than {max_pages} pages")


def parse_portal_listing(html: str) -> list[str]:
    """File links of a data.ecmwf.int folder page (href="/forecasts/...-oper-fc.grib2", probed 20 Dec 2026)."""
    return re.findall(r'href="([^"]*-oper-fc\.(?:grib2|index))"', html)


def steps_present(names: Sequence[str], run: datetime) -> set[int]:
    """Steps of ``run`` whose .grib2 and .index both appear among the listed names."""
    run = _utc(run)
    tag = f"{run:%Y%m%d}{run:%H}"
    seen: dict[int, set[str]] = {}
    for name in names:
        m = _FILE_RE.search(name)
        if m and m[1] + m[2] == tag:
            seen.setdefault(int(m[3]), set()).add(m[4])
    return {step for step, exts in seen.items() if exts >= {"grib2", "index"}}


def candidate_runs(since: datetime, until: datetime, cycles: Sequence[int]) -> list[datetime]:
    """Run times with an hour in ``cycles`` and since <= run <= until, oldest first."""
    since, until = _utc(since), _utc(until)
    day = since.replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    while day <= until:
        for h in sorted(cycles):
            run = day + timedelta(hours=h)
            if since <= run <= until:
                out.append(run)
        day += timedelta(days=1)
    return out


def plain(value: Any) -> Any:
    """GRIB key values as plain JSON types."""
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass
class StepFields:
    """Decoded messages of one step, by feed name, with their byte ranges and the file URL."""

    url: str
    mirror: str
    messages: dict[str, GribMessage] = field(default_factory=dict)
    ranges: dict[str, tuple[int, int | None]] = field(default_factory=dict)

    def source_url(self, *names: str) -> str:
        """``url#bytes=a-b`` (several ranges joined by commas, as in an HTTP Range header)."""
        parts = []
        for n in names:
            a, b = self.ranges[n]
            parts.append(f"{a}-{'' if b is None else b}")
        return f"{self.url}#bytes={','.join(parts)}"


def check_message(msg: GribMessage, *, short_name: str, run: datetime, step: int, url: str) -> None:
    """The decoded message is the field the index promised (shortName, run date and time, step)."""
    k = msg.keys
    run = _utc(run)
    problems = []
    if k.get("shortName") != short_name:
        problems.append(f"shortName {k.get('shortName')!r} != {short_name!r}")
    if int(k.get("dataDate") or 0) != int(f"{run:%Y%m%d}"):
        problems.append(f"dataDate {k.get('dataDate')} != {run:%Y%m%d}")
    if int(k.get("dataTime") or 0) != run.hour * 100:
        problems.append(f"dataTime {k.get('dataTime')} != {run.hour * 100}")
    if step_hours(k.get("endStep")) != float(step):
        problems.append(f"endStep {k.get('endStep')} != {step}")
    if k.get("gridType") != "regular_ll":
        problems.append(f"gridType {k.get('gridType')!r}")
    if msg.values is None:
        problems.append("not decoded")
    if problems:
        raise ValueError(f"unexpected GRIB message in {url}: " + "; ".join(problems))


# --------------------------------------------------------------------------------------------------
# The fetcher
# --------------------------------------------------------------------------------------------------


class EcmwfFetcher(Fetcher):
    """IFS 0.25 or AIFS Single from ECMWF open data (module docstring)."""

    def __init__(self, model_id: str, *, session: PoliteSession | None = None, data_dir: Any = None,
                 mirrors: Sequence[str] = MIRRORS) -> None:
        if model_id not in STREAM_DIR:
            raise ValueError(f"mlb.fc.ecmwf has no model {model_id!r}")
        super().__init__(model_id, session=session, data_dir=data_dir)
        self.mirrors: list[str] = [m.rstrip("/") for m in mirrors]
        self.fields = needed_fields(self.spec.native, self.spec.derived, self.spec.variables)
        self.orography_name = self.spec.orography

    # -- mirrors ------------------------------------------------------------------------------------

    def _prefer(self, mirror: str) -> None:
        """Ask the mirror that last answered first next time (a throttled mirror moves back)."""
        self.mirrors.remove(mirror)
        self.mirrors.insert(0, mirror)

    def _with_mirrors(self, what: str, fn: Any) -> Any:
        """Call fn(mirror) on each mirror in turn; NotFound only if every mirror says not found."""
        errors: list[Exception] = []
        for mirror in list(self.mirrors):
            try:
                result = fn(mirror)
            except HttpError as exc:
                log.info("%s: %s failed on %s: %s", self.model_id, what, mirror, exc)
                errors.append(exc)
                continue
            if mirror != self.mirrors[0]:
                self._prefer(mirror)
            return result
        if errors and all(isinstance(e, NotFound) for e in errors):
            raise errors[-1]
        raise next(e for e in reversed(errors) if not isinstance(e, NotFound))

    # -- listing ------------------------------------------------------------------------------------

    def list_run(self, run: datetime) -> set[int]:
        """Steps of one run that have both files, from one listing on the first mirror that answers."""
        prefix = run_prefix(self.model_id, run)

        def one(mirror: str) -> set[int]:
            if "amazonaws.com" in mirror:
                names = [k for k, _ in list_s3(self.session, mirror, prefix)]
            else:
                try:
                    names = parse_portal_listing(self.session.get_text(f"{mirror}/{prefix}"))
                except NotFound:
                    names = []
            return steps_present(names, run)

        return self._with_mirrors(f"listing {prefix}", one)

    def available_runs(self, since: datetime, *, now: datetime | None = None) -> list[datetime]:
        """Runs at or after ``since`` (scored cycles) whose step 0 and every lead in leads_for(run) are
        listed with both files. Runs younger than the first-file delay (ModelSpec.delay_h[0]) are not
        asked for. One listing request per candidate run."""
        now = _utc(now or datetime.now(timezone.utc))
        first = timedelta(hours=self.spec.delay_h[0])
        out = []
        for run in candidate_runs(since, now - first, self.spec.scored_cycles()):
            need = {0, *self.leads_for(run)}
            try:
                have = self.list_run(run)
            except HttpError as exc:
                log.warning("%s %s: listing failed: %s", self.model_id, run, exc)
                continue
            if need <= have:
                out.append(run)
        return out

    # -- reading fields -----------------------------------------------------------------------------

    def fetch_step(self, run: datetime, step: int, names: Sequence[str]) -> StepFields:
        """Index, byte ranges and decoded messages of the surface fields ``names`` at one step."""

        def one(mirror: str) -> StepFields:
            index_url = file_url(mirror, self.model_id, run, step, "index")
            grib_url = file_url(mirror, self.model_id, run, step, "grib2")
            records = parse_ecmwf_index(self.session.get_text(index_url))
            chosen: dict[str, IndexRecord] = {}
            for name in names:
                hits = select_ecmwf(records, param=name, levtype="sfc", step=step)
                if len(hits) != 1:
                    raise ValueError(f"{index_url}: {len(hits)} records for {name} sfc step {step}")
                chosen[name] = hits[0]
            ranges = [chosen[n].byte_range for n in names]
            blobs = self.session.fetch_ranges(grib_url, ranges)
            out = StepFields(url=grib_url, mirror=mirror)
            for name, blob, rng in zip(names, blobs, ranges):
                msgs = read_messages(blob)
                if len(msgs) != 1:
                    raise ValueError(f"{grib_url} {rng}: {len(msgs)} messages, expected 1")
                check_message(msgs[0], short_name=name, run=run, step=step, url=grib_url)
                out.messages[name] = msgs[0]
                out.ranges[name] = rng
                k = msgs[0].keys
                self.record(url=grib_url, index_url=index_url, mirror=mirror, byte_range=list(rng),
                            sha256=msgs[0].sha256, nbytes=msgs[0].nbytes, field=name, step=int(step),
                            grib={key: plain(k.get(key)) for key in (
                                "shortName", "units", "dataDate", "dataTime", "stepRange", "gridType", "Ni", "Nj",
                                "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                                "packingType", "centre")})
            return out

        return self._with_mirrors(f"step {step} of {run:%Y%m%d%H}", one)

    def _station_values(self, msg: GribMessage, field_id: str, stations: pd.DataFrame) -> tuple[np.ndarray, PointLookup]:
        grid = RegularGrid.from_grib_keys(msg.keys)
        lookup = self.lookup(grid, stations)
        assert msg.values is not None
        values = to_archive_units(field_id, lookup.values(msg.values), str(msg.keys.get("units")))
        return values, lookup

    def orography(self, run: datetime, stations: pd.DataFrame) -> tuple[str, np.ndarray] | None:
        """(grid key, cell heights in m per station) from surface z at step 0, or None when the step-0
        file cannot be read (cell_elev_m is then null)."""
        if not self.orography_name:
            return None
        try:
            got = self.fetch_step(run, 0, [self.orography_name])
        except (HttpError, ValueError) as exc:
            log.warning("%s %s: no orography at step 0: %s", self.model_id, run, exc)
            return None
        msg = got.messages[self.orography_name]
        heights, lookup = self._station_values(msg, OROG, stations)
        return lookup.grid_key, heights

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = _utc(run)
        if run.hour not in self.spec.cycles:
            raise ValueError(f"{self.model_id} has no {run:%H} UTC run")
        leads = tuple(self.leads_for(run) if leads is None else leads)
        on_feed = set(steps_on_feed(self.model_id, run.hour))
        bad = [lead for lead in leads if lead not in on_feed]
        if bad:
            raise ValueError(f"{self.model_id} {run:%H} UTC has no steps {bad}")
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        orog = self.orography(run, st)
        names = list(dict.fromkeys(self.fields.values()))
        frames: list[pd.DataFrame] = []
        for lead in leads:
            got = self.fetch_step(run, lead, names)
            frames.extend(step_rows(self, got, st, orog, run=run, lead_h=int(lead)))
        return concat_rows(frames)


    def fetch_rain(self, run: datetime, stations: pd.DataFrame) -> pd.DataFrame:
        """24 h rain windows of one run (mlb.fc.rain): 'tp', the total since the start (IFS in m, AIFS in
        kg m**-2, probed 22 Dec 2026), at each window's start and end step."""
        from mlb.fc import rain

        run = _utc(run)
        ends = rain.window_leads(self.model_id, run.hour)
        steps = rain.boundary_steps(ends)
        bad = [s for s in steps if s not in set(steps_on_feed(self.model_id, run.hour))]
        if bad:
            raise ValueError(f"{self.model_id} {run:%H} UTC has no steps {bad}")
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        totals: dict[int, np.ndarray] = {}
        srcs: dict[int, str] = {}
        lookup: PointLookup | None = None
        for step in steps:
            got = self.fetch_step(run, step, ["tp"])
            msg = got.messages["tp"]
            rain.check_accumulation(msg.keys, start=0, end=step, what=got.url)
            lookup = self.lookup(RegularGrid.from_grib_keys(msg.keys), st)
            assert msg.values is not None
            totals[step] = to_archive_units("precip", lookup.values(msg.values), str(msg.keys.get("units")))
            srcs[step] = got.source_url("tp")
        windows = rain.windows_from_totals(totals, ends)
        return rain.rain_rows(self.model_id, run, lookup, windows, {e: srcs[e] for e in ends})


FC_COLUMNS = ("model", "model_version", "run_init", "lead_h", "valid_time", "station_id", "variable", "value",
              "accum_h", "cell_lat", "cell_lon", "cell_elev_m", "source_url", "retrieved_at")


def concat_rows(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """One FC frame from per-variable frames (an empty frame with the FC columns when there are none)."""
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=list(FC_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def step_rows(fetcher: Fetcher, got: StepFields, stations: pd.DataFrame, orog: tuple[str, np.ndarray] | None, *,
              run: datetime, lead_h: int) -> list[pd.DataFrame]:
    """FC rows of one step for every board variable of ``fetcher.spec``: native fields as decoded,
    wind speed from u and v at the same cell; cell_elev_m from ``orog`` when it is on the same grid.
    ``fetcher.fields`` maps our field ids to the feed names used as keys of ``got.messages``."""
    spec = fetcher.spec
    fields: Mapping[str, str] = fetcher.fields  # type: ignore[attr-defined]
    retrieved = datetime.now(timezone.utc)
    vals: dict[str, np.ndarray] = {}
    lookups: dict[str, PointLookup] = {}
    for fid, name in fields.items():
        msg = got.messages[name]
        grid = RegularGrid.from_grib_keys(msg.keys)
        lookups[fid] = fetcher.lookup(grid, stations)
        assert msg.values is not None
        vals[fid] = to_archive_units(fid, lookups[fid].values(msg.values), str(msg.keys.get("units")))

    def elev(fid: str) -> np.ndarray | None:
        if orog is None:
            return None
        if orog[0] != lookups[fid].grid_key:
            log.warning("%s: orography grid differs from the %s grid; cell_elev_m left null", spec.id, fid)
            return None
        return orog[1]

    common = dict(model=spec.id, run=run, lead_h=int(lead_h), retrieved_at=retrieved)
    out = []
    for var in spec.variables:
        if var in fields:
            out.append(fc_rows_from_points(vals[var], lookups[var], variable=var,
                                           source_url=got.source_url(fields[var]), cell_elev_m=elev(var), **common))
            continue
        inputs = tuple(spec.derived[var])
        if var != "wspd10" or len(inputs) != 2:
            raise ValueError(f"no rule to derive {var!r} from {inputs}")
        u_id, v_id = inputs
        if lookups[u_id].grid_key != lookups[v_id].grid_key:
            raise ValueError(f"{var}: {u_id} and {v_id} are on different grids")
        out.append(fc_rows_from_points(wind_speed(vals[u_id], vals[v_id]), lookups[u_id], variable=var,
                                       source_url=got.source_url(fields[u_id], fields[v_id]),
                                       cell_elev_m=elev(u_id), **common))
    return out


def make_fetcher(model_id: str, **kwargs: Any) -> EcmwfFetcher:
    """Fetcher for ``ifs025`` or ``aifs_single`` (kwargs: session, data_dir, mirrors)."""
    return EcmwfFetcher(model_id, **kwargs)
