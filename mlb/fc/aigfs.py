"""AIGFS (NOAA NCEP, GraphCast-based) from NOMADS ``aigfs/prod`` only [ai-9, ai-11, ai-13].

The S3 ``aigfs.*`` files are experimental AIGFSdev runs, a different model (12 surface records against 6)
[ingest-23], so they are never used. Open-Meteo's data_run copy is the back-fill route
(mlb.fc.openmeteo_datarun, dossier 5.7).

Probed 20 Dec 2026 (run 2026-12-20 00 UTC):

- Day listing ``.../aigfs/prod/`` held aigfs.20261211 to aigfs.20261220: 10 days kept [ai-11].
- Run folder ``aigfs.{YYYYMMDD}/{HH}/model/atmos/grib2/`` lists ``aigfs.t{HH}z.sfc.f{FFF}.grib2`` (+ .idx) and
  ``pres`` files, f000 to f384 every 6 h (65 steps). The listing title reads
  ``/pub/data/nccf/com/aigfs/v1.1/...``: the version behind ``prod``. Listing times (UTC): sfc f000 03:37,
  last sfc file 04:14, so 3.6 to 4.2 h after run time [ai-11 says 3.7 to 4.3 h].
- sfc files are 3.4 MB (f000) to 4.9 MB (f384); f006 holds 6 records: UGRD and VGRD 10 m, TMP 2 m, PRMSL,
  then APCP 0-6 h twice. The four phase-1 records are contiguous, 3,561,920 bytes at f006, so one range
  request per step plus one for the .idx.
- GRIB headers (all four fields, f006 and f012): regular_ll 1440 x 721, lat 90 to -90, lon 0 to 359.75,
  standard scanning, grid_complex_spatial_differencing, no bitmap, centre kwbc, generating process 137;
  ecCodes shortName/units: 10u and 10v m s**-1, 2t K, prmsl Pa.
- No dewpoint and no orography in the files [ai-38]. Cell heights come from GFS 0.25 ``HGT:surface`` (ecCodes
  shortName orog, units m) of the same run's f000 on noaa-gfs-bdp-pds [nwp-11], whose header gives exactly the
  same grid (RegularGrid key equal, checked 20 Dec 2026). At the Athens cell (38.0 N 24.0 E) it reads 118.3 m;
  Open-Meteo gives 118 m for its AIGFS cell there (RECORD.md 18 Dec, and the Single Runs API on 20 Dec).

Manners: NOMADS gets one request at a time, at least 5 s apart, and 60 s back-off on 403/429/503 (http.py
HostPolicy). A full run to +240 h costs 1 listing + 40 x (.idx + one range) = 81 requests, about 7 minutes.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import io
from mlb.fc.base import Fetcher, PointLookup, fc_rows, to_archive_units, wind_speed
from mlb.util import grib
from mlb.util.grid import RegularGrid
from mlb.util.http import HttpError, NotFound

log = logging.getLogger("mlb.fc.aigfs")

NOMADS_PROD = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod"
#: A run not yet complete is listed again at most this often (task manners: no repeated listings;
#: interval a proposal, review C5, 20 Dec 2026).
LIST_MIN_INTERVAL = timedelta(minutes=30)
GFS_BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
#: GRIB shortName expected for each .idx "VAR:level" (probed 20 Dec 2026); a mismatch raises.
EXPECTED_SHORTNAME: Mapping[str, str] = {"TMP:2 m above ground": "2t", "UGRD:10 m above ground": "10u",
                                         "VGRD:10 m above ground": "10v", "PRMSL:mean sea level": "prmsl"}
#: How many earlier GFS cycles to try for HGT:surface when the same run's f000 is missing.
GFS_OROG_TRIES = 4


def run_dir(run: datetime) -> str:
    run = run.astimezone(timezone.utc)
    return f"{NOMADS_PROD}/aigfs.{run:%Y%m%d}/{run:%H}/model/atmos/grib2"


def sfc_url(run: datetime, lead_h: int) -> str:
    run = run.astimezone(timezone.utc)
    return f"{run_dir(run)}/aigfs.t{run:%H}z.sfc.f{int(lead_h):03d}.grib2"


def gfs_f000_url(run: datetime) -> str:
    run = run.astimezone(timezone.utc)
    return f"{GFS_BUCKET}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25.f000"


_HREF = re.compile(r'<a href="([^"]+)"', re.IGNORECASE)
_DAY = re.compile(r"^aigfs\.(\d{8})/?$")
_SFC = re.compile(r"^aigfs\.t(\d{2})z\.sfc\.f(\d{3})\.grib2(\.idx)?$")
_VERSION = re.compile(r"/aigfs/(v\d+(?:\.\d+)*)/")


def parse_day_listing(html: str) -> list[str]:
    """YYYYMMDD days in the ``aigfs/prod/`` listing (Apache index, HREF in upper case, seen 20 Dec 2026)."""
    out = []
    for href in _HREF.findall(html):
        m = _DAY.match(href)
        if m:
            out.append(m[1])
    return sorted(set(out))


def parse_run_listing(html: str) -> tuple[dict[int, set[str]], str | None]:
    """({lead_h: {'grib2', 'idx'}} of the sfc files, version such as 'v1.1' from the listing title or None)."""
    files: dict[int, set[str]] = {}
    for href in _HREF.findall(html):
        m = _SFC.match(href)
        if m:
            files.setdefault(int(m[2]), set()).add("idx" if m[3] else "grib2")
    v = _VERSION.search(html)
    return files, (v[1] if v else None)


def complete_for(files: Mapping[int, set[str]], leads: Sequence[int]) -> bool:
    """True when every lead has both its .grib2 and its .idx."""
    return all({"grib2", "idx"} <= files.get(lead, set()) for lead in leads)


class AigfsFetcher(Fetcher):
    """AIGFS from NOMADS by .idx byte ranges, strictly paced."""

    def __init__(self, model_id: str = "aigfs", **kwargs: Any) -> None:
        if model_id != "aigfs":
            raise ValueError(f"mlb.fc.aigfs serves only 'aigfs', not {model_id!r}")
        super().__init__(model_id, **kwargs)
        self._complete: dict[datetime, str | None] = {}   # runs seen complete -> version from the listing
        self._orog: dict[str, tuple[np.ndarray, str]] = {}  # grid key -> (flat heights, source url)
        self._lock = threading.Lock()

    # -- runs -----------------------------------------------------------------------------------------

    def available_runs(self, since: datetime) -> list[datetime]:
        """Runs from ``since`` whose files are all on NOMADS (or that are stored already).

        NOMADS manners (review C5, 20 Dec 2026): mlb-fc runs every 10 minutes with a fresh
        fetcher, so the in-memory "seen complete" set alone let every pass list the prod root and every
        run of the lookback again (about 720 listings a day). Now a run already stored (io.fc_exists) is
        never listed; a run still waiting is listed at most once per LIST_MIN_INTERVAL, remembered in
        a small state file; and the prod root is listed only when some run needs a listing.
        Runs whose first files cannot be out yet (run time + delay_h[0]) are not listed."""
        since = since.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        out: list[datetime] = []
        need: list[datetime] = []
        day = since.replace(hour=0, minute=0, second=0, microsecond=0)
        while day <= now:
            for hour in self.spec.scored_cycles():
                run = day.replace(hour=hour)
                if run < since or run + timedelta(hours=self.spec.delay_h[0]) > now:
                    continue
                if run in self._complete or io.fc_exists(self.model_id, run, self.data_dir):
                    out.append(run)
                else:
                    need.append(run)
            day += timedelta(days=1)
        if not need:
            return sorted(out)
        state = self._listing_state()
        need = [r for r in need if now - state.get(io.run_tag(r), datetime.min.replace(tzinfo=timezone.utc))
                >= LIST_MIN_INTERVAL]
        if need:
            days = set(parse_day_listing(self.session.get_text(f"{NOMADS_PROD}/")))
            for run in need:
                if f"{run:%Y%m%d}" not in days:
                    continue
                state[io.run_tag(run)] = now
                try:
                    files, version = parse_run_listing(self.session.get_text(run_dir(run) + "/"))
                except NotFound:
                    continue
                if not complete_for(files, self.leads_for(run)):
                    continue
                self._complete[run] = version
                out.append(run)
            self._save_listing_state(state, now)
        return sorted(out)

    def _state_path(self) -> Path:
        return self.paths.fc / self.model_id / "listing_state.json"

    def _listing_state(self) -> dict[str, datetime]:
        try:
            raw = json.loads(self._state_path().read_text(encoding="utf-8"))
            return {k: datetime.fromisoformat(v) for k, v in raw.items()}
        except (OSError, ValueError, AttributeError):
            return {}

    def _save_listing_state(self, state: dict[str, datetime], now: datetime) -> None:
        keep = {k: v.isoformat() for k, v in state.items() if now - v < timedelta(days=3)}
        io.write_json_atomic(keep, self._state_path())

    def model_version(self, run: datetime) -> str | None:
        """'AIGFS v1.1' when the run listing named the version, else the config label."""
        v = self._complete.get(run.astimezone(timezone.utc))
        return f"AIGFS {v}" if v else (self.spec.version or None)

    # -- orography ------------------------------------------------------------------------------------

    def orography(self, run: datetime, grid: RegularGrid) -> tuple[np.ndarray, str] | None:
        """GFS 0.25 HGT:surface (m) on ``grid`` from the f000 of ``run`` or up to GFS_OROG_TRIES earlier 6-hourly
        cycles; None (and a warning) when none is found or its grid differs."""
        with self._lock:
            if grid.key in self._orog:
                return self._orog[grid.key]
        run = run.astimezone(timezone.utc)
        for k in range(GFS_OROG_TRIES + 1):
            url = gfs_f000_url(run - timedelta(hours=6 * k))
            try:
                idx = grib.parse_noaa_idx(self.session.get_text(url + ".idx"))
                recs = grib.select_noaa(idx, ["HGT:surface"])
                if len(recs) != 1:
                    raise ValueError(f"{len(recs)} HGT:surface records in {url}.idx")
                rec = recs[0]
                if rec.end is None:   # last record: its end is the file size
                    size = int(self.session.head(url).headers["Content-Length"])
                    rec = grib.parse_noaa_idx(self.session.get_text(url + ".idx"), size)[int(rec.fields["num"]) - 1]
                blob = self.session.fetch_ranges(url, [rec.byte_range])[0]
            except (HttpError, ValueError) as exc:
                log.info("aigfs orography: %s not usable (%s)", url, exc)
                continue
            msg = grib.read_messages(blob)[0]
            if msg.regular_grid().key != grid.key:
                log.warning("aigfs orography: GFS grid %s differs from AIGFS grid %s; cell_elev_m left null",
                            msg.regular_grid().key, grid.key)
                return None
            heights = to_archive_units("orog", msg.values, msg.keys["units"])
            src = f"{url}#bytes={rec.start}-{rec.end}"
            self.record(url=url, byte_range=[rec.start, rec.end], sha256=msg.sha256, role="orography",
                        grib={k: _plain(msg.keys.get(k)) for k in ("shortName", "units", "Ni", "Nj", "dataDate")})
            with self._lock:
                self._orog[grid.key] = (heights, src)
            return heights, src
        log.warning("aigfs orography: no GFS f000 found near %s; cell_elev_m left null", run)
        return None

    # -- fetching -------------------------------------------------------------------------------------

    def fetch_lead(self, run: datetime, lead: int) -> tuple[dict[str, grib.GribMessage], dict[str, str]]:
        """The four phase-1 messages of one step, by our field id, and their source URLs with byte ranges."""
        url = sfc_url(run, lead)
        want = {self.spec.native[f]: f for f in ("t2m", "u10", "v10", "mslp")}
        records = grib.select_noaa(grib.parse_noaa_idx(self.session.get_text(url + ".idx")), list(want),
                                   kinds=["instant"], end_h=lead)
        found = {f"{r.fields['var']}:{r.fields['level']}": r for r in records}
        if set(found) != set(want) or len(records) != len(want):
            raise ValueError(f"{url}.idx: expected one record each of {sorted(want)}, got {[r.line for r in records]}")
        recs = [found[name] for name in want]
        if any(r.end is None for r in recs):
            size = int(self.session.head(url).headers["Content-Length"])
            ends = {r.start: r for r in grib.parse_noaa_idx(self.session.get_text(url + ".idx"), size)}
            recs = [ends[r.start] for r in recs]
        blobs = self.session.fetch_ranges(url, grib.byte_ranges(recs))
        out: dict[str, grib.GribMessage] = {}
        srcs: dict[str, str] = {}
        for name, rec, blob in zip(want, recs, blobs):
            msgs = grib.read_messages(blob)
            if len(msgs) != 1:
                raise ValueError(f"{url} bytes {rec.start}-{rec.end}: {len(msgs)} messages")
            msg = msgs[0]
            if msg.keys.get("shortName") != EXPECTED_SHORTNAME[name]:
                raise ValueError(f"{url}: {name} decoded as shortName {msg.keys.get('shortName')!r}")
            if grib.step_hours(msg.keys.get("endStep")) != float(lead):
                raise ValueError(f"{url}: {name} has endStep {msg.keys.get('endStep')}, not {lead}")
            fid = want[name]
            out[fid] = msg
            srcs[fid] = f"{url}#bytes={rec.start}-{rec.end}"
            self.record(url=url, byte_range=[rec.start, rec.end], sha256=msg.sha256, field=fid, lead_h=lead,
                        grib={k: _plain(msg.keys.get(k)) for k in ("shortName", "units", "stepRange", "dataDate",
                                                                    "dataTime", "Ni", "Nj")})
        return out, srcs

    def fetch_rain(self, run: datetime, stations: pd.DataFrame) -> pd.DataFrame:
        """24 h rain windows of one run (mlb.fc.rain): the sum of the four 6 h APCP records ('24-30 hour acc',
        kg m**-2) of each window. Not the totals since the start ('0-30 hour acc'), which GFS windows use:
        on the 22 Dec 2026 00 UTC run, AIGFS's total at +30 h minus its total at +24 h differed from its own
        24-30 h record by up to 3.4 mm (correlation 0.9997), and on the first server passes 74 to 733 of
        11,670 stations per window came out below -0.5 mm from the totals. None of the five 6 h records read
        (22 Dec 00 UTC +30 h; 20 Dec 00 UTC +204 to +222 h, where the totals gave 681 stations below -0.5 mm)
        had a value below 0."""
        from mlb.fc import rain

        run = run.astimezone(timezone.utc)
        ends = rain.window_leads(self.model_id, run.hour)
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        buckets: dict[int, np.ndarray] = {}
        srcs: dict[int, str] = {}
        lookup: PointLookup | None = None
        for step in rain.bucket_steps(ends, bucket_h=6):
            url = sfc_url(run, step)
            msg, srcs[step], rec = rain.noaa_total(self.session, url, url + ".idx", step, run=run, start=step - 6)
            self.record(url=url, byte_range=[rec.start, rec.end], sha256=msg.sha256, field="precip", lead_h=int(step),
                        grib={k: _plain(msg.keys.get(k)) for k in ("shortName", "units", "stepRange", "dataDate",
                                                                    "dataTime", "Ni", "Nj")})
            lookup = self.lookup(RegularGrid.from_grib_keys(msg.keys), st)
            assert msg.values is not None
            buckets[step] = to_archive_units("precip", lookup.values(msg.values), str(msg.keys.get("units")))
        return rain.rain_rows(self.model_id, run, lookup, rain.windows_from_buckets(buckets, ends, bucket_h=6),
                              {e: srcs[e] for e in ends})

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = run.astimezone(timezone.utc)
        leads = tuple(leads) if leads is not None else self.leads_for(run)
        version = self.model_version(run)
        retrieved = datetime.now(timezone.utc)
        frames: list[pd.DataFrame] = []
        lookup: PointLookup | None = None
        grid_key: str | None = None
        elev: np.ndarray | None = None
        for lead in leads:
            msgs, srcs = self.fetch_lead(run, lead)
            grids = {m.regular_grid().key for m in msgs.values()}
            if len(grids) != 1:
                raise ValueError(f"aigfs {run} f{lead:03d}: fields on different grids {sorted(grids)}")
            key = grids.pop()
            if lookup is None:
                grid = msgs["t2m"].regular_grid()
                lookup = self.lookup(grid, stations)
                grid_key = key
                orog = self.orography(run, grid)
                elev = lookup.values(orog[0]) if orog is not None else None
            elif key != grid_key:
                raise ValueError(f"aigfs {run} f{lead:03d}: grid changed within the run")
            vals = {f: to_archive_units(f, m.values, m.keys["units"]) for f, m in msgs.items()}
            common = dict(lookup=lookup, model=self.model_id, run=run, lead_h=lead, model_version=version,
                          cell_elev_m=elev, retrieved_at=retrieved)
            frames.append(fc_rows(vals["t2m"], variable="t2m", source_url=srcs["t2m"], **common))
            frames.append(fc_rows(wind_speed(vals["u10"], vals["v10"]), variable="wspd10", source_url=srcs["u10"],
                                  **common))
            frames.append(fc_rows(vals["mslp"], variable="mslp", source_url=srcs["mslp"], **common))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)


def _plain(value: Any) -> Any:
    """JSON-friendly value for provenance records."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def make_fetcher(model_id: str, **kwargs: Any) -> AigfsFetcher:
    """The AIGFS fetcher (model_id must be 'aigfs')."""
    return AigfsFetcher(model_id, **kwargs)
