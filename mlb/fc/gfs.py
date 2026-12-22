"""NOAA GFS 0.25 fetcher (``gfs025``) from the AWS bucket noaa-gfs-bdp-pds.

Route (dossier 3.3, 5.2, 5.7): ``gfs.{YYYYMMDD}/{HH}/atmos/gfs.t{HH}z.pgrb2.0p25.f{FFF}`` with a wgrib2
``.idx`` inventory beside each file [nwp-9, nwp-11]; archive from 2021-01-01 [nwp-11]. Only the records
the boards need are read, by grouped byte ranges taken from the .idx: TMP and DPT at 2 m, UGRD and VGRD
at 10 m and PRMSL (ModelSpec.native), plus HGT at the surface from f000 for the cell height.

Facts probed on 20 Dec 2026 (run 2026-12-19 00 UTC):

- The S3 ListObjectsV2 answer for ``gfs.20261219/00/atmos/gfs.t00z.pgrb2.0p25.f`` is one 139 KB page,
  418 keys (209 steps x 2 files), not truncated, in 0.8 s.
- f000, f006 and f240 .idx: each wanted "VAR:level" appears exactly once; f000 forecast text is "anl",
  later ones "N hour fcst". HGT:surface is in every step (f000 record 562).
- Bytes for the 5 board fields: 4.34 MB at f006 (PRMSL 1.03, TMP 0.87, DPT 0.54, UGRD 0.96,
  VGRD 0.94 MB); HGT:surface at f000 adds 0.49 MB.

Steps on the feed: every hour to 120 h, then every 3 h to 384 h [nwp-9]; the listing above has
121 + 88 = 209 steps, which matches.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb.fc.base import Fetcher, PointLookup, to_archive_units
from mlb.fc.ecmwf import StepFields, candidate_runs, concat_rows, list_s3, needed_fields, plain, step_rows
from mlb.util.grib import GribMessage, IndexRecord, parse_noaa_idx, read_messages, select_noaa, step_hours
from mlb.util.grid import RegularGrid
from mlb.util.http import HttpError, PoliteSession

log = logging.getLogger("mlb.fc.gfs")

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
#: ecCodes shortName of each .idx "VAR:level" we read, as decoded from run 2026-12-19 00 UTC on 20 Dec
#: 2026 (HGT:surface decodes as 'orog' in m, PRMSL as 'prmsl' in Pa).
SHORT_NAME: Mapping[str, str] = {
    "TMP:2 m above ground": "2t",
    "DPT:2 m above ground": "2d",
    "UGRD:10 m above ground": "10u",
    "VGRD:10 m above ground": "10v",
    "PRMSL:mean sea level": "prmsl",
    "HGT:surface": "orog",
}
OROG = "orog"


def _utc(when: datetime) -> datetime:
    if when.tzinfo is None:
        raise ValueError(f"naive datetime {when!r}; use timezone-aware UTC")
    return when.astimezone(timezone.utc)


def run_prefix(run: datetime) -> str:
    """Key prefix shared by every 0.25 deg file of one run (listing prefix)."""
    run = _utc(run)
    return f"gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.pgrb2.0p25.f"


def file_url(run: datetime, step: int, *, bucket: str = BUCKET, idx: bool = False) -> str:
    """URL of the GRIB2 file of one step, or of its .idx."""
    return f"{bucket.rstrip('/')}/{run_prefix(run)}{int(step):03d}" + (".idx" if idx else "")


def steps_on_feed(cycle: int) -> tuple[int, ...]:
    """Hourly to 120 h, then 3-hourly to 384 h, every cycle [nwp-9]."""
    return tuple(range(0, 121)) + tuple(range(123, 385, 3))


def steps_present(keys: Sequence[str], run: datetime) -> set[int]:
    """Steps whose GRIB file and .idx both appear among the listed keys."""
    prefix = run_prefix(run)
    seen: dict[int, set[str]] = {}
    for key in keys:
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        is_idx = rest.endswith(".idx")
        num = rest[:-4] if is_idx else rest
        if num.isdigit():
            seen.setdefault(int(num), set()).add("idx" if is_idx else "grib")
    return {s for s, kinds in seen.items() if kinds == {"idx", "grib"}}


def select_step(records: Sequence[IndexRecord], wanted: str, step: int) -> IndexRecord:
    """The one record of "VAR:level" ``wanted`` valid at ``step`` (analysis at f000, instant later)."""
    kinds = {"anl"} if step == 0 else {"instant"}
    hits = select_noaa(records, [wanted], kinds=kinds, end_h=step)
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} .idx records for {wanted!r} at step {step}")
    return hits[0]


def check_message(msg: GribMessage, *, wanted: str, run: datetime, step: int, url: str) -> None:
    """The decoded message is the record the .idx promised (shortName, run, step, grid type)."""
    k = msg.keys
    run = _utc(run)
    problems = []
    expect = SHORT_NAME.get(wanted)
    if expect is not None and k.get("shortName") != expect:
        problems.append(f"shortName {k.get('shortName')!r} != {expect!r}")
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
        raise ValueError(f"unexpected GRIB message for {wanted!r} in {url}: " + "; ".join(problems))


class GfsFetcher(Fetcher):
    """GFS 0.25 from noaa-gfs-bdp-pds (module docstring)."""

    def __init__(self, model_id: str, *, session: PoliteSession | None = None, data_dir: Any = None,
                 bucket: str = BUCKET) -> None:
        if model_id != "gfs025":
            raise ValueError(f"mlb.fc.gfs has no model {model_id!r}")
        super().__init__(model_id, session=session, data_dir=data_dir)
        self.bucket = bucket.rstrip("/")
        self.fields = needed_fields(self.spec.native, self.spec.derived, self.spec.variables)

    def list_run(self, run: datetime) -> set[int]:
        """Steps of one run with both files (one listing request)."""
        return steps_present([k for k, _ in list_s3(self.session, self.bucket, run_prefix(run))], run)

    def available_runs(self, since: datetime, *, now: datetime | None = None) -> list[datetime]:
        """Runs at or after ``since`` (scored cycles) whose f000 and every lead in leads_for(run) are
        listed with both files; runs younger than ModelSpec.delay_h[0] are not asked for."""
        now = _utc(now or datetime.now(timezone.utc))
        first = timedelta(hours=self.spec.delay_h[0])
        out = []
        for run in candidate_runs(since, now - first, self.spec.scored_cycles()):
            try:
                have = self.list_run(run)
            except HttpError as exc:
                log.warning("gfs025 %s: listing failed: %s", run, exc)
                continue
            if {0, *self.leads_for(run)} <= have:
                out.append(run)
        return out

    def fetch_rain(self, run: datetime, stations: pd.DataFrame) -> pd.DataFrame:
        """24 h rain windows of one run (mlb.fc.rain): APCP totals since the start (kg m**-2, probed
        22 Dec 2026) at each window's start and end step."""
        from mlb.fc import rain

        run = _utc(run)
        ends = rain.window_leads(self.model_id, run.hour)
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        totals: dict[int, np.ndarray] = {}
        srcs: dict[int, str] = {}
        lookup: PointLookup | None = None
        for step in rain.boundary_steps(ends):
            grib_url = file_url(run, step, bucket=self.bucket)
            msg, srcs[step], rec = rain.noaa_total(self.session, grib_url, file_url(run, step, bucket=self.bucket, idx=True),
                                                   step, run=run)
            self.record(url=grib_url, byte_range=[rec.start, rec.end], sha256=msg.sha256, field="precip", step=int(step),
                        grib={key: plain(msg.keys.get(key)) for key in ("shortName", "units", "stepRange", "dataDate",
                                                                         "dataTime", "Ni", "Nj")})
            lookup = self.lookup(RegularGrid.from_grib_keys(msg.keys), st)
            assert msg.values is not None
            totals[step] = to_archive_units("precip", lookup.values(msg.values), str(msg.keys.get("units")))
        return rain.rain_rows(self.model_id, run, lookup, rain.windows_from_totals(totals, ends),
                              {e: srcs[e] for e in ends})

    def fetch_step(self, run: datetime, step: int, wanted: Sequence[str]) -> StepFields:
        """.idx, byte ranges and decoded messages of the records ``wanted`` ("VAR:level") at one step."""
        idx_url = file_url(run, step, bucket=self.bucket, idx=True)
        grib_url = file_url(run, step, bucket=self.bucket)
        records = parse_noaa_idx(self.session.get_text(idx_url))
        chosen = [select_step(records, w, step) for w in wanted]
        ranges = [r.byte_range for r in chosen]
        blobs = self.session.fetch_ranges(grib_url, ranges)
        out = StepFields(url=grib_url, mirror=self.bucket)
        for w, blob, rng in zip(wanted, blobs, ranges):
            msgs = read_messages(blob)
            if len(msgs) != 1:
                raise ValueError(f"{grib_url} {rng}: {len(msgs)} messages, expected 1")
            check_message(msgs[0], wanted=w, run=run, step=step, url=grib_url)
            out.messages[w] = msgs[0]
            out.ranges[w] = rng
            k = msgs[0].keys
            self.record(url=grib_url, index_url=idx_url, byte_range=list(rng), sha256=msgs[0].sha256,
                        nbytes=msgs[0].nbytes, field=w, step=int(step),
                        grib={key: plain(k.get(key)) for key in (
                            "shortName", "units", "typeOfLevel", "level", "dataDate", "dataTime", "stepRange",
                            "gridType", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                            "longitudeOfFirstGridPointInDegrees", "packingType", "centre",
                            "generatingProcessIdentifier")})
        return out

    def _station_values(self, msg: GribMessage, field_id: str, stations: pd.DataFrame) -> tuple[np.ndarray, PointLookup]:
        lookup = self.lookup(RegularGrid.from_grib_keys(msg.keys), stations)
        assert msg.values is not None
        return to_archive_units(field_id, lookup.values(msg.values), str(msg.keys.get("units"))), lookup

    def orography(self, run: datetime, stations: pd.DataFrame) -> tuple[str, np.ndarray] | None:
        """(grid key, cell heights in m) from HGT:surface at f000, or None when unreadable."""
        name = self.spec.orography
        if not name:
            return None
        try:
            got = self.fetch_step(run, 0, [name])
        except (HttpError, ValueError) as exc:
            log.warning("gfs025 %s: no orography at f000: %s", run, exc)
            return None
        heights, lookup = self._station_values(got.messages[name], OROG, stations)
        return lookup.grid_key, heights

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = _utc(run)
        if run.hour not in self.spec.cycles:
            raise ValueError(f"gfs025 has no {run:%H} UTC run")
        leads = tuple(self.leads_for(run) if leads is None else leads)
        bad = [lead for lead in leads if lead not in set(steps_on_feed(run.hour))]
        if bad:
            raise ValueError(f"gfs025 has no steps {bad}")
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        orog = self.orography(run, st)
        wanted = list(dict.fromkeys(self.fields.values()))
        frames: list[pd.DataFrame] = []
        for lead in leads:
            got = self.fetch_step(run, lead, wanted)
            frames.extend(step_rows(self, got, st, orog, run=run, lead_h=int(lead)))
        return concat_rows(frames)


def make_fetcher(model_id: str, **kwargs: Any) -> GfsFetcher:
    """Fetcher for ``gfs025`` (kwargs: session, data_dir, bucket)."""
    return GfsFetcher(model_id, **kwargs)
