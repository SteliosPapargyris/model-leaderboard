"""ECCC fetchers: GEM GDPS 15 km (NWP) and GDPS-GEML 25 km (AI), from the MSC Datamart.

Route (dossier 3.1, 3.3 [ai-30, nwp-20]; probed 20 Dec 2026)::

    https://dd.weather.gc.ca/{YYYYMMDD}/WXO-DD/model_gdps/15km/{HH}/{FFF}/
        {YYYYMMDD}T{HH}Z_MSC_GDPS_{Var}_{Level}_LatLon0.15_PT{FFF}H.grib2
    https://dd.weather.gc.ca/{YYYYMMDD}/WXO-DD/model_gdps-geml/25km/{HH}/{FFF}/
        {YYYYMMDD}T{HH}Z_MSC_GDPS-GEML_{Var}_{Level}_LatLon0.25_PT{FFF}H.grib2

Facts seen on 20 Dec 2026:

- The root lists dated folders 20261121 to 20261220 (30 days) plus today/; model_gdps/15km and
  model_gdps-geml/25km answered 200 for the 00 UTC runs of 21 Nov and 1 Dec, so both keep 30 days.
- The dated folder is the publication date, not always the run date: 20261220/WXO-DD/model_gdps/10km/
  held an 18/ folder written at 01:07 on 20 Dec, which can only be the 19 Dec 18 UTC run. So a run's
  files are looked for under the run date, then the next day. The 00 and 12 UTC runs of 19 Dec were
  both under 20261219.
- GDPS: step folders 000 to 240 (hourly, then 3-hourly); 00 and 12 UTC. Phase-1 files at +6 h: AirTemp
  AGL-2m 1.01 MB, DewPoint AGL-2m 0.61 MB, WindU AGL-10m 1.32 MB, WindV AGL-10m 1.62 MB, Pressure MSL
  0.74 MB (grid_jpeg). Also WindSpeed AGL-10m and WindDir AGL-10m exist; u and v are used (base rule:
  speed from u and v at the cell). GeopotentialHeight_Sfc only at step 000 (0.72 MB): ecCodes decodes
  it as shortName 'orog', name 'Orography', units 'm'.
- GDPS grid (header): regular_ll 2400 x 1201, lat -90 to 90 (jScansPositively 1), lon 0 to 359.85,
  0.15 deg. GEML grid: regular_ll 1440 x 721, lat 90 to -90, lon 0 to 359.75, 0.25 deg, grid_simple;
  every GEML file was exactly 2,076,659 bytes. Both: uvRelativeToGrid 0 (earth-relative u and v).
- GEML: step folders 000 to 240 every 6 h; only four files per step: AirTemp AGL-2m, Pressure MSL,
  WindU AGL-10m, WindV AGL-10m (plus pressure levels). Its MSL field is shortName 'msl' ("Mean sea
  level pressure"); the GDPS one is 'prmsl' ("Pressure reduced to MSL").
- No GEML orography: cell_elev_m stays null. The GDPS 0.15 deg orography is not mapped onto the 0.25 deg
  cells (centres coincide only every 0.75 deg). ModelSpec.orography_from 'aifs_single' lets the matcher
  use AIFS's height, whose 0.25 deg cell centres are the same set (AIFS lon 180 to 179.75, GEML 0 to
  359.75, both 1440 x 721 from 90 to -90).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import schema
from mlb.fc.base import Fetcher, PointLookup, fc_rows_from_points, to_archive_units
from mlb.fc.dwd import FieldMismatch, check_message, derive, needed_fields, parse_listing
from mlb.util.grib import GribMessage, read_messages
from mlb.util.grid import RegularGrid
from mlb.util.http import HttpError, NotFound, PoliteSession, try_mirrors

log = logging.getLogger("mlb.fc.eccc")

DD = "https://dd.weather.gc.ca"
#: Largest file we accept, bytes (GDPS surface files seen up to 6.3 MB, GEML 2.1 MB).
MAX_FILE_BYTES = 32 * 1024 ** 2
#: Days after the run date in which its dated folder may sit (publication date; see the docstring).
FOLDER_DAY_OFFSETS = (0, 1)


@dataclass(frozen=True)
class Product:
    """One Datamart product tree."""

    tree: str
    prefix: str
    grid_tag: str


#: Our model id -> Datamart product (probed 20 Dec 2026).
PRODUCTS: Mapping[str, Product] = {
    "gdps": Product(tree="model_gdps/15km", prefix="MSC_GDPS", grid_tag="LatLon0.15"),
    "geml": Product(tree="model_gdps-geml/25km", prefix="MSC_GDPS-GEML", grid_tag="LatLon0.25"),
}
#: ecCodes shortName expected for each file-name part (decoded on 20 Dec 2026).
SHORT_NAMES: Mapping[str, frozenset[str]] = {
    "AirTemp_AGL-2m": frozenset({"2t"}), "DewPoint_AGL-2m": frozenset({"2d"}),
    "RelativeHumidity_AGL-2m": frozenset({"2r"}), "WindU_AGL-10m": frozenset({"10u"}),
    "WindV_AGL-10m": frozenset({"10v"}), "Pressure_MSL": frozenset({"prmsl", "msl"}),
    "GeopotentialHeight_Sfc": frozenset({"orog"}),
}


def file_name(product: Product, run: datetime, lead_h: int, var_level: str) -> str:
    """'20261220T00Z_MSC_GDPS_AirTemp_AGL-2m_LatLon0.15_PT006H.grib2'."""
    return f"{run:%Y%m%dT%H}Z_{product.prefix}_{var_level}_{product.grid_tag}_PT{int(lead_h):03d}H.grib2"


def folder_url(product: Product, day: date, run_hour: int, lead_h: int | None = None) -> str:
    base = f"{DD}/{day:%Y%m%d}/WXO-DD/{product.tree}/{run_hour:02d}/"
    return base if lead_h is None else f"{base}{int(lead_h):03d}/"


def file_urls(product: Product, run: datetime, lead_h: int, var_level: str) -> list[str]:
    """Candidate URLs of one file, the run date's folder first, then the next day's."""
    run = run.astimezone(timezone.utc)
    return [folder_url(product, run.date() + timedelta(days=d), run.hour, lead_h)
            + file_name(product, run, lead_h, var_level) for d in FOLDER_DAY_OFFSETS]


_FILE = re.compile(r"(\d{8})T(\d{2})Z_(MSC_[A-Za-z-]+?)_(.+)_(LatLon[0-9.]+)_PT(\d{3})H\.grib2")


def parse_file_name(name: str) -> tuple[datetime, str, str, str, int] | None:
    """(run, prefix, var_level, grid_tag, lead_h) of a Datamart file name, or None."""
    m = _FILE.fullmatch(name)
    if not m:
        return None
    run = datetime.strptime(m[1] + m[2], "%Y%m%d%H").replace(tzinfo=timezone.utc)
    return run, m[3], m[4], m[5], int(m[6])


#: GDPS 24 h precipitation file (probed 22 Dec 2026): GRIB2 0/1/8 (total precipitation), stepRange end-24 to end.
#: ecCodes reads its shortName and units as 'unknown' (tablesVersion 4), so the unit is set here: kg m**-2,
#: since its global mean for the 24 h ending +30 h of 21 Dec 00Z was 2.58 against 3.16 mm for IFS's 0-30 h.
RAIN_FILE = "Precip-Accum24h_Sfc"
RAIN_PARAM = (0, 1, 8)
RAIN_UNITS = "kg m**-2"


class EcccFetcher(Fetcher):
    """GDPS or GEML from dd.weather.gc.ca (see the module docstring)."""

    def __init__(self, model_id: str, *, session: PoliteSession | None = None, data_dir: Path | None = None) -> None:
        if model_id not in PRODUCTS:
            raise ValueError(f"mlb.fc.eccc serves {sorted(PRODUCTS)}, not {model_id!r}")
        super().__init__(model_id, session=session, data_dir=data_dir)
        self.product = PRODUCTS[model_id]
        self.fields = needed_fields(self.spec)
        #: Clock for available_runs (the last dated folder it lists); replaceable in tests.
        self.now = lambda: datetime.now(timezone.utc)

    def _list(self, url: str) -> list[str]:
        return parse_listing(self.session.get_text(url))

    def available_runs(self, since: datetime) -> list[datetime]:
        """Runs at or after ``since`` whose last needed step folder lists every needed file. One listing
        per dated folder, then one per candidate run (its last step folder)."""
        since = since.astimezone(timezone.utc)
        today = self.now().date()
        found: dict[datetime, bool] = {}
        day = since.date()
        while day <= today:
            try:
                hours = [n for n in self._list(f"{DD}/{day:%Y%m%d}/WXO-DD/{self.product.tree}/") if n.isdigit()]
            except NotFound:
                hours = []
            for hh in hours:
                hour = int(hh)
                if hour not in self.spec.scored_cycles():
                    continue
                last = max(self.spec.leads_for(hour), default=None)
                if last is None:
                    continue
                try:
                    names = self._list(folder_url(self.product, day, hour, last))
                except NotFound:
                    continue
                have: dict[datetime, set[str]] = {}
                for n in names:
                    parsed = parse_file_name(n)
                    if parsed and parsed[1] == self.product.prefix and parsed[3] == self.product.grid_tag:
                        have.setdefault(parsed[0], set()).add(parsed[2])
                want = {self.spec.native[f] for f in self.fields}
                for run, var_levels in have.items():
                    if run >= since and run.hour == hour:
                        found[run] = found.get(run, False) or want <= var_levels
            day += timedelta(days=1)
        return sorted(r for r, ok in found.items() if ok)

    # -- downloads -----------------------------------------------------------------------------------

    def _message(self, run: datetime, lead_h: int, var_level: str) -> tuple[GribMessage, str, datetime]:
        urls = file_urls(self.product, run, lead_h, var_level)
        url, content = try_mirrors(urls, lambda u: self.session.get_bytes(u, max_bytes=MAX_FILE_BYTES))
        when = datetime.now(timezone.utc)
        msgs = read_messages(content)
        if len(msgs) != 1:
            raise FieldMismatch(f"{url}: {len(msgs)} messages, expected 1")
        msg = msgs[0]
        check_message(msg.keys, run=run, lead_h=lead_h, short_names=SHORT_NAMES.get(var_level, ()), what=url)
        self.record(url=url, sha256=msg.sha256, nbytes=msg.nbytes, retrieved_at=when.isoformat(),
                    grib={k: msg.keys.get(k) for k in ("shortName", "units", "dataDate", "dataTime", "stepRange",
                                                        "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                                                        "longitudeOfFirstGridPointInDegrees")})
        return msg, url, when

    def _orography(self, run: datetime, grid: RegularGrid, lookup: PointLookup) -> np.ndarray | None:
        """Station cell heights from the run's step-0 orography (GDPS), or None (no field, other grid)."""
        if self.spec.orography is None:
            return None
        try:
            msg, url, _ = self._message(run, 0, self.spec.orography)
        except (NotFound, HttpError, FieldMismatch) as exc:
            log.warning("%s %s: no orography (%s); cell_elev_m left null", self.model_id, run, exc)
            return None
        if RegularGrid.from_grib_keys(msg.keys) != grid:
            log.warning("%s: orography grid differs from the field grid; cell_elev_m left null", url)
            return None
        assert msg.values is not None
        return lookup.values(to_archive_units("orog", msg.values, str(msg.keys.get("units"))))

    # -- the run -------------------------------------------------------------------------------------

    def fetch_rain(self, run: datetime, stations: pd.DataFrame) -> pd.DataFrame:
        """24 h rain windows of one GDPS run (mlb.fc.rain): the ready 24 h total file at each window end."""
        from mlb.fc import rain

        if self.model_id != "gdps":
            raise NotImplementedError(f"{self.model_id} has no precipitation field")
        run = run.astimezone(timezone.utc)
        ends = rain.window_leads(self.model_id, run.hour)
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        windows: dict[int, np.ndarray] = {}
        srcs: dict[int, str] = {}
        lookup: PointLookup | None = None
        for end in ends:
            msg, url, _ = self._message(run, end, RAIN_FILE)
            k = msg.keys
            param = (k.get("discipline"), k.get("parameterCategory"), k.get("parameterNumber"))
            if tuple(int(x) if x is not None else None for x in param) != RAIN_PARAM:
                raise FieldMismatch(f"{url}: parameter {param}, expected {RAIN_PARAM} (total precipitation)")
            rain.check_accumulation(k, start=end - rain.config.RAIN_ACCUM_H, end=end, what=url)
            lookup = self.lookup(RegularGrid.from_grib_keys(k), st)
            assert msg.values is not None
            windows[end] = rain.windows_from_totals(
                {end: to_archive_units("precip", lookup.values(msg.values), RAIN_UNITS),
                 end - rain.config.RAIN_ACCUM_H: np.zeros(len(st))}, [end])[end]
            srcs[end] = url
        return rain.rain_rows(self.model_id, run, lookup, windows, srcs)

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = run.astimezone(timezone.utc)
        leads = tuple(self.leads_for(run) if leads is None else leads)
        frames: list[pd.DataFrame] = []
        n_ok = n_missing = 0
        grid: RegularGrid | None = None
        lookup: PointLookup | None = None
        elev: np.ndarray | None = None
        for lead in leads:
            values: dict[str, np.ndarray] = {}
            urls: dict[str, str] = {}
            when: dict[str, datetime] = {}
            for fid in self.fields:
                var_level = self.spec.native[fid]
                try:
                    msg, urls[fid], when[fid] = self._message(run, lead, var_level)
                except NotFound:
                    n_missing += 1
                    log.warning("%s %s +%dh %s: not found", self.model_id, run, lead, var_level)
                    continue
                n_ok += 1
                g = RegularGrid.from_grib_keys(msg.keys)
                if g != grid:
                    if grid is not None:
                        log.warning("%s: grid changed within run %s: %s -> %s", self.model_id, run, grid.key, g.key)
                    grid = g
                    lookup = self.lookup(g, stations)
                    elev = self._orography(run, g, lookup)
                assert lookup is not None and msg.values is not None
                values[fid] = to_archive_units(fid, lookup.values(msg.values), str(msg.keys.get("units")))
            if lookup is None:
                continue
            for var in self.spec.variables:
                point_values = derive(var, self.spec, values)
                if point_values is None:
                    continue
                first = self.spec.derived.get(var, (var,))[0]
                frames.append(fc_rows_from_points(
                    point_values, lookup, model=self.model_id, run=run, lead_h=lead, variable=var,
                    source_url=urls[first], cell_elev_m=elev, retrieved_at=when[first]))
        if n_ok == 0 and n_missing:
            raise NotFound(f"{self.model_id} run {run:%Y-%m-%d %H} UTC not on the Datamart",
                           url=file_urls(self.product, run, leads[0] if leads else 0, self.spec.native[self.fields[0]])[0])
        if not frames:
            return schema.empty_frame(schema.FC)
        return pd.concat(frames, ignore_index=True)




def make_fetcher(model_id: str, **kwargs: Any) -> Fetcher:
    """Fetcher for 'gdps' or 'geml' (kwargs: session, data_dir)."""
    return EcccFetcher(model_id, **kwargs)
