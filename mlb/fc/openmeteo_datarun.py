"""Back-fill reader for Open-Meteo's per-run archive ``data_run`` on its public AWS bucket.

Why: DWD keeps about 4 runs and NOMADS about 10 days of AIGFS, so a missed fetch is lost unless an archive
holds it (dossier 5.7, 10.1). Open-Meteo keeps whole runs on S3 under CC BY 4.0 [ingest-14, ingest-16];
values are the raw model values on the native grid, stored in steps of 0.05 K for temperature
[ingest-17, ingest-31]. Credit line when used: "Weather data by Open-Meteo.com" [ingest-14].

Layout, probed 20 Dec 2026 on https://openmeteo.s3.amazonaws.com (ListObjectsV2):

- ``data_run/{folder}/{YYYY}/{MM}/{DD}/{HHMM}Z/{variable}.om`` plus ``meta.json`` in the same folder; meta.json
  is written after the .om files (ncep_aigfs025 run 2026-12-20 00Z: last .om 04:17:12, meta.json 04:17:19), so
  its presence marks a finished run. ``data_run/{folder}/latest.json`` names the newest run.
- meta.json keys: reference_time, valid_times (ISO, e.g. "2026-12-20T06:00Z"), variables, crs_wkt, created_at.
- each variable file is one OM array of shape (ny, nx, nt) on regular grids or (1, ncells, nt) on the ICON
  native grid, with children ``unit`` (e.g. "°C"), ``forecast_reference_time`` and ``time`` (unix seconds of
  the valid times). Temperature has scale_factor 20 (0.05 K steps).
- regular grids: crs_wkt WGS 84 with BBOX[south, west, north, east] = BBOX[-90.0,-180.0,90.0,179.75]; the
  first row is the southernmost (omfiles.grids.regular: origin = (west, south), dy = (north - south)/(ny - 1)).
- ICON native grid (crs "ICON Native Grid"): cell centres in ``data/dwd_icon_global_native/static/
  coordinates.om`` (group with lat and lon arrays of shape (1, 2949120), degrees); cell heights in
  ``data/{folder}/static/HSURF.om`` (metres, scale 1). dwd_aicon_global_native has no static folder of its own;
  it is read on the ICON coordinates (same R03B07 grid [ingest-24]; checked against the API's cell choice).

Folders and fields per model (probed 20 Dec 2026, run 2026-12-17 00Z):

| our id | folder | first run listed | time axis | phase-1 fields |
|---|---|---|---|---|
| aigfs | ncep_aigfs025 | 2026-09-17 00Z | 6 h, +6 to +384 h | temperature_2m, pressure_msl, wind_u/v_component_10m |
| aicon | dwd_aicon_global_native | 2026-10-20 12Z | 3 h, +3 to +180 h | as above plus relative_humidity_2m |
| icon | dwd_icon_global_native | 2026-10-03 00Z | 1 h to +78 h, then 3 h to +180 h | as above plus relative_humidity_2m |
| ifs025 | ecmwf_ifs025 | 2026-09-16 18Z | 3 h to +144 h, then 6 h | as above plus relative_humidity_2m |
| aifs_single | ecmwf_aifs025_single | 2026-09-17 00Z | 6 h, 0 to +360 h | as above plus relative_humidity_2m |

The archive rolls (about 3 months [ingest-16]); the first runs above move forward with time.

Cell heights (checked 20 Dec 2026): ncep_gfs025 HSURF equals round(GFS HGT:surface) on every cell that is not
marked -999; ecmwf_aifs025_single HSURF is AIFS's own step-0 z / g to within 1 m at 4 cells (97, 143, 62, 13 m
against 97.2, 143.8, 61.6, 12.5 m), not IFS's (65.6, 150.0, 20.9, 23.6 m). The Single Runs API reports the IFS
heights for AIFS (65 m at Athens), so its "elevation" is not AIFS's own height.

No folder holds dew_point_2m, so the dewpoint is derived here from T and RH (mlb.fc.base.dewpoint_from_rh):
that is the rule for AICON (dossier 3.5), but for ICON, IFS and AIFS it is a re-derivation and not the model's
own 2 m dewpoint, so it is off unless ``derive_dewpoint=True``. ``dwd_icon`` (Open-Meteo's regridded ICON) stopped
at the run of 2026-11-30 12Z and ``ncep_gfs025`` holds pressure_msl but no 2 m temperature or 10 m wind; neither
is used.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb.fc.base import (Fetcher, PointLookup, dewpoint_from_rh, fc_rows_from_points, to_archive_units,
                         wind_speed)
from mlb.util.grid import RegularGrid, UnstructuredGrid
from mlb.util.http import HttpError, NotFound, PoliteSession

log = logging.getLogger("mlb.fc.openmeteo")

BUCKET = "https://openmeteo.s3.amazonaws.com"
DATA_RUN = f"{BUCKET}/data_run"
STATIC = f"{BUCKET}/data"
#: Read sizes for remote OM files. Many stations: large blocks, so most of a file comes in a few big requests
#: instead of one request per chunk (a per-chunk reader took over 6 minutes for the 18 MB coordinates file on
#: 20 Dec 2026; one GET took 4.1 s). Few stations: small blocks (4 MiB blocks cost 60 MB for 5 points and
#: 4 variables of one AIGFS run, probed 20 Dec 2026). The switch is at SMALL_READ_CELLS distinct cells.
BLOCK_BYTES = 4 * 1024 ** 2
SMALL_BLOCK_BYTES = 64 * 1024
SMALL_READ_CELLS = 256
#: Open-Meteo variable names for our native field ids (meta.json "variables", probed 20 Dec 2026).
OM_NAMES: Mapping[str, str] = {"t2m": "temperature_2m", "mslp": "pressure_msl", "u10": "wind_u_component_10m",
                               "v10": "wind_v_component_10m", "rh2m": "relative_humidity_2m"}
ICON_COORDS_FOLDER = "dwd_icon_global_native"
#: HSURF.om marks water cells with -999 (the Single Runs API then reports elevation 0.0, e.g. cell -34.0 N
#: 151.25 E, probed 20 Dec 2026). The mark is not a height: of the 687,245 GFS 0.25 cells marked -999, the GFS
#: HGT:surface GRIB of run 2026-12-20 00Z gives -355.1 to 5135.9 m (234 of them above 1000 m, so lakes on high
#: ground are marked too), while all 350,995 other cells equal round(HGT) exactly. So -999 -> NaN, never 0.
SEA_HSURF = -999.0


@dataclass(frozen=True)
class DataRunModel:
    """One model in data_run. ``hsurf_folder``: whose static/HSURF.om gives cell_elev_m (None: null)."""

    model_id: str
    folder: str
    fields: tuple[str, ...]
    native_grid: bool
    hsurf_folder: str | None
    note: str = ""


DATA_RUN_MODELS: Mapping[str, DataRunModel] = {
    "aigfs": DataRunModel("aigfs", "ncep_aigfs025", ("t2m", "mslp", "u10", "v10"), False, "ncep_gfs025",
                          "No dewpoint, as on NOMADS. Cell heights from Open-Meteo's GFS 0.25 HSURF (same grid)."),
    "aicon": DataRunModel("aicon", "dwd_aicon_global_native", ("t2m", "rh2m", "mslp", "u10", "v10"), True,
                          "dwd_icon_global_native", "Grid and HSURF taken from the ICON native folder."),
    "icon": DataRunModel("icon", "dwd_icon_global_native", ("t2m", "rh2m", "mslp", "u10", "v10"), True,
                         "dwd_icon_global_native"),
    "ifs025": DataRunModel("ifs025", "ecmwf_ifs025", ("t2m", "rh2m", "mslp", "u10", "v10"), False, "ecmwf_ifs025"),
    "aifs_single": DataRunModel("aifs_single", "ecmwf_aifs025_single", ("t2m", "rh2m", "mslp", "u10", "v10"),
                                False, "ecmwf_aifs025_single"),
}


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


def run_prefix(folder: str, run: datetime) -> str:
    """``data_run/{folder}/{YYYY}/{MM}/{DD}/{HHMM}Z`` (probed 20 Dec 2026)."""
    run = run.astimezone(timezone.utc)
    return f"{DATA_RUN}/{folder}/{run:%Y/%m/%d/%H%M}Z"


_BBOX = re.compile(r"BBOX\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]")


def regular_grid_from_wkt(crs_wkt: str, ny: int, nx: int) -> RegularGrid:
    """The regular WGS 84 lat-lon grid of an OM array of shape (ny, nx, ...).

    WKT BBOX order is south, west, north, east; rows start in the south and columns in the west, with
    spacing (north - south)/(ny - 1) and (east - west)/(nx - 1), as omfiles.grids.regular computes it (read
    20 Dec 2026). Only geographic WGS 84 grids are accepted; projected grids raise.
    """
    if "GEOGCRS" not in crs_wkt or "WGS 84" not in crs_wkt or "PROJCRS" in crs_wkt:
        raise ValueError("not a geographic WGS 84 grid")
    m = _BBOX.search(crs_wkt)
    if not m:
        raise ValueError("no BBOX in crs_wkt")
    south, west, north, east = (float(x) for x in m.groups())
    if ny < 2 or nx < 2:
        raise ValueError("grid needs at least 2 x 2 points")
    return RegularGrid(lat0=south, lon0=west, dlat=(north - south) / (ny - 1), dlon=(east - west) / (nx - 1),
                       nlat=ny, nlon=nx)


def lead_indices(times_unix: Sequence[int], run: datetime, leads: Sequence[int]) -> dict[int, int]:
    """Lead (h) -> position on the file's time axis; leads not on the axis are left out."""
    t0 = int(run.astimezone(timezone.utc).timestamp())
    pos = {int(t): i for i, t in enumerate(times_unix)}
    return {lead: pos[t0 + 3600 * lead] for lead in leads if t0 + 3600 * lead in pos}


def meta_leads(meta: Mapping[str, Any], run: datetime) -> set[int]:
    """Leads (h) listed in a data_run meta.json ("valid_times" like "2026-12-20T06:00Z")."""
    out = set()
    for text in meta.get("valid_times", []):
        when = datetime.strptime(text, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
        out.add(int((when - run).total_seconds() // 3600))
    return out


class BlockFS:
    """The two methods omfiles.OmFileReader.from_fsspec needs (``cat_file`` and ``size``), over a
    PoliteSession, with an in-memory cache of aligned blocks so that many small reads become few requests."""

    def __init__(self, session: PoliteSession, block: int = BLOCK_BYTES) -> None:
        self.session = session
        self.block = block
        self._sizes: dict[str, int] = {}
        self._blocks: dict[tuple[str, int], bytes] = {}
        self.bytes_read = 0
        self.requests = 0

    def size(self, path: str) -> int:
        if path not in self._sizes:
            self._sizes[path] = int(self.session.head(path).headers["Content-Length"])
            self.requests += 1
        return self._sizes[path]

    def _block(self, path: str, i: int) -> bytes:
        key = (path, i)
        if key not in self._blocks:
            start = i * self.block
            end = min(start + self.block, self.size(path)) - 1
            data = self.session.get_bytes(path, byte_range=(start, end))
            self._blocks[key] = data
            self.bytes_read += len(data)
            self.requests += 1
        return self._blocks[key]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **_: Any) -> bytes:
        size = self.size(path)
        start = 0 if start is None else (size + start if start < 0 else start)
        end = size if end is None else (size + end if end < 0 else min(end, size))
        if end <= start:
            return b""
        parts = []
        for i in range(start // self.block, (end - 1) // self.block + 1):
            blk = self._block(path, i)
            lo = max(start - i * self.block, 0)
            hi = min(end - i * self.block, len(blk))
            parts.append(blk[lo:hi])
        return b"".join(parts)

    def set_block(self, block: int) -> None:
        """Change the block size (drops the cache, whose keys depend on it)."""
        if block != self.block:
            self.block = block
            self._blocks.clear()

    def forget(self, path: str) -> None:
        """Drop the cached blocks of one file."""
        for key in [k for k in self._blocks if k[0] == path]:
            del self._blocks[key]


def dequantise(values: Any, scale_factor: float, add_offset: float = 0.0) -> np.ndarray:
    """Undo the float32 rounding of values stored as integers / scale_factor (+ add_offset).

    OM files with "pfor" compression store round((x - add_offset) * scale_factor) as integers; omfiles returns
    float32, so 127 / 20 comes back as 6.3499999 and would round to 6.3 instead of 6.4. Here the integer is
    recovered in float64 and divided again: 6.35 exactly as a float64 decimal (probed 20 Dec 2026: before this
    step 19 of 75 temperatures differed from the Single Runs API by 0.1 after rounding, all at x.x5 values).
    """
    v = np.asarray(values, dtype="float64")
    if not scale_factor or scale_factor <= 1.0:
        return v
    return np.round((v - add_offset) * scale_factor) / scale_factor + add_offset


def _children(reader: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i in range(reader.num_children):
        child = reader.get_child_by_index(i)
        out[child.name] = child
    return out


def open_om(fs: BlockFS, url: str) -> tuple[Any, dict[str, Any]]:
    """An OmFileReader over ``fs`` and its children by name."""
    from omfiles import OmFileReader  # local import: optional for the rest of mlb

    reader = OmFileReader.from_fsspec(fs, url)
    return reader, _children(reader)


# --------------------------------------------------------------------------------------------------
# Static fields, cached per process
# --------------------------------------------------------------------------------------------------

_STATIC_LOCK = threading.Lock()
_STATIC: dict[str, Any] = {}


def _read_whole(session: PoliteSession, url: str) -> tuple[Any, bytes]:
    """An OmFileReader over a small static file fetched with one GET and kept in memory."""
    data = session.get_bytes(url)

    class _Mem:
        def size(self, path: str) -> int:
            return len(data)

        def cat_file(self, path: str, start: int | None = None, end: int | None = None, **_: Any) -> bytes:
            return data[slice(start, end)]

    from omfiles import OmFileReader

    reader = OmFileReader.from_fsspec(_Mem(), url)
    return reader, data


def icon_native_grid(session: PoliteSession) -> UnstructuredGrid:
    """ICON R03B07 cell centres from Open-Meteo's static coordinates.om (18.4 MB, one GET)."""
    url = f"{STATIC}/{ICON_COORDS_FOLDER}/static/coordinates.om"
    with _STATIC_LOCK:
        if url in _STATIC:
            return _STATIC[url]
    reader, _ = _read_whole(session, url)
    kids = _children(reader)
    lat = np.asarray(kids["lat"].read_array((0, slice(None))), dtype="float64")
    lon = np.asarray(kids["lon"].read_array((0, slice(None))), dtype="float64")
    grid = UnstructuredGrid(lat, lon, grid_id="openmeteo:dwd_icon_global_native")
    with _STATIC_LOCK:
        _STATIC[url] = grid
    return grid


def static_hsurf(session: PoliteSession, folder: str) -> np.ndarray:
    """Flat cell heights (m) from ``data/{folder}/static/HSURF.om`` in the order of the data arrays."""
    url = f"{STATIC}/{folder}/static/HSURF.om"
    with _STATIC_LOCK:
        if url in _STATIC:
            return _STATIC[url]
    reader, _ = _read_whole(session, url)
    values = np.asarray(reader.read_array(tuple(slice(None) for _ in reader.shape)), dtype="float64").reshape(-1)
    values = np.where(values <= SEA_HSURF, np.nan, values)
    with _STATIC_LOCK:
        _STATIC[url] = values
    return values


# --------------------------------------------------------------------------------------------------
# The reader
# --------------------------------------------------------------------------------------------------


class OpenMeteoDataRunFetcher(Fetcher):
    """A Fetcher that reads one model's runs from Open-Meteo data_run (back-fill route, dossier 5.7).

    Use it as ``fetch_and_store(model_id, run, fetcher=OpenMeteoDataRunFetcher(model_id))``. Values are taken
    at the nearest native cell (our own lookup, not Open-Meteo's cell selection) and are not height-corrected.
    """

    def __init__(self, model_id: str, *, session: PoliteSession | None = None, data_dir: Any = None,
                 derive_dewpoint: bool | None = None, block: int = BLOCK_BYTES) -> None:
        if model_id not in DATA_RUN_MODELS:
            raise NotImplementedError(f"no data_run route for {model_id!r}; known: {sorted(DATA_RUN_MODELS)}")
        super().__init__(model_id, session=session, data_dir=data_dir)
        self.dr = DATA_RUN_MODELS[model_id]
        #: Dewpoint from T and RH: always for models whose config derives it (AICON); others only on request.
        self.derive_dewpoint = ("td2m" in self.spec.derived) if derive_dewpoint is None else derive_dewpoint
        self.block = block
        self._meta: dict[datetime, dict[str, Any]] = {}

    # -- variables --------------------------------------------------------------------------------------

    def output_variables(self) -> tuple[str, ...]:
        """The spec variables this route can give."""
        have = set(self.dr.fields) | {"wspd10"}
        if self.derive_dewpoint and {"t2m", "rh2m"} <= set(self.dr.fields):
            have.add("td2m")
        return tuple(v for v in self.spec.variables if v in have)

    def _needed_fields(self) -> tuple[str, ...]:
        out = self.output_variables()
        need = {f for f in ("t2m", "mslp") if f in out}
        if "wspd10" in out:
            need |= {"u10", "v10"}
        if "td2m" in out:
            need |= {"t2m", "rh2m"}
        return tuple(f for f in self.dr.fields if f in need)

    # -- runs -------------------------------------------------------------------------------------------

    def run_meta(self, run: datetime) -> dict[str, Any]:
        """meta.json of a run (raises NotFound when the run is not, or no longer, in data_run)."""
        run = run.astimezone(timezone.utc)
        if run not in self._meta:
            self._meta[run] = self.session.get_json(f"{run_prefix(self.dr.folder, run)}/meta.json")
        return self._meta[run]

    def available_runs(self, since: datetime) -> list[datetime]:
        """Runs at or after ``since`` with a meta.json listing every lead of leads_for(run). One small GET per
        candidate run (00 and 12 UTC), newest day back to ``since``."""
        since = since.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        out = []
        day = since.date()
        while day <= now.date():
            for hour in self.spec.scored_cycles():
                run = datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)
                if run < since or run > now:
                    continue
                try:
                    meta = self.run_meta(run)
                except NotFound:
                    continue
                if set(self.leads_for(run)) <= meta_leads(meta, run):
                    out.append(run)
            day += timedelta(days=1)
        return out

    # -- fetching -----------------------------------------------------------------------------------------

    def _grid_and_lookup(self, shape: tuple[int, ...], crs_wkt: str, stations: pd.DataFrame) -> PointLookup:
        if self.dr.native_grid:
            if len(shape) != 3 or shape[0] != 1:
                raise ValueError(f"unexpected native-grid OM shape {shape}")
            grid = icon_native_grid(self.session)
            if grid.size != shape[1]:
                raise ValueError(f"{self.dr.folder}: {shape[1]} cells, ICON coordinates have {grid.size}")
            return self.lookup(grid, stations)
        if len(shape) != 3:
            raise ValueError(f"unexpected regular-grid OM shape {shape}")
        return self.lookup(regular_grid_from_wkt(crs_wkt, shape[0], shape[1]), stations)

    def _station_series(self, reader: Any, lookup: PointLookup, t_idx: Sequence[int]) -> np.ndarray:
        """(n_stations, len(t_idx)) values at each station's cell, NaN off the grid. One read per distinct cell."""
        n = lookup.station_ids.size
        out = np.full((n, len(t_idx)), np.nan)
        if not len(t_idx):
            return out
        lo, hi = min(t_idx), max(t_idx) + 1
        sel = np.asarray(t_idx) - lo
        shape = reader.shape
        cells = {}
        for k, idx in enumerate(lookup.nearest.index):
            if idx < 0:
                continue
            idx = int(idx)
            if idx not in cells:
                if self.dr.native_grid:
                    series = reader.read_array((0, idx, slice(lo, hi)))
                else:
                    iy, ix = divmod(idx, shape[1])
                    series = reader.read_array((iy, ix, slice(lo, hi)))
                cells[idx] = np.asarray(series, dtype="float64")[sel]
        if str(getattr(reader, "compression_name", "")).startswith("pfor"):
            cells = {k: dequantise(v, float(reader.scale_factor), float(reader.add_offset)) for k, v in cells.items()}
        for k, idx in enumerate(lookup.nearest.index):
            if idx >= 0:
                out[k] = cells[int(idx)]
        return out

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = run.astimezone(timezone.utc)
        leads = tuple(leads) if leads is not None else self.leads_for(run)
        meta = self.run_meta(run)
        crs_wkt = meta.get("crs_wkt", "")
        prefix = run_prefix(self.dr.folder, run)
        fs = BlockFS(self.session, SMALL_BLOCK_BYTES)
        values: dict[str, np.ndarray] = {}
        lookup: PointLookup | None = None
        lead_pos: dict[int, int] | None = None
        urls: dict[str, str] = {}
        retrieved = datetime.now(timezone.utc)
        for fid in self._needed_fields():
            name = OM_NAMES[fid]
            if name not in meta.get("variables", []):
                log.warning("%s %s: %s not in data_run", self.model_id, run, name)
                continue
            url = f"{prefix}/{name}.om"
            reader, kids = open_om(fs, url)
            ref = int(kids["forecast_reference_time"].read_scalar())
            if ref != int(run.timestamp()):
                raise ValueError(f"{url}: forecast_reference_time {ref} is not the run {run:%Y-%m-%d %H} UTC")
            times = np.asarray(kids["time"].read_array((slice(None),)), dtype="int64")
            unit = str(kids["unit"].read_scalar())
            pos = lead_indices(times, run, leads)
            if lead_pos is None:
                lead_pos = pos
            elif pos != lead_pos:
                raise ValueError(f"{url}: time axis differs from the other variables")
            if lookup is None:
                lookup = self._grid_and_lookup(tuple(reader.shape), crs_wkt, stations)
                n_cells = int(np.unique(lookup.nearest.index[lookup.inside]).size)
                if n_cells > SMALL_READ_CELLS:
                    fs.set_block(self.block)
                    reader, kids = open_om(fs, url)
            got_leads = sorted(pos)
            series = self._station_series(reader, lookup, [pos[lead] for lead in got_leads])
            full = np.full((lookup.station_ids.size, len(leads)), np.nan)
            for j, lead in enumerate(leads):
                if lead in pos:
                    full[:, j] = series[:, got_leads.index(lead)]
            values[fid] = to_archive_units(fid, full, unit)
            urls[fid] = url
            self.record(url=url, unit=unit, scale_factor=float(reader.scale_factor), shape=list(reader.shape),
                        forecast_reference_time=ref, bytes_read_total=fs.bytes_read,
                        meta_created_at=meta.get("created_at"))
            fs.forget(url)
        if lookup is None:
            raise NotFound(f"{prefix}: no usable variables", url=prefix)
        elev = None
        if self.dr.hsurf_folder:
            try:
                hs = static_hsurf(self.session, self.dr.hsurf_folder)
                elev = lookup.values(hs) if hs.size == lookup.grid_size else None
                if elev is None:
                    log.warning("%s: HSURF of %s has %d cells, grid %d", self.model_id, self.dr.hsurf_folder,
                                hs.size, lookup.grid_size)
            except HttpError as exc:
                log.warning("%s: no HSURF (%s)", self.model_id, exc)
        frames = []
        for j, lead in enumerate(leads):
            def add(var: str, vals: np.ndarray, url: str) -> None:
                frames.append(fc_rows_from_points(vals, lookup, model=self.model_id, run=run, lead_h=lead,
                                                  variable=var, source_url=url, cell_elev_m=elev,
                                                  retrieved_at=retrieved))
            outs = self.output_variables()
            if "t2m" in outs and "t2m" in values:
                add("t2m", values["t2m"][:, j], urls["t2m"])
            if "td2m" in outs and "t2m" in values and "rh2m" in values:
                add("td2m", dewpoint_from_rh(values["t2m"][:, j], values["rh2m"][:, j]), urls["rh2m"])
            if "wspd10" in outs and "u10" in values and "v10" in values:
                add("wspd10", wind_speed(values["u10"][:, j], values["v10"][:, j]), urls["u10"])
            if "mslp" in outs and "mslp" in values:
                add("mslp", values["mslp"][:, j], urls["mslp"])
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)


def make_fetcher(model_id: str, **kwargs: Any) -> OpenMeteoDataRunFetcher:
    """The data_run reader for ``model_id`` (aigfs, aicon, icon, ifs025, aifs_single)."""
    return OpenMeteoDataRunFetcher(model_id, **kwargs)
