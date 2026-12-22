"""DWD fetchers: ICON (NWP) and AICON (AI), both on the native icosahedral grid of DWD open data.

Route (dossier 3.1, 3.3 [ai-21, nwp-14]; probed 20 Dec 2026)::

    https://opendata.dwd.de/weather/nwp/v1/m/{icon|aicon}/p/{VAR}/r/{YYYY-MM-DD}T{HH}:00/s/PT{FFF}H00M.grib2

Facts seen on 20 Dec 2026 (listings and decoded messages of the 20 Dec 00 UTC run):

- Files are plain GRIB2, not compressed, one message per file, packing grid_ccsds. A field file is
  about 3.0 to 4.2 MB (ICON T_2M 3.33 MB, TD_2M 3.48 MB, U_10M 3.91 MB, V_10M 3.93 MB, PMSL 2.95 MB;
  AICON T_2M 3.26 MB, RELHUM_2M 4.16 MB, U_10M 3.79 MB, V_10M 3.80 MB, PMSL 3.00 MB, all at +6 h).
  The server answers byte ranges (206), but the files have no index, so whole files are read.
- ICON steps: every hour to PT078H, then every 3 h to PT180H (00 UTC run). AICON: every 3 h to PT180H.
- The listing kept 5 ICON runs of T_2M (19 Dec 06 UTC to 20 Dec 06 UTC) and 4 runs of CLAT, CLON and
  HSURF (19 Dec 12 UTC onward): about 24 h, so a missed run cannot be fetched later from DWD.
- Every message (ICON and AICON fields, CLAT, CLON, HSURF) has gridType unstructured_grid,
  numberOfGridUsed 26, numberOfGridInReference 1, uuidOfHGrid a27b8de618c411e4820ab5b098c6a5c0 and
  2,949,120 values: AICON is on ICON's grid #26 [ingest-24], checked by grid number and UUID.
- The aicon tree has no CLAT, CLON or HSURF (its p/ listing holds P, PMSL, PS, QV, RELHUM_2M, T,
  TOT_PREC, T_2M, U, U_10M, V, V_10M), so both models take the cell centres from the icon tree.
  CLAT/CLON/HSURF are only at PT000H00M of each ICON run.
- ecCodes names: T_2M '2t' K, TD_2M '2d' K, RELHUM_2M '2r' % (values up to 100.999), U_10M '10u' and
  V_10M '10v' m s**-1, PMSL 'prmsl' Pa, HSURF 'HSURF' m, CLAT 'tlat' 'Degree N', CLON 'tlon' 'Degree E'.

Rules (mlb.fc.base): nearest native cell through a unit-sphere KD-tree (dossier 5.3 [ingest-24,
ingest-28]), cached on disk per station set. Cell centres: exact float64 clon/clat read by byte range from
the ICON grid file on the MPI-M grid server (GRID_FILE_URLS), checked against GRIB CLAT/CLON; the GRIB
fields are only the fallback, because their 16-bit packing moved 2.24% of 11,629 stations to a cell that
is not the nearest (check of 20 Dec 2026; see GRID_FILE_URLS); cell_elev_m from ICON's HSURF for ICON; for AICON
null (ModelSpec.orography None, orography_from 'icon': the matcher fills it where cell centres match).
AICON dewpoint from T_2M and RELHUM_2M with mlb.fc.base.dewpoint_from_rh (dossier 3.5).
Grid change (dossier 5.3 [nwp-15]): the invariants are keyed by the uuidOfHGrid of each field message; a
new UUID loads new CLAT/CLON/HSURF, and the lookup cache key contains the UUID, so stations are re-mapped.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import struct
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote

import numpy as np
import pandas as pd

from mlb import config, schema
from mlb.fc.base import (Fetcher, PointLookup, dewpoint_from_rh, fc_rows_from_points, point_lookup,
                         to_archive_units, wind_speed)
from mlb.util.grib import DEFAULT_KEYS, UNSTRUCTURED_GRID_KEYS, GribMessage, read_messages, step_hours
from mlb.util.grid import UnstructuredGrid
from mlb.util.http import HttpError, NotFound, PoliteSession

log = logging.getLogger("mlb.fc.dwd")

BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m"
#: Our model id -> folder under BASE_URL (probed 20 Dec 2026).
FEEDS: Mapping[str, str] = {"icon": "icon", "aicon": "aicon"}
#: The tree that holds CLAT, CLON and HSURF for both models (the aicon tree has none; probed 20 Dec 2026).
INVARIANT_FEED = "icon"
#: Grid seen in every message on 20 Dec 2026; a different UUID is handled (re-mapped), but logged.
KNOWN_GRID_NUMBER = 26
KNOWN_GRID_UUID = "a27b8de618c411e4820ab5b098c6a5c0"
KNOWN_GRID_CELLS = 2_949_120
#: Exact cell centres per grid number: the ICON grid files of the MPI-M grid server. Header read on
#: 20 Dec 2026: NetCDF-3 64-bit offset, global attributes uuidOfHGrid a27b8de6-18c4-11e4-820a-b5b098c6a5c0
#: and number_of_grid_used 26; clon and clat float64 in radians over dimension cell = 2,949,120, 23,592,960
#: bytes each; file 1,857,954,544 bytes, so only the header and the two variables are read by range.
#: Why: GRIB CLAT and CLON are packed in 16 bits (steps 1/256 deg in latitude, 1/128 deg in longitude), and
#: on 20 Dec 2026 they gave a cell that is not the nearest for 260 of 11,629 stations (2.24%), up to 0.56 km
#: farther; the exact centres matched Open-Meteo's cells to 1e-6 deg at three points.
GRID_FILE_URLS: Mapping[int, str] = {
    26: "http://icon-downloads.mpimet.mpg.de/grids/public/edzw/icon_grid_0026_R03B07_G.nc"}
#: Exact centres may differ from GRIB CLAT/CLON by at most this (packing error at most 1/256 deg; cells are
#: about 0.1 deg apart), so a file in another cell order is refused.
EXACT_VS_GRIB_TOL_DEG = 0.01
EXACT_FILE = "cell_centres_exact.npz"
NC_HEADER_BYTES = (65_536, 1_048_576)
#: Largest file we accept, bytes (the biggest field seen was 4.33 MB, AICON RELHUM_2M at +0 h).
MAX_FILE_BYTES = 32 * 1024 ** 2
#: ecCodes shortName expected for each DWD folder name (decoded on 20 Dec 2026).
SHORT_NAMES: Mapping[str, frozenset[str]] = {
    "T_2M": frozenset({"2t"}), "TD_2M": frozenset({"2d"}), "RELHUM_2M": frozenset({"2r"}),
    "U_10M": frozenset({"10u"}), "V_10M": frozenset({"10v"}), "PMSL": frozenset({"prmsl"}),
    "HSURF": frozenset({"HSURF"}), "CLAT": frozenset({"tlat"}), "CLON": frozenset({"tlon"}),
    "TOT_PREC": frozenset({"tp"}),
}
#: Precipitation: total since the start, kg m**-2, on the same grid as the other fields (ICON and AICON,
#: probed on the 22 Dec 2026 12 UTC run).
RAIN_VAR = "TOT_PREC"
_KEYS: tuple[str, ...] = DEFAULT_KEYS + UNSTRUCTURED_GRID_KEYS


class FieldMismatch(ValueError):
    """A downloaded message is not the field, run, step or grid that was asked for."""


# --------------------------------------------------------------------------------------------------
# Pure helpers (also used by mlb.fc.eccc)
# --------------------------------------------------------------------------------------------------

_HREF = re.compile(r'href="([^"]+)"', re.IGNORECASE)


def parse_listing(html: str) -> list[str]:
    """Entry names of an HTML directory listing (nginx on opendata.dwd.de, Apache on dd.weather.gc.ca;
    both seen on 20 Dec 2026): href targets without the trailing '/', the parent link and sort links."""
    names: list[str] = []
    for href in _HREF.findall(html):
        if href.startswith(("?", "/", "../", "http:", "https:")) or href in {"./", "../"}:
            continue
        name = unquote(href).rstrip("/")
        if name and name not in names:
            names.append(name)
    return names


def needed_fields(spec: config.ModelSpec) -> tuple[str, ...]:
    """Native field ids a model must download for its board variables, in first-use order:
    a variable in spec.derived needs its inputs, any other variable is native itself."""
    out: list[str] = []
    for var in spec.variables:
        for fid in spec.derived.get(var, (var,)):
            if fid not in spec.native:
                raise KeyError(f"{spec.id}: {var} needs {fid!r}, which is not a native field")
            if fid not in out:
                out.append(fid)
    return tuple(out)


def derive(var: str, spec: config.ModelSpec, values: Mapping[str, np.ndarray]) -> np.ndarray | None:
    """Station values of board variable ``var`` from native station values in archive units, or None
    when an input is missing. Rules: wspd10 = hypot(u10, v10) at the cell; td2m from t2m (degC) and rh2m
    (%) with the WMO-No. 8 Magnus form when the model has no dewpoint (AICON, dossier 3.5); any other
    variable is its native field."""
    inputs = spec.derived.get(var, (var,))
    if any(fid not in values for fid in inputs):
        return None
    if var == "wspd10" and inputs == ("u10", "v10"):
        return wind_speed(values["u10"], values["v10"])
    if var == "td2m" and inputs == ("t2m", "rh2m"):
        return dewpoint_from_rh(values["t2m"], values["rh2m"])
    if len(inputs) == 1:
        return np.asarray(values[inputs[0]], dtype="float64")
    raise ValueError(f"{spec.id}: no rule to derive {var} from {inputs}")


def check_message(keys: Mapping[str, Any], *, run: datetime, lead_h: int, short_names: Iterable[str],
                  what: str) -> None:
    """Raise FieldMismatch unless the message is from ``run`` at step ``lead_h`` with a known shortName."""
    want_date = int(run.strftime("%Y%m%d"))
    want_time = run.hour * 100 + run.minute
    if int(keys.get("dataDate") or -1) != want_date or int(keys.get("dataTime") or 0) != want_time:
        raise FieldMismatch(f"{what}: message is for {keys.get('dataDate')} {keys.get('dataTime')}, "
                            f"not {run:%Y-%m-%d %H:%M}")
    step = str(keys.get("stepRange"))
    try:
        # ecCodes prints stepRange in its own unit with a suffix when not hours ('6', '0m', '0-6').
        step_h = step_hours(step.split("-")[-1])
    except ValueError as exc:
        raise FieldMismatch(f"{what}: cannot read the step {step!r}") from exc
    if abs(step_h - lead_h) > 1e-6:
        raise FieldMismatch(f"{what}: message step {keys.get('stepRange')!r} is not +{lead_h} h")
    names = set(short_names)
    if names and keys.get("shortName") not in names:
        raise FieldMismatch(f"{what}: shortName {keys.get('shortName')!r}, expected one of {sorted(names)}")


def run_folder(run: datetime) -> str:
    """'2026-12-20T00:00' (DWD v1 run folder)."""
    return run.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def parse_run_folder(name: str) -> datetime | None:
    try:
        return datetime.strptime(name, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def step_file(lead_h: int) -> str:
    """'PT006H00M.grib2' for +6 h."""
    return f"PT{int(lead_h):03d}H00M.grib2"


_STEP_FILE = re.compile(r"PT(\d{3})H(\d{2})M\.grib2")


def parse_step_file(name: str) -> int | None:
    """Whole hours of a step file name, or None (other files, or steps with minutes)."""
    m = _STEP_FILE.fullmatch(name)
    if not m or int(m[2]) != 0:
        return None
    return int(m[1])


def file_url(feed: str, var: str, run: datetime, lead_h: int) -> str:
    """URL of one field and step of one run."""
    return f"{BASE_URL}/{feed}/p/{var}/r/{run_folder(run)}/s/{step_file(lead_h)}"


# --------------------------------------------------------------------------------------------------
# Exact cell centres: NetCDF-3 header reader
# --------------------------------------------------------------------------------------------------


class IncompleteHeader(ValueError):
    """The bytes end before the NetCDF header does."""


@dataclass(frozen=True)
class Nc3Var:
    """One variable of a NetCDF-3 file: type code (6 = double), dimensions, attributes, data offset, size."""

    nc_type: int
    dims: tuple[tuple[str, int], ...]
    attrs: Mapping[str, Any]
    begin: int
    vsize: int


@dataclass(frozen=True)
class Nc3Header:
    version: int
    dims: tuple[tuple[str, int], ...]
    attrs: Mapping[str, Any]
    variables: Mapping[str, Nc3Var]


_NC_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}
_NC_FMT = {1: "b", 3: "h", 4: "i", 5: "f", 6: "d"}


def parse_netcdf3_header(data: bytes) -> Nc3Header:
    """Header of a NetCDF classic (CDF1) or 64-bit offset (CDF2) file, from its first bytes.

    Layout per Unidata's NetCDF classic format specification: magic 'CDF' + version byte, numrecs,
    dim_list (tag 10), gatt_list (tag 12), var_list (tag 11); names and values padded to 4 bytes; big
    endian; var 'begin' is 4 bytes in CDF1 and 8 in CDF2. Raises IncompleteHeader when ``data`` is too short
    and ValueError when it is not NetCDF-3.
    """
    if data[:3] != b"CDF" or len(data) < 4 or data[3] not in (1, 2):
        raise ValueError("not a NetCDF-3 file")
    version = data[3]
    pos = 4

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise IncompleteHeader(f"header longer than {len(data)} bytes")
        out = data[pos:pos + n]
        pos += n
        return out

    def u32() -> int:
        return int.from_bytes(take(4), "big")

    def name() -> str:
        n = u32()
        raw = take((n + 3) // 4 * 4)
        return raw[:n].decode("utf-8")

    def attrs() -> dict[str, Any]:
        tag, n = u32(), u32()
        if tag not in (0, 12):
            raise ValueError(f"bad attribute list tag {tag}")
        out: dict[str, Any] = {}
        for _ in range(n):
            key, t, m = name(), u32(), u32()
            raw = take((m * _NC_SIZE[t] + 3) // 4 * 4)[:m * _NC_SIZE[t]]
            out[key] = raw.decode("utf-8", "replace") if t == 2 else struct.unpack(">" + _NC_FMT[t] * m, raw)
        return out

    u32()  # numrecs
    tag, n = u32(), u32()
    if tag not in (0, 10):
        raise ValueError(f"bad dimension list tag {tag}")
    dims = tuple((name(), u32()) for _ in range(n))
    gattrs = attrs()
    tag, n = u32(), u32()
    if tag not in (0, 11):
        raise ValueError(f"bad variable list tag {tag}")
    variables: dict[str, Nc3Var] = {}
    for _ in range(n):
        vname = name()
        ids = [u32() for _ in range(u32())]
        vattrs = attrs()
        t, vsize = u32(), u32()
        begin = int.from_bytes(take(8 if version == 2 else 4), "big")
        variables[vname] = Nc3Var(t, tuple(dims[i] for i in ids), vattrs, begin, vsize)
    return Nc3Header(version, dims, gattrs, variables)


# --------------------------------------------------------------------------------------------------
# Invariants (CLAT, CLON, HSURF) per grid UUID
# --------------------------------------------------------------------------------------------------


@dataclass
class IconGrid:
    """Cell centres and surface height of one ICON grid, loaded lazily from the disk cache.

    ``coords`` says where the cell centres come from: 'exact' (float64 from the grid file, see
    GRID_FILE_URLS) or 'grib16' (CLAT/CLON GRIB, 16-bit packed); it is part of the lookup key, so a later
    switch to exact centres re-maps the stations.
    """

    uuid: str
    number: int
    size: int
    folder: Path
    coords: str = "grib16"
    _grid: UnstructuredGrid | None = None
    _hsurf: np.ndarray | None = None

    @property
    def key(self) -> str:
        return f"icon_native:grid{self.number}:{self.uuid}:{self.size}:{self.coords}"

    @property
    def exact_path(self) -> Path:
        return self.folder / EXACT_FILE

    def grid(self) -> UnstructuredGrid:
        if self._grid is None:
            if self.coords == "exact":
                with np.load(self.exact_path, allow_pickle=False) as z:
                    lat, lon = z["clat_deg"], z["clon_deg"]
            else:
                lat = _decode_invariant(self.folder / "CLAT.grib2", self)
                lon = _decode_invariant(self.folder / "CLON.grib2", self)
            self._grid = UnstructuredGrid(lat, lon, grid_id=f"icon{self.number}:{self.uuid}:{self.coords}")
        return self._grid

    def hsurf(self) -> np.ndarray:
        if self._hsurf is None:
            self._hsurf = _decode_invariant(self.folder / "HSURF.grib2", self, units=True)
        return self._hsurf


def _decode_invariant(path: Path, g: IconGrid, *, units: bool = False) -> np.ndarray:
    msg = read_messages(path.read_bytes(), _KEYS)[0]
    _check_grid(msg.keys, g.uuid, g.number, g.size, str(path))
    assert msg.values is not None
    if units:
        return to_archive_units("orog", msg.values, str(msg.keys.get("units")))
    return msg.values


def _check_grid(keys: Mapping[str, Any], uuid: str, number: int, size: int, what: str) -> None:
    if keys.get("gridType") != "unstructured_grid":
        raise FieldMismatch(f"{what}: gridType {keys.get('gridType')!r}, expected unstructured_grid")
    if (str(keys.get("uuidOfHGrid")) != uuid or int(keys.get("numberOfGridUsed") or -1) != number
            or int(keys.get("numberOfValues") or -1) != size):
        raise FieldMismatch(f"{what}: grid {keys.get('numberOfGridUsed')}/{keys.get('uuidOfHGrid')} with "
                            f"{keys.get('numberOfValues')} values, expected {number}/{uuid} with {size}")


def check_exact_against_grib(lat: np.ndarray, lon: np.ndarray, grib_lat: np.ndarray, grib_lon: np.ndarray,
                             tol_deg: float | None = None) -> float:
    """Largest difference (degrees) between exact and GRIB cell centres; raises ValueError above
    ``tol_deg`` (default EXACT_VS_GRIB_TOL_DEG), which catches a file in another cell order."""
    tol = EXACT_VS_GRIB_TOL_DEG if tol_deg is None else tol_deg
    if lat.shape != grib_lat.shape or lon.shape != grib_lon.shape:
        raise ValueError(f"{lat.size} exact cells, {grib_lat.size} GRIB cells")
    worst = float(max(np.max(np.abs(lat - grib_lat)), np.max(np.abs((lon - grib_lon + 180.0) % 360.0 - 180.0))))
    if not worst <= tol:
        raise ValueError(f"exact and GRIB cell centres differ by up to {worst:.4f} deg (limit {tol})")
    return worst


_GRIDS: dict[tuple[str, str], IconGrid] = {}
_GRIDS_LOCK = threading.Lock()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------
# The fetcher
# --------------------------------------------------------------------------------------------------


class DwdFetcher(Fetcher):
    """ICON or AICON from opendata.dwd.de (see the module docstring)."""

    def __init__(self, model_id: str, *, session: PoliteSession | None = None, data_dir: Path | None = None) -> None:
        if model_id not in FEEDS:
            raise ValueError(f"mlb.fc.dwd serves {sorted(FEEDS)}, not {model_id!r}")
        super().__init__(model_id, session=session, data_dir=data_dir)
        self.feed = FEEDS[model_id]
        self.fields = needed_fields(self.spec)

    # -- listings ------------------------------------------------------------------------------------

    def _list(self, url: str) -> list[str]:
        return parse_listing(self.session.get_text(url))

    def available_runs(self, since: datetime) -> list[datetime]:
        """Runs at or after ``since`` (scored cycles only) whose step files exist for every needed field
        and lead. One listing of the run folders, then one step listing per (run, field)."""
        since = since.astimezone(timezone.utc)
        first = self.spec.native[self.fields[0]]
        try:
            names = self._list(f"{BASE_URL}/{self.feed}/p/{first}/r/")
        except NotFound:
            return []
        runs = sorted(r for r in (parse_run_folder(n) for n in names)
                      if r is not None and r >= since and r.hour in self.spec.scored_cycles())
        out: list[datetime] = []
        for run in runs:
            want = set(self.leads_for(run))
            complete = True
            for fid in self.fields:
                var = self.spec.native[fid]
                try:
                    have = {parse_step_file(n) for n in self._list(f"{BASE_URL}/{self.feed}/p/{var}/r/{run_folder(run)}/s/")}
                except NotFound:
                    complete = False
                    break
                if not want <= have:
                    complete = False
                    break
            if complete:
                out.append(run)
        return out

    # -- downloads -----------------------------------------------------------------------------------

    def _download(self, url: str) -> tuple[bytes, datetime]:
        content = self.session.get_bytes(url, max_bytes=MAX_FILE_BYTES)
        return content, datetime.now(timezone.utc)

    def _message(self, url: str, *, run: datetime, lead_h: int, var: str) -> tuple[GribMessage, datetime]:
        content, when = self._download(url)
        msgs = read_messages(content, _KEYS)
        if len(msgs) != 1:
            raise FieldMismatch(f"{url}: {len(msgs)} messages, expected 1")
        msg = msgs[0]
        check_message(msg.keys, run=run, lead_h=lead_h, short_names=SHORT_NAMES.get(var, ()), what=url)
        self.record(url=url, sha256=msg.sha256, nbytes=msg.nbytes, retrieved_at=when.isoformat(),
                    grib={k: msg.keys.get(k) for k in ("shortName", "units", "dataDate", "dataTime", "stepRange",
                                                        "numberOfValues", "numberOfGridUsed", "uuidOfHGrid")})
        return msg, when

    def _icon_grid(self, uuid: str, number: int, size: int, run: datetime) -> IconGrid:
        """The grid with this UUID: from memory, or from DATA/grids/icon_invariants/<uuid>/ (CLAT, CLON,
        HSURF GRIB files and the exact centres), downloading what is missing: the GRIB files from the ICON
        tree (this run first, then the newest runs listed), the exact centres from GRID_FILE_URLS."""
        folder = self.paths.grids / "icon_invariants" / uuid
        mem_key = (str(folder), uuid)
        with _GRIDS_LOCK:
            g = _GRIDS.get(mem_key)
        if g is not None and g.size == size and g.number == number:
            return g
        if uuid != KNOWN_GRID_UUID or number != KNOWN_GRID_NUMBER:
            log.warning("%s: grid %s/%s differs from the one probed on 20 Dec 2026 (%s/%s); re-mapping",
                        self.model_id, number, uuid, KNOWN_GRID_NUMBER, KNOWN_GRID_UUID)
        g = IconGrid(uuid=uuid, number=number, size=size, folder=folder)
        for name in ("CLAT", "CLON", "HSURF"):
            path = folder / f"{name}.grib2"
            if path.exists():
                continue
            _write_atomic(path, self._invariant_bytes(name, g, run))
        if not g.exact_path.exists() and number in GRID_FILE_URLS:
            try:
                self._fetch_exact_centres(g, GRID_FILE_URLS[number])
            except (HttpError, ValueError) as exc:
                log.warning("%s: exact cell centres not available (%s); using GRIB CLAT/CLON (16-bit)",
                            self.model_id, exc)
        g.coords = "exact" if g.exact_path.exists() else "grib16"
        if g.coords == "exact":
            with _GRIDS_LOCK:
                _GRIDS[mem_key] = g
        return g

    def _fetch_exact_centres(self, g: IconGrid, url: str) -> None:
        """Read clon and clat (float64 radians) from the NetCDF-3 grid file by byte ranges, check the UUID,
        grid number, size and agreement with GRIB CLAT/CLON, and save them in degrees."""
        header: Nc3Header | None = None
        for nbytes in NC_HEADER_BYTES:
            head = self.session.get_bytes(url, byte_range=(0, nbytes - 1), max_bytes=nbytes)
            try:
                header = parse_netcdf3_header(head)
                break
            except IncompleteHeader:
                continue
        if header is None:
            raise ValueError(f"{url}: NetCDF header longer than {NC_HEADER_BYTES[-1]} bytes")
        file_uuid = str(header.attrs.get("uuidOfHGrid", "")).replace("-", "").strip().lower()
        file_number = header.attrs.get("number_of_grid_used", (None,))[0]
        if file_uuid != g.uuid or file_number != g.number:
            raise ValueError(f"{url}: grid {file_number}/{file_uuid}, expected {g.number}/{g.uuid}")
        arrays: dict[str, np.ndarray] = {}
        for name in ("clat", "clon"):
            var = header.variables.get(name)
            if var is None or var.nc_type != 6 or [d[1] for d in var.dims] != [g.size]:
                raise ValueError(f"{url}: {name} is not a float64 array of {g.size} cells")
            if str(var.attrs.get("units", "")).strip() not in ("radian", "radians"):
                raise ValueError(f"{url}: {name} units {var.attrs.get('units')!r}")
            rng = (var.begin, var.begin + 8 * g.size - 1)
            raw = self.session.get_bytes(url, byte_range=rng, max_bytes=8 * g.size)
            if len(raw) != 8 * g.size:
                raise ValueError(f"{url}: {name} has {len(raw)} bytes, expected {8 * g.size}")
            arrays[name] = np.degrees(np.frombuffer(raw, dtype=">f8").astype("float64"))
            self.record(url=url, byte_range=list(rng), sha256=hashlib.sha256(raw).hexdigest(), nbytes=len(raw),
                        retrieved_at=datetime.now(timezone.utc).isoformat(), netcdf={"variable": name})
        grib_lat = _decode_invariant(g.folder / "CLAT.grib2", g)
        grib_lon = _decode_invariant(g.folder / "CLON.grib2", g)
        worst = check_exact_against_grib(arrays["clat"], arrays["clon"], grib_lat, grib_lon)
        log.info("%s: exact cell centres read; largest difference to GRIB CLAT/CLON %.5f deg", self.model_id, worst)
        g.folder.mkdir(parents=True, exist_ok=True)
        tmp = g.folder / f".{EXACT_FILE}.{os.getpid()}.tmp.npz"
        np.savez(tmp, clat_deg=arrays["clat"], clon_deg=arrays["clon"], uuid=np.array(g.uuid), source=np.array(url))
        os.replace(tmp, g.exact_path)

    def _invariant_bytes(self, name: str, g: IconGrid, run: datetime) -> bytes:
        tried: list[str] = []
        candidates = [run]
        try:
            listed = sorted((r for r in (parse_run_folder(n) for n in self._list(
                f"{BASE_URL}/{INVARIANT_FEED}/p/{name}/r/")) if r is not None), reverse=True)
            candidates += [r for r in listed if r != run]
        except NotFound:
            pass
        for r in candidates:
            url = file_url(INVARIANT_FEED, name, r, 0)
            try:
                content, when = self._download(url)
            except NotFound:
                tried.append(url)
                continue
            msg = read_messages(content, _KEYS, decode=False)[0]
            if msg.keys.get("shortName") not in SHORT_NAMES[name]:
                raise FieldMismatch(f"{url}: shortName {msg.keys.get('shortName')!r}")
            try:
                _check_grid(msg.keys, g.uuid, g.number, g.size, url)
            except FieldMismatch as exc:
                log.warning("%s", exc)
                tried.append(url)
                continue
            self.record(url=url, sha256=msg.sha256, nbytes=msg.nbytes, retrieved_at=when.isoformat(),
                        grib={k: msg.keys.get(k) for k in ("shortName", "units", "numberOfValues",
                                                            "numberOfGridUsed", "uuidOfHGrid")})
            return content
        raise NotFound(f"no {name} for grid {g.uuid} on {INVARIANT_FEED} (tried {len(tried)} runs)",
                       url=f"{BASE_URL}/{INVARIANT_FEED}/p/{name}/r/")

    def _lookup(self, g: IconGrid, stations: pd.DataFrame) -> PointLookup:
        return point_lookup(g.key, g.size, stations, lambda lat, lon: g.grid().nearest(lat, lon),
                            cache_dir=self.paths.grids / self.model_id)

    # -- the run -------------------------------------------------------------------------------------

    def fetch_rain(self, run: datetime, stations: pd.DataFrame) -> pd.DataFrame:
        """24 h rain windows of one run (mlb.fc.rain): TOT_PREC at each window's start and end step."""
        from mlb.fc import rain

        run = run.astimezone(timezone.utc)
        ends = rain.window_leads(self.model_id, run.hour)
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        totals: dict[int, np.ndarray] = {}
        srcs: dict[int, str] = {}
        grid: IconGrid | None = None
        lookup: PointLookup | None = None
        for step in rain.boundary_steps(ends):
            url = file_url(self.feed, RAIN_VAR, run, step)
            msg, _ = self._message(url, run=run, lead_h=step, var=RAIN_VAR)
            keys = msg.keys
            rain.check_accumulation(keys, start=0, end=step, what=url)
            uuid, number, size = (str(keys.get("uuidOfHGrid")), int(keys.get("numberOfGridUsed") or -1),
                                  int(keys.get("numberOfValues") or -1))
            if grid is None or (grid.uuid, grid.number, grid.size) != (uuid, number, size):
                if keys.get("gridType") != "unstructured_grid":
                    raise FieldMismatch(f"{url}: gridType {keys.get('gridType')!r}")
                grid = self._icon_grid(uuid, number, size, run)
                lookup = self._lookup(grid, st)
            assert lookup is not None and msg.values is not None
            totals[step] = to_archive_units("precip", lookup.values(msg.values), str(keys.get("units")))
            srcs[step] = url
        return rain.rain_rows(self.model_id, run, lookup, rain.windows_from_totals(totals, ends),
                              {e: srcs[e] for e in ends})

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = run.astimezone(timezone.utc)
        leads = tuple(self.leads_for(run) if leads is None else leads)
        frames: list[pd.DataFrame] = []
        n_ok = n_missing = 0
        grid: IconGrid | None = None
        lookup: PointLookup | None = None
        elev: np.ndarray | None = None
        for lead in leads:
            values: dict[str, np.ndarray] = {}
            urls: dict[str, str] = {}
            when: dict[str, datetime] = {}
            for fid in self.fields:
                var = self.spec.native[fid]
                url = file_url(self.feed, var, run, lead)
                try:
                    msg, when[fid] = self._message(url, run=run, lead_h=lead, var=var)
                except NotFound:
                    n_missing += 1
                    log.warning("%s %s +%dh %s: not found", self.model_id, run_folder(run), lead, var)
                    continue
                n_ok += 1
                keys = msg.keys
                uuid, number, size = (str(keys.get("uuidOfHGrid")), int(keys.get("numberOfGridUsed") or -1),
                                      int(keys.get("numberOfValues") or -1))
                if grid is None or (grid.uuid, grid.number, grid.size) != (uuid, number, size):
                    if keys.get("gridType") != "unstructured_grid":
                        raise FieldMismatch(f"{url}: gridType {keys.get('gridType')!r}")
                    grid = self._icon_grid(uuid, number, size, run)
                    lookup = self._lookup(grid, stations)
                    elev = (lookup.values(grid.hsurf()) if self.spec.orography is not None else None)
                assert lookup is not None and msg.values is not None
                values[fid] = to_archive_units(fid, lookup.values(msg.values), str(keys.get("units")))
                urls[fid] = url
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
            raise NotFound(f"{self.model_id} run {run_folder(run)} not on {BASE_URL}/{self.feed}",
                           url=file_url(self.feed, self.spec.native[self.fields[0]], run, leads[0] if leads else 0))
        if not frames:
            return _empty_fc()
        return pd.concat(frames, ignore_index=True)


def _empty_fc() -> pd.DataFrame:
    return schema.empty_frame(schema.FC)


def make_fetcher(model_id: str, **kwargs: Any) -> Fetcher:
    """Fetcher for 'icon' or 'aicon' (kwargs: session, data_dir)."""
    return DwdFetcher(model_id, **kwargs)
