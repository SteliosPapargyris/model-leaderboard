"""The fetcher contract shared by every model fetcher, plus unit helpers and the run store.

A fetcher module (config.ModelSpec.fetcher_module: mlb.fc.ecmwf, mlb.fc.gfs, mlb.fc.aigfs, mlb.fc.dwd,
mlb.fc.eccc, mlb.fc.cira) defines::

    def make_fetcher(model_id: str, **kwargs) -> Fetcher

returning a subclass of :class:`Fetcher` that implements ``available_runs`` and ``fetch_run``.
``kwargs`` may hold ``session`` (a PoliteSession) and ``data_dir``; pass them to Fetcher.__init__.
Fetchers never write files themselves: :func:`fetch_and_store` validates their rows, writes
``DATA/fc/<model>/<YYYYMMDDHH>.parquet`` atomically and the provenance sidecar next to it.

Rules for fetch_run rows (schema.FC): nearest native grid cell (WMO [method-4]); archive units (degC,
hPa, m/s); wind speed from u and v at the cell; dewpoint from the model's own fields only (AICON: from
T and RH, dossier 3.5); no height correction (the scorer applies it); cell_elev_m from the model's own
orography or null; one row per (lead_h, station_id, variable).
"""

from __future__ import annotations

import abc
import hashlib
import importlib
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import config, io, schema
from mlb.util.grid import NearestResult, RegularGrid, UnstructuredGrid, points_key
from mlb.util.http import NotFound, PoliteSession

log = logging.getLogger("mlb.fc")

# --------------------------------------------------------------------------------------------------
# Units and derived quantities
# --------------------------------------------------------------------------------------------------

#: 0 degC in kelvin (definition of the Celsius scale).
ZERO_C_IN_K = 273.15
#: Standard gravity, m s-2, used to turn surface geopotential into height (the CGPM standard value).
G0 = 9.80665
#: Magnus coefficients over liquid water, WMO-No. 8 (CIMO Guide) Annex 4.B, formula 4.B.1:
#: e_w(t) = 6.112 exp(17.62 t / (243.12 + t)) hPa, t in degC, stated for -45 to 60 degC. Read on
#: 18 Dec 2026 in the 2018 preliminary edition, Part I chapter 4 (old.wmo.int/.../8_I_4_en_MR_clean.pdf).
MAGNUS_A = 17.62
MAGNUS_B = 243.12
MAGNUS_E0_HPA = 6.112


def k_to_c(x: Any) -> Any:
    """Kelvin to degrees Celsius."""
    return np.asarray(x, dtype="float64") - ZERO_C_IN_K


def pa_to_hpa(x: Any) -> Any:
    """Pascal to hectopascal."""
    return np.asarray(x, dtype="float64") / 100.0


def wind_speed(u: Any, v: Any) -> np.ndarray:
    """Speed from the u and v components, same unit as the inputs."""
    return np.hypot(np.asarray(u, dtype="float64"), np.asarray(v, dtype="float64"))


def saturation_vapour_pressure_hpa(t_c: Any) -> np.ndarray:
    """e_w(t) over water, WMO-No. 8 Annex 4.B formula 4.B.1 (see MAGNUS_*)."""
    t = np.asarray(t_c, dtype="float64")
    return MAGNUS_E0_HPA * np.exp(MAGNUS_A * t / (MAGNUS_B + t))


def dewpoint_from_rh(t_c: Any, rh_pct: Any) -> np.ndarray:
    """Dewpoint (degC) from temperature (degC) and relative humidity over water (%).

    Derived here from formula 4.B.1 (the annex's own dewpoint formula 4.B.6 was located in the PDF but
    its equation did not survive text extraction, so it is not quoted): relative humidity over water
    gives the vapour pressure e' = U/100 * f(p) * e_w(t), and the dewpoint is where
    f(p) * e_w(td) = e', so f(p) cancels and a td / (b + td) = g with g = ln(U/100) + a t / (b + t);
    hence td = b g / (a - g), a = 17.62, b = 243.12 degC. RH above 100% is clipped to 100% (td = t);
    RH at or below 0 gives NaN. Outside -45 to 60 degC the annex does not vouch for the fit.
    Known answer: t = 20 degC, U = 50% gives td = 9.2552 degC (tests/test_fc_base.py).
    """
    t = np.asarray(t_c, dtype="float64")
    rh = np.asarray(rh_pct, dtype="float64")
    rh = np.where(rh > 100.0, 100.0, rh)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.log(np.where(rh > 0, rh, np.nan) / 100.0) + MAGNUS_A * t / (MAGNUS_B + t)
        return MAGNUS_B * g / (MAGNUS_A - g)


def geopotential_to_m(z: Any) -> np.ndarray:
    """Surface geopotential (m2 s-2) to height (m): z / G0."""
    return np.asarray(z, dtype="float64") / G0


#: Unit strings accepted by to_archive_units, per kind of field. 'K' and 'm**2 s**-2' were seen in
#: messages decoded on 18 Dec 2026; the other spellings are accepted forms. Anything else raises, so a
#: fetcher meets a new unit loudly instead of storing wrong numbers.
_UNITS: Mapping[str, Mapping[str, Callable[[Any], Any]]] = {
    "temperature": {"K": k_to_c, "C": np.asarray, "degC": np.asarray, "deg C": np.asarray, "°C": np.asarray},
    "pressure": {"Pa": pa_to_hpa, "hPa": np.asarray},
    "speed": {"m s**-1": np.asarray, "m/s": np.asarray, "m s-1": np.asarray},
    # precipitation: IFS 'tp' and CIRA 'apcp' in m, the others in kg m**-2 = mm (probed 22 Dec 2026)
    "precip": {"m": lambda v: np.asarray(v, dtype="float64") * 1000.0, "kg m**-2": np.asarray,
               "kg m-2": np.asarray, "mm": np.asarray},
    "humidity": {"%": np.asarray},
    "height": {"m**2 s**-2": geopotential_to_m, "m2 s-2": geopotential_to_m, "m": np.asarray, "gpm": np.asarray},
}
_KIND_OF = {"t2m": "temperature", "td2m": "temperature", "mslp": "pressure", "u10": "speed", "v10": "speed",
            "wspd10": "speed", "rh2m": "humidity", "orog": "height", "precip": "precip"}


def to_archive_units(field_id: str, values: Any, units: str) -> np.ndarray:
    """Convert a decoded field (our field id, e.g. 't2m', 'mslp', 'orog') to archive units."""
    kind = _KIND_OF.get(field_id)
    if kind is None:
        raise ValueError(f"no unit rule for field {field_id!r}")
    conv = _UNITS[kind].get(str(units).strip())
    if conv is None:
        raise ValueError(f"unexpected unit {units!r} for {field_id!r}; known: {sorted(_UNITS[kind])}")
    return np.asarray(conv(values), dtype="float64")


# --------------------------------------------------------------------------------------------------
# Station lookups
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PointLookup:
    """Nearest cells of a station set on one model grid."""

    grid_key: str
    grid_size: int
    station_ids: np.ndarray
    nearest: NearestResult

    @property
    def cell_lat(self) -> np.ndarray:
        return self.nearest.cell_lat

    @property
    def cell_lon(self) -> np.ndarray:
        return self.nearest.cell_lon

    @property
    def inside(self) -> np.ndarray:
        return self.nearest.inside

    def values(self, field: np.ndarray) -> np.ndarray:
        """Station values of a flat decoded field (NaN off the grid)."""
        flat = np.asarray(field).reshape(-1)
        if flat.size != self.grid_size:
            raise ValueError(f"field has {flat.size} values, grid {self.grid_key} has {self.grid_size}")
        return self.nearest.take(flat)


_LOOKUPS: dict[tuple[str, str], PointLookup] = {}
_LOOKUP_LOCK = threading.Lock()


def point_lookup(grid_key: str, grid_size: int, stations: pd.DataFrame,
                 build: Callable[[np.ndarray, np.ndarray], NearestResult], *,
                 cache_dir: Path | None = None) -> PointLookup:
    """Nearest cells of ``stations`` (columns station_id, lat, lon) on a grid, computed once by
    ``build(lat, lon)`` and cached in memory, and on disk under ``cache_dir`` when given
    (``<sha1(grid_key)[:16]>_<points_key>.npz``). ``build`` is only called on a cache miss, so an ICON
    fetcher can load CLAT and CLON lazily inside it."""
    lat = stations["lat"].to_numpy(dtype="float64")
    lon = stations["lon"].to_numpy(dtype="float64")
    ids = stations["station_id"].to_numpy(dtype=object)
    pkey = points_key(lat, lon) + hashlib.sha1("\n".join(map(str, ids)).encode()).hexdigest()[:8]
    mem_key = (grid_key, pkey)
    with _LOOKUP_LOCK:
        hit = _LOOKUPS.get(mem_key)
    if hit is not None:
        return hit
    disk = None
    if cache_dir is not None:
        disk = Path(cache_dir) / f"{hashlib.sha1(grid_key.encode()).hexdigest()[:16]}_{pkey}.npz"
        if disk.exists():
            with np.load(disk, allow_pickle=False) as z:
                if str(z["grid_key"]) == grid_key and int(z["grid_size"]) == grid_size:
                    nearest = NearestResult(z["index"], z["cell_lat"], z["cell_lon"], z["distance_km"])
                    lookup = PointLookup(grid_key, grid_size, ids, nearest)
                    with _LOOKUP_LOCK:
                        _LOOKUPS[mem_key] = lookup
                    return lookup
    nearest = build(lat, lon)
    if nearest.index.shape != ids.shape:
        raise ValueError("lookup builder returned the wrong number of points")
    if np.any(nearest.index >= grid_size):
        raise ValueError("lookup builder returned indices outside the grid")
    lookup = PointLookup(grid_key, grid_size, ids, nearest)
    if disk is not None:
        disk.parent.mkdir(parents=True, exist_ok=True)
        tmp = disk.with_suffix(".tmp.npz")
        np.savez(tmp, grid_key=np.array(grid_key), grid_size=np.array(grid_size), index=nearest.index,
                 cell_lat=nearest.cell_lat, cell_lon=nearest.cell_lon, distance_km=nearest.distance_km)
        tmp.replace(disk)
    with _LOOKUP_LOCK:
        _LOOKUPS[mem_key] = lookup
    return lookup


def grid_lookup(grid: RegularGrid | UnstructuredGrid, stations: pd.DataFrame, *,
                cache_dir: Path | None = None) -> PointLookup:
    """point_lookup for a grid object with ``key``, ``size`` and ``nearest``."""
    return point_lookup(grid.key, grid.size, stations, grid.nearest, cache_dir=cache_dir)


def clear_lookup_cache() -> None:
    with _LOOKUP_LOCK:
        _LOOKUPS.clear()


# --------------------------------------------------------------------------------------------------
# Building FC rows
# --------------------------------------------------------------------------------------------------


def _utc(when: datetime) -> datetime:
    if when.tzinfo is None:
        raise ValueError(f"naive datetime {when!r}; use timezone-aware UTC")
    return when.astimezone(timezone.utc)


def fc_rows_from_points(point_values: Any, lookup: PointLookup, *, model: str, run: datetime, lead_h: int,
                        variable: str, source_url: str, model_version: str | None = None,
                        accum_h: float | None = None, cell_elev_m: Any = None,
                        retrieved_at: datetime | None = None) -> pd.DataFrame:
    """FC rows from values already taken at the lookup's stations (archive units).

    Rows whose value is NaN (station off the grid, or missing in the field) are dropped.
    ``cell_elev_m``: per-station cell heights (lookup.values(orography)) or None for null.
    """
    spec = config.get_model(model)
    if variable not in config.VARIABLES:
        raise ValueError(f"unknown variable {variable!r}")
    vals = np.asarray(point_values, dtype="float64").reshape(-1)
    n = lookup.station_ids.size
    if vals.size != n:
        raise ValueError(f"{vals.size} values for {n} stations")
    elev = (np.full(n, np.nan) if cell_elev_m is None
            else np.asarray(cell_elev_m, dtype="float64").reshape(-1))
    if elev.size != n:
        raise ValueError("cell_elev_m must have one value per station")
    keep = lookup.inside & np.isfinite(vals)
    run = _utc(run)
    k = int(keep.sum())
    return pd.DataFrame({
        "model": [model] * k,
        "model_version": [model_version if model_version is not None else (spec.version or None)] * k,
        "run_init": pd.Series([pd.Timestamp(run)] * k, dtype="datetime64[s, UTC]"),
        "lead_h": np.full(k, int(lead_h), dtype="int16"),
        "valid_time": pd.Series([pd.Timestamp(run + timedelta(hours=int(lead_h)))] * k, dtype="datetime64[s, UTC]"),
        "station_id": lookup.station_ids[keep].astype(str),
        "variable": [variable] * k,
        "value": vals[keep],
        "accum_h": np.full(k, np.nan if accum_h is None else float(accum_h)),
        "cell_lat": lookup.cell_lat[keep],
        "cell_lon": lookup.cell_lon[keep],
        "cell_elev_m": elev[keep],
        "source_url": [source_url] * k,
        "retrieved_at": pd.Series([pd.Timestamp(_utc(retrieved_at or datetime.now(timezone.utc))).floor("s")] * k,
                                  dtype="datetime64[s, UTC]"),
    })


def fc_rows(field: np.ndarray, lookup: PointLookup, **kwargs: Any) -> pd.DataFrame:
    """FC rows from one whole decoded field (flat, archive units) and a lookup; kwargs as in
    fc_rows_from_points (model, run, lead_h, variable, source_url, model_version, accum_h,
    cell_elev_m, retrieved_at)."""
    return fc_rows_from_points(lookup.values(field), lookup, **kwargs)


# --------------------------------------------------------------------------------------------------
# The fetcher interface
# --------------------------------------------------------------------------------------------------


class ContractError(ValueError):
    """A fetcher returned rows that break the FC contract."""


class IncompleteRun(RuntimeError):
    """Some expected (lead, variable) cells are missing; nothing was written."""


class Fetcher(abc.ABC):
    """One model's fetcher. Subclass it in the module named by ModelSpec.fetcher_module."""

    def __init__(self, model_id: str, *, session: PoliteSession | None = None,
                 data_dir: Path | None = None) -> None:
        self.model_id = model_id
        self.spec = config.get_model(model_id)
        self.session = session if session is not None else PoliteSession()
        self.data_dir = data_dir
        self.paths = config.data_paths(data_dir)
        #: Provenance of the last fetch_run: dicts with at least url and sha256, plus byte_range
        #: [start, end] and grib keys where they apply. fetch_and_store writes them to the sidecar.
        self.provenance_records: list[dict[str, Any]] = []

    @abc.abstractmethod
    def available_runs(self, since: datetime) -> list[datetime]:
        """Run times (aware UTC) at or after ``since``, with run hours in spec.scored_cycles(), whose
        files for every lead in leads_for(run) can be fetched now from any source this fetcher knows
        (live feed or archive mirror); oldest first. Keep it cheap: one listing per source and call."""

    @abc.abstractmethod
    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        """FC rows (schema.FC columns) of ``run`` at ``stations`` (schema.STATIONS rows) for ``leads``
        (None: leads_for(run)), one row per (lead_h, station_id, variable) for every variable in
        spec.variables. Do not write files. Raise http.NotFound when the run is not (or no longer)
        published. Append provenance dicts to self.provenance_records."""

    # helpers ---------------------------------------------------------------------------------------

    def leads_for(self, run: datetime, max_lead: int | None = None) -> tuple[int, ...]:
        """config.LEADS this run has (spec.max_lead_h of its cycle), cut at ``max_lead``."""
        leads = self.spec.leads_for(_utc(run).hour)
        return tuple(lead for lead in leads if max_lead is None or lead <= max_lead)

    def lookup(self, grid: RegularGrid | UnstructuredGrid, stations: pd.DataFrame) -> PointLookup:
        """Cached nearest-cell lookup on ``grid`` (disk cache under DATA/grids/<model>)."""
        return grid_lookup(grid, stations, cache_dir=self.paths.grids / self.model_id)

    def record(self, **fields: Any) -> None:
        """Add one provenance record (e.g. url=, byte_range=[a, b], sha256=, grib={...})."""
        self.provenance_records.append(fields)


def make_fetcher(model_id: str, **kwargs: Any) -> Fetcher:
    """Import ModelSpec.fetcher_module and call its make_fetcher(model_id, **kwargs).

    Raises NotImplementedError naming the module (and so its owner) while it is not written yet.
    """
    spec = config.get_model(model_id)
    name = spec.fetcher_module
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            raise NotImplementedError(
                f"{name} is not written yet: the fetcher module for {spec.producer} ({model_id}) owns it; "
                f"it must define make_fetcher(model_id: str, **kwargs) -> mlb.fc.base.Fetcher") from exc
        raise
    factory = getattr(module, "make_fetcher", None)
    if factory is None:
        raise NotImplementedError(f"{name} has no make_fetcher(model_id, **kwargs)")
    fetcher = factory(model_id, **kwargs)
    if not isinstance(fetcher, Fetcher) or fetcher.model_id != model_id:
        raise TypeError(f"{name}.make_fetcher({model_id!r}) did not return a Fetcher for that model")
    return fetcher


def missing_cells(df: pd.DataFrame, model_id: str, leads: Iterable[int]) -> list[tuple[int, str]]:
    """(lead_h, variable) pairs of a run with no row at all."""
    spec = config.get_model(model_id)
    have = set(zip(df["lead_h"].astype(int), df["variable"])) if len(df) else set()
    return [(lead, var) for lead in leads for var in spec.variables if (lead, var) not in have]


def check_rows(df: pd.DataFrame, model_id: str, run: datetime, leads: Sequence[int]) -> None:
    """Contract checks on fetch_run output beyond the schema (raises ContractError)."""
    spec = config.get_model(model_id)
    if not len(df):
        return
    if set(df["model"].unique()) != {model_id}:
        raise ContractError(f"rows for other models: {sorted(set(df['model']) - {model_id})}")
    runs = schema.as_utc(df["run_init"], "run_init")
    if (runs != pd.Timestamp(_utc(run))).any():
        raise ContractError("rows for another run_init")
    extra_leads = set(df["lead_h"].astype(int)) - set(leads)
    if extra_leads:
        raise ContractError(f"leads not asked for: {sorted(extra_leads)}")
    extra_vars = set(df["variable"]) - set(spec.variables)
    if extra_vars:
        raise ContractError(f"variables this model does not join: {sorted(extra_vars)}")


def fetch_and_store(model_id: str, run: datetime | None = None, *, max_lead: int | None = None,
                    force: bool = False, allow_partial: bool = False, data_dir: Path | None = None,
                    fetcher: Fetcher | None = None, stations: pd.DataFrame | None = None) -> Path | None:
    """Fetch one run of one model and write DATA/fc/<model>/<YYYYMMDDHH>.parquet (+ .prov.json).

    ``run`` None means the newest run from available_runs(now - 2 days). Returns None, before any
    download, when the file exists and ``force`` is False (or no run is available). Raises
    IncompleteRun when (lead, variable) cells are missing, unless ``allow_partial``.
    """
    stations = stations if stations is not None else io.read_stations(data_dir)
    if not len(stations):
        raise RuntimeError("no stations yet: run `python -m mlb stations` first")
    fetcher = fetcher if fetcher is not None else make_fetcher(model_id, data_dir=data_dir)
    if run is None:
        runs = fetcher.available_runs(datetime.now(timezone.utc) - timedelta(days=2))
        if not runs:
            log.info("%s: no run available", model_id)
            return None
        run = runs[-1]
    run = _utc(run)
    if run.hour not in fetcher.spec.cycles:
        raise ValueError(f"{model_id} has no {run:%H} UTC run (cycles {fetcher.spec.cycles})")
    if io.fc_exists(model_id, run, data_dir) and not force:
        log.info("%s %s: already stored", model_id, io.run_tag(run))
        return None
    leads = fetcher.leads_for(run, max_lead)
    fetcher.provenance_records = []
    df = fetcher.fetch_run(run, stations, leads)
    check_rows(df, model_id, run, leads)
    missing = missing_cells(df, model_id, leads)
    if missing and not allow_partial:
        raise IncompleteRun(f"{model_id} {io.run_tag(run)}: {len(missing)} (lead, variable) cells missing, "
                            f"first {missing[:5]}")
    if not len(df):
        raise IncompleteRun(f"{model_id} {io.run_tag(run)}: no rows")
    path = io.write_fc(df, force=force, data_dir=data_dir)
    if path is not None and fetcher.provenance_records:
        io.write_provenance(model_id, run, fetcher.provenance_records, data_dir)
    log.info("%s %s: %d rows -> %s", model_id, io.run_tag(run), len(df), path)
    return path


def backfill(model_ids: Sequence[str], start: datetime, end: datetime, *, force: bool = False,
             allow_partial: bool = True, data_dir: Path | None = None, max_lead: int | None = None,
             max_runs: int | None = None) -> list[Path]:
    """Fetch every available run with start <= run_init <= end and an hour in config.RUN_HOURS, oldest
    first, for each model. Existing files are skipped unless ``force``. A run that is gone (NotFound)
    or incomplete without allow_partial is logged and skipped. ``max_lead`` cuts the leads (a short
    test); ``max_runs`` keeps only the newest that many runs per model (slow feeds on a test machine).
    A model whose fetcher fails is logged and skipped, so one feed cannot stop the others."""
    start, end = _utc(start), _utc(end)
    stations = io.read_stations(data_dir)
    written: list[Path] = []
    for model_id in model_ids:
        try:
            fetcher = make_fetcher(model_id, data_dir=data_dir)
            runs = [r for r in fetcher.available_runs(start) if r <= end and r.hour in config.RUN_HOURS]
        except Exception:  # noqa: BLE001 - one broken feed must not stop the others
            log.exception("%s: listing runs failed", model_id)
            continue
        if max_runs is not None:
            runs = runs[-max_runs:] if max_runs > 0 else []
        log.info("%s: runs to fetch %s", model_id, [io.run_tag(r) for r in runs])
        for run in runs:
            try:
                path = fetch_and_store(model_id, run, max_lead=max_lead, force=force,
                                       allow_partial=allow_partial, data_dir=data_dir, fetcher=fetcher,
                                       stations=stations)
            except (NotFound, IncompleteRun) as exc:
                log.warning("%s %s skipped: %s", model_id, io.run_tag(run), exc)
                continue
            except Exception:  # noqa: BLE001
                log.exception("%s %s failed", model_id, io.run_tag(run))
                continue
            if path is not None:
                written.append(path)
    return written


def fetch_due(model_ids: Sequence[str] | None = None, *, lookback_h: float = 48.0,
              data_dir: Path | None = None, max_lead: int | None = None) -> list[Path]:
    """One pass of the model clock (dossier 5.6): for each model, fetch every available run of the last
    ``lookback_h`` hours (run hours in config.RUN_HOURS) that is not stored yet. A model whose fetcher
    module is missing or failing is logged and skipped, so one feed cannot stop the others.
    ``max_lead`` cuts the leads (short tests); a run stored that way is not fetched again later."""
    since = datetime.now(timezone.utc) - timedelta(hours=lookback_h)
    stations = io.read_stations(data_dir)
    written: list[Path] = []
    for model_id in (model_ids or config.MODEL_IDS):
        try:
            fetcher = make_fetcher(model_id, data_dir=data_dir)
            for run in fetcher.available_runs(since):
                if run.hour not in config.RUN_HOURS or io.fc_exists(model_id, run, data_dir):
                    continue
                path = fetch_and_store(model_id, run, max_lead=max_lead, data_dir=data_dir, fetcher=fetcher,
                                       stations=stations)
                if path is not None:
                    written.append(path)
        except NotImplementedError as exc:
            log.warning("%s: %s", model_id, exc)
        except Exception:  # noqa: BLE001 - one broken feed must not stop the others
            log.exception("%s: fetch failed", model_id)
    return written
