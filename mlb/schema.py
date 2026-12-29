"""Data contracts: Parquet schemas (with a doc string on every column), flag bits, the JSON export
contract, and helpers to round and validate.

Tables (all times timezone-aware UTC, archive units from config.VARIABLES):

- STATIONS    one row per station the boards may use (written by the stations module)
- OBS         observations, long format, one file per UTC day of obs_time (observations module)
- FC          forecasts at stations, long format, one file per model run (fetcher modules)
- PAIRS       matched forecast-observation cases with QC flags, one file per run time (scoring module)
- DAILY_SUMS  sufficient statistics per run, model, variable, region and lead (scoring module)

Values in OBS, FC and PAIRS are rounded to 0.1 before writing (dossier 5.9: 2.00-2.07 B a row
rounded against 7.26 B raw float32 [landscape-34]); ``to_table`` does it for every column whose field
metadata carries ``round: 0.1``. Stored as float32, so read values back through ``round01`` before
showing them.

Change a schema only here first: seven modules read and write these.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping, NotRequired, TypedDict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from mlb import config

SCHEMA_VERSION = 1

UTC_TS = pa.timestamp("s", tz="UTC")

#: SYNOP ids: "S:" + 5-digit WMO block and station number, or "S:" + a WIGOS id for stations without
#: one; METAR ids: "M:" + 4-character ICAO id.
STATION_ID_PATTERN = r"^(S:(\d{5}|\d+-\d+-\d+-[A-Za-z0-9]{1,16})|M:[A-Z0-9]{4})$"


class SchemaError(ValueError):
    """A frame or JSON object does not meet its contract."""


def _f(name: str, type_: pa.DataType, nullable: bool, doc: str, *, allowed: Iterable[str] | None = None,
       unit: str | None = None, rounded: bool = False, pattern: str | None = None,
       lo: float | None = None, hi: float | None = None) -> pa.Field:
    meta: dict[str, str] = {"doc": doc}
    if allowed is not None:
        meta["allowed"] = json.dumps(sorted(set(allowed)))
    if unit is not None:
        meta["unit"] = unit
    if rounded:
        meta["round"] = "0.1"
    if pattern is not None:
        meta["pattern"] = pattern
    if lo is not None:
        meta["min"] = repr(float(lo))
    if hi is not None:
        meta["max"] = repr(float(hi))
    return pa.field(name, type_, nullable=nullable, metadata=meta)


_VARS = tuple(config.VARIABLES)
_PARAMS = tuple(config.PARAMS)
_MODELS = tuple(config.MODELS)
_REGIONS = tuple(config.REGIONS)

# --------------------------------------------------------------------------------------------------
# Flag bits
# --------------------------------------------------------------------------------------------------

#: OBS.flags bits (set by the observations module).
OBS_FLAGS: Mapping[str, int] = {
    "whole_degree": 1 << 0,     # T or Td reported in whole degrees C (METAR outside North America) [method-42]
    "corrected": 1 << 1,        # value from a corrected or amended report (COR, RRA, ...) [obs-17]
    "converted": 1 << 2,        # converted from another reported unit (kt, degF, inHg, ...)
    "derived": 1 << 3,          # computed from other reported quantities (e.g. Td from T and RH)
    "duplicate_resolved": 1 << 4,  # several differing reports for the same station and time; this one kept
    "source_suspect": 1 << 5,   # the source's own quality flag marks the value suspect
}

#: PAIRS.qc_flag bits (dossier 6.2 and 6.4). 0 means the case passes. QC is case-level: every model
#: row of one (station_id, run_init, lead_h, variable) case carries the same bits.
QC_FLAGS: Mapping[str, int] = {
    "range": 1 << 0,            # 6.4.1 outside physical limits [method-28]
    "supersaturation": 1 << 1,  # 6.4.2 Td > T: both dropped [method-28]
    "spike": 1 << 2,            # 6.4.3 3-hour jump or 24 h persistence [method-28]
    "gross": 1 << 3,            # 6.4.4 gross departure from the multi-model median [method-5]
    "blacklist": 1 << 4,        # 6.4.5 station on the rolling blacklist [method-6]
    "availability": 1 << 5,     # 6.4.6 station under 90% of its reports in the window [method-6]
    "height": 1 << 6,           # 6.2 any model cell 500 m or more from the station height (T, Td)
    "no_height": 1 << 7,        # station or cell height unknown where the board needs a height correction
    "obs_flagged": 1 << 8,      # observation flagged suspect by its source (OBS.flags source_suspect)
}
QC_OK = 0

# --------------------------------------------------------------------------------------------------
# Parquet schemas
# --------------------------------------------------------------------------------------------------

STATIONS = pa.schema([
    _f("station_id", pa.string(), False, "Station key: 'S:16716' for SYNOP, 'M:LGAV' for METAR.",
       pattern=STATION_ID_PATTERN),
    _f("wmo_id", pa.string(), True, "WMO block and station number, 5 digits as text (leading zeros kept).",
       pattern=r"^\d{5}$"),
    _f("icao", pa.string(), True, "ICAO location indicator, 4 characters.", pattern=r"^[A-Z0-9]{4}$"),
    _f("name", pa.string(), True, "Station name as given by the source."),
    _f("lat", pa.float64(), False, "Latitude, degrees north.", unit="deg", lo=-90, hi=90),
    _f("lon", pa.float64(), False, "Longitude, degrees east, in [-180, 180).", unit="deg", lo=-180, hi=180),
    _f("elev_m", pa.float32(), True, "Station height above mean sea level, metres; null if unknown.", unit="m"),
    _f("country", pa.string(), True, "ISO 3166-1 alpha-2 country code, upper case.", pattern=r"^[A-Z]{2}$"),
    _f("is_europe", pa.bool_(), False, "On the Europe tab (config.REGIONS['europe'].rule)."),
    _f("is_greece", pa.bool_(), False, "On the Greece tab (config.REGIONS['greece'].rule)."),
    _f("station_type", pa.string(), False,
       "BUFR 0 02 001 type of station: 0 automatic, 1 manned, 2 hybrid, 3 missing -> 'unknown' "
       "(codes.wmo.int/bufr4/codeflag/0-02-001, read 18 Dec 2026). METAR sites: 'unknown' unless known.",
       allowed=("automatic", "manned", "hybrid", "unknown")),
    _f("source", pa.string(), False,
       "Feed id(s) that supplied the metadata, ';'-joined, from config.OBS_SOURCES or a metadata source "
       "named in the station module."),
], metadata={"name": "stations", "key": "station_id", "version": str(SCHEMA_VERSION)})

OBS = pa.schema([
    _f("station_id", pa.string(), False, "Station key, as in STATIONS.", pattern=STATION_ID_PATTERN),
    _f("obs_time", UTC_TS, False,
       "Nominal time of the report, UTC (12:00 for a 12 UTC SYNOP, 12:50 for a METAR issued then)."),
    _f("variable", pa.string(), False, "Variable id from config.VARIABLES.", allowed=_VARS),
    _f("value", pa.float32(), False, "Value in config.VARIABLES[variable].unit, rounded to 0.1.", rounded=True),
    _f("period_h", pa.float32(), True,
       "Length in hours of the period ending at obs_time, for period variables (precip, gust10); "
       "null for instantaneous values."),
    _f("source", pa.string(), False, "Report type.", allowed=("SYNOP", "METAR")),
    _f("source_detail", pa.string(), False, "Feed id from config.OBS_SOURCES.", allowed=tuple(config.OBS_SOURCES)),
    _f("flags", pa.int32(), False, "Bitmask of schema.OBS_FLAGS; 0 when none apply."),
    _f("message_hash", pa.string(), False,
       "First 16 hex characters of the sha256 of the raw report (METAR text, or BUFR message bytes plus "
       "subset number); links rows of one report and finds repeats.", pattern=r"^[0-9a-f]{16}$"),
], metadata={"name": "obs", "key": "station_id,obs_time,variable,period_h", "version": str(SCHEMA_VERSION)})

FC = pa.schema([
    _f("model", pa.string(), False, "Model id from config.MODELS.", allowed=_MODELS),
    _f("model_version", pa.string(), True, "Version label from the source (GRIB keys or path), else ModelSpec.version."),
    _f("run_init", UTC_TS, False, "Run start time (analysis time), UTC."),
    _f("lead_h", pa.int16(), False, "Lead time in hours; valid_time = run_init + lead_h.", lo=0, hi=400),
    _f("valid_time", UTC_TS, False, "Valid time, UTC."),
    _f("station_id", pa.string(), False, "Station key, as in STATIONS.", pattern=STATION_ID_PATTERN),
    _f("variable", pa.string(), False, "Variable id from config.VARIABLES.", allowed=_VARS),
    _f("value", pa.float32(), False,
       "Forecast at the nearest native grid cell, archive unit, rounded to 0.1. Never height-corrected.",
       rounded=True),
    _f("accum_h", pa.float32(), True,
       "Length in hours of the window ending at valid_time for period variables (precip, gust10); null otherwise."),
    _f("cell_lat", pa.float32(), False, "Latitude of the grid cell centre used, degrees.", unit="deg", lo=-90, hi=90),
    _f("cell_lon", pa.float32(), False, "Longitude of the grid cell centre used, degrees in [-180, 180].",
       unit="deg", lo=-180, hi=180),
    _f("cell_elev_m", pa.float32(), True,
       "Model surface height of that cell, metres, from the model's own orography; null when the feed has "
       "none (the matcher then applies ModelSpec.orography_from).", unit="m", rounded=True),
    _f("source_url", pa.string(), False,
       "URL of the file the value came from, without tokens; for a byte-range read append "
       "'#bytes=<start>-<end>' (inclusive); several ranges are joined by commas ('#bytes=a-b,c-d', e.g. u "
       "then v for wind speed) and a range open at the file end is written 'a-'. Full provenance goes to "
       "fc/<model>/<run>.prov.json."),
    _f("retrieved_at", UTC_TS, False, "When the bytes were downloaded, UTC."),
], metadata={"name": "fc", "key": "model,run_init,lead_h,station_id,variable,accum_h", "version": str(SCHEMA_VERSION)})

PAIRS = pa.schema([
    _f("model", pa.string(), False, "Model id.", allowed=_MODELS),
    _f("run_init", UTC_TS, False, "Run start time, UTC."),
    _f("run_hour", pa.int8(), False, "Hour of run_init, 0 or 12 in phase 1.", lo=0, hi=23),
    _f("lead_h", pa.int16(), False, "Lead time, hours (config.LEADS).", lo=0, hi=400),
    _f("valid_time", UTC_TS, False, "run_init + lead_h, UTC."),
    _f("station_id", pa.string(), False, "Station key.", pattern=STATION_ID_PATTERN),
    _f("variable", pa.string(), False, "Board parameter id from config.PARAMS.", allowed=_PARAMS),
    _f("fc_raw", pa.float32(), False, "FC.value at the nearest cell, rounded to 0.1.", rounded=True),
    _f("fc_corr", pa.float32(), False,
       "fc_raw + lapse_rate * dz_m for T and Td when config.HEIGHT_CORRECTION is on and dz_m is known; "
       "else equal to fc_raw. Rounded to 0.1.", rounded=True),
    _f("obs", pa.float32(), False, "OBS.value of the chosen report, rounded to 0.1.", rounded=True),
    _f("obs_time", UTC_TS, False,
       "Time of the chosen report: nearest to valid_time within config.REPORT_WINDOW_MIN minutes."),
    _f("dz_m", pa.float32(), True,
       "Cell height minus station height, metres (z_model - z_station); null if either is unknown.",
       unit="m", rounded=True),
    _f("qc_flag", pa.int32(), False, "Bitmask of schema.QC_FLAGS; 0 = case passes every check."),
    _f("is_europe", pa.bool_(), False, "Copied from STATIONS."),
    _f("is_greece", pa.bool_(), False, "Copied from STATIONS."),
], metadata={"name": "pairs", "key": "model,run_init,lead_h,station_id,variable", "version": str(SCHEMA_VERSION)})

DAILY_SUMS = pa.schema([
    _f("date", pa.date32(), False,
       "Run date: the UTC calendar date of run_init. Windows count run dates (dossier 6.6)."),
    _f("run_hour", pa.int8(), False, "Hour of run_init.", lo=0, hi=23),
    _f("model", pa.string(), False, "Model id.", allowed=_MODELS),
    _f("variable", pa.string(), False, "Board parameter id.", allowed=_PARAMS),
    _f("region", pa.string(), False, "Region id from config.REGIONS.", allowed=_REGIONS),
    _f("lead_h", pa.int16(), False, "Lead time, hours.", lo=0, hi=400),
    _f("n", pa.int32(), False,
       "Cases in the homogenised sample (qc_flag == 0, every model of the run present): equal for every "
       "model of one (date, run_hour, variable, region, lead_h).", lo=0),
    _f("sum_e", pa.float64(), False, "Sum of e = f - o, where f = fc_corr (fc_raw if HEIGHT_CORRECTION is off)."),
    _f("sum_e2", pa.float64(), False, "Sum of e squared."),
    _f("sum_abs_e", pa.float64(), False, "Sum of |e|."),
    _f("sum_f", pa.float64(), False, "Sum of f."),
    _f("sum_f2", pa.float64(), False, "Sum of f squared."),
    _f("sum_o", pa.float64(), False, "Sum of o."),
    _f("sum_o2", pa.float64(), False, "Sum of o squared."),
    _f("sum_fo", pa.float64(), False, "Sum of f times o."),
    _f("n_large_err", pa.int32(), True,
       "Cases with |e| > config.PARAMS[variable].large_error; null when that threshold is None."),
    _f("n_close", pa.int32(), True,
       "Cases with |e| <= config.PARAMS[variable].close; null in rows scored before 24 Dec 2026."),
], metadata={"name": "daily_sums", "key": "date,run_hour,model,variable,region,lead_h",
             "version": str(SCHEMA_VERSION)})

SCHEMAS: Mapping[str, pa.Schema] = {
    "stations": STATIONS, "obs": OBS, "fc": FC, "pairs": PAIRS, "daily_sums": DAILY_SUMS}

#: Primary keys: io merges keep the newest row per key.
KEYS: Mapping[str, tuple[str, ...]] = {
    name: tuple(s.metadata[b"key"].decode().split(",")) for name, s in SCHEMAS.items()}


def schema_name(schema: pa.Schema) -> str:
    """The 'name' stored in a schema's metadata ('fc', 'obs', ...)."""
    meta = schema.metadata or {}
    return meta.get(b"name", b"?").decode()


def column_docs(schema: pa.Schema) -> dict[str, str]:
    """Column name -> doc string, for READMEs and the methodology page."""
    return {f.name: (f.metadata or {}).get(b"doc", b"").decode() for f in schema}


# --------------------------------------------------------------------------------------------------
# Rounding and validation
# --------------------------------------------------------------------------------------------------


def round01(x: Any) -> Any:
    """Round to one decimal, halves away from zero; NaN stays NaN; no -0.0.

    The half is decided on x * 10 as computed in float64, so 0.15 -> 0.2 and 0.25 -> 0.3 (numpy's
    round would give 0.2 for both, halves to even). Examples (hand-checked): 14.24 -> 14.2,
    14.25 -> 14.3, -14.25 -> -14.3, -0.04 -> 0.0.
    x * 10 is first rounded to 3 decimals, so float noise from a unit conversion does not decide the
    half: 272.8 - 273.15 (= -0.34999999999997) -> -0.4, like the same -0.35 degC read as a decimal;
    float32 6.3499999 -> 6.4 (fix proposed by the NOAA/CIRA fetcher module and checked, 20 Dec 2026).
    The cost: a value within 5e-5 below a half is rounded up.
    Accepts a scalar (returns float), a numpy array (returns float64 array) or a pandas Series
    (returns a float64 Series with the same index).
    """
    if isinstance(x, pd.Series):
        values = x.to_numpy(dtype="float64", na_value=np.nan)
        return pd.Series(round01(values), index=x.index, name=x.name)
    arr = np.asarray(x, dtype="float64")
    with np.errstate(invalid="ignore"):
        out = np.trunc(np.round(arr * 10.0, 3) + np.copysign(0.5, arr)) / 10.0
    out = out + 0.0
    if out.ndim == 0:
        return float(out)
    return out


def _meta(field: pa.Field, key: str) -> str | None:
    value = (field.metadata or {}).get(key.encode())
    return value.decode() if value is not None else None


def as_utc(series: pd.Series, name: str) -> pd.Series:
    """A timezone-aware UTC datetime series; a naive one is an error (times are always UTC-aware)."""
    if len(series) == 0:
        return pd.Series(pd.to_datetime(series, utc=True), index=series.index, name=name)
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if getattr(series.dt, "tz", None) is None:
            raise SchemaError(f"column {name!r}: naive datetimes; use timezone-aware UTC")
        return series.dt.tz_convert("UTC")
    # object column of python datetimes or Timestamps: every value must carry a timezone
    for v in series.dropna():
        if not isinstance(v, (datetime, pd.Timestamp)) or v.tzinfo is None:
            raise SchemaError(f"column {name!r}: expected timezone-aware datetimes, got {v!r}")
    return pd.Series(pd.to_datetime(series, utc=True), index=series.index, name=name)


def as_date(series: pd.Series, name: str) -> pd.Series:
    """A series of datetime.date; aware datetimes are converted to their UTC date, naive ones refused."""
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if getattr(series.dt, "tz", None) is None:
            raise SchemaError(f"column {name!r}: naive datetimes; pass datetime.date or aware UTC times")
        return series.dt.tz_convert("UTC").dt.date
    for v in series.dropna():
        if isinstance(v, datetime) or not isinstance(v, date):
            raise SchemaError(f"column {name!r}: expected datetime.date values, got {v!r}")
    return series


def to_table(df: pd.DataFrame, schema: pa.Schema, *, round_values: bool = True) -> pa.Table:
    """Check ``df`` against ``schema`` and return it as an Arrow table with the schema's exact types.

    Checks: the same column set (missing or extra columns fail), castable types, timezone-aware UTC
    times, no nulls in non-nullable columns, allowed values, id patterns, numeric bounds, and for FC
    and PAIRS ``valid_time == run_init + lead_h`` (PAIRS also ``run_hour == hour(run_init)``).
    Columns marked ``round: 0.1`` are rounded with :func:`round01` first. Raises SchemaError.
    """
    name = schema_name(schema)
    missing = [c for c in schema.names if c not in df.columns]
    extra = [c for c in df.columns if c not in schema.names]
    if missing or extra:
        raise SchemaError(f"{name}: missing columns {missing}, unexpected columns {extra}")
    cols: dict[str, pd.Series] = {}
    for field in schema:
        s = df[field.name]
        if pa.types.is_timestamp(field.type):
            s = as_utc(s, field.name)
        elif pa.types.is_date32(field.type):
            s = as_date(s, field.name)
        elif round_values and _meta(field, "round") == "0.1":
            s = round01(s)
        cols[field.name] = s
    frame = pd.DataFrame(cols, index=df.index)
    try:
        table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False, safe=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, TypeError, ValueError) as exc:
        raise SchemaError(f"{name}: cannot cast to the schema: {exc}") from exc
    _check_table(table, schema)
    return table.replace_schema_metadata(schema.metadata)


def _check_table(table: pa.Table, schema: pa.Schema) -> None:
    name = schema_name(schema)
    for field in schema:
        col = table.column(field.name)
        if not field.nullable and col.null_count:
            raise SchemaError(f"{name}.{field.name}: {col.null_count} nulls in a non-nullable column")
        if table.num_rows == 0:
            continue
        allowed = _meta(field, "allowed")
        if allowed is not None:
            seen = {v for v in pc.unique(col).to_pylist() if v is not None}
            bad = seen - set(json.loads(allowed))
            if bad:
                raise SchemaError(f"{name}.{field.name}: values not allowed: {sorted(bad)[:10]}")
        pattern = _meta(field, "pattern")
        if pattern is not None:
            uniq = pc.drop_null(pc.unique(col))
            ok = pc.match_substring_regex(uniq, pattern)
            if not pc.all(ok).as_py() and len(uniq):
                bad = [v for v, good in zip(uniq.to_pylist(), ok.to_pylist()) if not good]
                raise SchemaError(f"{name}.{field.name}: values do not match {pattern}: {bad[:10]}")
        lo, hi = _meta(field, "min"), _meta(field, "max")
        if lo is not None or hi is not None:
            mm = pc.min_max(col)
            vmin, vmax = mm["min"].as_py(), mm["max"].as_py()
            if vmin is not None and lo is not None and vmin < float(lo):
                raise SchemaError(f"{name}.{field.name}: minimum {vmin} below {lo}")
            if vmax is not None and hi is not None and vmax > float(hi):
                raise SchemaError(f"{name}.{field.name}: maximum {vmax} above {hi}")
    if name in ("fc", "pairs") and table.num_rows:
        run = table.column("run_init").cast(pa.int64()).to_numpy()
        valid = table.column("valid_time").cast(pa.int64()).to_numpy()
        lead = table.column("lead_h").cast(pa.int64()).to_numpy()
        if not np.array_equal(valid - run, lead * 3600):
            raise SchemaError(f"{name}: valid_time != run_init + lead_h on some rows")
        if name == "pairs":
            hours = (run // 3600) % 24
            if not np.array_equal(hours, table.column("run_hour").cast(pa.int64()).to_numpy()):
                raise SchemaError("pairs: run_hour != hour of run_init on some rows")


def validate_frame(df: pd.DataFrame, schema: pa.Schema, *, round_values: bool = True) -> pd.DataFrame:
    """:func:`to_table` and back to pandas: a frame with the schema's column order and types."""
    return to_table(df, schema, round_values=round_values).to_pandas()


def empty_frame(schema: pa.Schema) -> pd.DataFrame:
    """A zero-row frame with the schema's columns and types."""
    return schema.empty_table().to_pandas()


def iso_utc(when: datetime) -> str:
    """'2026-12-18T00:00:00Z' for an aware datetime; naive datetimes are rejected."""
    if when.tzinfo is None:
        raise SchemaError(f"naive datetime {when!r}; use timezone-aware UTC")
    return when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------------------
# JSON export contract: data/manifest.json plus one board file per parameter, region, run hour and
# window, holding all 40 leads (dossier 7, 8.4). The export module writes, the site reads.
# --------------------------------------------------------------------------------------------------

#: Folder of the data files inside the site bundle; the page loads ``data/manifest.json``.
SITE_DATA_DIR = "data"
MANIFEST_NAME = "manifest.json"
#: Board file path relative to the manifest; ``digest`` = first DIGEST_CHARS hex of sha256(file bytes),
#: so every changed board gets a new name and only the manifest can be stale (dossier 8.4).
BOARD_PATH_TEMPLATE = "boards/{param}_{region}_{run_hour:02d}z_{window}.{digest}.json"
STATIONS_PATH_TEMPLATE = "stations.{digest}.json"
#: Folder of the station data for the simple view's graphics (mlb.export.graphics), one per export, relative to the
#: manifest; ``digest`` covers every file in it (25 Dec 2026).
GRAPHICS_DIR_TEMPLATE = "graphics/{digest}"
DIGEST_CHARS = 10
#: Decimal places of each per-lead number in a board file (proposal; keeps a board near 22 KB, 8.4).
JSON_DECIMALS: Mapping[str, int] = {
    "rmse": 3, "mae": 3, "bias": 3, "skill_pct": 1, "skill_lo": 1, "skill_hi": 1,
    "activity": 2, "large_err_share": 3, "close_share": 2}
#: Per-lead number lists in a BoardModel, in this order.
BOARD_METRICS: tuple[str, ...] = tuple(JSON_DECIMALS)


class ManifestParam(TypedDict):
    id: str                       # "t2m"
    label: str                    # "2 m temperature"
    unit: str                     # score unit: "K", "m/s", "hPa"
    value_unit: str               # archive unit: "degC", "m/s", "hPa"
    rank_metric: str              # "rmse" (D2)
    shown: list[str]              # extra columns: "bias", "mae", "activity", "large_err_share"
    large_error: float | None     # threshold of the large-error share, in ``unit``
    close: NotRequired[float]     # tolerance of the close share, in ``unit`` (24 Dec 2026)
    models: list[str]             # model ids on this board (config.models_for_param)
    kind: NotRequired[str]        # "rain" for the 24 h precipitation boards (RainBoard); absent otherwise
    leads: NotRequired[dict[str, list[int]]]  # rain: window-end leads per run hour, {"00": [30, ...]}
    thresholds_mm: NotRequired[list[float]]   # rain: event thresholds


class ManifestRegion(TypedDict):
    id: str
    label: str
    rule: str


class ManifestWindow(TypedDict):
    id: str                       # "30d"
    days: int
    ranked: bool
    label: str


class ManifestModel(TypedDict):
    id: str
    name: str                     # display name, no brackets
    kind: str                     # "AI" or "NWP"
    kind_note: NotRequired[str]   # words beside the kind, "guided by AI" for GEM GDPS; "" for the rest (24 Dec 2026)
    producer: str
    ic_tag: str                   # "IFS", "GFS", "GDPS", "ICON" or "own"
    ic_verified: bool             # False: show the tag as unconfirmed
    version: str
    step_h: int
    max_lead_h: dict[str, int]    # run hour "00", "12" -> max lead
    params: list[str]
    credit: str
    licence: str


class ManifestBoard(TypedDict):
    param: str
    region: str
    run_hour: int
    window: str
    file: str                     # BOARD_PATH_TEMPLATE, relative to the manifest
    updated_at: str               # iso_utc
    last_run: str | None          # "YYYY-MM-DD", newest run date in the board


class ManifestRunStatus(TypedDict):
    run_init: str                 # iso_utc of the newest run of that run hour
    models_in: list[str]          # models whose FC file for that run exists
    models_expected: list[str]    # models that publish that run hour


class ManifestBreak(TypedDict):
    when: str                     # iso_utc
    models: list[str]             # empty: informational
    text: str


class ManifestDefault(TypedDict):
    param: str
    region: str
    run_hour: int
    window: str
    lead_h: int


class ManifestDay(TypedDict):
    param: str
    run_hour: int
    valid: str                    # iso_utc of the day shown: the newest one whose reports are in


class ManifestAreas(TypedDict):
    param: str
    run_hour: int


class ManifestGraphics(TypedDict):
    """Station data for the graphics of the simple view (mlb.export.graphics; 25 Dec 2026)."""

    dir: str                      # GRAPHICS_DIR_TEMPLATE, relative to the manifest
    days: list[ManifestDay]
    regions: NotRequired[list[ManifestAreas]]   # which weather has a map of the best model (mlb.export.regions)


class Manifest(TypedDict):
    schema_version: int
    method_version: str           # config.METHOD_VERSION
    generated_at: str             # iso_utc
    reference_model: str          # config.REFERENCE_MODEL
    default: ManifestDefault
    leads: list[int]              # config.LEADS
    headline_leads: list[int]
    run_hours: list[int]
    provisional_days: int
    params: list[ManifestParam]
    regions: list[ManifestRegion]
    windows: list[ManifestWindow]
    models: list[ManifestModel]
    boards: list[ManifestBoard]
    latest_runs: list[ManifestRunStatus]
    breaks: list[ManifestBreak]
    credits: list[str]            # observation and service credit lines (model credits sit in models)
    stations_file: str | None     # STATIONS_PATH_TEMPLATE or None
    graphics: NotRequired[ManifestGraphics]   # absent when the export could not make it


class BoardSpread(TypedDict):
    """A hundred typical misses per model (mlb.export.graphics.hundred), one text of 100 characters per lead time: each
    character a step of ``levels``, sorted from too low to too high. As many lie within the limit as the close share
    says. None where a model is not in the lead time's common sample."""

    leads: list[int]              # whole days
    levels: list[int]             # tenths of the unit
    models: dict[str, list[str | None]]
    usual: list[str | None]       # the yardstick without a forecast


class BoardModel(TypedDict):
    """One model on one board. Every list has one entry per lead, aligned with Board.leads."""

    model: str
    ranked: bool                  # False: below the line (under 90% of runs) or an unranked window
    version_break: bool           # a config.VERSION_BREAKS entry for this model falls in the window
    rank: list[str | None]        # "1", "1=" (tie with the rank above), "3"; None when not ranked
    rmse: list[float | None]
    mae: list[float | None]
    bias: list[float | None]      # mean of f - o
    skill_pct: list[float | None]  # 100 * (1 - score / score_ref) on the rank metric; None for the reference
    skill_lo: list[float | None]  # bootstrap interval of skill_pct at config.BOOTSTRAP.level
    skill_hi: list[float | None]
    activity: list[float | None]  # median over stations of sd(f) / sd(o) (dossier 6.9)
    large_err_share: list[float | None]  # share of cases with |e| > large_error, 0..1
    close_share: NotRequired[list[float | None]]  # share of cases with |e| <= close, 0..1 (24 Dec 2026)
    close_group: NotRequired[list[int | None]]  # models not told apart by close_share share a number, 1 best (rank.plain_groups);
    # None under config.GROUP_MIN_DAYS days
    runs: list[int]               # runs of this model that entered each lead
    days: NotRequired[list[int]]  # own run dates with at least one station check, per lead (23 Dec 2026)
    in_sample: list[bool]         # scored on the lead's common sample (like-for-like group); False: own runs


class Board(TypedDict):
    schema_version: int
    param: str
    region: str
    run_hour: int
    window: str
    window_days: int
    ranked: bool
    unit: str
    rank_metric: str
    reference_model: str
    generated_at: str
    first_run: str | None         # "YYYY-MM-DD", oldest run date used at any lead
    last_run: str | None          # newest run date used at any lead
    leads: list[int]              # all 40 config.LEADS
    cases: list[int]              # homogenised cases per lead, the same for every ranked model
    runs_expected: list[int]      # runs per lead the window should hold
    provisional_runs: list[int]   # runs per lead still inside config.PROVISIONAL_DAYS
    qc_rejected: dict[str, int]   # QC_FLAGS name -> cases rejected in the window, all leads
    models: list[BoardModel]      # registry order (config.MODEL_IDS); the page sorts by rank
    notes: NotRequired[list[str]]  # free-text notes for the page, e.g. a feed outage
    demo: NotRequired[bool]       # True while the window holds fewer runs than window_days: never ranked
    runs_in_window: NotRequired[int]  # distinct run dates with any scored case in the window, any lead
    lead_runs: NotRequired[list[list[str]]]  # per lead: [oldest, newest] run date of that lead's window
    usual: NotRequired[dict[str, list[float | None]]]  # close_share and mae without a forecast (config.USUAL_MIN_SHARE)
    shared_days: NotRequired[list[int]]  # per lead: days with station checks the models above the line share
    spread: NotRequired[BoardSpread]     # 25 Dec 2026


class StationsFile(TypedDict):
    schema_version: int
    generated_at: str
    columns: list[str]            # STATIONS_JSON_COLUMNS
    rows: list[list[Any]]


STATIONS_JSON_COLUMNS: tuple[str, ...] = (
    "station_id", "name", "lat", "lon", "elev_m", "country", "station_type", "is_europe", "is_greece")

# Literal examples. Numbers are placeholders that show the format, not results; the board example is
# shortened to three leads (real board files hold all 40 config.LEADS).
BOARD_EXAMPLE: Board = {
    "schema_version": 1, "param": "t2m", "region": "greece", "run_hour": 0, "window": "30d",
    "window_days": 30, "ranked": True, "unit": "K", "rank_metric": "rmse", "reference_model": "ifs025",
    "generated_at": "2026-12-18T09:00:00Z", "first_run": "2026-11-08", "last_run": "2026-12-17",
    "leads": [6, 12, 18], "cases": [1050, 1048, 1049], "runs_expected": [30, 30, 30],
    "provisional_runs": [5, 5, 5], "qc_rejected": {"range": 0, "gross": 3, "height": 12},
    "models": [
        {"model": "ifs025", "ranked": True, "version_break": False, "rank": ["1", "1", "1"],
         "rmse": [1.234, 1.301, 1.402], "mae": [0.951, 1.002, 1.088], "bias": [-0.12, -0.08, 0.05],
         "skill_pct": [None, None, None], "skill_lo": [None, None, None], "skill_hi": [None, None, None],
         "activity": [0.97, 0.96, 0.96], "large_err_share": [0.004, 0.005, 0.007], "runs": [30, 30, 30],
         "in_sample": [True, True, True]},
        {"model": "aigfs", "ranked": False, "version_break": False, "rank": [None, None, None],
         "rmse": [1.402, 1.455, 1.398], "mae": [1.101, 1.143, 1.096], "bias": [0.31, 0.28, 0.22],
         "skill_pct": [-13.6, -11.8, 0.3], "skill_lo": [-18.0, -16.1, -3.9], "skill_hi": [-9.4, -7.7, 4.4],
         "activity": [0.88, 0.87, 0.87], "large_err_share": [0.009, 0.010, 0.008], "runs": [21, 21, 21],
         "in_sample": [False, False, False]},
    ],
}

MANIFEST_EXAMPLE: Manifest = {
    "schema_version": 1, "method_version": "1", "generated_at": "2026-12-18T09:00:00Z",
    "reference_model": "ifs025",
    "default": {"param": "t2m", "region": "global", "run_hour": 0, "window": "30d", "lead_h": 72},
    "leads": list(config.LEADS), "headline_leads": list(config.HEADLINE_LEADS), "run_hours": [0, 12],
    "provisional_days": 5,
    "params": [{"id": "t2m", "label": "2 m temperature", "unit": "K", "value_unit": "degC",
                "rank_metric": "rmse", "shown": ["bias", "mae", "activity", "large_err_share"],
                "large_error": 5.0, "models": ["ifs025", "aifs_single"]}],
    "regions": [{"id": "global", "label": "Global", "rule": "Every station that passes the station screening."}],
    "windows": [{"id": "30d", "days": 30, "ranked": True, "label": "30 days"}],
    "models": [{"id": "ifs025", "name": "IFS 0.25", "kind": "NWP", "producer": "ECMWF", "ic_tag": "own",
                "ic_verified": True, "version": "IFS 50r1", "step_h": 6, "max_lead_h": {"00": 360, "12": 360},
                "params": ["t2m", "td2m", "wspd10", "mslp"], "credit": "This service is based on data ...",
                "licence": "CC BY 4.0 plus ECMWF terms"}],
    "boards": [{"param": "t2m", "region": "global", "run_hour": 0, "window": "30d",
                "file": "boards/t2m_global_00z_30d.3f9a1c07be.json", "updated_at": "2026-12-18T09:00:00Z",
                "last_run": "2026-12-17"}],
    "latest_runs": [{"run_init": "2026-12-18T00:00:00Z", "models_in": ["icon", "aicon"],
                     "models_expected": ["ifs025", "aifs_single", "gfs025", "aigfs", "icon", "aicon", "gdps",
                                         "geml", "cira_graphcast_gfs"]}],
    "breaks": [{"when": "2026-05-12T06:00:00Z", "models": ["ifs025", "aifs_single"],
                "text": "IFS 50r1 and AIFS v2, from 06 UTC"}],
    "credits": ["Observations: Deutscher Wetterdienst open data, international SYNOP in BUFR, CC BY 4.0."],
    "stations_file": "stations.0b1c2d3e4f.json",
}

_MANIFEST_OPTIONAL = ("graphics",)
_MANIFEST_KEYS = tuple(k for k in Manifest.__annotations__ if k not in _MANIFEST_OPTIONAL)
_PARAM_OPTIONAL = ("kind", "leads", "thresholds_mm", "close")   # NotRequired is lost under postponed annotations
_BOARD_OPTIONAL = ("notes", "demo", "runs_in_window", "lead_runs", "shared_days", "usual", "spread")
_BOARD_KEYS = tuple(k for k in Board.__annotations__ if k not in _BOARD_OPTIONAL)
_BOARD_MODEL_OPTIONAL = ("days", "close_share", "close_group")
_BOARD_MODEL_KEYS = tuple(k for k in BoardModel.__annotations__ if k not in _BOARD_MODEL_OPTIONAL)
_PER_LEAD_BOARD = ("cases", "runs_expected", "provisional_runs")
_PER_LEAD_MODEL = ("rank", *(k for k in BOARD_METRICS if k not in _BOARD_MODEL_OPTIONAL), "runs", "in_sample")


def _need_keys(obj: Mapping[str, Any], keys: Iterable[str], where: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise SchemaError(f"{where}: missing keys {missing}")


def validate_board(board: Mapping[str, Any], *, leads: Iterable[int] | None = tuple(config.LEADS)) -> None:
    """Structural check of a board object; ``leads=None`` accepts any lead list (for the short example)."""
    _need_keys(board, _BOARD_KEYS, "board")
    extra = set(board) - set(Board.__annotations__)
    if extra:
        raise SchemaError(f"board: unexpected keys {sorted(extra)}")
    n = len(board["leads"])
    if leads is not None and list(board["leads"]) != list(leads):
        raise SchemaError("board: leads differ from config.LEADS")
    for key in _PER_LEAD_BOARD:
        if len(board[key]) != n:
            raise SchemaError(f"board.{key}: {len(board[key])} entries for {n} leads")
    if "lead_runs" in board:
        spans = board["lead_runs"]
        if len(spans) != n or any(len(x) != 2 or not (str(x[0]) <= str(x[1])) for x in spans):
            raise SchemaError("board.lead_runs: one [oldest, newest] run date per lead")
    if "shared_days" in board and len(board["shared_days"]) != n:
        raise SchemaError(f"board.shared_days: {len(board['shared_days'])} entries for {n} leads")
    for key, vals in board.get("usual", {}).items():
        if key not in ("close_share", "mae") or len(vals) != n:
            raise SchemaError(f"board.usual.{key}: unknown, or {len(vals)} entries for {n} leads")
    if "spread" in board:
        sp = board["spread"]
        _need_keys(sp, BoardSpread.__annotations__, "board.spread")
        for name, texts in [*sp["models"].items(), ("usual", sp["usual"])]:
            if len(texts) != len(sp["leads"]) or any(t is not None and len(t) != 100 for t in texts):
                raise SchemaError(f"board.spread.{name}: one text of 100 characters, or None, per lead time")
    if board["param"] not in config.PARAMS or board["region"] not in config.REGIONS:
        raise SchemaError("board: unknown param or region")
    for m in board["models"]:
        _need_keys(m, _BOARD_MODEL_KEYS, f"board.models[{m.get('model')}]")
        if m["model"] not in config.MODELS:
            raise SchemaError(f"board: unknown model {m['model']!r}")
        for key in (*_PER_LEAD_MODEL, *(k for k in _BOARD_MODEL_OPTIONAL if k in m)):
            if len(m[key]) != n:
                raise SchemaError(f"board.models[{m['model']}].{key}: {len(m[key])} entries for {n} leads")
        for r in m["rank"]:
            if r is not None and not re.fullmatch(r"\d+=?", r):
                raise SchemaError(f"board.models[{m['model']}].rank: bad rank {r!r}")


#: Per-lead numbers of a model on a rain board (mlb.export.rain_board), with their decimals: ETS, frequency bias
#: and SEDI at each threshold of config.RAIN_THRESHOLDS_MM, the ETS difference from the reference with its
#: interval, and the mean forecast 24 h total in mm. RAIN_PLAIN (24 Dec 2026, the simple view of the page): at
#: 1 and 10 mm, the share of observed events that were forecast (caught, the hit rate) and of forecast events that
#: did not come (false, the false-alarm ratio). Always shown as a pair: a model that forecasts rain every day catches
#: all of it. The share of days called right is left out, because dry days alone make it high.
RAIN_DECIMALS: Mapping[str, int] = {
    **{f"ets{t:g}": 3 for t in config.RAIN_THRESHOLDS_MM}, **{f"fbi{t:g}": 2 for t in config.RAIN_THRESHOLDS_MM},
    **{f"sedi{t:g}": 3 for t in config.RAIN_THRESHOLDS_MM},
    "ets_diff": 3, "ets_diff_lo": 3, "ets_diff_hi": 3, "mean_fc": 2}
RAIN_PLAIN: Mapping[str, int] = {"caught1": 2, "caught10": 2, "false1": 2, "false10": 2}
#: The groups of models the simple view shows no clear difference in, for rain by the ETS that orders the models
#: (rain_board.ets_groups).
RAIN_GROUPS: tuple[str, ...] = ("ets1", "ets10")
_RAIN_MODEL_OPTIONAL = ("days", *RAIN_PLAIN, *(f"{k}_group" for k in RAIN_GROUPS))
RAIN_QC_NAMES: tuple[str, ...] = ("gross", "inconsistent", "unsupported")
_RAIN_BOARD_KEYS = ("schema_version", "param", "region", "run_hour", "window", "window_days", "ranked", "unit",
                    "rank_metric", "reference_model", "generated_at", "first_run", "last_run", "leads",
                    "thresholds_mm", "cases", "events", "mean_obs", "runs_expected", "provisional_runs",
                    "qc_rejected", "models", "demo", "runs_in_window", "lead_runs")
_RAIN_PER_LEAD_MODEL = ("rank", *RAIN_DECIMALS, "runs", "in_sample")


def validate_rain_board(board: Mapping[str, Any]) -> None:
    """Structural check of a rain board object (24 h precipitation)."""
    _need_keys(board, _RAIN_BOARD_KEYS, "rain board")
    extra = set(board) - set(_RAIN_BOARD_KEYS) - {"notes", "shared_days"}
    if extra:
        raise SchemaError(f"rain board: unexpected keys {sorted(extra)}")
    if board["param"] != config.RAIN_ID or board["region"] not in config.REGIONS:
        raise SchemaError("rain board: wrong param or unknown region")
    if list(board["leads"]) != list(config.rain_leads(int(board["run_hour"]))):
        raise SchemaError("rain board: leads differ from config.rain_leads")
    n = len(board["leads"])
    for key in ("cases", "mean_obs", "runs_expected", "provisional_runs", "lead_runs", "shared_days"):
        if key in board and len(board[key]) != n:
            raise SchemaError(f"rain board.{key}: {len(board[key])} entries for {n} leads")
    if sorted(board["events"]) != sorted(f"{t:g}" for t in config.RAIN_THRESHOLDS_MM) or \
            any(len(v) != n for v in board["events"].values()):
        raise SchemaError("rain board.events: one list per threshold, one entry per lead")
    if set(board["qc_rejected"]) != set(RAIN_QC_NAMES):
        raise SchemaError("rain board.qc_rejected: keys differ from RAIN_QC_NAMES")
    for m in board["models"]:
        _need_keys(m, ("model", "ranked", "version_break", *_RAIN_PER_LEAD_MODEL), f"rain board.models[{m.get('model')}]")
        if m["model"] not in config.RAIN_MODEL_IDS:
            raise SchemaError(f"rain board: model {m['model']!r} has no rain")
        for key in (*_RAIN_PER_LEAD_MODEL, *(k for k in _RAIN_MODEL_OPTIONAL if k in m)):
            if len(m[key]) != n:
                raise SchemaError(f"rain board.models[{m['model']}].{key}: {len(m[key])} entries for {n} leads")
        for r in m["rank"]:
            if r is not None and not re.fullmatch(r"\d+=?", r):
                raise SchemaError(f"rain board.models[{m['model']}].rank: bad rank {r!r}")


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Structural check of a manifest object."""
    _need_keys(manifest, _MANIFEST_KEYS, "manifest")
    extra = set(manifest) - set(_MANIFEST_KEYS) - set(_MANIFEST_OPTIONAL)
    if extra:
        raise SchemaError(f"manifest: unexpected keys {sorted(extra)}")
    if "graphics" in manifest:
        g = manifest["graphics"]
        _need_keys(g, ("dir", "days"), "manifest.graphics")
        for d in g.get("regions", []):
            _need_keys(d, ManifestAreas.__annotations__, "manifest.graphics.regions[]")
        if not re.fullmatch(r"graphics/[0-9a-f]{%d}" % DIGEST_CHARS, g["dir"]):
            raise SchemaError(f"manifest.graphics: bad folder name {g['dir']!r}")
        for d in g["days"]:
            _need_keys(d, ManifestDay.__annotations__, "manifest.graphics.days[]")
    _need_keys(manifest["default"], ManifestDefault.__annotations__, "manifest.default")
    for b in manifest["boards"]:
        _need_keys(b, ManifestBoard.__annotations__, "manifest.boards[]")
        if not b["file"].startswith("boards/") or not b["file"].endswith(".json"):
            raise SchemaError(f"manifest.boards[]: bad file name {b['file']!r}")
    for m in manifest["models"]:
        _need_keys(m, (k for k in ManifestModel.__annotations__ if k != "kind_note"), "manifest.models[]")
    for p in manifest["params"]:
        _need_keys(p, [k for k in ManifestParam.__annotations__ if k not in _PARAM_OPTIONAL], "manifest.params[]")
