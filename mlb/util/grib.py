"""ecCodes helpers and GRIB index parsers.

- split_messages / read_messages / iter_messages: GRIB bytes (one or many messages, e.g. a grouped
  byte-range response) -> keys and decoded values, never touching the disk.
- decode_values: missing points become NaN only when the message says it has missing points (bitmap or
  missing-value management); a real value equal to missingValue stays a value.
- regular_ll_grid / regular_ll_coords: the grid of a regular_ll message from its header (dossier 5.3:
  "take the grid from each GRIB header").
- parse_ecmwf_index: ECMWF open-data JSON .index lines; probed 18 Dec 2026 on data.ecmwf.int
  (aifs-single and ifs 0p25, run 2026-12-17 00z): one JSON object per line with string keys domain,
  date, time, expver, class, type, stream, step, levtype, param, levelist (pressure levels only),
  model (AIFS only) and integer _offset and _length; records are contiguous from offset 0.
- parse_noaa_idx: NOAA wgrib2 inventories (.idx); probed 18 Dec 2026 on noaa-gfs-bdp-pds (gfs 0p25
  f000, f006, f240) and NOMADS aigfs prod (sfc f006): "num:offset:d=YYYYMMDDHH:VAR:level:forecast:";
  forecast texts seen: "anl", "6 hour fcst", "0-6 hour acc fcst", "234-240 hour acc fcst",
  "0-10 day acc fcst". A record ends one byte before the next larger offset; the last one runs to the
  end of the file.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Sequence

import eccodes
import numpy as np

from mlb.util.grid import RegularGrid

#: Keys read by default for every message.
DEFAULT_KEYS: tuple[str, ...] = (
    "edition", "centre", "shortName", "name", "units", "paramId", "discipline", "parameterCategory",
    "parameterNumber", "typeOfLevel", "level", "dataDate", "dataTime", "stepUnits", "startStep", "endStep",
    "stepRange", "stepType", "validityDate", "validityTime", "gridType", "numberOfValues", "Ni", "Nj",
    "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
    "latitudeOfLastGridPointInDegrees", "longitudeOfLastGridPointInDegrees",
    "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "iScansNegatively",
    "jScansPositively", "jPointsAreConsecutive", "alternativeRowScanning", "missingValue",
    "bitmapPresent", "packingType", "generatingProcessIdentifier", "perturbationNumber")
#: Extra keys that identify an unstructured (ICON) grid; watch them for grid changes (dossier 5.3).
UNSTRUCTURED_GRID_KEYS: tuple[str, ...] = ("numberOfGridUsed", "numberOfGridInReference", "uuidOfHGrid")


# --------------------------------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------------------------------


def split_messages(data: bytes) -> list[bytes]:
    """Cut bytes into GRIB messages using the total length in section 0 (edition 2: 8 bytes at
    offset 8; edition 1: 3 bytes at offset 4). Each message must end with b"7777".

    Raises ValueError when no message is found (e.g. an HTML error page) or a message is cut short.
    Large GRIB1 messages (over 8 MB, special length coding) are not supported; our feeds are GRIB2.
    """
    out: list[bytes] = []
    pos, n = 0, len(data)
    while True:
        start = data.find(b"GRIB", pos)
        if start < 0:
            break
        if start + 16 > n:
            raise ValueError(f"truncated GRIB header at byte {start}")
        edition = data[start + 7]
        if edition == 2:
            length = int.from_bytes(data[start + 8:start + 16], "big")
        elif edition == 1:
            length = int.from_bytes(data[start + 4:start + 7], "big")
        else:
            raise ValueError(f"unknown GRIB edition {edition} at byte {start}")
        end = start + length
        if length < 16 or end > n:
            raise ValueError(f"truncated GRIB message at byte {start}: {length} bytes announced, {n - start} left")
        if data[end - 4:end] != b"7777":
            raise ValueError(f"GRIB message at byte {start} does not end with 7777")
        out.append(data[start:end])
        pos = end
    if not out:
        raise ValueError("no GRIB message found")
    return out


@dataclass(frozen=True)
class GribMessage:
    """Keys and (optionally) decoded values of one message."""

    keys: Mapping[str, Any]
    values: np.ndarray | None
    sha256: str
    nbytes: int

    def regular_grid(self) -> RegularGrid:
        return regular_ll_grid(self.keys)


def get_key(handle: int, key: str, default: Any = None) -> Any:
    """One key, or ``default`` when the message has no such key."""
    try:
        if not eccodes.codes_is_defined(handle, key):
            return default
        if eccodes.codes_is_missing(handle, key):
            return default
        return eccodes.codes_get(handle, key)
    except eccodes.CodesInternalError:
        return default


def read_keys(handle: int, keys: Iterable[str] = DEFAULT_KEYS) -> dict[str, Any]:
    return {k: get_key(handle, k) for k in keys}


def decode_values(handle: int) -> np.ndarray:
    """Values as float64 in the message's scanning order; NaN only at points the message marks missing."""
    values = np.asarray(eccodes.codes_get_values(handle), dtype="float64")
    has_missing = bool(get_key(handle, "bitmapPresent", 0)) or bool(get_key(handle, "missingValueManagementUsed", 0))
    if has_missing:
        missing = get_key(handle, "missingValue", 9999)
        values = np.where(values == float(missing), np.nan, values)
    return values


def iter_messages(data: bytes, keys: Sequence[str] = DEFAULT_KEYS, *, decode: bool = True) -> Iterator[GribMessage]:
    """Yield each message of ``data`` with its keys and, when ``decode``, its values."""
    for raw in split_messages(data):
        handle = eccodes.codes_new_from_message(raw)
        try:
            k = read_keys(handle, keys)
            v = decode_values(handle) if decode else None
        finally:
            eccodes.codes_release(handle)
        yield GribMessage(k, v, hashlib.sha256(raw).hexdigest(), len(raw))


def read_messages(data: bytes, keys: Sequence[str] = DEFAULT_KEYS, *, decode: bool = True) -> list[GribMessage]:
    return list(iter_messages(data, keys, decode=decode))


def regular_ll_grid(keys: Mapping[str, Any]) -> RegularGrid:
    """The RegularGrid of a regular_ll message (see RegularGrid.from_grib_keys)."""
    return RegularGrid.from_grib_keys(keys)


def regular_ll_coords(keys: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """1-D latitudes (in scanning order) and longitudes (in [-180, 180), scanning order) of the grid."""
    g = regular_ll_grid(keys)
    return g.lats(), g.lons()


def step_hours(value: Any) -> float:
    """A GRIB step as hours; ecCodes may give 6, '6', '0m', '180m', '3h' or '1d' (desk sources.py)."""
    if isinstance(value, (int, float, np.number)):
        return float(value)
    match = re.fullmatch(r"([\d.+-]+)([smhd]?)", str(value).strip())
    if not match:
        raise ValueError(f"unrecognised GRIB step: {value!r}")
    return float(match[1]) * {"": 1.0, "s": 1 / 3600, "m": 1 / 60, "h": 1.0, "d": 24.0}[match[2]]


# --------------------------------------------------------------------------------------------------
# Index files
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexRecord:
    """One field in a GRIB file: inclusive byte range plus the index's own description."""

    start: int
    end: int | None
    fields: Mapping[str, str]
    line: str

    @property
    def byte_range(self) -> tuple[int, int | None]:
        return (self.start, self.end)

    @property
    def length(self) -> int | None:
        return None if self.end is None else self.end - self.start + 1


def parse_ecmwf_index(text: str) -> list[IndexRecord]:
    """Records of an ECMWF open-data .index file (JSON lines with _offset and _length)."""
    out: list[IndexRecord] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            start, length = int(obj["_offset"]), int(obj["_length"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"bad ECMWF index line {lineno}: {line[:120]!r}") from exc
        if start < 0 or length <= 0:
            raise ValueError(f"bad offset or length on ECMWF index line {lineno}")
        fields = {k: str(v) for k, v in obj.items() if not k.startswith("_")}
        out.append(IndexRecord(start, start + length - 1, fields, line))
    return out


def _as_set(value: Any) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, int, np.integer)):
        value = [value]
    return {str(int(v)) if isinstance(v, (int, np.integer)) else str(v) for v in value}


def select_ecmwf(records: Iterable[IndexRecord], *, param: Any = None, levtype: Any = None, step: Any = None,
                 levelist: Any = None, **other: Any) -> list[IndexRecord]:
    """Records whose fields match every given filter; each filter is one value or a collection.
    Steps and levels compare as text, so step=6 matches "6"."""
    filters = {"param": _as_set(param), "levtype": _as_set(levtype), "step": _as_set(step),
               "levelist": _as_set(levelist), **{k: _as_set(v) for k, v in other.items()}}
    return [r for r in records
            if all(allowed is None or r.fields.get(k) in allowed for k, allowed in filters.items())]


def parse_noaa_idx(text: str, file_size: int | None = None) -> list[IndexRecord]:
    """Records of a NOAA wgrib2 .idx inventory. Fields: num, offset, date (YYYYMMDDHH), var, level,
    forecast, extra (anything after the sixth colon, without the trailing colon)."""
    rows: list[tuple[int, dict[str, str], str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6 or not parts[1].isdigit():
            raise ValueError(f"bad .idx line {lineno}: {line[:120]!r}")
        date = parts[2][2:] if parts[2].startswith("d=") else parts[2]
        fields = {"num": parts[0], "offset": parts[1], "date": date, "var": parts[3], "level": parts[4],
                  "forecast": parts[5], "extra": ":".join(parts[6:]).strip(":")}
        rows.append((int(parts[1]), fields, line))
    offsets = sorted({r[0] for r in rows})
    following = dict(zip(offsets, offsets[1:]))
    last_end = file_size - 1 if file_size is not None else None
    out: list[IndexRecord] = []
    for start, fields, line in rows:
        nxt = following.get(start)
        out.append(IndexRecord(start, nxt - 1 if nxt is not None else last_end, fields, line))
    return out


@dataclass(frozen=True)
class ForecastTime:
    """Forecast time of a .idx record: a window [start_h, end_h] and its statistic."""

    start_h: float
    end_h: float
    kind: str  # "anl", "instant", "acc", "ave", "max", "min"


_FCST = re.compile(r"^(?:(\d+)-)?(\d+) (min|hour|day) (?:(acc|ave|max|min) )?fcst$")
_UNIT_H = {"min": 1 / 60, "hour": 1.0, "day": 24.0}


def parse_forecast_time(text: str) -> ForecastTime:
    """'anl' -> (0, 0, anl); '6 hour fcst' -> (6, 6, instant); '0-6 hour acc fcst' -> (0, 6, acc);
    '0-10 day acc fcst' -> (0, 240, acc). Unknown forms raise ValueError."""
    t = text.strip()
    if t == "anl":
        return ForecastTime(0.0, 0.0, "anl")
    m = _FCST.fullmatch(t)
    if not m:
        raise ValueError(f"unrecognised forecast time {text!r}")
    unit = _UNIT_H[m[3]]
    end = float(m[2]) * unit
    if m[1] is None:
        if m[4] is not None:
            raise ValueError(f"statistic without a window: {text!r}")
        return ForecastTime(end, end, "instant")
    return ForecastTime(float(m[1]) * unit, end, m[4] or "instant")


def select_noaa(records: Iterable[IndexRecord], wanted: Iterable[str], *, kinds: Iterable[str] | None = None,
                end_h: float | None = None, start_h: float | None = None) -> list[IndexRecord]:
    """Records whose "VAR:level" is in ``wanted`` (the form used in ModelSpec.native), optionally with a
    given statistic kind, window end and window start. A step-0 analysis ('anl') has end_h 0."""
    want = set(wanted)
    kind_set = set(kinds) if kinds is not None else None
    out = []
    for r in records:
        if f"{r.fields['var']}:{r.fields['level']}" not in want:
            continue
        ft = parse_forecast_time(r.fields["forecast"])
        if kind_set is not None and ft.kind not in kind_set:
            continue
        if end_h is not None and ft.end_h != float(end_h):
            continue
        if start_h is not None and ft.start_h != float(start_h):
            continue
        out.append(r)
    return out


def byte_ranges(records: Iterable[IndexRecord]) -> list[tuple[int, int | None]]:
    """The inclusive byte ranges of the records, in order."""
    return [r.byte_range for r in records]
