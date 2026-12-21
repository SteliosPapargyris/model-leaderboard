"""DWD open-data international SYNOP in BUFR: find the folder, download new files, decode, de-duplicate.

Feed [obs-21]: https://opendata.dwd.de/weather/weather_reports/synoptic/international/ holds about 24 h
of files, a new one about every 5 min. Probed 20 Dec 2026: 252 files ``Z__C_EDZW_<yyyymmddHHMMSS>_bda01,
synop_bufr_999999_999999__MW_<nnn>.bin`` (17.0 MB, oldest 19 Dec 08:37 UTC), one alias
``Z__C_EDZW_latest_..._MW_XXX.bin`` (skipped), and ``gda01-synop-*.txt`` files that carry SYNOPs in text
form (TAC), which this module does not read. The parent folder also lists ``germany/`` (German SYNOP in
BUFR, about 48 h kept), which is not read either: German stations appear in the international files.

Decoding (probed 20 Dec 2026 on 21 of the files, 566 messages, 7,130 subsets):

- Editions 4, uncompressed (550) and compressed (16) messages; templates 307080, 307086, 307096 and
  307079, some behind 301150 (the WIGOS identifier). One message did not decode ("Edition not
  supported"), as the check behind [obs-21] also saw, so messages are split by hand and a bad one is
  skipped, never the whole file.
- Within a subset the first ``airTemperature``, ``dewpointTemperature``, ``relativeHumidity``,
  ``windDirection`` and ``windSpeed`` are the station's 2 m and 10 m values; 86 of the subsets (template
  307096 plus 22061 and 20058) carry a second ``airTemperature`` after the wind group, a different
  quantity with values such as 0.1, so only the first one is used.
- Precipitation: each ``totalPrecipitationOrTotalWaterEquivalent`` is preceded by its ``timePeriod``
  in hours, negative (-1, -3, -6, -12, -24 seen); ``totalPrecipitationPast24Hours`` is a 24 h total.
  Only periods of 1, 3, 6, 12 and 24 h are kept, per [obs-23] and dossier 4.5. Values arrive in kg m-2,
  which is mm.
- ``cloudCoverTotal`` is in per cent; values are converted to oktas as round(per cent / 12.5) and
  values above 100 (sky obscured) are dropped. Phase 2 only.
- Station type: BUFR 0 02 001, 0 automatic, 1 manned, 2 hybrid, 3 missing (codes.wmo.int, read
  18 Dec 2026, see schema.STATIONS).
- ``updateSequenceNumber`` > 0 marks a corrected message (counts seen: 0 in 479, 1 to 7 in 87).
- Subsets with no time (NIL reports, 583 of 7,130) are skipped.
- Wind direction 0 with a speed above 0 is read as "variable" and gives no direction: Athens 16716 at
  12 UTC on 19 Dec 2026 has direction 0 and 2.1 m/s in the BUFR, while the same report as text on
  OGIMET reads ``/9904`` (dd = 99, variable; 4 kt), fetched 20 Dec 2026.

Units: temperature K -> degC (minus 273.15), pressure Pa -> hPa, wind m/s, precipitation mm.

German stations send SYNOP every 10 min since May 2026; only their minute-00 reports are kept [obs-7].
The rule is applied to WMO block 10 (Germany); minutes other than 0 were rare in the probe (5 of 6,557).

De-duplication (dossier 4.5, 6.4 item 7): when several subsets give one station and time, each variable
takes the value of the best subset: the highest update sequence number first (the latest correction),
then the most complete subset (most phase-1 variables), then the latest file. A value chosen over a
differing one carries the OBS flag ``duplicate_resolved``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import unquote

import numpy as np
import pandas as pd

from mlb import config, io, schema
from mlb.obs import obs_rows, report_hash, rows_to_frame, utc_now, write_new_obs
from mlb.util.http import HostPolicy, HttpError, PoliteSession

log = logging.getLogger("mlb.obs.synop_dwd")

SOURCE_ID = "dwd_synop_bufr"
BASE_URL = "https://opendata.dwd.de/weather/weather_reports/synoptic/"
#: Folder names tried under BASE_URL, in order (probed 20 Dec 2026: "international/" exists).
FOLDER_CANDIDATES: tuple[str, ...] = ("international/",)
#: Polite manners for opendata.dwd.de (proposal: no published limit was found).
DWD_POLICY = HostPolicy(min_interval_s=0.25, max_concurrency=2, source="proposal, 20 Dec 2026")

FILE_RE = re.compile(r'href="(Z__C_EDZW_(\d{14})_bda01%2Csynop_bufr_[^"]*?_MW_\d+\.bin)"')

#: Raw BUFR files are kept this many days (dossier 5.9: "keep 30 days raw").
RAW_KEEP_DAYS = 30
#: Names in the state file are forgotten after this many days (the feed keeps about 24 h [obs-21]).
STATE_KEEP_DAYS = 3

MISSING_LONG = 2147483647
PRECIP_PERIODS_H = (1, 3, 6, 12, 24)
PHASE1 = ("t2m", "td2m", "wspd10", "mslp")

_ID_KEYS = ("blockNumber", "stationNumber", "wigosIdentifierSeries", "wigosIssuerOfIdentifier",
            "wigosIssueNumber", "wigosLocalIdentifierCharacter", "stationOrSiteName", "stationType",
            "year", "month", "day", "hour", "minute", "latitude", "longitude",
            "heightOfStationGroundAboveMeanSeaLevel")
_VALUE_KEYS = ("pressureReducedToMeanSeaLevel", "nonCoordinatePressure", "airTemperature",
               "dewpointTemperature", "relativeHumidity", "windDirection", "windSpeed", "cloudCoverTotal",
               "totalPrecipitationOrTotalWaterEquivalent", "totalPrecipitationPast24Hours", "timePeriod")
WANTED = frozenset(_ID_KEYS + _VALUE_KEYS)

STATION_TYPES = {0: "automatic", 1: "manned", 2: "hybrid"}


# --------------------------------------------------------------------------------------------------
# Listing and BUFR splitting (pure)
# --------------------------------------------------------------------------------------------------


def parse_listing(html: str) -> list[tuple[str, datetime]]:
    """(file name, time in the name) of every BUFR file in a directory listing, oldest first.

    The alias ``Z__C_EDZW_latest_...`` has no time and is skipped. Names are unquoted (%2C -> ',').
    """
    out = {}
    for m in FILE_RE.finditer(html):
        name = unquote(m.group(1))
        out[name] = datetime.strptime(m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return sorted(out.items(), key=lambda kv: (kv[1], kv[0]))


def split_bufr(data: bytes) -> list[bytes | None]:
    """Messages of a BUFR file, in order. A message whose length field or end marker is wrong gives
    None and the search goes on at the next 'BUFR'. Section 0 is 'BUFR', a 3-byte total length and the
    edition byte (editions 3 and 4 kept)."""
    out: list[bytes | None] = []
    i = 0
    while True:
        j = data.find(b"BUFR", i)
        if j < 0 or j + 8 > len(data):
            break
        length = int.from_bytes(data[j + 4:j + 7], "big")
        edition = data[j + 7]
        if edition in (3, 4) and length >= 8 and j + length <= len(data) and data[j + length - 4:j + length] == b"7777":
            out.append(data[j:j + length])
            i = j + length
        else:
            out.append(None)
            i = j + 4
    return out


# --------------------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------------------


def _clean(value: Any) -> Any:
    """ecCodes missing values (-1e100 or 2147483647) and blank strings become None."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if isinstance(value, (np.integer, int)):
        return None if int(value) in (MISSING_LONG, -MISSING_LONG - 1) else int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if (not np.isfinite(v) or abs(v) >= 1e99) else v
    return value


def extract_subsets(msg: bytes) -> tuple[dict[str, Any], list[list[tuple[str, Any]]]]:
    """Header keys and, per subset, the ordered (key name, value) pairs of the WANTED keys.

    Works on uncompressed messages (keys walked subset by subset) and compressed ones (one walk, each
    key read as an array over the subsets). Raises on a message ecCodes cannot read.
    """
    import eccodes

    h = eccodes.codes_new_from_message(msg)
    try:
        header = {k: eccodes.codes_get(h, k) for k in ("edition", "updateSequenceNumber", "compressedData",
                                                        "numberOfSubsets", "dataCategory")}
        ns = int(header["numberOfSubsets"])
        eccodes.codes_set(h, "unpack", 1)
        it = eccodes.codes_bufr_keys_iterator_new(h)
        names: list[str] = []
        try:
            while eccodes.codes_bufr_keys_iterator_next(it):
                names.append(eccodes.codes_bufr_keys_iterator_get_name(it))
        finally:
            eccodes.codes_bufr_keys_iterator_delete(it)
        subsets: list[list[tuple[str, Any]]] = []
        if int(header["compressedData"]) == 0:
            current: list[tuple[str, Any]] | None = None
            for k in names:
                base = k.rsplit("#", 1)[-1]
                if base == "subsetNumber":
                    current = []
                    subsets.append(current)
                    continue
                if current is None or base not in WANTED:
                    continue
                try:
                    current.append((base, _clean(eccodes.codes_get(h, k))))
                except Exception:  # noqa: BLE001 - one odd key never loses the subset
                    current.append((base, None))
        else:
            subsets = [[] for _ in range(ns)]
            for k in names:
                base = k.rsplit("#", 1)[-1]
                if base not in WANTED or not k.startswith("#"):
                    continue
                try:
                    size = eccodes.codes_get_size(h, k)
                    if eccodes.codes_get_native_type(h, k) is str:
                        vals = list(eccodes.codes_get_string_array(h, k)) if size > 1 else [eccodes.codes_get_string(h, k)]
                    else:
                        vals = list(eccodes.codes_get_array(h, k)) if size > 1 else [eccodes.codes_get(h, k)]
                except Exception:  # noqa: BLE001
                    vals = [None]
                if len(vals) == 1:
                    vals = vals * ns
                for s in range(min(ns, len(vals))):
                    subsets[s].append((base, _clean(vals[s])))
        return header, subsets
    finally:
        eccodes.codes_release(h)


@dataclass
class SubsetReport:
    """One decoded SYNOP subset: station metadata, time and values in archive units."""

    station_id: str
    wmo_id: str | None
    wigos_id: str | None
    name: str | None
    lat: float | None
    lon: float | None
    elev_m: float | None
    station_type: str
    obs_time: datetime
    values: dict[str, Any] = field(default_factory=dict)   # var -> value, precip -> [(value, period)]
    update_seq: int = 0
    message_hash: str = ""
    order: tuple[int, int, int] = (0, 0, 0)                 # (file, message, subset) for "latest"

    @property
    def completeness(self) -> int:
        return sum(1 for v in PHASE1 if self.values.get(v) is not None)


def k_to_c(k: float | None) -> float | None:
    """Kelvin to degrees C, kept to 0.01 (BUFR 0 12 101 precision) before the archive's 0.1 rounding."""
    return None if k is None else round(k - 273.15, 2)


def percent_to_okta(pct: float | None) -> float | None:
    """BUFR total cloud (per cent) to oktas: round(pct / 12.5); None above 100 (sky obscured)."""
    if pct is None or pct < 0 or pct > 100:
        return None
    return float(int(pct / 12.5 + 0.5))


#: Variables whose presence shows a subset is a real report and not a T/Td placeholder.
_PLACEHOLDER_OTHERS = ("rh2m", "wspd10", "wdir10", "mslp", "psta", "cloud_okta")


def is_placeholder_t_td(values: dict[str, Any]) -> bool:
    """True for a subset whose only values are T = Td = 273.15 K exactly (0.00 degC).

    Seen on 19 and 20 Dec 2026 (review N1, decoded from the stored raw files): Mamakan 30252
    at 12 UTC on 19 Dec has an original with T -28.4, Td -30.8 degC and MSLP 1027.0 hPa, and two
    corrections (update sequence 1 and 2) carrying only T = Td = 273.15 K; Vanzhil'kynak 23656 at
    00 UTC on 20 Dec is the same. Of the 84,325 subsets of 19 to 20 Dec, only these 3 have T = Td =
    0.00 with no wind, pressure, humidity or cloud; the 45 other T = Td = 0.00 subsets all carry
    wind or pressure and are kept. Such a subset's T and Td are dropped, so a placeholder correction
    can never replace a real report, whether both arrive in one poll or not."""
    return (values.get("t2m") == 0.0 and values.get("td2m") == 0.0
            and all(values.get(k) is None for k in _PLACEHOLDER_OTHERS))


def parse_subset(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any] | None:
    """Semantic reading of one subset's ordered (key, value) pairs (pure).

    Returns a dict with ids, time parts, position and values in archive units, or None when the
    subset has no usable station id or time. First occurrence wins for every key except
    precipitation, whose period comes from the ``timePeriod`` just before it.
    """
    first: dict[str, Any] = {}
    precip: dict[int, float] = {}
    last_period: Any = None
    for name, value in pairs:
        if name == "timePeriod":
            last_period = value
            continue
        if name == "totalPrecipitationOrTotalWaterEquivalent":
            if value is not None and isinstance(last_period, int) and -last_period in PRECIP_PERIODS_H:
                precip.setdefault(-last_period, value)
            continue
        if name == "totalPrecipitationPast24Hours":
            if value is not None:
                precip.setdefault(24, value)
            continue
        if name not in first:
            first[name] = value
        elif first[name] is None and name in _ID_KEYS:
            first[name] = value
    block, number = first.get("blockNumber"), first.get("stationNumber")
    wmo_id = f"{block:02d}{number:03d}" if isinstance(block, int) and isinstance(number, int) and \
        0 <= block <= 99 and 0 <= number <= 999 else None
    wigos_id = None
    series, issuer, issue, local = (first.get(k) for k in ("wigosIdentifierSeries", "wigosIssuerOfIdentifier",
                                                           "wigosIssueNumber", "wigosLocalIdentifierCharacter"))
    if isinstance(series, int) and isinstance(issuer, int) and isinstance(issue, int) and local and \
            re.fullmatch(r"[A-Za-z0-9]{1,16}", str(local)):
        wigos_id = f"{series}-{issuer}-{issue}-{local}"
    if wmo_id:
        station_id = f"S:{wmo_id}"
    elif wigos_id:
        station_id = f"S:{wigos_id}"
    else:
        return None
    parts = [first.get(k) for k in ("year", "month", "day", "hour", "minute")]
    if any(not isinstance(p, int) for p in parts):
        return None
    try:
        when = datetime(*parts, tzinfo=timezone.utc)  # type: ignore[misc]
    except ValueError:
        return None
    lat, lon = first.get("latitude"), first.get("longitude")
    if lat is not None and not -90 <= lat <= 90:
        lat = None
    if lon is not None:
        lon = ((lon + 180.0) % 360.0) - 180.0
    wspd, wdir = first.get("windSpeed"), first.get("windDirection")
    if wdir == 0 and wspd is not None and wspd > 0:
        wdir = None  # direction 0 with wind: variable (see the module doc), so no direction
    pres = first.get("pressureReducedToMeanSeaLevel")
    psta = first.get("nonCoordinatePressure")
    values: dict[str, Any] = {
        "t2m": k_to_c(first.get("airTemperature")),
        "td2m": k_to_c(first.get("dewpointTemperature")),
        "rh2m": first.get("relativeHumidity"),
        "wspd10": wspd,
        "wdir10": wdir,
        "mslp": None if pres is None else round(pres / 100.0, 2),
        "psta": None if psta is None else round(psta / 100.0, 2),
        "cloud_okta": percent_to_okta(first.get("cloudCoverTotal")),
    }
    if is_placeholder_t_td(values):
        values["t2m"] = values["td2m"] = None
    if precip:
        values["precip"] = [(max(v, 0.0), float(p)) for p, v in sorted(precip.items())]
    st = first.get("stationType")
    return {"station_id": station_id, "wmo_id": wmo_id, "wigos_id": wigos_id,
            "name": first.get("stationOrSiteName"), "lat": lat, "lon": lon,
            "elev_m": first.get("heightOfStationGroundAboveMeanSeaLevel"),
            "station_type": STATION_TYPES.get(st, "unknown") if isinstance(st, int) else "unknown",
            "obs_time": when, "values": values}


def decode_message(msg: bytes, *, file_index: int = 0, message_index: int = 0) -> list[SubsetReport]:
    """Every usable subset of one BUFR message as a SubsetReport."""
    header, subsets = extract_subsets(msg)
    usn = int(header.get("updateSequenceNumber") or 0)
    out = []
    for s, pairs in enumerate(subsets, start=1):
        parsed = parse_subset(pairs)
        if parsed is None:
            continue
        out.append(SubsetReport(**parsed, update_seq=usn, message_hash=report_hash(msg, str(s)),
                                order=(file_index, message_index, s)))
    return out


def decode_file(data: bytes, *, file_index: int = 0) -> tuple[list[SubsetReport], int]:
    """(reports, number of messages that could not be read) of one BUFR file."""
    reports: list[SubsetReport] = []
    bad = 0
    for m_i, msg in enumerate(split_bufr(data)):
        if msg is None:
            bad += 1
            continue
        try:
            reports.extend(decode_message(msg, file_index=file_index, message_index=m_i))
        except Exception as exc:  # noqa: BLE001 - one bad message never stops the file
            bad += 1
            log.warning("BUFR message %d of file %d skipped: %s", m_i, file_index, exc)
    return reports, bad


def keep_report(rep: SubsetReport) -> bool:
    """False for German (WMO block 10) reports off minute 00 [obs-7]; True otherwise."""
    if rep.wmo_id and rep.wmo_id.startswith("10") and rep.obs_time.minute != 0:
        return False
    return True


# --------------------------------------------------------------------------------------------------
# De-duplication and rows (pure)
# --------------------------------------------------------------------------------------------------


def _rank(rep: SubsetReport) -> tuple[int, int, tuple[int, int, int]]:
    return (rep.update_seq, rep.completeness, rep.order)


def reports_to_obs(reports: Iterable[SubsetReport]) -> pd.DataFrame:
    """De-duplicated long OBS rows (see the module doc for the rule)."""
    by_key: dict[tuple[str, datetime], list[SubsetReport]] = {}
    for rep in reports:
        if keep_report(rep):
            by_key.setdefault((rep.station_id, rep.obs_time), []).append(rep)
    rows: list[dict[str, Any]] = []
    dup_flag = schema.OBS_FLAGS["duplicate_resolved"]
    corr_flag = schema.OBS_FLAGS["corrected"]
    for (sid, when), reps in by_key.items():
        reps = sorted(reps, key=_rank, reverse=True)
        variables: set[str] = set()
        for r in reps:
            variables.update(k for k, v in r.values.items() if v is not None)
        for var in sorted(variables):
            if var == "precip":
                periods: dict[float, list[tuple[float, SubsetReport]]] = {}
                for r in reps:
                    for v, p in r.values.get("precip") or []:
                        periods.setdefault(p, []).append((v, r))
                for p, cands in periods.items():
                    v, r = cands[0]
                    flags = (corr_flag if r.update_seq > 0 else 0)
                    if len({round(c[0], 1) for c in cands}) > 1:
                        flags |= dup_flag
                    rows += obs_rows(sid, when, {"precip": [(v, p)]}, source="SYNOP", source_detail=SOURCE_ID,
                                     message_hash=r.message_hash, flags={"precip": flags})
                continue
            cands = [(r.values[var], r) for r in reps if r.values.get(var) is not None]
            v, r = cands[0]
            flags = corr_flag if r.update_seq > 0 else 0
            if len({float(schema.round01(c[0])) for c in cands}) > 1:
                flags |= dup_flag
            rows += obs_rows(sid, when, {var: v}, source="SYNOP", source_detail=SOURCE_ID,
                             message_hash=r.message_hash, flags={var: flags})
    return rows_to_frame(rows)


def reports_to_meta(reports: Iterable[SubsetReport]) -> pd.DataFrame:
    """Station metadata seen in the reports: the most recent subset with a position, per station."""
    best: dict[str, SubsetReport] = {}
    for rep in reports:
        if rep.lat is None or rep.lon is None:
            continue
        cur = best.get(rep.station_id)
        if cur is None or (rep.obs_time, rep.order) >= (cur.obs_time, cur.order):
            best[rep.station_id] = rep
    cols = ["station_id", "wmo_id", "wigos_id", "name", "lat", "lon", "elev_m", "station_type", "last_seen"]
    data = [{"station_id": r.station_id, "wmo_id": r.wmo_id, "wigos_id": r.wigos_id, "name": r.name,
             "lat": r.lat, "lon": r.lon, "elev_m": r.elev_m, "station_type": r.station_type,
             "last_seen": r.obs_time} for r in best.values()]
    df = pd.DataFrame(data, columns=cols)
    df["last_seen"] = pd.to_datetime(df["last_seen"], utc=True)
    return df


# --------------------------------------------------------------------------------------------------
# State, raw files and metadata store
# --------------------------------------------------------------------------------------------------


def raw_dir(data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).raw / "dwd_synop"


def state_path(data_dir: Path | None = None) -> Path:
    return raw_dir(data_dir) / "seen.json"


def meta_path(data_dir: Path | None = None) -> Path:
    """SYNOP station metadata gathered by the poller (read by mlb.obs.stations)."""
    return config.data_paths(data_dir).stations / "synop_meta.parquet"


def load_state(data_dir: Path | None = None) -> dict[str, str]:
    p = state_path(data_dir)
    if not p.exists():
        return {}
    return dict(json.loads(p.read_text(encoding="utf-8")).get("seen", {}))


def save_state(seen: dict[str, str], now: datetime, data_dir: Path | None = None) -> None:
    cutoff = now - timedelta(days=STATE_KEEP_DAYS)
    kept = {n: t for n, t in seen.items() if datetime.fromisoformat(t) >= cutoff}
    io.write_json_atomic({"source": SOURCE_ID, "seen": kept}, state_path(data_dir))


def merge_meta(new: pd.DataFrame, data_dir: Path | None = None) -> Path:
    """Add newly seen station metadata to the store; the most recent sighting wins."""
    import pyarrow as pa

    p = meta_path(data_dir)
    old = pd.read_parquet(p) if p.exists() else None
    df = pd.concat([old, new], ignore_index=True) if old is not None and len(old) else new
    df = df.sort_values("last_seen").drop_duplicates("station_id", keep="last").sort_values("station_id")
    return io.write_table_atomic(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False), p)


def read_meta(data_dir: Path | None = None) -> pd.DataFrame:
    p = meta_path(data_dir)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(
        columns=["station_id", "wmo_id", "wigos_id", "name", "lat", "lon", "elev_m", "station_type", "last_seen"])


def _prune_raw(now: datetime, data_dir: Path | None) -> None:
    root = raw_dir(data_dir)
    if not root.exists():
        return
    cutoff = (now - timedelta(days=RAW_KEEP_DAYS)).strftime("%Y%m%d")
    for d in root.iterdir():
        if d.is_dir() and d.name.isdigit() and d.name < cutoff:
            for f in d.iterdir():
                f.unlink()
            d.rmdir()


# --------------------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------------------


def make_session() -> PoliteSession:
    return PoliteSession(policies={"opendata.dwd.de": DWD_POLICY})


def find_folder(session: PoliteSession) -> tuple[str, str]:
    """(folder URL, its listing HTML): the first FOLDER_CANDIDATES entry that is listed under BASE_URL
    and holds BUFR files. Raises HttpError if none does."""
    parent = session.get_text(BASE_URL)
    for name in FOLDER_CANDIDATES:
        if f'href="{name}"' in parent:
            url = BASE_URL + name
            html = session.get_text(url)
            if parse_listing(html):
                return url, html
    raise HttpError(f"no SYNOP BUFR folder under {BASE_URL} (tried {FOLDER_CANDIDATES})", url=BASE_URL)


@dataclass
class PollResult:
    files_listed: int = 0
    files_new: int = 0
    bytes: int = 0
    messages_bad: int = 0
    reports: int = 0
    rows: int = 0
    rows_new: int = 0
    stations: int = 0
    first_file: str | None = None
    last_file: str | None = None


def poll_dwd(*, data_dir: Path | None = None, session: PoliteSession | None = None,
             max_files: int | None = None, keep_raw: bool = True, now: datetime | None = None) -> PollResult:
    """One poll: list the folder, download files not seen before (oldest first), decode, de-duplicate,
    merge into the OBS archive and the SYNOP station-metadata store, then record the names as seen.
    A file that fails to download is left for the next poll.

    At most ``max_files`` (default config.DWD_POLL_MAX_FILES), the oldest unseen ones, are taken per poll,
    so a backlog drains over several polls and each poll saves what it did (21 Dec 2026: on the server a
    poll over the whole day's backlog ran past its 15 min limit and was stopped before it saved anything,
    so every poll started again from zero)."""
    session = session or make_session()
    now = now or utc_now()
    res = PollResult()
    url, html = find_folder(session)
    files = parse_listing(html)
    res.files_listed = len(files)
    seen = load_state(data_dir)
    todo = [(n, t) for n, t in files if n not in seen]
    cap = config.DWD_POLL_MAX_FILES if max_files is None else max_files
    todo = todo[:max(1, int(cap))]
    reports: list[SubsetReport] = []
    done: list[str] = []
    for f_i, (name, ftime) in enumerate(todo):
        try:
            blob = session.get_bytes(url + name.replace(",", "%2C"))
        except HttpError as exc:
            log.warning("DWD file %s not fetched: %s", name, exc)
            continue
        res.bytes += len(blob)
        if keep_raw:
            dest = raw_dir(data_dir) / ftime.strftime("%Y%m%d") / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        reps, bad = decode_file(blob, file_index=f_i)
        res.messages_bad += bad
        reports.extend(reps)
        done.append(name)
    res.files_new = len(done)
    if done:
        res.first_file, res.last_file = done[0], done[-1]
    res.reports = len(reports)
    obs = reports_to_obs(reports)
    res.rows = len(obs)
    res.rows_new = write_new_obs(obs, data_dir)
    meta = reports_to_meta(reports)
    res.stations = len(meta)
    if len(meta):
        merge_meta(meta, data_dir)
    for name in done:
        seen[name] = now.isoformat()
    save_state(seen, now, data_dir)
    if keep_raw:
        _prune_raw(now, data_dir)
    return res


def decode_raw(day_dirs: Sequence[Path]) -> list[SubsetReport]:
    """Decode stored raw files again (for a re-run after a decoder change), oldest name first."""
    files = sorted((p for d in day_dirs for p in d.glob("*.bin")), key=lambda p: p.name)
    out: list[SubsetReport] = []
    for i, p in enumerate(files):
        out.extend(decode_file(p.read_bytes(), file_index=i)[0])
    return out


def placeholder_hashes(reports: Iterable[SubsetReport]) -> set[str]:
    """message_hash of every subset that is a T/Td placeholder (see :func:`is_placeholder_t_td`).

    The placeholder's T and Td are already None in ``reports`` (parse_subset drops them), so this
    looks for subsets with no phase-1 value at all except, possibly, precipitation."""
    out = set()
    for r in reports:
        v = r.values
        if all(v.get(k) is None for k in ("t2m", "td2m", *_PLACEHOLDER_OTHERS)):
            out.add(r.message_hash)
    return out


def repair_placeholders(*, data_dir: Path | None = None) -> dict[str, int]:
    """One-off archive repair for review N1 (20 Dec 2026): OBS rows written before
    :func:`is_placeholder_t_td` existed came from placeholder corrections and carry the 'corrected'
    flag, so the normal merge (mlb.obs.new_rows) would never let the original replace them.

    Re-decodes the stored raw files; every archive T or Td row whose message_hash is a placeholder
    subset is replaced by the re-decoded value for that key, or removed when no real report exists.
    Returns counts {'replaced': n, 'removed': n}. Touches nothing else."""
    days = sorted(p for p in raw_dir(data_dir).iterdir() if p.is_dir()) if raw_dir(data_dir).exists() else []
    reports = decode_raw(days)
    bad = placeholder_hashes(reports)
    if not bad:
        return {"replaced": 0, "removed": 0}
    fresh = reports_to_obs(reports)
    fresh = fresh.loc[fresh["variable"].isin(["t2m", "td2m"])]
    key = ["station_id", "obs_time", "variable"]
    replaced = removed = 0
    folder = config.data_paths(data_dir).obs
    for path in sorted(folder.glob("*.parquet")):
        old = io.read_frame(path, schema.OBS)
        hit = old["message_hash"].isin(bad) & old["variable"].isin(["t2m", "td2m"])
        if not hit.any():
            continue
        keys = old.loc[hit, key]
        new = fresh.merge(keys, on=key, how="inner")
        kept = old.loc[~hit]
        replaced += len(new)
        removed += int(hit.sum()) - len(new)
        io.write_frame(pd.concat([kept, new], ignore_index=True) if len(new) else kept, path, schema.OBS)
        log.info("%s: %d placeholder rows, %d replaced", path.name, int(hit.sum()), len(new))
    return {"replaced": replaced, "removed": removed}
