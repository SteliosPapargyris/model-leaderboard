"""METAR text parser (shared with the IEM back-fill) and the AWC METAR cache-file poller.

Feed [obs-1, obs-2]: https://aviationweather.gov/data/cache/metars.cache.csv.gz, rewritten every
minute with the latest report per station. Probed 20 Dec 2026: 245,886 bytes gzip, 5,042 lines
(header included), columns ``raw_text, station_id, observation_time, latitude, longitude, temp_c,
dewpoint_c, wind_dir_degrees, wind_speed_kt, ..., altim_in_hg, sea_level_pressure_mb, corrected, ...,
metar_type, elevation_m`` (sky_cover and cloud_base_ft_agl appear four times each). The cache file is
used, never per-station calls (task brief; [obs-2]).

Values come from the report text, so that AWC and IEM rows are normalised the same way:

- **Temperature and dewpoint:** the RMK group ``TsTTTsDDD`` (tenths of degC, s = 1 for below zero;
  ``////`` for a missing dewpoint; probed 20 Dec 2026 against AWC's own temp_c, see the tests) when present, else the main group ``TT/DD`` (``M`` for minus) in whole degrees, which sets the OBS
  flag ``whole_degree`` [method-42; dossier 4.5: outside North America nearly all reports].
- **Wind:** ``dddffGggKT``, ``MPS`` or ``KMH``; knots to m/s with 1 kt = 1852/3600 m/s (the
  international nautical mile, 1852 m), km/h divided by 3.6; both set the flag ``converted``.
  ``VRB`` keeps the speed and gives no direction; ``00000`` is calm (0 m/s); ``P`` (above) values are
  dropped. Probed 20 Dec 2026: Russian reports use MPS (e.g. ``16008MPS``, which AWC's own
  ``wind_speed_kt`` column gives as 16 kt).
- **Pressure:** the altimeter setting (``Q`` hPa or ``A`` inHg, QNH) is NEVER used as MSLP: QNH is
  reduced with the standard atmosphere, not the actual temperature, so it differs from MSLP. MSLP is
  taken only from the RMK group ``SLPppp`` (tenths of hPa, the leading 9 or 10 restored: ppp >= 500
  gives 900 + ppp/10, else 1000 + ppp/10). Probed 20 Dec 2026: ``SLP992`` with AWC's
  ``sea_level_pressure_mb`` 999.2; ``SLP062`` with 1006.2. Reports without it give no MSLP.
- ``COR`` sets the flag ``corrected``; ``NIL`` reports are skipped. Only the part before ``RMK`` is
  read for the main groups, and trend groups (``TEMPO``, ``BECMG``, ``NOSIG``) end the main part.
"""

from __future__ import annotations

import csv
import gzip
import io as _io
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from mlb import schema
from mlb.obs import obs_rows, report_hash, rows_to_frame, write_new_obs
from mlb.util.http import PoliteSession

log = logging.getLogger("mlb.obs.metar_awc")

SOURCE_ID = "awc_metar_cache"
CACHE_URL = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
STATIONS_URL = "https://aviationweather.gov/data/cache/stations.cache.json.gz"

KT_TO_MS = 1852.0 / 3600.0

_WIND = re.compile(r"^(?P<dir>\d{3}|VRB)(?P<spd>P?\d{2,3})(?:G(?P<gust>P?\d{2,3}))?(?P<unit>KT|MPS|KMH)$")
_TEMP = re.compile(r"^(?P<t>M?\d{2})/(?:(?P<d>M?\d{2})|/{1,2})?$")
_TGROUP = re.compile(r"(?:^|\s)T(?P<ts>[01])(?P<t>\d{3})(?:(?P<ds>[01])(?P<d>\d{3})|////)?(?=[\s;=]|$)")
_SLP = re.compile(r"(?:^|\s)SLP(?P<p>\d{3})(?=[\s;=]|$)")
_ICAO = re.compile(r"^[A-Z][A-Z0-9]{3}$")
_TIME = re.compile(r"^\d{6}Z$")
_TREND = {"TEMPO", "BECMG", "NOSIG", "RMK"}


@dataclass(frozen=True)
class Metar:
    """The values of one METAR, in archive units; None where absent."""

    icao: str
    day: int | None
    hour: int | None
    minute: int | None
    t2m: float | None
    td2m: float | None
    whole_degree: bool
    wspd10: float | None
    wdir10: float | None
    wind_converted: bool
    mslp: float | None
    corrected: bool
    nil: bool


def _temp(text: str) -> float:
    return -float(text[1:]) if text.startswith("M") else float(text)


def slp_hpa(ppp: str) -> float:
    """RMK SLPppp to hPa: 900 + ppp/10 when ppp >= 500, else 1000 + ppp/10 (SLP992 -> 999.2)."""
    v = int(ppp) / 10.0
    return round(900.0 + v if v >= 50.0 else 1000.0 + v, 1)


def parse_metar(text: str) -> Metar | None:
    """Parse one METAR or SPECI (pure). None when no ICAO id is found."""
    tokens = text.replace("=", " ").split()
    i = 0
    corrected = False
    while i < len(tokens) and tokens[i] in ("METAR", "SPECI", "COR"):
        corrected |= tokens[i] == "COR"
        i += 1
    if i >= len(tokens) or not _ICAO.match(tokens[i]):
        return None
    icao = tokens[i]
    i += 1
    day = hour = minute = None
    if i < len(tokens) and _TIME.match(tokens[i]):
        day, hour, minute = int(tokens[i][0:2]), int(tokens[i][2:4]), int(tokens[i][4:6])
        i += 1
    main: list[str] = []
    for tok in tokens[i:]:
        if tok in _TREND:
            break
        main.append(tok)
    nil = "NIL" in main
    corrected |= "COR" in main
    wspd = wdir = None
    converted = False
    t = td = None
    for tok in main:
        m = _WIND.match(tok)
        if m and wspd is None:
            spd = m["spd"]
            if not spd.startswith("P"):
                unit = m["unit"]
                raw = float(spd)
                wspd = raw * KT_TO_MS if unit == "KT" else (raw / 3.6 if unit == "KMH" else raw)
                converted = unit != "MPS"
                if m["dir"] != "VRB":
                    wdir = float(m["dir"])
            continue
        m = _TEMP.match(tok)
        if m and t is None:
            t = _temp(m["t"])
            td = _temp(m["d"]) if m["d"] else None
    whole = t is not None
    rmk = text.split(" RMK ", 1)[1] if " RMK " in text else ""
    m = _TGROUP.search(rmk)
    if m:
        t = (-1 if m["ts"] == "1" else 1) * int(m["t"]) / 10.0
        td = ((-1 if m["ds"] == "1" else 1) * int(m["d"]) / 10.0) if m["d"] else None
        whole = False
    m = _SLP.search(rmk)
    mslp = slp_hpa(m["p"]) if m else None
    return Metar(icao=icao, day=day, hour=hour, minute=minute, t2m=t, td2m=td, whole_degree=whole,
                 wspd10=wspd, wdir10=wdir, wind_converted=converted, mslp=mslp, corrected=corrected, nil=nil)


def metar_obs_rows(text: str, obs_time: datetime, *, source_detail: str) -> list[dict[str, Any]]:
    """Long OBS rows of one METAR (empty for NIL or unreadable reports). ``obs_time`` is the feed's own
    time column; a report whose day-hour-minute group disagrees with it gives no rows."""
    m = parse_metar(text)
    if m is None or m.nil:
        return []
    if m.day is not None and (m.day, m.hour, m.minute) != (obs_time.day, obs_time.hour, obs_time.minute):
        return []
    flags: dict[str, int] = {}
    corr = schema.OBS_FLAGS["corrected"] if m.corrected else 0
    whole = schema.OBS_FLAGS["whole_degree"] if m.whole_degree else 0
    conv = schema.OBS_FLAGS["converted"] if m.wind_converted else 0
    for var in ("t2m", "td2m"):
        flags[var] = corr | whole
    for var in ("wspd10", "wdir10"):
        flags[var] = corr | (conv if var == "wspd10" else 0)
    flags["mslp"] = corr
    values = {"t2m": m.t2m, "td2m": m.td2m, "wspd10": m.wspd10, "wdir10": m.wdir10, "mslp": m.mslp}
    return obs_rows(f"M:{m.icao}", obs_time, values, source="METAR", source_detail=source_detail,
                    message_hash=report_hash(normalise_text(text)), flags=flags)


def normalise_text(text: str) -> str:
    """The report text used for the hash: whitespace collapsed, a leading METAR or SPECI token and a
    trailing '=' removed. Probed 20 Dec 2026: AWC's raw_text starts with 'METAR ' and IEM's text does
    not, so without this the same report would hash differently in the two feeds."""
    tokens = text.replace("=", " ").split()
    while tokens and tokens[0] in ("METAR", "SPECI"):
        tokens = tokens[1:]
    return " ".join(tokens)


def read_cache_csv(blob: bytes) -> pd.DataFrame:
    """The AWC cache file (gzip CSV) as a frame of raw_text, station_id, obs_time (aware UTC) and the
    AWC-decoded temp_c, dewpoint_c, wind_speed_kt, sea_level_pressure_mb (kept for cross-checks)."""
    text = gzip.decompress(blob).decode("utf-8", errors="replace")
    reader = csv.reader(_io.StringIO(text))
    header = next(reader)
    idx = {name: header.index(name) for name in ("raw_text", "station_id", "observation_time", "temp_c",
                                                   "dewpoint_c", "wind_speed_kt", "sea_level_pressure_mb",
                                                   "latitude", "longitude", "elevation_m")}
    rows = [{k: (r[i] if i < len(r) else "") for k, i in idx.items()} for r in reader if r]
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df["obs_time"] = pd.to_datetime(df.pop("observation_time"), utc=True, errors="coerce")
    for c in ("temp_c", "dewpoint_c", "wind_speed_kt", "sea_level_pressure_mb", "latitude", "longitude", "elevation_m"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["obs_time"]).reset_index(drop=True)


def cache_to_obs(cache: pd.DataFrame, *, source_detail: str = SOURCE_ID,
                 station_ids: Iterable[str] | None = None) -> pd.DataFrame:
    """OBS rows of every report in a parsed cache frame (optionally only the given 'M:' station ids)."""
    keep = set(station_ids) if station_ids is not None else None
    rows: list[dict[str, Any]] = []
    for text, when in zip(cache["raw_text"], cache["obs_time"]):
        r = metar_obs_rows(str(text), when.to_pydatetime(), source_detail=source_detail)
        if keep is not None:
            r = [x for x in r if x["station_id"] in keep]
        rows += r
    df = rows_to_frame(rows)
    return df.drop_duplicates(subset=["station_id", "obs_time", "variable", "period_h"], keep="last")


@dataclass
class AwcResult:
    bytes: int = 0
    reports: int = 0
    rows: int = 0
    rows_new: int = 0
    last_modified: str | None = None


def poll_awc(*, data_dir: Path | None = None, session: PoliteSession | None = None,
             station_ids: Iterable[str] | None = None) -> AwcResult:
    """One poll of the AWC cache file: parse, and merge only new reports into the OBS archive."""
    session = session or PoliteSession()
    got = session.get(CACHE_URL)
    res = AwcResult(bytes=len(got.content), last_modified=got.headers.get("Last-Modified"))
    cache = read_cache_csv(got.content)
    res.reports = len(cache)
    obs = cache_to_obs(cache, station_ids=station_ids)
    res.rows = len(obs)
    res.rows_new = write_new_obs(obs, data_dir)
    return res


def fetch_station_meta(session: PoliteSession | None = None) -> list[dict[str, Any]]:
    """AWC station metadata (stations.cache.json.gz; probed 20 Dec 2026: 9,968 records with id, icaoId,
    wmoId, site, lat, lon, elev in m, country, siteType)."""
    import json

    session = session or PoliteSession()
    blob = session.get_bytes(STATIONS_URL)
    return json.loads(gzip.decompress(blob).decode("utf-8"))
