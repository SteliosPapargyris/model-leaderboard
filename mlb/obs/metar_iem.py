"""IEM ASOS/METAR archive back-fill [obs-4, obs-5].

Service: https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py. Its help page (read 20 Dec 2026)
says: GET only; ``data=metar`` returns the report text; with no ``station`` the request covers every
station of every network but at most 24 hours; ``sts`` and ``ets`` give the window; ``tz`` the time
zone of the output; ``report_type`` 1 (HFMETAR), 3 (routine) and 4 (specials); a 1 s per-IP throttle
(429 when exceeded, 503 under load), and the author's own advice "Just make an hourly request for all
stations and be done with it in one shot".

So global stations are requested as ONE all-station request per UTC day (``sts`` 00:00, ``ets`` 24:00,
``report_type=3,4``, ``tz=UTC``), and the rows are kept only for the catalogue's METAR stations. The
reports go through the same parser as AWC (mlb.obs.metar_awc.parse_metar), so both feeds are normalised
the same way. Probed 20 Dec 2026 with LGAV and EGLL: columns ``station,valid,...,metar``, times
``2026-12-19 11:20`` in UTC; EGLL texts begin with ``COR``.

Back-fill never overwrites a row the live AWC feed already wrote (write_new_obs prefer_existing).
"""

from __future__ import annotations

import csv
import io as _io
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from mlb.obs import rows_to_frame, utc_now, write_new_obs
from mlb.obs.metar_awc import metar_obs_rows
from mlb.util.http import PoliteSession

log = logging.getLogger("mlb.obs.metar_iem")

SOURCE_ID = "iem_asos"
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
#: The largest window of one all-station request (help page, read 20 Dec 2026).
MAX_WINDOW_H = 24


def request_params(start: datetime, end: datetime) -> dict[str, str]:
    """Query of one all-station request for start <= valid < end (at most 24 h)."""
    if end - start > timedelta(hours=MAX_WINDOW_H):
        raise ValueError("IEM all-station requests cover at most 24 h")
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return {"data": "metar", "tz": "UTC", "format": "onlycomma", "missing": "empty",
            "report_type": "3,4", "sts": start.strftime(fmt), "ets": end.strftime(fmt)}


def parse_csv(text: str) -> pd.DataFrame:
    """The service's CSV (station, valid, metar) as a frame with an aware UTC obs_time."""
    reader = csv.reader(_io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return pd.DataFrame(columns=["station", "obs_time", "metar"])
    i_st, i_valid, i_metar = header.index("station"), header.index("valid"), header.index("metar")
    rows = [(r[i_st], r[i_valid], r[i_metar]) for r in reader if len(r) > max(i_st, i_valid, i_metar)]
    df = pd.DataFrame(rows, columns=["station", "valid", "metar"])
    df["obs_time"] = pd.to_datetime(df.pop("valid"), format="%Y-%m-%d %H:%M", utc=True, errors="coerce")
    return df.dropna(subset=["obs_time"]).reset_index(drop=True)


def to_obs(df: pd.DataFrame, station_ids: Iterable[str] | None = None) -> pd.DataFrame:
    """OBS rows of the reports, optionally only for the given 'M:' station ids."""
    keep = set(station_ids) if station_ids is not None else None
    rows: list[dict[str, Any]] = []
    for text, when in zip(df["metar"], df["obs_time"]):
        r = metar_obs_rows(str(text), when.to_pydatetime(), source_detail=SOURCE_ID)
        if keep is not None:
            r = [x for x in r if x["station_id"] in keep]
        rows += r
    out = rows_to_frame(rows)
    return out.drop_duplicates(subset=["station_id", "obs_time", "variable", "period_h"], keep="last")


def day_windows(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """UTC-day windows covering start <= t < end, each cut to [start, end)."""
    out = []
    day = start.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end:
        nxt = day + timedelta(days=1)
        out.append((max(day, start), min(nxt, end)))
        day = nxt
    return out


@dataclass
class IemResult:
    windows: list[str] = field(default_factory=list)
    bytes: int = 0
    reports: int = 0
    rows: int = 0
    rows_new: int = 0
    per_day: dict[str, int] = field(default_factory=dict)


def backfill_iem(start: datetime, end: datetime, *, station_ids: Iterable[str] | None = None,
                 data_dir: Path | None = None, session: PoliteSession | None = None,
                 now: datetime | None = None) -> IemResult:
    """Fetch every METAR for start <= valid < min(end, now), one all-station request per UTC day,
    and merge the catalogue stations' rows into the OBS archive without overwriting live rows."""
    session = session or PoliteSession(timeout=(30.0, 900.0))
    now = now or utc_now()
    end = min(end, now)
    ids = list(station_ids) if station_ids is not None else None
    res = IemResult()
    for w0, w1 in day_windows(start, end):
        got = session.get(URL, params=request_params(w0, w1), max_bytes=400 * 1024 * 1024)
        res.bytes += len(got.content)
        df = parse_csv(got.content.decode("utf-8", errors="replace"))
        res.reports += len(df)
        obs = to_obs(df, ids)
        res.rows += len(obs)
        n = write_new_obs(obs, data_dir, prefer_existing=True)
        res.rows_new += n
        tag = w0.strftime("%Y-%m-%d")
        res.windows.append(f"{w0.isoformat()} to {w1.isoformat()}: {len(df)} reports, {len(obs)} rows, {n} new")
        res.per_day[tag] = res.per_day.get(tag, 0) + n
        log.info("IEM %s", res.windows[-1])
    return res
