"""Report choice: one observation per station, valid time and variable (dossier 6.4 item 7).

Rule [landscape-9, dossier 6.4]: among the reports within plus or minus ``window_min`` minutes of the
valid time, take SYNOP before METAR (config.OBS_SOURCES priority: DWD SYNOP 1, AWC METAR 2, IEM METAR 3),
then the report nearest in time; on an exact tie in time, the report before the valid time (proposal:
it is the one a forecaster would have had). De-duplicated subsets are already resolved in the archive
(mlb.obs.synop_dwd).

Linked stations: when the catalogue links a METAR site to a SYNOP station (STATIONS.icao filled on an
'S:' row, mlb.obs.stations), that site's METAR rows count as reports of the SYNOP station, so its
METAR fills a gap in its SYNOP and never makes a second case at the same place.

Period variables (precip, gust10) are not chosen here: their totals must tile exactly (dossier 4.5).
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

from mlb import config

#: Variables chosen by default: the phase-1 parameters.
DEFAULT_VARIABLES: tuple[str, ...] = tuple(config.PARAM_IDS)

OUT_COLUMNS = ("station_id", "valid_time", "variable", "value", "obs_time", "report_station_id",
               "source", "source_detail", "flags", "message_hash", "dt_min")


def _ns(times: pd.Series) -> np.ndarray:
    """Aware UTC times as int64 nanoseconds since 1970 (whatever the frame's time unit)."""
    return pd.to_datetime(times, utc=True).dt.tz_localize(None).to_numpy("datetime64[ns]").astype(np.int64)


def _ns1(t: pd.Timestamp) -> np.int64:
    return np.datetime64(pd.Timestamp(t).tz_convert("UTC").tz_localize(None), "ns").astype(np.int64)


def link_map(stations: pd.DataFrame | None) -> dict[str, str]:
    """'M:ICAO' -> 'S:...' for METAR sites linked to a SYNOP station in the catalogue."""
    if stations is None or not len(stations):
        return {}
    s = stations[stations["station_id"].str.startswith("S:") & stations["icao"].notna()]
    return {f"M:{i}": sid for i, sid in zip(s["icao"], s["station_id"])}


def select_reports(obs: pd.DataFrame, valid_times: Iterable[datetime], window_min: float = config.REPORT_WINDOW_MIN,
                   *, stations: pd.DataFrame | None = None,
                   variables: Iterable[str] | None = DEFAULT_VARIABLES) -> pd.DataFrame:
    """One row per (station_id, valid_time, variable) with the chosen report (pure).

    Columns: station_id (after linking), valid_time, variable, value, obs_time, report_station_id
    (the station id the report was filed under), source, source_detail, flags, message_hash, dt_min
    (obs_time minus valid_time, minutes).
    """
    vts = pd.DatetimeIndex(pd.to_datetime(list(valid_times), utc=True)).unique().sort_values()
    if not len(obs) or not len(vts):
        return pd.DataFrame(columns=list(OUT_COLUMNS))
    df = obs
    if variables is not None:
        df = df[df["variable"].isin(list(variables))]
    df = df[~df["variable"].map(lambda v: config.VARIABLES[v].period)]
    if not len(df):
        return pd.DataFrame(columns=list(OUT_COLUMNS))
    links = link_map(stations)
    df = df.assign(report_station_id=df["station_id"],
                   station_id=df["station_id"].map(lambda s: links.get(s, s)),
                   _prio=df["source_detail"].map(lambda s: config.OBS_SOURCES[s].priority))
    times = pd.to_datetime(df["obs_time"], utc=True)
    window = pd.Timedelta(minutes=window_min)
    tvals = _ns(times)
    order = np.argsort(tvals, kind="stable")
    sorted_t = tvals[order]
    parts = []
    for vt in vts:
        lo = np.searchsorted(sorted_t, _ns1(vt - window), side="left")
        hi = np.searchsorted(sorted_t, _ns1(vt + window), side="right")
        if hi <= lo:
            continue
        part = df.iloc[order[lo:hi]].copy()
        dt = (pd.to_datetime(part["obs_time"], utc=True) - vt) / pd.Timedelta(minutes=1)
        part["valid_time"] = vt
        part["dt_min"] = dt.to_numpy()
        part["_abs"] = np.abs(dt.to_numpy())
        part["_after"] = (dt.to_numpy() > 0).astype(int)
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=list(OUT_COLUMNS))
    cand = pd.concat(parts, ignore_index=True)
    cand = cand.sort_values(["station_id", "valid_time", "variable", "_prio", "_abs", "_after"], kind="stable")
    best = cand.drop_duplicates(["station_id", "valid_time", "variable"], keep="first")
    return best[list(OUT_COLUMNS)].reset_index(drop=True)
