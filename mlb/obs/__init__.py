"""Observations and stations.

Modules (observation and stations modules):

- ``stations``   the station catalogue (DWD SYNOP BUFR metadata plus AWC METAR station metadata)
- ``synop_dwd``  DWD open-data international SYNOP BUFR poller and decoder [obs-21]
- ``metar_awc``  METAR text parser and the AWC cache-file poller [obs-1, obs-2]
- ``metar_iem``  IEM METAR archive back-fill [obs-4, obs-5]
- ``select``     one report per station, valid time and variable (dossier 6.4 item 7)
- ``qc``         observation QC flags: range, supersaturation, spike, persistence (dossier 6.4 items 1-3)
- ``poll`` and ``backfill``  the CLI targets of mlb.cli.DISPATCH ("obs-poll", "obs-backfill")

This file holds the helpers every feed shares: building long OBS rows, the report hash, and
:func:`write_new_obs`, which merges rows into the OBS archive through mlb.io.write_obs and counts
only rows that are really new.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from mlb import io, schema

#: OBS columns in schema order.
OBS_COLUMNS: tuple[str, ...] = tuple(schema.OBS.names)


def report_hash(raw: bytes | str, extra: str = "") -> str:
    """First 16 hex characters of sha256(raw + extra) (schema.OBS.message_hash).

    METAR: the report text. BUFR: the message bytes plus ``extra`` = the subset number.
    """
    data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    return hashlib.sha256(data + extra.encode("utf-8")).hexdigest()[:16]


def obs_rows(station_id: str, obs_time: datetime, values: Mapping[str, Any], *, source: str,
             source_detail: str, message_hash: str, flags: Mapping[str, int] | None = None,
             periods: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Long OBS rows of one report: one row per variable whose value is not None or NaN.

    ``values`` maps a config.VARIABLES id to a value in archive units, or for a period variable
    (precip, gust10) to a list of (value, period_h) pairs. ``flags`` maps a variable to its
    schema.OBS_FLAGS bits.
    """
    flags = flags or {}
    out: list[dict[str, Any]] = []
    for var, val in values.items():
        pairs: Iterable[tuple[Any, float | None]]
        if isinstance(val, list):
            pairs = val
        else:
            pairs = [(val, (periods or {}).get(var))]
        for v, period in pairs:
            if v is None or pd.isna(v):
                continue
            out.append({"station_id": station_id, "obs_time": obs_time, "variable": var,
                        "value": float(v), "period_h": None if period is None else float(period),
                        "source": source, "source_detail": source_detail,
                        "flags": int(flags.get(var, 0)), "message_hash": message_hash})
    return out


def rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """OBS rows (dicts) as a frame in schema order; an empty list gives an empty OBS frame."""
    if not rows:
        return schema.empty_frame(schema.OBS)
    df = pd.DataFrame(rows, columns=list(OBS_COLUMNS))
    df["obs_time"] = pd.to_datetime(df["obs_time"], utc=True)
    df["period_h"] = pd.to_numeric(df["period_h"], errors="coerce").astype("float64")
    return df


def _key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The OBS key with a period_h that compares equal when null (-1 stands for null)."""
    out = df[["station_id", "obs_time", "variable"]].copy()
    out["obs_time"] = pd.to_datetime(out["obs_time"], utc=True)
    out["_p"] = pd.to_numeric(df["period_h"], errors="coerce").fillna(-1.0).round(3).to_numpy()
    return out


def new_rows(df: pd.DataFrame, existing: pd.DataFrame, *, prefer_existing: bool = False) -> pd.DataFrame:
    """Rows of ``df`` that would change the archive ``existing`` (pure; both in OBS form).

    - A row whose key, value and flags already exist is dropped (a repeat, even if the report text
      differs in form, e.g. AWC's 'METAR ' prefix).
    - With ``prefer_existing`` (back-fill), any row whose key exists is dropped: the live feed's copy
      is kept and an archive never overwrites it.
    - A row that would replace a corrected report (OBS_FLAGS 'corrected') by an uncorrected one is
      dropped, so a late re-send of the original never undoes a correction [obs-17].
    Otherwise the row is kept and will replace the old one (newest wins, mlb.io).
    """
    if not len(df):
        return df
    if not len(existing):
        return df
    new_k = _key_frame(df)
    old_k = _key_frame(existing)
    old_k["_old_value"] = schema.round01(existing["value"].astype("float64")).to_numpy()
    old_k["_old_hash"] = existing["message_hash"].to_numpy()
    old_k["_old_flags"] = existing["flags"].astype("int64").to_numpy()
    old_k = old_k.drop_duplicates(subset=["station_id", "obs_time", "variable", "_p"], keep="last")
    joined = new_k.reset_index().merge(old_k, on=["station_id", "obs_time", "variable", "_p"], how="left")
    joined = joined.set_index("index").loc[df.index]
    present = joined["_old_hash"].notna().to_numpy()
    same = present & (joined["_old_value"].to_numpy() == schema.round01(df["value"].astype("float64")).to_numpy()) & (
        joined["_old_flags"].fillna(-1).astype("int64").to_numpy() == df["flags"].astype("int64").to_numpy())
    corrected = schema.OBS_FLAGS["corrected"]
    old_corr = present & ((joined["_old_flags"].fillna(0).astype("int64").to_numpy() & corrected) != 0)
    new_corr = (df["flags"].astype("int64").to_numpy() & corrected) != 0
    drop = same | (old_corr & ~new_corr)
    if prefer_existing:
        drop = drop | present
    return df.loc[~drop]


def write_new_obs(df: pd.DataFrame, data_dir: Path | None = None, *, prefer_existing: bool = False) -> int:
    """Merge ``df`` into the OBS archive (mlb.io.write_obs, one file per UTC day of obs_time) and
    return the number of rows that were new or changed (see :func:`new_rows`)."""
    if not len(df):
        return 0
    df = schema.validate_frame(df, schema.OBS)
    t0 = df["obs_time"].min().to_pydatetime()
    t1 = df["obs_time"].max().to_pydatetime() + timedelta(seconds=1)
    existing = io.read_obs(t0, t1, data_dir, station_ids=df["station_id"].unique())
    fresh = new_rows(df, existing, prefer_existing=prefer_existing)
    if len(fresh):
        io.write_obs(fresh, data_dir)
    return int(len(fresh))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
