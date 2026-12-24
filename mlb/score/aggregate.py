"""Homogenised daily sums and scoring windows (dossier 5.9, 6.5, 6.6).

Homogenisation inside one run: a case (station, run, lead, variable) enters the sums only when its
qc_flag is 0 and every model present for that (run, variable, lead) has it, so n is the same for every
model of one DAILY_SUMS key (event equalisation [method-41], WMO's "smallest common denominator"
[method-8]). Across days, mlb.score.rank keeps only the run dates where every ranked model is present,
and lists models with under config.MODEL_RUN_AVAILABILITY of the expected runs below the line.

Windows count run dates (the UTC date of run_init). For lead L the window ends at the newest run date
whose valid time plus SCORE_DELAY_H has passed, so every lead holds the same number of runs.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mlb import config, io, schema
from mlb.score import metrics, qc

log = logging.getLogger("mlb.score.aggregate")

RUN_KEY = ["run_init", "variable", "lead_h"]

#: The DAILY_SUMS layout and rules, kept in each run's stamp: a change makes every run of the export's reach scored
#: once more from its PAIRS file (stale_runs). 2: the count of close forecasts, n_close, and the rows of the yardstick
#: config.NO_CHANGE (24 Dec 2026).
SUMS_VERSION = 2


def homogeneous_mask(pairs: pd.DataFrame) -> np.ndarray:
    """True for rows of cases that pass QC and are held by every model present at their
    (run_init, variable, lead_h). A model is present when it has any row there."""
    if not len(pairs):
        return np.zeros(0, dtype=bool)
    present = pairs.groupby(RUN_KEY, observed=True)["model"].transform("nunique")
    ok = pairs["qc_flag"].astype("int64") == schema.QC_OK
    held = ok.groupby([pairs[c] for c in qc.CASE_KEY], observed=True).transform("sum")
    return (ok & (held == present)).to_numpy()


def start_reports(run: datetime, data_dir: Path | None = None) -> pd.DataFrame:
    """Each station's report at the start of ``run``, as (station_id, variable, start): the forecast "no change" of the
    whole run (config.NO_CHANGE). Taken from the PAIRS file of the run 12 h earlier at +12 h, or of the runs 24, 36 or
    48 h earlier at that lead time where it is missing; only reports that passed every check."""
    cols = ["station_id", "variable", "obs"]
    for h in (12, 24, 36, 48):
        p = io.pairs_path(run - timedelta(hours=h), data_dir)
        if not p.exists():
            continue
        t = pq.read_table(p, columns=cols, filters=[("lead_h", "=", h), ("qc_flag", "=", schema.QC_OK)])
        if t.num_rows:   # one row per model, all with the same report
            return t.to_pandas().drop_duplicates(cols[:2]).rename(columns={"obs": "start"}).reset_index(drop=True)
    return pd.DataFrame({"station_id": pd.Series(dtype=object), "variable": pd.Series(dtype=object), "start": pd.Series(dtype="float64")})


def daily_sums_from_pairs(pairs: pd.DataFrame, start: pd.DataFrame | None = None) -> pd.DataFrame:
    """DAILY_SUMS rows from PAIRS rows: one per (date, run_hour, model, variable, region, lead_h) for
    every model present at that (run, variable, lead); n = 0 rows are kept so a present model's run
    still counts. e = fc_corr - obs (fc_corr equals fc_raw when HEIGHT_CORRECTION is off).
    ``start``: start_reports() of the one run in ``pairs``; adds the rows of config.NO_CHANGE, on the same cases
    as the models, less those of stations without a report at the start."""
    cols = list(schema.DAILY_SUMS.names)
    if not len(pairs):
        return schema.empty_frame(schema.DAILY_SUMS)
    p = pairs.copy()
    p["run_init"] = schema.as_utc(p["run_init"], "run_init")
    keep = p.loc[homogeneous_mask(p)].copy()
    present = p[["run_init", "run_hour", "model", "variable", "lead_h"]].drop_duplicates()
    if start is not None and len(start) and len(keep):
        same = keep.drop_duplicates(qc.CASE_KEY).merge(start, on=["station_id", "variable"], how="inner")
        same = same.assign(fc_corr=same["start"], model=config.NO_CHANGE)
        keep = pd.concat([keep, same[list(keep.columns)]], ignore_index=True)
        present = pd.concat([present, same[list(present.columns)].drop_duplicates()], ignore_index=True)
    f = schema.round01(keep["fc_corr"].astype("float64")).to_numpy()
    o = schema.round01(keep["obs"].astype("float64")).to_numpy()
    e = metrics.errors(f, o)
    large = keep["variable"].map(lambda v: config.PARAMS[v].large_error).astype("float64").to_numpy()
    close = keep["variable"].map(lambda v: config.PARAMS[v].close).astype("float64").to_numpy()
    keep = keep.assign(e=e, e2=e * e, ae=np.abs(e), f=f, f2=f * f, o=o, o2=o * o, fo=f * o,
                       lg=(np.abs(e) > large).astype("int64"), cl=(np.abs(e) <= close).astype("int64"))
    group = ["run_init", "model", "variable", "lead_h"]
    out = []
    for region in config.REGION_IDS:
        col = config.REGIONS[region].column
        sub = keep if col is None else keep.loc[keep[col].astype(bool)]
        g = sub.groupby(group, observed=True).agg(
            n=("e", "size"), sum_e=("e", "sum"), sum_e2=("e2", "sum"), sum_abs_e=("ae", "sum"),
            sum_f=("f", "sum"), sum_f2=("f2", "sum"), sum_o=("o", "sum"), sum_o2=("o2", "sum"),
            sum_fo=("fo", "sum"), n_large_err=("lg", "sum"), n_close=("cl", "sum")).reset_index()
        r = present.merge(g, on=group, how="left")
        r["region"] = region
        out.append(r)
    s = pd.concat(out, ignore_index=True)
    for c in ("sum_e", "sum_e2", "sum_abs_e", "sum_f", "sum_f2", "sum_o", "sum_o2", "sum_fo"):
        s[c] = s[c].fillna(0.0).astype("float64")
    s["n"] = s["n"].fillna(0).astype("int32")
    has_large = s["variable"].map(lambda v: config.PARAMS[v].large_error is not None)
    s["n_large_err"] = s["n_large_err"].fillna(0).astype("Int32").where(has_large, pd.NA)
    s["n_close"] = s["n_close"].fillna(0).astype("Int32")
    s["date"] = s["run_init"].dt.date
    s["run_hour"] = s["run_hour"].astype("int8")
    s["lead_h"] = s["lead_h"].astype("int16")
    return s[cols].sort_values(["date", "run_hour", "variable", "region", "lead_h", "model"]).reset_index(drop=True)


def _pairs_version(ppath: Path) -> dict[str, int]:
    st = ppath.stat()
    return {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size), "sums": SUMS_VERSION}


def run_is_scored(run: datetime, data_dir: Path | None = None) -> bool:
    """True when the run's stamp names the current version (mtime and size) of its PAIRS file and SUMS_VERSION."""
    ppath, stamp = io.pairs_path(run, data_dir), io.scored_stamp_path(run, data_dir)
    if not ppath.exists() or not stamp.exists():
        return False
    try:
        with open(stamp, encoding="utf-8") as f:
            return json.load(f) == _pairs_version(ppath)
    except (OSError, ValueError):
        return False


def score_run(run: datetime, *, force: bool = False, data_dir: Path | None = None) -> int:
    """Write the DAILY_SUMS rows of one run time; returns rows written.

    Without ``force`` a run is skipped only when its own stamp (io.scored_stamp_path) records the
    current version of its PAIRS file. The skip used to compare the per-date daily-sums file with the
    pairs file, so scoring the 00 UTC run of a date made the 12 UTC run of that date look done and its
    new leads were never scored (review C1, 20 Dec 2026)."""
    run = run.astimezone(timezone.utc)
    ppath = io.pairs_path(run, data_dir)
    if not ppath.exists():
        return 0
    if not force and run_is_scored(run, data_dir):
        return 0
    version = _pairs_version(ppath)
    start = start_reports(run, data_dir)
    total = 0
    for var in config.PARAM_IDS:  # one variable at a time keeps memory to a quarter of the run
        part = io.read_frame(ppath, schema.PAIRS, filters=[("variable", "=", var)])
        if not len(part):
            continue
        sums = daily_sums_from_pairs(part, start)
        io.write_daily_sums(sums, data_dir)
        total += len(sums)
    if _pairs_version(ppath) == version:  # pairs unchanged while scoring: record it
        io.write_json_atomic(version, io.scored_stamp_path(run, data_dir))
    return total


def stale_runs(newest: datetime, data_dir: Path | None = None) -> list[datetime]:
    """Runs whose DAILY_SUMS were written under an older SUMS_VERSION and that a board can still use: from ``newest``
    back over the longest window, the longest lead and two days. The score job looks back 31 days only, while the
    30-day window at +240 h reaches 40 days back, so without this the oldest run dates kept no n_close and the long
    leads had no close share until those dates left the window (24 Dec 2026)."""
    reach = newest - timedelta(days=max(w.days for w in config.WINDOWS) + 2, hours=max(config.LEADS) + config.SCORE_DELAY_H)
    out = []
    for run in io.list_pairs_runs(data_dir):
        stamp = io.scored_stamp_path(run, data_dir)
        if not (reach <= run <= newest) or not stamp.exists():
            continue
        try:
            with open(stamp, encoding="utf-8") as f:
                old = json.load(f).get("sums", 1) != SUMS_VERSION
        except (OSError, ValueError, AttributeError):
            old = True
        if old:
            out.append(run)
    return out


def score_runs(runs: Sequence[datetime], *, force: bool = False, data_dir: Path | None = None) -> int:
    """CLI ``score`` target: homogenise PAIRS of each run and write DAILY_SUMS; returns rows written. Runs of the
    boards' reach whose sums are of an older layout are scored once more too (stale_runs)."""
    todo = set(runs)
    if todo:
        todo |= set(stale_runs(max(todo), data_dir))
    return sum(score_run(r, force=force and r in runs, data_dir=data_dir) for r in sorted(todo))


# --------------------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------------------


def run_time(day: date, run_hour: int) -> datetime:
    return datetime(day.year, day.month, day.day, run_hour, tzinfo=timezone.utc)


def lead_window(run_hour: int, lead_h: int, days: int, now: datetime) -> list[date]:
    """The ``days`` run dates of the window at one lead, oldest first: ending at the newest date whose
    run + lead + SCORE_DELAY_H is not after ``now``."""
    now = now.astimezone(timezone.utc)
    last = (now - timedelta(hours=lead_h + config.SCORE_DELAY_H)).date()
    if run_time(last, run_hour) + timedelta(hours=lead_h + config.SCORE_DELAY_H) > now:
        last -= timedelta(days=1)
    return [last - timedelta(days=days - 1 - i) for i in range(days)]


def is_provisional(day: date, run_hour: int, lead_h: int, now: datetime) -> bool:
    """Valid time within config.PROVISIONAL_DAYS of ``now``: the score may still change (dossier 5.6)."""
    valid = run_time(day, run_hour) + timedelta(hours=lead_h)
    return valid > now - timedelta(days=config.PROVISIONAL_DAYS)


def date_span(now: datetime, days: int) -> tuple[date, date]:
    """Oldest and newest run dates any lead of a ``days`` window can use."""
    first = lead_window(max(config.RUN_HOURS), max(config.LEADS), days, now)[0]
    last = lead_window(min(config.RUN_HOURS), min(config.LEADS), days, now)[-1]
    return first, last
