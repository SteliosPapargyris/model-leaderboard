"""24-hour forecast precipitation at the stations: one file per model run, fc_rain/<model>/<YYYYMMDDHH>.parquet.

Rows follow the FC schema with variable 'precip', accum_h 24, lead_h the window's end (config.rain_leads:
windows end at 06 UTC) and the value in mm at the nearest grid cell, as for the other variables.

Each feed gives rain in one of three forms (probed on the 21 Dec 2026 00 UTC run, 22 Dec; RECORD.md):

- the total since the run started, at every step: IFS 0.25 'tp' (units m), AIFS Single 'tp' (kg m**-2),
  GFS 0.25 and AIGFS 'APCP:surface' records '0-N hour acc' (kg m**-2; '0-1 day acc' at +24 h), ICON and
  AICON 'TOT_PREC' (kg m**-2). A window is the total at its end minus the total at its start.
- a 24 h total ending at the step: GEM GDPS 'Precip-Accum24h_Sfc', GRIB2 discipline 0, category 1,
  number 8 with stepRange end-24 to end. ecCodes names it 'unknown' with units 'unknown' (tables version
  4), so its unit is taken as kg m**-2: the global mean of the 24 h ending +30 h was 2.58, against
  3.16 mm for IFS's 0-30 h total.
- 6 h totals ending at each step: CIRA GraphCast 'apcp' ("6-hr accumulated precipitation", m). A window is
  the sum of its four. That apcp at lead L covers L-6 h to L was checked against GFS's 0-6 h total of the
  same run: correlation 0.80 with apcp at +6 h, 0.58 with apcp at +12 h.

GEML has no precipitation field. The fetchers implement ``fetch_rain(run, stations)``; this module holds the
window arithmetic, the rows, the files and the pass of the forecast clock (fetch_rain_due).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import config, io, schema

log = logging.getLogger("mlb.fc.rain")

VARIABLE = "precip"
#: A window total a little below zero is packing noise of two large totals and becomes 0; below this
#: (mm) the field is not trusted and the station is left out.
NEGATIVE_TOLERANCE_MM = 0.5


# --------------------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------------------


def window_leads(model_id: str, run_hour: int) -> tuple[int, ...]:
    """Window-end leads of the model for a run hour (config.model_rain_leads)."""
    return config.model_rain_leads(model_id, run_hour)


def boundary_steps(ends: Sequence[int], accum_h: int = config.RAIN_ACCUM_H) -> tuple[int, ...]:
    """Steps whose totals since the start give the windows ending at ``ends``: each end and each start."""
    return tuple(sorted({int(e) for e in ends} | {int(e) - accum_h for e in ends}))


def bucket_steps(ends: Sequence[int], bucket_h: int = 6, accum_h: int = config.RAIN_ACCUM_H) -> tuple[int, ...]:
    """Steps whose ``bucket_h`` totals (each ending at its step) tile the windows ending at ``ends``."""
    k = accum_h // bucket_h
    return tuple(sorted({int(e) - bucket_h * i for e in ends for i in range(k)}))


def _clean(w: np.ndarray, what: str) -> np.ndarray:
    w = np.asarray(w, dtype="float64").copy()
    bad = w < -NEGATIVE_TOLERANCE_MM
    if bad.any():
        log.warning("%s: %d stations with a window total below -%.1f mm left out", what, int(bad.sum()),
                    NEGATIVE_TOLERANCE_MM)
        w[bad] = np.nan
    w[(w < 0) & ~bad] = 0.0
    return w


def windows_from_totals(totals: Mapping[int, np.ndarray], ends: Sequence[int],
                        accum_h: int = config.RAIN_ACCUM_H) -> dict[int, np.ndarray]:
    """Window totals from totals since the run started: total(end) - total(end - accum_h)."""
    return {int(e): _clean(np.asarray(totals[int(e)], dtype="float64")
                           - np.asarray(totals[int(e) - accum_h], dtype="float64"), f"window ending +{e} h")
            for e in ends}


def windows_from_buckets(buckets: Mapping[int, np.ndarray], ends: Sequence[int], bucket_h: int = 6,
                         accum_h: int = config.RAIN_ACCUM_H) -> dict[int, np.ndarray]:
    """Window totals as the sum of the ``bucket_h`` totals that end inside the window."""
    k = accum_h // bucket_h
    return {int(e): _clean(sum(np.asarray(buckets[int(e) - bucket_h * i], dtype="float64") for i in range(k)),
                           f"window ending +{e} h") for e in ends}


def check_accumulation(keys: Mapping[str, Any], *, start: int, end: int, what: str) -> None:
    """Raise ValueError unless a decoded GRIB message accumulates from step ``start`` to ``end`` (hours)."""
    from mlb.util.grib import step_hours

    problems = []
    if str(keys.get("stepType")) != "accum":
        problems.append(f"stepType {keys.get('stepType')!r}")
    try:
        s0, s1 = step_hours(keys.get("startStep")), step_hours(keys.get("endStep"))
    except (TypeError, ValueError):
        s0 = s1 = None
    if s0 != float(start) or s1 != float(end):
        problems.append(f"steps {keys.get('startStep')}-{keys.get('endStep')}, expected {start}-{end}")
    if problems:
        raise ValueError(f"{what}: not a {start}-{end} h accumulation: " + "; ".join(problems))


def noaa_total(session: Any, grib_url: str, idx_url: str, step: int, *, run: datetime,
               start: int = 0) -> tuple[Any, str, Any]:
    """The 'APCP:surface <start>-<step> hour acc' record of a GFS or AIGFS step file: with start 0 the total
    since the start (at +6 h the 6 h record and the total are both 0-6 h, so the last of them is taken),
    with start step - 6 the 6 h record. Returns the decoded message, its source URL with the byte range, and
    the .idx record."""
    from mlb.util import grib

    hits = grib.select_noaa(grib.parse_noaa_idx(session.get_text(idx_url)), ["APCP:surface"], kinds=["acc"],
                            start_h=start, end_h=step)
    if not hits:
        raise ValueError(f"{idx_url}: no APCP:surface {start}-{step} h record")
    rec = hits[-1]
    msgs = grib.read_messages(session.fetch_ranges(grib_url, [rec.byte_range])[0])
    if len(msgs) != 1:
        raise ValueError(f"{grib_url} {rec.byte_range}: {len(msgs)} messages, expected 1")
    k = msgs[0].keys
    run = run.astimezone(timezone.utc)
    if k.get("shortName") != "tp" or int(k.get("dataDate") or 0) != int(f"{run:%Y%m%d}") \
            or k.get("dataTime") is None or int(k["dataTime"]) != run.hour * 100 or k.get("gridType") != "regular_ll":
        raise ValueError(f"{grib_url}: APCP record decoded as {k.get('shortName')!r} {k.get('dataDate')} "
                         f"{k.get('dataTime')} {k.get('gridType')!r}")
    check_accumulation(k, start=start, end=step, what=grib_url)
    src = f"{grib_url}#bytes={rec.start}-{'' if rec.end is None else rec.end}"
    return msgs[0], src, rec


def rain_rows(model_id: str, run: datetime, lookup: Any, windows: Mapping[int, np.ndarray],
              sources: Mapping[int, str], retrieved_at: datetime | None = None) -> pd.DataFrame:
    """FC rows (variable 'precip', accum_h 24) of the window totals, one block per window end."""
    from mlb.fc.base import fc_rows_from_points

    frames = [fc_rows_from_points(windows[e], lookup, model=model_id, run=run, lead_h=int(e), variable=VARIABLE,
                                  source_url=sources[e], accum_h=float(config.RAIN_ACCUM_H), cell_elev_m=None,
                                  retrieved_at=retrieved_at) for e in sorted(windows)]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else schema.empty_frame(schema.FC)


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------


def rain_path(model_id: str, run: datetime, data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).fc_rain / model_id / f"{io.run_tag(run)}.parquet"


def _marker_path(model_id: str, run: datetime, data_dir: Path | None = None) -> Path:
    """A run that could not be fetched: when and why (tried again after config.RAIN_RETRY_H)."""
    return config.data_paths(data_dir).fc_rain / model_id / f"{io.run_tag(run)}.failed.json"


def _method_path(model_id: str, run: datetime, data_dir: Path | None = None) -> Path:
    """How the file was made, when config.RAIN_METHOD names a method for the model."""
    return config.data_paths(data_dir).fc_rain / model_id / f"{io.run_tag(run)}.method.json"


def _method_ok(model_id: str, run: datetime, data_dir: Path | None) -> bool:
    want = config.RAIN_METHOD.get(model_id)
    if want is None:
        return True
    try:
        with open(_method_path(model_id, run, data_dir), encoding="utf-8") as f:
            return json.load(f).get("method") == want
    except (OSError, ValueError):
        return False


def rain_exists(model_id: str, run: datetime, data_dir: Path | None = None) -> bool:
    """A rain file made by the model's current method (config.RAIN_METHOD); an older one counts as missing,
    so the next pass fetches it again and the score leaves it out until then."""
    return rain_path(model_id, run, data_dir).exists() and _method_ok(model_id, run, data_dir)


def list_rain_runs(model_id: str, data_dir: Path | None = None) -> list[datetime]:
    folder = config.data_paths(data_dir).fc_rain / model_id
    if not folder.exists():
        return []
    return sorted(io.parse_run_tag(p.stem) for p in folder.glob("*.parquet") if p.stem.isdigit() and len(p.stem) == 10)


def write_rain(df: pd.DataFrame, data_dir: Path | None = None) -> Path:
    """Write the rain rows of one model run (one model, one run, precip with accum_h 24 only)."""
    if not len(df):
        raise schema.SchemaError("fc_rain: no rows to write")
    models, runs = df["model"].unique(), schema.as_utc(df["run_init"], "run_init").unique()
    if len(models) != 1 or len(runs) != 1:
        raise schema.SchemaError(f"fc_rain: one model and run per file, got {list(models)} and {len(runs)} runs")
    if set(df["variable"]) != {VARIABLE} or not (df["accum_h"] == config.RAIN_ACCUM_H).all():
        raise schema.SchemaError("fc_rain: only 24 h precipitation rows")
    if df.duplicated(subset=["lead_h", "station_id"]).any():
        raise schema.SchemaError("fc_rain: duplicate (lead_h, station_id) rows")
    path = rain_path(str(models[0]), pd.Timestamp(runs[0]).to_pydatetime(), data_dir)
    return io.write_frame(df, path, schema.FC)


def read_rain(model_id: str, run: datetime, data_dir: Path | None = None) -> pd.DataFrame:
    return io.read_frame(rain_path(model_id, run, data_dir), schema.FC)


# --------------------------------------------------------------------------------------------------
# The pass of the forecast clock
# --------------------------------------------------------------------------------------------------


def fetch_rain_and_store(model_id: str, run: datetime, *, fetcher: Any = None, stations: pd.DataFrame | None = None,
                         data_dir: Path | None = None) -> Path | None:
    """Fetch the rain windows of one run and write them; None when the run has no window for this model."""
    from mlb.fc.base import make_fetcher

    run = run.astimezone(timezone.utc)
    if not window_leads(model_id, run.hour):
        return None
    stations = stations if stations is not None else io.read_stations(data_dir)
    fetcher = fetcher if fetcher is not None else make_fetcher(model_id, data_dir=data_dir)
    fetcher.provenance_records = []
    df = fetcher.fetch_rain(run, stations[["station_id", "lat", "lon"]].reset_index(drop=True))
    if not len(df):
        raise ValueError(f"{model_id} {io.run_tag(run)}: no rain rows")
    want = set(window_leads(model_id, run.hour))
    got = set(int(x) for x in df["lead_h"].unique())
    if got != want:
        raise ValueError(f"{model_id} {io.run_tag(run)}: rain windows {sorted(got)}, expected {sorted(want)}")
    path = write_rain(df, data_dir)
    if fetcher.provenance_records:
        io.write_json_atomic(fetcher.provenance_records, path.with_suffix(".prov.json"))
    if model_id in config.RAIN_METHOD:
        io.write_json_atomic({"method": config.RAIN_METHOD[model_id]}, _method_path(model_id, run, data_dir))
    _marker_path(model_id, run, data_dir).unlink(missing_ok=True)
    log.info("%s %s: %d rain rows -> %s", model_id, io.run_tag(run), len(df), path)
    return path


def _recently_failed(model_id: str, run: datetime, now: datetime, data_dir: Path | None) -> bool:
    try:
        with open(_marker_path(model_id, run, data_dir), encoding="utf-8") as f:
            when = datetime.fromisoformat(json.load(f)["at"])
    except (OSError, ValueError, KeyError):
        return False
    return now - when < timedelta(hours=config.RAIN_RETRY_H)


def candidate_runs(model_id: str, now: datetime, *, days: float = config.RAIN_BACKFILL_DAYS,
                   data_dir: Path | None = None) -> list[datetime]:
    """Run times of the last ``days`` with rain windows for this model, no rain file yet and no recent
    failure, newest first (so the live board keeps up while the back-fill goes back in time)."""
    spec = config.get_model(model_id)
    start = (now - timedelta(days=days)).replace(minute=0, second=0, microsecond=0)
    out = []
    t = now.replace(minute=0, second=0, microsecond=0)
    while t >= start:
        if (t.hour in config.RUN_HOURS and t.hour in spec.cycles and window_leads(model_id, t.hour)
                and not rain_exists(model_id, t, data_dir) and not _recently_failed(model_id, t, now, data_dir)):
            out.append(t)
        t -= timedelta(hours=1)
    return out


def fetch_rain_due(model_ids: Sequence[str] | None = None, *, days: float = config.RAIN_BACKFILL_DAYS,
                   max_runs: int = config.RAIN_MAX_RUNS_PER_PASS, data_dir: Path | None = None,
                   now: datetime | None = None) -> list[Path]:
    """One pass: for each model with rain, fetch up to ``max_runs`` runs of the last ``days`` that the feed
    holds and that have no rain file yet, newest first. A run the feed does not hold, or whose fetch fails,
    gets a marker and is tried again after config.RAIN_RETRY_H hours, so an old run past the feed's
    retention costs one listing, not a download, per half day."""
    from mlb.fc.base import make_fetcher

    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    stations = io.read_stations(data_dir)
    if not len(stations):
        log.warning("rain: no stations yet")
        return []
    written: list[Path] = []
    for model_id in (model_ids or config.RAIN_MODEL_IDS):
        if model_id not in config.RAIN_MODEL_IDS:
            continue
        try:
            todo = candidate_runs(model_id, now, days=days, data_dir=data_dir)
            if not todo:
                continue
            fetcher = make_fetcher(model_id, data_dir=data_dir)
            available = set(fetcher.available_runs(min(todo)))
            done = 0
            for run in todo:
                if done >= max_runs:
                    break
                if run not in available:
                    if now - run > timedelta(days=2):   # past the feed's retention: do not list it again soon
                        _mark_failed(model_id, run, now, "not on the feed", data_dir)
                    continue
                try:
                    path = fetch_rain_and_store(model_id, run, fetcher=fetcher, stations=stations, data_dir=data_dir)
                except Exception as exc:  # noqa: BLE001 - one bad run must not stop the pass
                    log.warning("%s %s: rain fetch failed: %s", model_id, io.run_tag(run), exc)
                    _mark_failed(model_id, run, now, str(exc)[:300], data_dir)
                    continue
                done += 1
                if path is not None:
                    written.append(path)
        except NotImplementedError as exc:
            log.warning("%s: %s", model_id, exc)
        except Exception:  # noqa: BLE001 - one broken feed must not stop the others
            log.exception("%s: rain pass failed", model_id)
    return written


def _mark_failed(model_id: str, run: datetime, now: datetime, why: str, data_dir: Path | None) -> None:
    io.write_json_atomic({"at": now.isoformat(), "why": why}, _marker_path(model_id, run, data_dir))
