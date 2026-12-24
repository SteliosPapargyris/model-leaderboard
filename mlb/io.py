"""Parquet read and write helpers for every table, with atomic writes and idempotent merges.

Atomic: each file is written to a temporary name in its folder, then renamed over the target
(os.replace), so a reader never sees half a file. Idempotent: writing the same rows twice leaves one
copy; a newer row with the same key replaces the older one. File layout: config.DataPaths.

Merge rules per table (scoring and export modules rely on them):

- stations   whole file replaced by write_stations
- obs        one file per UTC day of obs_time; merge on the OBS key, newest row wins
- fc         one file per model run; written once (skipped if present unless force=True)
- pairs      one file per run time; rows of each (lead_h, variable) in the new frame replace all old
             rows of that (lead_h, variable), so a re-match of a lead never leaves stale cases
- daily_sums one file per run date; rows of each (date, run_hour, variable, lead_h) in the new frame
             replace the old ones, across all models and regions

Pass ``data_dir`` to work under another root (tests, back-fill trials); None means config.DATA.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mlb import config, schema

COMPRESSION = "zstd"


# --------------------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------------------


def _utc(when: datetime) -> datetime:
    if when.tzinfo is None:
        raise ValueError(f"naive datetime {when!r}; use timezone-aware UTC")
    return when.astimezone(timezone.utc)


def run_tag(run: datetime) -> str:
    """'2026121700' for the 00 UTC run of 17 Dec 2026 (whole hours only)."""
    r = _utc(run)
    if r.minute or r.second or r.microsecond:
        raise ValueError(f"run time not on the hour: {run!r}")
    return r.strftime("%Y%m%d%H")


def parse_run_tag(tag: str) -> datetime:
    return datetime.strptime(tag, "%Y%m%d%H").replace(tzinfo=timezone.utc)


def day_tag(day: date) -> str:
    if isinstance(day, datetime):
        day = _utc(day).date()
    return day.strftime("%Y%m%d")


def stations_path(data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).stations / "stations.parquet"


def obs_path(day: date, data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).obs / f"{day_tag(day)}.parquet"


def fc_path(model: str, run: datetime, data_dir: Path | None = None) -> Path:
    config.get_model(model)
    return config.data_paths(data_dir).fc / model / f"{run_tag(run)}.parquet"


def provenance_path(model: str, run: datetime, data_dir: Path | None = None) -> Path:
    return fc_path(model, run, data_dir).with_suffix(".prov.json")


def pairs_path(run: datetime, data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).pairs / f"{run_tag(run)}.parquet"


def daily_sums_path(day: date, data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).daily_sums / f"{day_tag(day)}.parquet"


def scored_stamp_path(run: datetime, data_dir: Path | None = None) -> Path:
    """``scores/scored/<YYYYMMDDHH>.json``: which version of a run's PAIRS file was last scored.

    Per run, not per date: the 00 and 12 UTC runs of one date share a daily-sums file, so that file's
    mtime cannot tell whether a given run is up to date (review C1, 20 Dec 2026)."""
    return config.data_paths(data_dir).scores / "scored" / f"{run_tag(run)}.json"


def qc_rules_stamp_path(run: datetime, data_dir: Path | None = None) -> Path:
    """``pairs/qc_rules/<YYYYMMDDHH>.json``: the per-run QC rules (mlb.score.qc.QC_RULES_VERSION) that a
    run's PAIRS file carries. A file without the current stamp gets its per-run bits rewritten once."""
    return config.data_paths(data_dir).pairs / "qc_rules" / f"{run_tag(run)}.json"


def rewrite_parquet_by_row_group(path: Path, fn: Any) -> bool:
    """Rewrite ``path`` one row group at a time: ``fn(arrow_table) -> arrow_table or None`` (None keeps it).
    Memory stays at one row group. Returns False, without writing, when ``fn`` changed no group."""
    pf = pq.ParquetFile(path)
    changed = False
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with pq.ParquetWriter(tmp, pf.schema_arrow, compression=COMPRESSION) as writer:
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i)
                new = fn(t)
                if new is not None:
                    changed = True
                    t = new
                writer.write_table(t, row_group_size=max(1, t.num_rows))
        if changed:
            os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return changed


def globs(data_dir: Path | None = None) -> dict[str, str]:
    """Glob patterns of every table, e.g. for DuckDB: read_parquet(globs()['fc'])."""
    p = config.data_paths(data_dir)
    return {"stations": str(p.stations / "stations.parquet"), "obs": str(p.obs / "*.parquet"),
            "fc": str(p.fc / "*" / "*.parquet"), "pairs": str(p.pairs / "*.parquet"),
            "daily_sums": str(p.daily_sums / "*.parquet")}


# --------------------------------------------------------------------------------------------------
# Generic
# --------------------------------------------------------------------------------------------------


def write_table_atomic(table: pa.Table, path: Path) -> Path:
    """Write an Arrow table to ``path`` through a temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        pq.write_table(table, tmp, compression=COMPRESSION)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def write_json_atomic(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), default=str)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _key_of(sch: pa.Schema) -> list[str]:
    return list(schema.KEYS[schema.schema_name(sch)])


def write_frame(df: pd.DataFrame, path: Path, sch: pa.Schema) -> Path:
    """Validate ``df`` against ``sch`` (rounding values), sort by the key, write atomically."""
    table = schema.to_table(df, sch)
    key = _key_of(sch)
    if table.num_rows:
        table = table.sort_by([(k, "ascending") for k in key])
    return write_table_atomic(table, path)


def read_frame(path: Path, sch: pa.Schema | None = None, *, columns: Sequence[str] | None = None,
               filters: Any = None) -> pd.DataFrame:
    """Read one file; a missing file gives an empty frame of ``sch`` (or raises if no schema)."""
    if not path.exists():
        if sch is None:
            raise FileNotFoundError(path)
        frame = schema.empty_frame(sch)
        return frame[list(columns)] if columns is not None else frame
    table = pq.read_table(path, columns=list(columns) if columns is not None else None, filters=filters)
    return (_with_new_columns(table, sch) if sch is not None and columns is None else table).to_pandas()


def _with_new_columns(table: pa.Table, sch: pa.Schema) -> pa.Table:
    """``table`` with the nullable columns of ``sch`` it lacks, all null: a file written before a column was added
    (DAILY_SUMS.n_close, 24 Dec 2026) reads and merges like the others."""
    for f in sch:
        if f.nullable and f.name not in table.column_names:
            table = table.append_column(f, pa.nulls(table.num_rows, f.type))
    return table


def merge_frame(path: Path, df: pd.DataFrame, sch: pa.Schema, *, replace_on: Sequence[str] | None = None) -> Path:
    """Merge rows into one file idempotently.

    With ``replace_on``, existing rows whose values on those columns occur in ``df`` are dropped first
    (partition replace). Then rows are de-duplicated on the schema key, the newest (from ``df``) kept.
    """
    new = schema.validate_frame(df, sch)
    key = _key_of(sch)
    if path.exists() and replace_on and set(replace_on) <= set(key) and _merge_arrow is not None:
        return _merge_arrow(path, new, sch, list(replace_on), key)
    if path.exists():
        old = read_frame(path, sch)
        if replace_on and len(old) and len(new):
            parts = new[list(replace_on)].drop_duplicates()
            hit = old[list(replace_on)].merge(parts.assign(_hit=True), on=list(replace_on), how="left")["_hit"]
            old = old.loc[hit.isna().to_numpy()]
        merged = pd.concat([old, new], ignore_index=True) if len(old) else new
    else:
        merged = new
    merged = merged.drop_duplicates(subset=key, keep="last")
    return write_frame(merged, path, sch)


def _merge_arrow(path: Path, new: pd.DataFrame, sch: pa.Schema, replace_on: list[str], key: list[str]) -> Path:
    """Partition replace done in Arrow and streamed to disk, so the old file never becomes a pandas frame.

    Same rows as the pandas path when ``replace_on`` is part of the key: every old row that shares a
    key with a new row lies in a replaced partition, so after dropping those partitions only the new
    rows can hold duplicates, and they are de-duplicated (last wins) first. The file is sorted by the key,
    as write_frame does. String columns are held as dictionaries while merging and sorting, and the file
    is written in batches. Measured on a synthetic full-size run of 7.2 M rows (20 Dec 2026): the pandas path
    needs about 4 GB, this one far less (see RECORD.md).
    """
    import pyarrow.compute as pc

    new = new.drop_duplicates(subset=key, keep="last")
    new_t = schema.to_table(new, sch)
    str_cols = [f.name for f in sch if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    old = _with_new_columns(pq.read_table(path, read_dictionary=str_cols), sch).select(sch.names)
    if old.num_rows and new_t.num_rows:
        parts = new[replace_on].drop_duplicates()
        hit = None
        for values in parts.itertuples(index=False):
            m = None
            for col, v in zip(replace_on, values):
                c = pc.equal(old.column(col), pa.scalar(v, type=sch.field(col).type))
                m = c if m is None else pc.and_(m, c)
            hit = m if hit is None else pc.or_(hit, m)
        hit = pc.fill_null(hit, False)
        if pc.any(hit).as_py():
            old = old.filter(pc.invert(hit))
    dict_schema = old.schema
    merged = pa.concat_tables([old, new_t.cast(dict_schema)]).unify_dictionaries() if new_t.num_rows else old
    del old
    # Sort by the key without materialising strings: each dictionary column is sorted through the rank
    # of its (unified) dictionary values, which gives the same order as sorting the strings.
    sort_cols = {}
    for k in key:
        col = merged.column(k)
        if pa.types.is_dictionary(col.type):
            col = col.combine_chunks() if col.num_chunks != 1 else col.chunk(0)
            ranks = pc.rank(col.dictionary, sort_keys="ascending", tiebreaker="first")
            sort_cols[k] = pc.take(ranks, col.indices)
        else:
            sort_cols[k] = merged.column(k)
    order = pc.sort_indices(pa.table(sort_cols), sort_keys=[(k, "ascending") for k in key]) if merged.num_rows else None
    del sort_cols
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with pq.ParquetWriter(tmp, sch, compression=COMPRESSION) as w:
            step = 500_000
            for i in range(0, merged.num_rows, step):
                w.write_table(merged.take(order.slice(i, step)).cast(sch))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


# --------------------------------------------------------------------------------------------------
# Stations
# --------------------------------------------------------------------------------------------------


def write_stations(df: pd.DataFrame, data_dir: Path | None = None) -> Path:
    """Replace the station table; station_id must be unique."""
    if df["station_id"].duplicated().any():
        dup = df.loc[df["station_id"].duplicated(), "station_id"].head(5).tolist()
        raise schema.SchemaError(f"stations: duplicate station_id {dup}")
    return write_frame(df, stations_path(data_dir), schema.STATIONS)


def read_stations(data_dir: Path | None = None) -> pd.DataFrame:
    return read_frame(stations_path(data_dir), schema.STATIONS)


# --------------------------------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------------------------------


def write_obs(df: pd.DataFrame, data_dir: Path | None = None) -> list[Path]:
    """Merge OBS rows into their UTC-day files; returns the files touched."""
    if not len(df):
        return []
    tags = schema.as_utc(df["obs_time"], "obs_time").dt.strftime("%Y%m%d")
    paths = []
    for tag, part in df.groupby(tags, sort=True):
        day = datetime.strptime(str(tag), "%Y%m%d").date()
        paths.append(merge_frame(obs_path(day, data_dir), part, schema.OBS))
    return paths


def read_obs(start: datetime, end: datetime, data_dir: Path | None = None, *,
             variables: Iterable[str] | None = None, station_ids: Iterable[str] | None = None) -> pd.DataFrame:
    """OBS rows with start <= obs_time < end (aware datetimes)."""
    start, end = _utc(start), _utc(end)
    # The filters go into the Parquet read, so only the rows asked for become pandas rows (21 Dec 2026: the
    # live poll read whole day files of every station first, which helped push the jobs past their
    # memory budget). The mask below stays, so the result is the same rows as before.
    filters: list[tuple[str, str, Any]] = [("obs_time", ">=", start), ("obs_time", "<", end)]
    variables = None if variables is None else list(variables)
    station_ids = None if station_ids is None else list(station_ids)
    if variables:
        filters.append(("variable", "in", sorted(set(variables))))
    if station_ids:
        filters.append(("station_id", "in", sorted(set(station_ids))))
    frames = []
    day = start.date()
    while datetime(day.year, day.month, day.day, tzinfo=timezone.utc) < end:
        p = obs_path(day, data_dir)
        if p.exists():
            frames.append(read_frame(p, schema.OBS, filters=filters))
        day += timedelta(days=1)
    if not frames:
        return schema.empty_frame(schema.OBS)
    out = pd.concat(frames, ignore_index=True)
    mask = (out["obs_time"] >= start) & (out["obs_time"] < end)
    if variables is not None:
        mask &= out["variable"].isin(list(variables))
    if station_ids is not None:
        mask &= out["station_id"].isin(list(station_ids))
    return out.loc[mask].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------
# Forecasts
# --------------------------------------------------------------------------------------------------


def fc_exists(model: str, run: datetime, data_dir: Path | None = None) -> bool:
    return fc_path(model, run, data_dir).exists()


def write_fc(df: pd.DataFrame, *, force: bool = False, data_dir: Path | None = None) -> Path | None:
    """Write the FC rows of one model run; returns None (and writes nothing) if the file exists and
    ``force`` is False. Every row must carry the same model and run_init."""
    if not len(df):
        raise schema.SchemaError("fc: no rows to write")
    models = df["model"].unique()
    runs = schema.as_utc(df["run_init"], "run_init").unique()
    if len(models) != 1 or len(runs) != 1:
        raise schema.SchemaError(f"fc: one model and run per file, got {list(models)} and {len(runs)} runs")
    run = pd.Timestamp(runs[0]).to_pydatetime()
    path = fc_path(str(models[0]), run, data_dir)
    if path.exists() and not force:
        return None
    key = _key_of(schema.FC)
    if df.duplicated(subset=key).any():
        raise schema.SchemaError("fc: duplicate rows for one key (model, run_init, lead_h, station_id, variable, accum_h)")
    return write_frame(df, path, schema.FC)


def read_fc(model: str, run: datetime, data_dir: Path | None = None, *,
            leads: Sequence[int] | None = None) -> pd.DataFrame:
    """FC rows of one run; with ``leads``, only those leads are read from the file."""
    filters = [("lead_h", "in", [int(x) for x in leads])] if leads is not None else None
    return read_frame(fc_path(model, run, data_dir), schema.FC, filters=filters)


def list_fc_runs(model: str, data_dir: Path | None = None) -> list[datetime]:
    """Runs with an FC file for ``model``, oldest first."""
    folder = config.data_paths(data_dir).fc / model
    if not folder.exists():
        return []
    return sorted(parse_run_tag(p.stem) for p in folder.glob("*.parquet") if p.stem.isdigit() and len(p.stem) == 10)


def write_provenance(model: str, run: datetime, records: Sequence[dict[str, Any]], data_dir: Path | None = None) -> Path:
    """Sidecar JSON of a run: one record per field read (url, byte range, sha256, GRIB keys, ...)."""
    return write_json_atomic({"model": model, "run_init": schema.iso_utc(run), "records": list(records)},
                             provenance_path(model, run, data_dir))


# --------------------------------------------------------------------------------------------------
# Pairs and daily sums
# --------------------------------------------------------------------------------------------------


def write_pairs(df: pd.DataFrame, data_dir: Path | None = None, *,
                replace_on: Sequence[str] = ("lead_h", "variable")) -> list[Path]:
    """Merge PAIRS rows into their run files (see the module rules); returns the files touched."""
    if not len(df):
        return []
    tags = schema.as_utc(df["run_init"], "run_init").dt.strftime("%Y%m%d%H")
    paths = []
    for tag, part in df.groupby(tags, sort=True):
        paths.append(merge_frame(pairs_path(parse_run_tag(str(tag)), data_dir), part, schema.PAIRS,
                                 replace_on=replace_on))
    return paths


def read_pairs(runs: Iterable[datetime], data_dir: Path | None = None) -> pd.DataFrame:
    frames = [read_frame(pairs_path(r, data_dir), schema.PAIRS) for r in runs]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else schema.empty_frame(schema.PAIRS)


def list_pairs_runs(data_dir: Path | None = None) -> list[datetime]:
    folder = config.data_paths(data_dir).pairs
    if not folder.exists():
        return []
    return sorted(parse_run_tag(p.stem) for p in folder.glob("*.parquet") if p.stem.isdigit() and len(p.stem) == 10)


def write_daily_sums(df: pd.DataFrame, data_dir: Path | None = None, *,
                     replace_on: Sequence[str] = ("date", "run_hour", "variable", "lead_h")) -> list[Path]:
    """Merge DAILY_SUMS rows into their run-date files (see the module rules)."""
    if not len(df):
        return []
    tags = schema.as_date(df["date"], "date").map(day_tag)
    paths = []
    for tag, part in df.groupby(tags, sort=True):
        day = datetime.strptime(str(tag), "%Y%m%d").date()
        paths.append(merge_frame(daily_sums_path(day, data_dir), part, schema.DAILY_SUMS, replace_on=replace_on))
    return paths


def read_daily_sums(start: date, end: date, data_dir: Path | None = None) -> pd.DataFrame:
    """DAILY_SUMS rows with start <= date <= end (run dates, inclusive)."""
    frames = []
    day = start
    while day <= end:
        p = daily_sums_path(day, data_dir)
        if p.exists():
            frames.append(read_frame(p, schema.DAILY_SUMS))
        day += timedelta(days=1)
    return pd.concat(frames, ignore_index=True) if frames else schema.empty_frame(schema.DAILY_SUMS)
