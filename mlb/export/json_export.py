"""Static JSON for the site: manifest.json, one board file per (parameter, region, run hour, window)
with all 40 leads, and the station list (schema JSON contract; dossier 7.3, 8.4).

Board and station files get content-hashed names (schema.BOARD_PATH_TEMPLATE, first 10 hex of the
sha256 of the file bytes), so only manifest.json can be stale in a cache (8.4). Files are written
first, the manifest last, each atomically; board files referenced by neither the new nor the previous
manifest are then removed.

Sources of the numbers:
- rmse, mae, bias, large_err_share, close_share, skill and ranks: DAILY_SUMS through mlb.score.rank.
- activity (median over stations of sd(f) / sd(o), 6.9), usual, spread and qc_rejected: PAIRS, read with DuckDB,
  because none can come from daily sums (scaffold note). Activity uses the homogenised cases of
  every run in the lead's window.
- the station data of the simple view's graphics (25 Dec 2026): PAIRS, in mlb.export.graphics.
- the best model of every region (29 Dec 2026): the same cases, counted here per region, in mlb.export.regions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from mlb import config, io, schema
from mlb.export import graphics, regions
from mlb.score import aggregate, metrics, rank

log = logging.getLogger("mlb.export")

#: Lead of the default view (proposal: day 3, one of config.HEADLINE_LEADS, as in MANIFEST_EXAMPLE).
DEFAULT_LEAD_H = 72
#: Per-board size target: 22.4 KB in dossier 8.4, 25 KB at first; 30 KB since 24 Dec 2026, as the live 30-day boards had
#: reached 25.9 KB (day counts, 23 Dec) and the close share adds 1.8 KB; 41 KB since 25 Dec 2026, for the hundred misses
#: per model that the simple view draws (spread, 9.6 KB). The web server sends them compressed.
BOARD_SIZE_TARGET = 41_000

_CLAIMS = re.compile(r"\s*\[[a-z]+-\d+(?:,\s*[a-z]+-\d+)*\]")


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------


def public_text(text: str) -> str:
    """Drop dossier claim ids such as ' [ai-7, nwp-1]' from text shown on the page."""
    return _CLAIMS.sub("", text).strip()


def rnd(x: Any, decimals: int) -> float | None:
    """Round for JSON; None for missing, NaN or infinite values; no -0.0."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, decimals) + 0.0


def encode(obj: Any) -> bytes:
    """Compact UTF-8 JSON bytes; NaN is refused (the page must never see it)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[: schema.DIGEST_CHARS]


#: Mode of published files: readable by the web server's own user (mkstemp would leave 0600, which a
#: Caddy running as another user cannot read; found on the 20 Dec 2026 bundle).
PUBLIC_FILE_MODE = 0o644


def write_bytes_atomic(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, PUBLIC_FILE_MODE)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def board_models(param: str, run_hour: int) -> list[str]:
    """Models on a board, registry order: they publish the parameter and the run hour."""
    return [m for m in config.models_for_param(param) if run_hour in config.MODELS[m].scored_cycles()]


def window_dates(run_hour: int, days: int, now: datetime) -> dict[int, list[date]]:
    return {lead: aggregate.lead_window(run_hour, lead, days, now) for lead in config.LEADS}


# --------------------------------------------------------------------------------------------------
# PAIRS-based numbers (DuckDB)
# --------------------------------------------------------------------------------------------------


def pairs_files(first: date, last: date, data_dir: Path | None = None) -> list[str]:
    """PAIRS files whose run date lies in [first, last]."""
    out = []
    for run in io.list_pairs_runs(data_dir):
        if first <= run.date() <= last:
            out.append(str(io.pairs_path(run, data_dir)))
    return out


def windows_table(now: datetime) -> pd.DataFrame:
    """(win, run_hour, lead_h, d0, d1): the run-date range of every window at every lead."""
    rows = []
    for w in config.WINDOWS:
        for h in config.RUN_HOURS:
            for lead in config.LEADS:
                ds = aggregate.lead_window(h, lead, w.days, now)
                rows.append({"win": w.id, "run_hour": h, "lead_h": lead, "d0": ds[0], "d1": ds[-1]})
    return pd.DataFrame(rows)


def lead_chunks(leads: Sequence[int], n: int) -> list[tuple[int, int]]:
    """``leads`` (sorted) cut into at most ``n`` contiguous (first, last) ranges of near-equal length."""
    leads = sorted(int(x) for x in leads)
    n = max(1, min(int(n), len(leads)))
    size, extra = divmod(len(leads), n)
    out, i = [], 0
    for k in range(n):
        j = i + size + (1 if k < extra else 0)
        out.append((leads[i], leads[j - 1]))
        i = j
    return out


#: The homogenised model rows of a piece of the PAIRS files, as CTE ``ok``: cases that pass QC and are held by every
#: model present at their run, parameter and lead (aggregate.homogeneous_mask in SQL).
_HOMOGENEOUS = """
            WITH p AS (
                SELECT model, run_init, CAST(run_hour AS INTEGER) AS run_hour, CAST(lead_h AS INTEGER) AS lead_h,
                       station_id, variable, CAST(fc_corr AS DOUBLE) AS f, CAST(obs AS DOUBLE) AS o,
                       qc_flag, is_europe, is_greece, CAST(run_init AS DATE) AS d
                FROM read_parquet(?) {piece}),
            pres AS (SELECT run_init, variable, lead_h, COUNT(DISTINCT model) AS nm FROM p GROUP BY ALL),
            held AS (SELECT run_init, variable, lead_h, station_id, COUNT(*) AS nc FROM p WHERE qc_flag = 0
                     GROUP BY ALL),
            ok AS (SELECT p.* FROM p JOIN pres USING (run_init, variable, lead_h)
                   JOIN held USING (run_init, variable, lead_h, station_id)
                   WHERE p.qc_flag = 0 AND held.nc = pres.nm)"""


def pairs_numbers(now: datetime, data_dir: Path | None = None, *,
                  min_cases: int = metrics.ACTIVITY_MIN_CASES,
                  lead_chunks_n: int | None = None, areas: regions.RegionCounts | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, graphics.MissCounts]:
    """(activity, qc, usual, misses) from PAIRS.

    activity: win, run_hour, variable, lead_h, model, region, activity.
    qc: win, run_hour, variable, region, then one count column per schema.QC_FLAGS name (cases, not
    model rows, over all leads of the window).
    usual: win, run_hour, variable, lead_h, region, date, n, n_close, sum_abs_e: daily sums of the yardstick
    (config.USUAL_MIN_SHARE), a forecast that always gives the station's average of the window's other days.
    misses: how many misses of each size per run date, of the models and of that yardstick, at whole-day lead times.
    ``min_cases``: the days a station needs for its activity and for its average (the tests take fewer).
    ``areas``: filled with the close forecasts per region and run date at whole-day lead times (mlb.export.regions).
    """
    import duckdb

    max_days = max(w.days for w in config.WINDOWS)
    first, last = aggregate.date_span(now, max_days)
    files = pairs_files(first, last, data_dir)
    act_cols = ["win", "run_hour", "variable", "lead_h", "model", "region", "activity"]
    qc_cols = ["win", "run_hour", "variable", "region", *schema.QC_FLAGS]
    use_cols = ["win", "run_hour", "variable", "lead_h", "region", "date", "n", "n_close", "sum_abs_e"]
    misses = graphics.MissCounts()
    if not files:
        return pd.DataFrame(columns=act_cols), pd.DataFrame(columns=qc_cols), pd.DataFrame(columns=use_cols), misses
    spill = Path(tempfile.gettempdir()) / "mlb_duckdb"
    spill.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"memory_limit": config.DUCKDB_MEMORY_LIMIT, "threads": int(config.DUCKDB_THREADS),
                                 "temp_directory": str(spill), "preserve_insertion_order": False,
                                 "max_temp_directory_size": config.DUCKDB_MAX_TEMP})
    # One piece per run hour, parameter and lead range (21 Dec 2026: the whole 30 days at once spilled 12 GiB on
    # the server and failed; 22 Dec: one piece per run hour and parameter spilled past 4 GiB once the window was
    # full). Every grouping below holds run_hour (from run_init), variable and lead_h, so the pieces are disjoint:
    # activity rows are concatenated, QC counts (distinct cases, lead_h in the key) are summed.
    counts = ", ".join(f"SUM(CASE WHEN (qc_flag & {bit}) <> 0 THEN 1 ELSE 0 END) AS \"{name}\""
                       for name, bit in schema.QC_FLAGS.items())
    act_parts: list[pd.DataFrame] = []
    qc_parts: list[pd.DataFrame] = []
    use_parts: list[pd.DataFrame] = []
    try:
        con.execute("SET TimeZone='UTC'")
        con.register("wins", windows_table(now))
        if areas is not None:
            con.register("places", areas.places)
        chunks = lead_chunks(config.LEADS, config.EXPORT_LEAD_CHUNKS if lead_chunks_n is None else lead_chunks_n)
        pieces = [(h, v, lo, hi) for h in config.RUN_HOURS for v in config.PARAM_IDS for lo, hi in chunks]
        for run_hour, variable, lo, hi in pieces:
            piece = (f"WHERE run_hour = {int(run_hour)} AND variable = '{variable}' "
                     f"AND lead_h BETWEEN {int(lo)} AND {int(hi)}")
            con.execute(("CREATE OR REPLACE TEMP TABLE good AS" + _HOMOGENEOUS + """,
            w AS (SELECT ok.*, wins.win FROM ok JOIN wins
                  ON ok.run_hour = wins.run_hour AND ok.lead_h = wins.lead_h AND ok.d BETWEEN wins.d0 AND wins.d1),
            st AS (SELECT win, run_hour, variable, lead_h, model, station_id, bool_or(is_europe) AS ie,
                          bool_or(is_greece) AS ig, COUNT(*) AS n, stddev_samp(f) AS sf, stddev_samp(o) AS so
                   FROM w GROUP BY ALL)
            SELECT * FROM st WHERE n >= {min_cases} AND so > 1e-9
            """).format(piece=piece, min_cases=int(min_cases)), [files])
            sel = []
            for region in config.REGION_IDS:
                col = config.REGIONS[region].column
                where = "" if col is None else f" WHERE {'ie' if col == 'is_europe' else 'ig'}"
                sel.append(f"SELECT win, run_hour, variable, lead_h, model, '{region}' AS region, "
                           f"median(sf / so) AS activity FROM good{where} "
                           f"GROUP BY win, run_hour, variable, lead_h, model")
            part = con.execute(" UNION ALL ".join(sel)).df()
            if len(part):  # an empty part would turn the string columns of the concat into object
                act_parts.append(part)
            # The yardstick: one row per case, its forecast the mean report of the station's other days at this lead,
            # to 0.1 like every forecast here; a case is close by the rule of the models. In whole tenths, so the sums
            # do not depend on the order in which DuckDB's threads add them.
            con.execute(("CREATE OR REPLACE TEMP TABLE spread AS" + _HOMOGENEOUS + """,
            c AS (SELECT run_init, d, run_hour, lead_h, variable, station_id, CAST(ROUND(any_value(o) * 10) AS BIGINT) AS o,
                         bool_or(is_europe) AS ie, bool_or(is_greece) AS ig FROM ok GROUP BY ALL),
            w AS (SELECT c.*, wins.win, COUNT(*) OVER s AS n, SUM(c.o) OVER s AS so FROM c JOIN wins
                  ON c.run_hour = wins.run_hour AND c.lead_h = wins.lead_h AND c.d BETWEEN wins.d0 AND wins.d1
                  WINDOW s AS (PARTITION BY wins.win, c.lead_h, c.station_id))
            SELECT win, run_hour, variable, lead_h, d, ie, ig, CAST(ROUND((so - o) / (n - 1)) - o AS BIGINT) AS e, ABS(e) AS ae
            FROM w WHERE n >= {min_cases} AND n > 1
            """).format(piece=piece, min_cases=int(min_cases)), [files])
            sel = []
            for region in config.REGION_IDS:
                col = config.REGIONS[region].column
                where = "" if col is None else f" WHERE {'ie' if col == 'is_europe' else 'ig'}"
                sel.append(f"SELECT win, run_hour, variable, lead_h, '{region}' AS region, d AS date, COUNT(*) AS n, "
                           f"SUM(CASE WHEN ae <= {round(10 * config.PARAMS[variable].close)} THEN 1 ELSE 0 END) AS n_close, "
                           f"SUM(ae) / 10 AS sum_abs_e FROM spread{where} GROUP BY win, run_hour, variable, lead_h, d")
            part = con.execute(" UNION ALL ".join(sel)).df()
            if len(part):
                use_parts.append(part)
            # The size of every miss at whole-day lead times, counted per run date, so that a board can add up the dates
            # its models share: first the yardstick's, then the models'.
            sized = ("COUNT(*) AS n, COUNT(*) FILTER (WHERE {e}) AS ne, COUNT(*) FILTER (WHERE {g}) AS ng "
                     "FROM {t} WHERE lead_h % 24 = 0 GROUP BY ALL")
            for (win,), part in con.execute("SELECT win, lead_h, 'usual' AS model, d, e, " +
                                            sized.format(e="ie", g="ig", t="spread")).df().groupby(["win"]):
                misses.add(part, variable=variable, run_hour=run_hour, window=win)
            con.execute(("CREATE OR REPLACE TEMP TABLE whole AS" + _HOMOGENEOUS + " SELECT lead_h, model, d, station_id, is_europe, "
                         "is_greece, CAST(ROUND(f * 10) - ROUND(o * 10) AS INTEGER) AS e FROM ok").format(piece=piece + " AND lead_h % 24 = 0"),
                        [files])
            misses.add(con.execute("SELECT lead_h, model, d, e, " + sized.format(e="is_europe", g="is_greece", t="whole")).df(),
                       variable=variable, run_hour=run_hour)
            if areas is not None:
                areas.add(con.execute(" UNION ALL ".join(
                    f"SELECT '{g}' AS grid, {g} AS cell, lead_h, model, d, COUNT(*) AS n, COUNT(DISTINCT station_id) AS st, "
                    f"COUNT(*) FILTER (WHERE ABS(e) <= {round(10 * config.PARAMS[variable].close)}) AS k "
                    f"FROM whole JOIN places USING (station_id) WHERE {g} >= 0 GROUP BY ALL" for g in regions.GRIDS)).df(), variable=variable, run_hour=run_hour)
            qbase = """
            WITH c AS (
                SELECT DISTINCT run_init, CAST(run_hour AS INTEGER) AS run_hour, CAST(lead_h AS INTEGER) AS lead_h,
                       station_id, variable, qc_flag, is_europe, is_greece, CAST(run_init AS DATE) AS d
                FROM read_parquet(?) {piece}),
            cw AS (SELECT c.*, wins.win FROM c JOIN wins
                   ON c.run_hour = wins.run_hour AND c.lead_h = wins.lead_h AND c.d BETWEEN wins.d0 AND wins.d1)
            """.format(piece=piece)
            qsel = []
            for region in config.REGION_IDS:
                col = config.REGIONS[region].column
                where = "" if col is None else f" WHERE {col}"
                qsel.append(f"SELECT win, run_hour, variable, '{region}' AS region, {counts} FROM cw{where} "
                            f"GROUP BY win, run_hour, variable")
            part = con.execute(qbase + " UNION ALL ".join(qsel), [files]).df()
            if len(part):
                qc_parts.append(part)
    finally:
        con.close()
    activity = pd.concat(act_parts, ignore_index=True) if act_parts else pd.DataFrame(columns=act_cols)
    qc_all = pd.concat(qc_parts, ignore_index=True) if qc_parts else pd.DataFrame(columns=qc_cols)
    flags = list(schema.QC_FLAGS)
    if len(qc_all):
        qc_all[flags] = qc_all[flags].astype("int64")
        qcount = qc_all.groupby(["win", "run_hour", "variable", "region"], as_index=False, sort=True)[flags].sum()
    else:
        qcount = qc_all
    usual = pd.concat(use_parts, ignore_index=True) if use_parts else pd.DataFrame(columns=use_cols)
    usual["date"] = pd.to_datetime(usual["date"]).dt.date
    return activity[act_cols], qcount[qc_cols], usual[use_cols], misses


# --------------------------------------------------------------------------------------------------
# Boards
# --------------------------------------------------------------------------------------------------


def usual_scores(rows: pd.DataFrame, dates: Sequence[date], cases: int) -> tuple[float | None, float | None]:
    """Close share and mean absolute error of the yardstick on the run dates ``dates`` that the models above the line
    share; (None, None) where its station checks are under config.USUAL_MIN_SHARE of theirs (``cases``). ``rows``: the
    ``usual`` rows of pairs_numbers for one board and lead."""
    r = rows.loc[rows["date"].isin(set(dates))] if len(rows) else rows
    n = int(r["n"].astype("int64").sum()) if len(r) else 0
    if not n or n < config.USUAL_MIN_SHARE * cases:
        return None, None
    return float(r["n_close"].astype("float64").sum()) / n, float(r["sum_abs_e"].astype("float64").sum()) / n


def build_board(sums: pd.DataFrame, *, param: str, region: str, run_hour: int, window: config.WindowSpec,
                now: datetime, generated_at: str, activity: pd.DataFrame | None = None,
                qc_rejected: Mapping[str, int] | None = None, usual: pd.DataFrame | None = None,
                misses: graphics.MissCounts | None = None) -> schema.Board:
    """One board object. ``sums``: DAILY_SUMS rows (any extent; filtered here). ``activity`` and ``usual``: rows of
    pairs_numbers()[0] and [2] (filtered here); ``misses``: its [3], for the board's spread."""
    spec = config.PARAMS[param]
    models = board_models(param, run_hour)
    s = sums.loc[(sums["variable"] == param) & (sums["region"] == region) &
                 (sums["run_hour"].astype(int) == run_hour)] if len(sums) else sums
    dates_by_lead = window_dates(run_hour, window.days, now)
    runs_in = runs_in_window(s, dates_by_lead)
    eligible = rank.eligible_models(s, dates_by_lead, models, run_hour)
    # Demo lasts until the window is full AND enough models pass the same availability test that
    # ranking uses. Long leads fill up to 10 days after short ones, so "window full" alone left
    # about 3 days of ranked boards with no ranked model (review C2, 20 Dec 2026). "Some model passes"
    # then ranked GFS alone as rank 1 on a dewpoint board (22 Dec 2026): a ranking needs
    # config.MIN_RANKED_MODELS models, the reference among them, or it is no ranking.
    enough = (len(eligible) >= min(config.MIN_RANKED_MODELS, len(models)) and
              (config.REFERENCE_MODEL in eligible or config.REFERENCE_MODEL not in models))
    demo = bool(config.DEMO_UNTIL_FULL_WINDOW and (runs_in < window.days or not enough))
    if demo:
        # No ranks. At each lead the models with nearly the best record share one common sample; a model
        # with a much shorter record is shown on its own runs (rank.demo_sample_at_lead, below).
        eligible = set(models)
    short_record: set[str] = set()
    ranked_window = window.ranked and not demo
    act: dict[tuple[str, int], float] = {}
    if activity is not None and len(activity):
        a = activity.loc[(activity["win"] == window.id) & (activity["run_hour"].astype(int) == run_hour) &
                         (activity["variable"] == param) & (activity["region"] == region)]
        act = {(m, int(lead)): float(v) for m, lead, v in zip(a["model"], a["lead_h"], a["activity"])}
    use_by_lead: dict[int, pd.DataFrame] = {}
    if usual is not None and len(usual):
        u = usual.loc[(usual["win"] == window.id) & (usual["run_hour"].astype(int) == run_hour) &
                      (usual["variable"] == param) & (usual["region"] == region)]
        use_by_lead = {int(k): g for k, g in u.groupby("lead_h")}
    by_lead = {int(k): g for k, g in s.groupby("lead_h")} if len(s) else {}
    dec = schema.JSON_DECIMALS
    per_model: dict[str, dict[str, list]] = {
        m: {k: [] for k in ("rank", *schema.BOARD_METRICS, "close_group", "runs", "days", "in_sample")} for m in models}
    cases, provisional, used, shared = [], [], [], []
    yard: dict[str, list[float | None]] = {"close_share": [], "mae": []}
    spread: schema.BoardSpread = {"leads": [], "levels": list(graphics.MISS_LEVELS), "models": {m: [] for m in models}, "usual": []}
    for lead in config.LEADS:
        dates = dates_by_lead[lead]
        rows = by_lead.get(lead, s.iloc[0:0] if len(s) else s)
        lead_eligible = eligible
        if demo:
            lead_eligible = rank.demo_sample_at_lead(rows, dates, models)
            short_record |= set(models) - lead_eligible
        res = rank.score_lead(rows, dates, models=models, eligible=lead_eligible, ranked_window=ranked_window,
                              metric=spec.rank_metric, has_large=spec.large_error is not None,
                              key=(param, region, run_hour, window.id, lead))
        cases.append(res.cases)
        shared.append(res.shared_days)
        for k, v in zip(yard, usual_scores(use_by_lead.get(lead, pd.DataFrame()), res.common_dates, res.cases)):
            yard[k].append(rnd(v, dec[k]))
        provisional.append(sum(1 for d in dates if aggregate.is_provisional(d, run_hour, lead, now)))
        for m in models:
            ml = res.models[m]
            used.extend(ml.dates if ml.n else [])
            pm = per_model[m]
            pm["rank"].append(ml.rank)
            pm["rmse"].append(rnd(ml.rmse, dec["rmse"]))
            pm["mae"].append(rnd(ml.mae, dec["mae"]))
            pm["bias"].append(rnd(ml.bias, dec["bias"]))
            pm["skill_pct"].append(rnd(ml.skill_pct, dec["skill_pct"]))
            # demo: a bootstrap over one or two run dates collapses to a point; no interval is shown
            pm["skill_lo"].append(None if demo else rnd(ml.skill_lo, dec["skill_lo"]))
            pm["skill_hi"].append(None if demo else rnd(ml.skill_hi, dec["skill_hi"]))
            pm["activity"].append(rnd(act.get((m, lead)), dec["activity"]) if ml.runs else None)
            pm["large_err_share"].append(rnd(ml.large_err_share, dec["large_err_share"]))
            pm["close_share"].append(rnd(ml.close_share, dec["close_share"]))
            pm["close_group"].append(ml.close_group)
            # demo: every model is scored on the common sample, so show that sample's run count, not
            # the model's own (review C5, review N5, 20 Dec 2026)
            pm["runs"].append(int(len(ml.dates) if demo and ml.n else ml.runs))
            pm["days"].append(int(ml.days))
            # the page's headline cards and table groups compare only the models in the common sample
            pm["in_sample"].append(bool(ml.in_sample and ml.n))
        if misses is not None and lead % 24 == 0:
            spread["leads"].append(lead)
            key = dict(variable=param, run_hour=run_hour, lead_h=lead, region=region, dates=res.common_dates)
            for m in models:
                pm = per_model[m]
                spread["models"][m].append(graphics.spread_text(
                    misses.total(model=m, **key), pm["close_share"][-1], spec.close) if pm["in_sample"][-1] else None)
            spread["usual"].append(graphics.spread_text(
                misses.total(model="usual", window=window.id, **key), yard["close_share"][-1], spec.close))
    first_run = min(used).isoformat() if used else None
    last_run = max(used).isoformat() if used else None
    out_models: list[schema.BoardModel] = []
    for m in models:
        breaks = [b for b in config.VERSION_BREAKS if m in b.models and first_run and last_run
                  and first_run <= b.when.date().isoformat() <= last_run]
        out_models.append({"model": m, "ranked": bool(ranked_window and m in eligible),
                           "version_break": bool(breaks), **per_model[m]})  # type: ignore[typeddict-item]
    board: schema.Board = {
        "schema_version": schema.SCHEMA_VERSION, "param": param, "region": region, "run_hour": run_hour,
        "window": window.id, "window_days": window.days, "ranked": ranked_window, "unit": spec.error_unit,
        "rank_metric": spec.rank_metric, "reference_model": config.REFERENCE_MODEL,
        "generated_at": generated_at, "first_run": first_run, "last_run": last_run,
        "leads": list(config.LEADS), "cases": cases, "runs_expected": [window.days] * len(config.LEADS),
        "provisional_runs": provisional,
        "qc_rejected": {name: int((qc_rejected or {}).get(name, 0)) for name in schema.QC_FLAGS},
        "models": out_models,
        # the days the models above the line share at each lead, counted as days with station checks; "runs"
        # gives each model's own count on full boards (23 Dec 2026: the page showed 7/7 for a score from 6 days)
        "shared_days": shared,
        "usual": yard,
    }
    if misses is not None:
        board["spread"] = spread
    # runs_in_window also with the preview rule off: the page caps day counts by it (fix check, 23 Dec 2026)
    board["runs_in_window"] = runs_in
    if config.DEMO_UNTIL_FULL_WINDOW:
        board["demo"] = demo
    # first_run and last_run span every lead: 16 days on a 7-day board, since +240 h fills 10 days after +6 h.
    # The page names the chosen lead's own window (22 Dec 2026).
    board["lead_runs"] = [[dates_by_lead[lead][0].isoformat(), dates_by_lead[lead][-1].isoformat()]
                          for lead in config.LEADS]
    if demo:
        why = (f"this window holds {runs_in} of {window.days} runs" if runs_in < window.days else
               f"fewer than {config.MIN_RANKED_MODELS} models, the reference "
               f"{config.MODELS[config.REFERENCE_MODEL].name} among them, have "
               f"{config.MODEL_RUN_AVAILABILITY:.0%} of their runs over all leads (long leads fill last)")
        short = [m for m in models if m in short_record]
        note = (f"Demo, not ranked: {why}. At each lead the models with a full record are scored on the cases "
                "they all share, so their numbers compare like with like, but they cannot rank models yet.")
        if short:
            names = ", ".join(config.MODELS[m].name for m in short)
            note += (f" {names}: shorter record, so shown on their own runs (see Runs) and not comparable "
                     "with the others.")
        board["notes"] = [note]
    return board


def shared_samples(sums: pd.DataFrame, board: Mapping[str, Any], now: datetime) -> dict[int, regions.Sample]:
    """Per whole-day lead time of a board: the models of its common sample, the run dates they share (as
    rank.score_lead finds them), its cases and its close shares, not rounded as the board's own are (two decimals are too
    few to check a count by). mlb.export.regions counts on the same ones."""
    dates = window_dates(board["run_hour"], board["window_days"], now)
    s = sums.loc[(sums["variable"] == board["param"]) & (sums["region"] == board["region"]) &
                 (sums["run_hour"].astype(int) == board["run_hour"])] if len(sums) else sums
    out = {}
    for i, lead in enumerate(board["leads"]):
        if lead % 24:
            continue
        models = [m["model"] for m in board["models"] if m["in_sample"][i]]
        r = s.loc[(s["lead_h"].astype(int) == lead) & s["date"].isin(set(dates[lead]))] if len(s) else s
        have = [set(r.loc[r["model"] == m, "date"]) for m in models]
        common = sorted(set.intersection(*have)) if have else []
        shares: dict[str, float | None] = {}
        for m in models:
            x = r.loc[(r["model"] == m) & r["date"].isin(set(common))]
            n = int(x["n"].sum())
            shares[m] = None if not n or x["n_close"].isna().any() else int(x["n_close"].sum()) / n
        out[lead] = regions.Sample(models, common, board["cases"][i], shares)
    return out


def runs_in_window(sums: pd.DataFrame, dates_by_lead: Mapping[int, Sequence[date]]) -> int:
    """The most run dates any one lead holds inside its own window (rows with n > 0), so the value
    never exceeds the window length. It used to count distinct dates over all leads together, whose
    windows are offset by up to 10 days, and could read 33 of 30 (review C2, 20 Dec 2026)."""
    if not len(sums):
        return 0
    ok = sums.loc[sums["n"].astype("int64") > 0, ["lead_h", "date"]]
    wins = {int(k): set(v) for k, v in dates_by_lead.items()}
    per_lead: dict[int, set[date]] = {}
    for lead, d in zip(ok["lead_h"].astype(int), ok["date"]):
        if d in wins.get(lead, ()):
            per_lead.setdefault(lead, set()).add(d)
    return max((len(v) for v in per_lead.values()), default=0)


# --------------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------------


def manifest_params() -> list[schema.ManifestParam]:
    out: list[schema.ManifestParam] = [
        {"id": p.id, "label": p.label, "unit": p.error_unit, "value_unit": p.value_unit,
         "rank_metric": p.rank_metric, "shown": list(p.shown), "large_error": p.large_error, "close": p.close,
         "models": list(config.models_for_param(p.id))} for p in config.PARAMS.values()]
    if config.RAIN_BOARDS:
        from mlb.export import rain_board
        out.append({"id": config.RAIN_ID, "label": config.RAIN_LABEL, "unit": "mm", "value_unit": "mm",
                    "rank_metric": rain_board.RANK_METRIC, "shown": ["fbi", "sedi"], "large_error": None,
                    "models": list(config.RAIN_MODEL_IDS), "kind": "rain",
                    "leads": {f"{h:02d}": list(config.rain_leads(h)) for h in config.RUN_HOURS},
                    "thresholds_mm": [float(t) for t in config.RAIN_THRESHOLDS_MM]})
    return out


def _rain_boards(out: Path, *, now: datetime, generated_at: str,
                 data_dir: Path | None = None) -> list[schema.ManifestBoard]:
    """Write the rain boards (mlb.export.rain_board) and return their manifest entries. Off while
    config.RAIN_BOARDS is False."""
    if not config.RAIN_BOARDS:
        return []
    from mlb.export import rain_board
    from mlb.score import rain as srain

    first, last = rain_board.rain_date_span(now, max(w.days for w in config.WINDOWS))
    sums = srain.read_rain_sums(first, last, data_dir)
    entries: list[schema.ManifestBoard] = []
    for region in config.REGION_IDS:
        for h in config.RUN_HOURS:
            for w in config.WINDOWS:
                board = rain_board.build_rain_board(sums, region=region, run_hour=h, window=w, now=now,
                                                    generated_at=generated_at)
                schema.validate_rain_board(board)
                data = encode(board)
                rel = schema.BOARD_PATH_TEMPLATE.format(param=config.RAIN_ID, region=region, run_hour=h,
                                                        window=w.id, digest=digest(data))
                write_bytes_atomic(out / rel, data)
                entries.append({"param": config.RAIN_ID, "region": region, "run_hour": h, "window": w.id,
                                "file": rel, "updated_at": generated_at, "last_run": board["last_run"]})
    return entries


def manifest_models() -> list[schema.ManifestModel]:
    out: list[schema.ManifestModel] = []
    for m in config.MODELS.values():
        out.append({"id": m.id, "name": m.name, "kind": m.kind, "kind_note": m.kind_note, "producer": m.producer, "ic_tag": m.ic_tag,
                    "ic_verified": m.ic_verified, "version": m.version, "step_h": m.step_h,
                    "max_lead_h": {f"{h:02d}": int(m.max_lead_h[h]) for h in m.scored_cycles()},
                    "params": list(m.variables), "credit": public_text(m.credit),
                    "licence": public_text(m.licence)})
    return out


def latest_runs(now: datetime, data_dir: Path | None = None) -> list[schema.ManifestRunStatus]:
    """Per run hour: the newest run (not after ``now``) with any FC file, and which models have it."""
    runs = {m: set(io.list_fc_runs(m, data_dir)) for m in config.MODEL_IDS}
    out: list[schema.ManifestRunStatus] = []
    for h in config.RUN_HOURS:
        expected = [m for m in config.MODEL_IDS if h in config.MODELS[m].scored_cycles()]
        cands = [r for m in expected for r in runs[m] if r.hour == h and r <= now]
        if not cands:
            continue
        newest = max(cands)
        out.append({"run_init": schema.iso_utc(newest), "models_in": [m for m in expected if newest in runs[m]],
                    "models_expected": expected})
    return out


def _text(x: Any) -> str | None:
    """A string column value for JSON; None for null (pandas gives NaN or None for a missing string)."""
    return x if isinstance(x, str) else None


def stations_json(stations: pd.DataFrame, generated_at: str) -> schema.StationsFile:
    rows = []
    for r in stations[list(schema.STATIONS_JSON_COLUMNS)].itertuples(index=False):
        d = r._asdict()
        rows.append([d["station_id"], _text(d["name"]), rnd(d["lat"], 4), rnd(d["lon"], 4), rnd(d["elev_m"], 1),
                     _text(d["country"]), _text(d["station_type"]),
                     bool(d["is_europe"]), bool(d["is_greece"])])
    return {"schema_version": schema.SCHEMA_VERSION, "generated_at": generated_at,
            "columns": list(schema.STATIONS_JSON_COLUMNS), "rows": rows}


def pick_default_lead(cases: Sequence[int] | None) -> int:
    """DEFAULT_LEAD_H when the default board has cases there (or no board is given); else the longest
    headline lead with cases, else the longest lead with cases (a short test archive), else
    DEFAULT_LEAD_H. ``cases`` is the default board's per-lead list, aligned with config.LEADS."""
    if not cases:
        return DEFAULT_LEAD_H
    have = {lead for lead, n in zip(config.LEADS, cases) if n}
    if not have or DEFAULT_LEAD_H in have:
        return DEFAULT_LEAD_H
    headline = [lead for lead in config.HEADLINE_LEADS if lead in have]
    return max(headline) if headline else max(have)


def build_manifest(boards: Sequence[schema.ManifestBoard], *, generated_at: str, now: datetime,
                   stations_file: str | None, data_dir: Path | None = None,
                   default_cases: Sequence[int] | None = None) -> schema.Manifest:
    default_lead = pick_default_lead(default_cases)
    return {
        "schema_version": schema.SCHEMA_VERSION, "method_version": config.METHOD_VERSION,
        "generated_at": generated_at, "reference_model": config.REFERENCE_MODEL,
        "default": {"param": config.PARAM_IDS[0], "region": config.REGION_IDS[0],
                    "run_hour": config.RUN_HOURS[0], "window": config.DEFAULT_WINDOW, "lead_h": default_lead},
        "leads": list(config.LEADS), "headline_leads": list(config.HEADLINE_LEADS),
        "run_hours": list(config.RUN_HOURS), "provisional_days": config.PROVISIONAL_DAYS,
        "params": manifest_params(),
        "regions": [{"id": r.id, "label": r.label, "rule": public_text(r.rule)} for r in config.REGIONS.values()],
        "windows": [{"id": w.id, "days": w.days, "ranked": w.ranked, "label": w.label} for w in config.WINDOWS],
        "models": manifest_models(), "boards": list(boards), "latest_runs": latest_runs(now, data_dir),
        "breaks": [{"when": schema.iso_utc(b.when), "models": list(b.models), "text": b.text}
                   for b in config.VERSION_BREAKS],
        "credits": [public_text(s.credit) for s in config.OBS_SOURCES.values()],
        "stations_file": stations_file,
    }


# --------------------------------------------------------------------------------------------------
# Site build
# --------------------------------------------------------------------------------------------------


def _referenced(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    refs = {b["file"] for b in m.get("boards", []) if isinstance(b, dict) and "file" in b}
    if m.get("stations_file"):
        refs.add(m["stations_file"])
    if isinstance(m.get("graphics"), dict) and "dir" in m["graphics"]:
        refs.add(m["graphics"]["dir"])
    return refs


def _graphics(out: Path, mpath: Path, **kw: Any) -> schema.ManifestGraphics | None:
    """The station data of the simple view's graphics. An error there must not hold back the scores, so it is logged and
    the folder of the manifest before stays in use, if there is one."""
    try:
        return graphics.build(out, **kw)
    except Exception:  # noqa: BLE001
        log.exception("graphics: the station data could not be made; the last ones stay")
    try:
        old = json.loads(mpath.read_text(encoding="utf-8")).get("graphics")
        return old if old and (out / old["dir"]).is_dir() else None
    except (OSError, ValueError, AttributeError, KeyError):
        return None


def build_site(*, out_dir: Path | None = None, now: datetime | None = None,
               data_dir: Path | None = None) -> Path:
    """CLI ``export`` target: write manifest.json, boards/*.json and stations.*.json under
    ``out_dir``/data (out_dir None = DATA/site_build); returns the folder holding manifest.json."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    generated_at = schema.iso_utc(now.replace(microsecond=0))
    out = Path(out_dir or config.data_paths(data_dir).site_build) / schema.SITE_DATA_DIR
    max_days = max(w.days for w in config.WINDOWS)
    first, last = aggregate.date_span(now, max_days)
    sums = io.read_daily_sums(first, last, data_dir)
    if len(sums):
        sums = sums.assign(date=pd.to_datetime(sums["date"]).dt.date)
    stations = io.read_stations(data_dir)
    areas = regions.RegionCounts(stations) if len(stations) else None
    samples: dict[tuple[str, int], dict[int, regions.Sample]] = {}
    activity, qcounts, usual, misses = pairs_numbers(now, data_dir, areas=areas)
    entries: list[schema.ManifestBoard] = []
    default_cases: list[int] | None = None
    default_key = (config.PARAM_IDS[0], config.REGION_IDS[0], config.RUN_HOURS[0], config.DEFAULT_WINDOW)
    for param in config.PARAM_IDS:
        for region in config.REGION_IDS:
            for h in config.RUN_HOURS:
                for w in config.WINDOWS:
                    q = qcounts.loc[(qcounts["win"] == w.id) & (qcounts["run_hour"].astype(int) == h) &
                                    (qcounts["variable"] == param) & (qcounts["region"] == region)]
                    qd = {name: int(q[name].sum()) for name in schema.QC_FLAGS} if len(q) else None
                    board = build_board(sums, param=param, region=region, run_hour=h, window=w, now=now,
                                        generated_at=generated_at, activity=activity, qc_rejected=qd, usual=usual,
                                        misses=misses)
                    schema.validate_board(board)
                    if areas is not None and region == regions.REGION and w.id == regions.WINDOW.id:
                        samples[param, h] = shared_samples(sums, board, now)
                    if (param, region, h, w.id) == default_key:
                        default_cases = list(board["cases"])
                    data = encode(board)
                    if len(data) > BOARD_SIZE_TARGET:
                        log.warning("board %s_%s_%02dz_%s is %d bytes, over %d", param, region, h, w.id,
                                    len(data), BOARD_SIZE_TARGET)
                    rel = schema.BOARD_PATH_TEMPLATE.format(param=param, region=region, run_hour=h,
                                                            window=w.id, digest=digest(data))
                    write_bytes_atomic(out / rel, data)
                    entries.append({"param": param, "region": region, "run_hour": h, "window": w.id,
                                    "file": rel, "updated_at": generated_at, "last_run": board["last_run"]})
    entries += _rain_boards(out, now=now, generated_at=generated_at, data_dir=data_dir)
    stations_rel = None
    if len(stations):
        data = encode(stations_json(stations, generated_at))
        stations_rel = schema.STATIONS_PATH_TEMPLATE.format(digest=digest(data))
        write_bytes_atomic(out / stations_rel, data)
    manifest = build_manifest(entries, generated_at=generated_at, now=now, stations_file=stations_rel,
                              data_dir=data_dir, default_cases=default_cases)
    mpath = out / schema.MANIFEST_NAME
    drawn = _graphics(out, mpath, now=now, sums=sums, stations=stations, areas=areas, samples=samples, data_dir=data_dir)
    if drawn:
        manifest["graphics"] = drawn
    schema.validate_manifest(manifest)
    keep = _referenced(mpath) | {e["file"] for e in entries} | ({stations_rel} if stations_rel else set())
    keep |= {drawn["dir"]} if drawn else set()
    write_bytes_atomic(mpath, encode(manifest))
    for old in list((out / "boards").glob("*.json")) + list(out.glob("stations.*.json")):
        if old.relative_to(out).as_posix() not in keep:
            old.unlink(missing_ok=True)
    for old in (out / "graphics").glob("*"):  # unfinished folders of a stopped export too
        if old.relative_to(out).as_posix() not in keep:
            shutil.rmtree(old, ignore_errors=True)
    return out
