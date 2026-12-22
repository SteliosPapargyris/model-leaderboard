"""Forecast-observation matching: PAIRS with height correction and case-level QC (dossier 6.2, 6.4).

Pure core:

- :func:`select_reports` picks one observation per (station, valid time, variable): the report nearest
  the valid time within config.REPORT_WINDOW_MIN minutes [landscape-9]; at equal distance the earlier
  report, then the higher-priority feed (SYNOP before METAR, config.OBS_SOURCES priority), then the
  message hash for a fixed order. The observations module may later provide its own; :func:`match_run`
  takes any function with the same signature.
- :func:`borrow_orography` fills cell_elev_m for models without orography from ModelSpec.orography_from,
  only where the cell centres agree (dossier 6.2 proposal).
- :func:`build_pairs` joins FC to the chosen reports and stations, applies the lapse-rate correction
  (D3: corrected = raw + lapse x (z_model - z_station), raw kept) and sets the QC bits.

I/O: :func:`match_run` and :func:`match_runs` (the CLI ``match`` target) read FC, OBS, STATIONS and
the rolling blacklist statistics, write PAIRS (io.write_pairs) and this run's blacklist statistics
(DATA/scores/station_qc/<run>.parquet).
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from mlb import config, io, schema
from mlb.obs.select import link_map
from mlb.score import qc

log = logging.getLogger("mlb.score.match")

QC = schema.QC_FLAGS
#: Two cell centres are the same cell when both coordinates agree this closely, degrees (proposal:
#: far below the 0.15-0.25 deg spacing of the phase-1 grids).
CELL_TOLERANCE_DEG = 1e-3

SelectFn = Callable[..., pd.DataFrame]

SELECTED_COLUMNS = ["station_id", "valid_time", "variable", "obs", "obs_time", "obs_flags", "source_detail"]


# --------------------------------------------------------------------------------------------------
# Report choice
# --------------------------------------------------------------------------------------------------


def select_reports(obs: pd.DataFrame, targets: pd.DataFrame, *,
                   window_min: int = config.REPORT_WINDOW_MIN) -> pd.DataFrame:
    """One report per target (station_id, valid_time, variable), or none.

    ``obs`` holds OBS rows (instantaneous variables: period_h null). ``targets`` must have valid times
    on the 6-hourly synoptic grid (always true for 00/12 UTC runs with 6-hourly leads, dossier 6.3).
    Returns SELECTED_COLUMNS; targets without a report in the window are absent.
    """
    if not len(obs) or not len(targets):
        return pd.DataFrame({c: pd.Series(dtype="object") for c in SELECTED_COLUMNS})
    o = obs.loc[obs["period_h"].isna()] if "period_h" in obs else obs
    o = o.loc[o["variable"].isin(targets["variable"].unique())]
    o = o.assign(obs_time=_ts(o["obs_time"]))
    o = o.assign(valid_time=qc.slot_of(o["obs_time"], window_min)).dropna(subset=["valid_time"])
    t = targets[["station_id", "valid_time", "variable"]].drop_duplicates()
    t = t.assign(valid_time=_ts(t["valid_time"]))
    o = o.merge(t,
                on=["station_id", "valid_time", "variable"], how="inner")
    if not len(o):
        return pd.DataFrame({c: pd.Series(dtype="object") for c in SELECTED_COLUMNS})
    prio = {k: s.priority for k, s in config.OBS_SOURCES.items()}
    o = o.assign(_dt=(o["obs_time"] - o["valid_time"]).abs(), _prio=o["source_detail"].map(prio).fillna(99))
    o = o.sort_values(["station_id", "valid_time", "variable", "_dt", "obs_time", "_prio", "message_hash"],
                      kind="mergesort")
    best = o.drop_duplicates(subset=["station_id", "valid_time", "variable"], keep="first")
    best = best.rename(columns={"value": "obs", "flags": "obs_flags"})
    return best[SELECTED_COLUMNS].reset_index(drop=True)


def _obs_qc_function() -> Callable[[pd.DataFrame], pd.Series] | None:
    """mlb.obs.qc.qc_flags (observations module: range, supersaturation, spike, persistence, source
    flag as QC_FLAGS bits per OBS row) when that module exists, else None."""
    try:
        from mlb.obs.qc import qc_flags
    except ImportError:
        return None
    return qc_flags


def choose_reports(obs: pd.DataFrame, targets: pd.DataFrame, *, stations: pd.DataFrame | None = None) -> pd.DataFrame:
    """One report per target with the observations module's rule when mlb.obs.select exists (SYNOP
    before METAR, then nearest, then before the valid time; METAR sites linked to a SYNOP station
    count as that station), else :func:`select_reports`. Returns SELECTED_COLUMNS plus ``qc_obs``
    (the chosen report's observation QC bits, 0 if unknown)."""
    try:
        from mlb.obs.select import select_reports as obs_select
    except ImportError:
        obs_select = None
    if obs_select is None:
        sel = select_reports(obs, targets)
        if "qc_obs" in obs and len(sel):
            sel = sel.merge(obs[["station_id", "obs_time", "variable", "qc_obs"]].assign(obs_time=lambda d: _ts(d["obs_time"])),
                            on=["station_id", "obs_time", "variable"], how="left")
    else:
        if not len(obs) or not len(targets):
            return pd.DataFrame({c: pd.Series(dtype="object") for c in [*SELECTED_COLUMNS, "qc_obs"]})
        vts = pd.to_datetime(targets["valid_time"], utc=True).unique()
        raw = obs_select(obs, list(vts), stations=stations,
                         variables=sorted(set(targets["variable"])))
        if not len(raw):
            return pd.DataFrame({c: pd.Series(dtype="object") for c in [*SELECTED_COLUMNS, "qc_obs"]})
        sel = raw.rename(columns={"value": "obs", "flags": "obs_flags"})
        sel = sel.assign(valid_time=_ts(sel["valid_time"]), obs_time=_ts(sel["obs_time"]))
        if "qc_obs" in obs:
            q = obs[["station_id", "obs_time", "variable", "source_detail", "qc_obs"]].rename(
                columns={"station_id": "report_station_id"})
            q = q.assign(obs_time=_ts(q["obs_time"]))
            sel = sel.merge(q, on=["report_station_id", "obs_time", "variable", "source_detail"], how="left")
        t = targets[["station_id", "valid_time", "variable"]].drop_duplicates()
        sel = sel.merge(t.assign(valid_time=_ts(t["valid_time"])), on=["station_id", "valid_time", "variable"])
    if "qc_obs" not in sel:
        sel = sel.assign(qc_obs=0)
    sel["qc_obs"] = sel["qc_obs"].fillna(0).astype("int64")
    return sel[[*SELECTED_COLUMNS, "qc_obs"]].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------
# Heights
# --------------------------------------------------------------------------------------------------


def _lon_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((np.asarray(a, dtype="float64") - np.asarray(b, dtype="float64") + 180.0) % 360.0 - 180.0)


def cell_heights(fc: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, station_id): cell_lat, cell_lon and the first known cell_elev_m."""
    known = fc.dropna(subset=["cell_elev_m"]) if "cell_elev_m" in fc else fc.iloc[0:0]
    cells = fc.drop_duplicates(subset=["model", "station_id"])[["model", "station_id", "cell_lat", "cell_lon"]]
    elev = known.drop_duplicates(subset=["model", "station_id"])[["model", "station_id", "cell_elev_m"]]
    return cells.merge(elev, on=["model", "station_id"], how="left")


def borrow_orography(fc: pd.DataFrame, sources: pd.DataFrame | None = None, *,
                     tol: float = CELL_TOLERANCE_DEG) -> pd.DataFrame:
    """Fill null cell_elev_m of models with ModelSpec.orography_from from that model's cell at the same
    station, only where both cell centres agree within ``tol`` degrees (dossier 6.2 proposal; the
    scaffold report asks to check cell_lat and cell_lon). ``sources`` is an optional cell_heights
    table of source models taken from another run; rows in ``fc`` itself win."""
    if not len(fc):
        return fc
    out = fc.copy()
    table = cell_heights(fc)
    if sources is not None and len(sources):
        table = pd.concat([table.dropna(subset=["cell_elev_m"]), sources], ignore_index=True)
        table = table.drop_duplicates(subset=["model", "station_id"], keep="first")
    for model_id in out["model"].unique():
        # The model's own cells first: orography is static, so a run whose own field failed to download
        # (21 Dec 2026: S3 503 at step 0 for 13 IFS and AIFS runs) takes it from another run of the same
        # model, which ``sources`` then holds (match._own_height_sources). Same cell within ``tol`` only.
        for src in (model_id, config.get_model(model_id).orography_from):
            if src is None:
                continue
            _fill_heights(out, table, model_id, src, tol)
    return out


def _fill_heights(out: pd.DataFrame, table: pd.DataFrame, model_id: str, src: str, tol: float) -> None:
    """Fill null cell_elev_m of ``model_id`` rows in ``out`` (in place) from ``src`` rows of ``table``."""
    rows = (out["model"] == model_id) & out["cell_elev_m"].isna()
    if not rows.any():
        return
    s = table.loc[(table["model"] == src)].dropna(subset=["cell_elev_m"])
    part = out.loc[rows, ["station_id", "cell_lat", "cell_lon"]].reset_index()
    m = part.merge(s[["station_id", "cell_lat", "cell_lon", "cell_elev_m"]], on="station_id",
                   how="left", suffixes=("", "_src"))
    same = (np.abs(m["cell_lat"].astype("float64") - m["cell_lat_src"].astype("float64")) <= tol) & \
           (_lon_diff(m["cell_lon"], m["cell_lon_src"]) <= tol)
    m = m.loc[same.fillna(False).to_numpy()]
    out.loc[m["index"].to_numpy(), "cell_elev_m"] = m["cell_elev_m"].to_numpy()


def height_correct(fc_raw: pd.Series, dz: pd.Series, variable: pd.Series, *,
                   enabled: bool = config.HEIGHT_CORRECTION,
                   lapse: dict[str, float] | None = None) -> pd.Series:
    """fc_raw + lapse x dz for variables with a lapse rate (D3, [method-2]); else fc_raw.

    dz = z_model - z_station. A cell above the station is colder than the station should be, so the
    forecast is raised: 300 m gives +1.95 K for T and +0.36 K for Td (dossier 6.2 example).
    Null dz or ``enabled=False`` leaves the raw value.
    """
    rates = dict(config.LAPSE_RATES if lapse is None else lapse)
    rate = variable.map(lambda v: rates.get(v, 0.0)).astype("float64")
    d = dz.astype("float64")
    raw = fc_raw.astype("float64")
    if not enabled:
        return raw
    return raw + (rate * d).where(d.notna() & (rate != 0), 0.0)


# --------------------------------------------------------------------------------------------------
# Pairs
# --------------------------------------------------------------------------------------------------


def _ts(s: pd.Series) -> pd.Series:
    """Aware UTC timestamps at nanosecond resolution, so merge keys from different sources agree."""
    return schema.as_utc(s, s.name or "time").astype("datetime64[ns, UTC]")


def _member(left: pd.DataFrame, keys: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Boolean array: is each row of ``left`` (on ``cols``) present in ``keys``."""
    k = keys[cols].drop_duplicates().assign(_hit=True)
    return left[cols].merge(k, on=cols, how="left")["_hit"].fillna(False).to_numpy(dtype=bool)


def build_pairs(fc: pd.DataFrame, obs_sel: pd.DataFrame, stations: pd.DataFrame, *,
                blacklist: pd.DataFrame | None = None, unavailable: pd.DataFrame | None = None,
                orography_sources: pd.DataFrame | None = None,
                height_correction: bool = config.HEIGHT_CORRECTION,
                lapse: dict[str, float] | None = None) -> pd.DataFrame:
    """PAIRS rows of one or more runs from FC rows, chosen reports and the station table.

    ``blacklist`` and ``unavailable`` are (station_id, variable) frames from qc.blacklisted and
    qc.unavailable. Only board parameters (config.PARAMS) and instantaneous rows are used. A model row
    without a station or a report gives no pair. Every row of one case gets the same qc_flag.
    """
    rates = dict(config.LAPSE_RATES if lapse is None else lapse)
    cols = list(schema.PAIRS.names)
    f = fc.loc[fc["variable"].isin(config.PARAM_IDS)]
    if "accum_h" in f:
        f = f.loc[f["accum_h"].isna()]
    if not len(f):
        return schema.empty_frame(schema.PAIRS)
    f = borrow_orography(f, orography_sources)
    f = f.assign(valid_time=_ts(f["valid_time"]), run_init=_ts(f["run_init"]))
    obs_sel = obs_sel.assign(valid_time=_ts(obs_sel["valid_time"]), obs_time=_ts(obs_sel["obs_time"]))
    st = stations[["station_id", "elev_m", "is_europe", "is_greece"]]
    p = f.merge(st, on="station_id", how="inner")
    if "qc_obs" not in obs_sel:
        obs_sel = obs_sel.assign(qc_obs=0)
    p = p.merge(obs_sel[["station_id", "valid_time", "variable", "obs", "obs_time", "obs_flags", "qc_obs"]],
                on=["station_id", "valid_time", "variable"], how="inner")
    if not len(p):
        return schema.empty_frame(schema.PAIRS)
    p = p.reset_index(drop=True)
    p["fc_raw"] = schema.round01(p["value"].astype("float64"))
    p["obs"] = schema.round01(p["obs"].astype("float64"))
    p["dz_m"] = schema.round01(p["cell_elev_m"].astype("float64") - p["elev_m"].astype("float64"))
    p["fc_corr"] = schema.round01(height_correct(p["fc_raw"], p["dz_m"], p["variable"],
                                                 enabled=height_correction, lapse=rates))
    run_init = schema.as_utc(p["run_init"], "run_init")
    p["run_init"] = run_init
    p["run_hour"] = run_init.dt.hour.astype("int8")

    # observation QC of the chosen report (mlb.obs.qc: range, supersaturation, spike, persistence)
    bits = p["qc_obs"].fillna(0).astype("int64").to_numpy().copy()
    # 1. range, on the observation
    bits |= np.where(qc.range_fails(p["variable"], p["obs"]).to_numpy(), QC["range"], 0)
    # obs flagged suspect by its source
    suspect = (p["obs_flags"].fillna(0).astype("int64") & schema.OBS_FLAGS["source_suspect"]) != 0
    bits |= np.where(suspect.to_numpy(), QC["obs_flagged"], 0)
    tt = p["variable"].isin(list(rates)).to_numpy()
    # 1b. dewpoint with an impossible observed RH (config.TD_MIN_RH_PCT): the Td case only
    dry = qc.too_dry(obs_sel)
    if len(dry):
        dry = dry.assign(valid_time=_ts(dry["valid_time"]))
        bits |= np.where(_member(p, dry, ["station_id", "valid_time"]) & (p["variable"] == "td2m").to_numpy(),
                         QC["range"], 0)
    # 2. supersaturation: Td > T at the same station and valid time, both cases
    sat = qc.supersaturated(obs_sel)
    if len(sat):
        sat = sat.assign(valid_time=_ts(sat["valid_time"]))
        bits |= np.where(_member(p, sat, ["station_id", "valid_time"]) & p["variable"].isin(["t2m", "td2m"]).to_numpy(),
                         QC["supersaturation"], 0)
    # 6.2 height rule: T and Td of a station dropped when any model cell is >= 500 m away
    if tt.any():
        far = qc.height_fails(p["dz_m"]).to_numpy() & tt
        far_st = p.loc[far, ["run_init", "station_id"]].drop_duplicates()
        bits |= np.where(_member(p, far_st, ["run_init", "station_id"]) & tt, QC["height"], 0)
        if height_correction:
            bits |= np.where(p["dz_m"].isna().to_numpy() & tt, QC["no_height"], 0)
    # 4. gross departure from the multi-model median of fc_corr, never one competitor [method-5]
    med = p.groupby(qc.CASE_KEY, observed=True)["fc_corr"].transform("median")
    for var in p["variable"].unique():
        rows = (p["variable"] == var).to_numpy()
        fails = qc.gross_fails(var, p.loc[rows, "obs"], med[rows], p.loc[rows, "elev_m"])
        bits[rows] |= np.where(fails.to_numpy(), QC["gross"], 0)
    # 5. rolling blacklist and 6. availability, per (station, variable)
    for name, table in (("blacklist", blacklist), ("availability", unavailable)):
        if table is not None and len(table):
            bits |= np.where(_member(p, table, ["station_id", "variable"]), QC[name], 0)
    # case-level: OR the bits over every model row of the case
    codes = p.groupby(qc.CASE_KEY, observed=True, sort=False).ngroup().to_numpy()
    case_bits = np.zeros(codes.max() + 1, dtype=np.int64)
    np.bitwise_or.at(case_bits, codes, bits)
    p["qc_flag"] = case_bits[codes].astype("int32")
    p["obs_time"] = schema.as_utc(p["obs_time"], "obs_time")
    return p[cols].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------------------


def station_qc_dir(data_dir: Path | None = None) -> Path:
    """Folder of the per-run blacklist statistics (qc.station_qc_stats), one file per run."""
    return config.data_paths(data_dir).scores / "station_qc"


def pc_min(col) -> datetime:
    """Minimum of an Arrow timestamp column as an aware datetime."""
    return pc.min(col).as_py()


class ObsCache:
    """OBS rows of the board parameters near synoptic times, loaded once per UTC day, with the
    observation QC bits of each report in column ``qc_obs`` (mlb.obs.qc.qc_flags, computed on the day
    plus the day before as history and the first hours of the next day as the spike neighbour)."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir
        self._raw: dict[date, pd.DataFrame] = {}
        self._days: dict[date, pd.DataFrame] = {}
        self._start: datetime | None | bool = False

    def _read(self, day: date) -> pd.DataFrame:
        if day not in self._raw:
            df = io.read_frame(io.obs_path(day, self.data_dir), schema.OBS)
            self._raw[day] = df.loc[df["variable"].isin(config.PARAM_IDS) & df["period_h"].isna()].reset_index(drop=True)
            if len(self._raw) > 4:  # keep memory bounded: only neighbours are re-read
                self._raw.pop(next(iter(self._raw)))
        return self._raw[day]

    def _day(self, day: date) -> pd.DataFrame:
        if day not in self._days:
            df = self._read(day)
            if len(df):
                obs_qc = _obs_qc_function()
                if obs_qc is not None:
                    prev, nxt = self._read(day - timedelta(days=1)), self._read(day + timedelta(days=1))
                    edge = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(hours=28)
                    nxt = nxt.loc[nxt["obs_time"] < edge]
                    full = pd.concat([prev, df, nxt], ignore_index=True)
                    # nanosecond times: mlb.obs.qc's merge_asof fails on the second-resolution times
                    # io.read_frame returns (MergeError seen 20 Dec 2026; noted at integration)
                    full["obs_time"] = _ts(full["obs_time"])
                    bits = obs_qc(full).to_numpy()
                    df = df.assign(qc_obs=bits[len(prev):len(prev) + len(df)])
                else:
                    df = df.assign(qc_obs=0)
                df = df.loc[qc.slot_of(df["obs_time"]).notna().to_numpy()]
            else:
                df = df.assign(qc_obs=pd.Series(dtype="int64"))
            self._days[day] = df.reset_index(drop=True)
        return self._days[day]

    def window(self, start: datetime, end: datetime) -> pd.DataFrame:
        """Rows with start <= obs_time < end."""
        frames, day = [], start.astimezone(timezone.utc).date()
        while datetime(day.year, day.month, day.day, tzinfo=timezone.utc) < end:
            frames.append(self._day(day))
            day += timedelta(days=1)
        frames = [f for f in frames if len(f)]
        if not frames:
            return schema.empty_frame(schema.OBS)
        out = pd.concat(frames, ignore_index=True)
        return out.loc[(out["obs_time"] >= start) & (out["obs_time"] < end)].reset_index(drop=True)

    def archive_start(self) -> datetime | None:
        """Earliest obs_time in the archive (its first day file), or None. The availability window is
        clipped here, so a station is not judged on days before the archive began."""
        if self._start is False:
            folder = config.data_paths(self.data_dir).obs
            days = sorted(p for p in folder.glob("*.parquet") if p.stem.isdigit()) if folder.exists() else []
            self._start = None
            if days:
                t = pq.read_table(days[0], columns=["obs_time"]).column("obs_time")
                if len(t):
                    self._start = pd.Timestamp(pc_min(t)).to_pydatetime().astimezone(timezone.utc)
        return self._start  # type: ignore[return-value]


def _read_station_qc(run: datetime, data_dir: Path | None, days: int) -> pd.DataFrame:
    folder = station_qc_dir(data_dir)
    if not folder.exists():
        return pd.DataFrame(columns=["station_id", "variable", "n", "n_gross", "sum_dep"])
    lo = run - timedelta(days=days)
    frames = []
    for path in folder.glob("*.parquet"):
        try:
            t = io.parse_run_tag(path.stem)
        except ValueError:
            continue
        if lo <= t < run:
            frames.append(pq.read_table(path).to_pandas())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["station_id", "variable", "n", "n_gross", "sum_dep"])


def _orography_sources(models: Iterable[str], run: datetime, loaded: set[str],
                       data_dir: Path | None) -> pd.DataFrame | None:
    """Cell heights of orography_from models not loaded for this run: from their newest earlier run."""
    need = {config.get_model(m).orography_from for m in models} - {None} - loaded
    frames = []
    for src in sorted(need):  # type: ignore[arg-type]
        runs = [r for r in io.list_fc_runs(src, data_dir) if r <= run] or io.list_fc_runs(src, data_dir)
        if not runs:
            continue
        df = io.read_frame(io.fc_path(src, runs[-1], data_dir), schema.FC,
                           columns=["model", "station_id", "cell_lat", "cell_lon", "cell_elev_m"])
        frames.append(cell_heights(df))
    return pd.concat(frames, ignore_index=True) if frames else None


def _own_height_sources(models: Iterable[str], run: datetime, data_dir: Path | None,
                        tries: int = 6) -> pd.DataFrame | None:
    """Cell heights from another run of the same model, for models with their own orography whose FC file
    for ``run`` has rows without cell_elev_m (the step-0 field failed). Nearest runs first, earlier before
    later; the first with heights is used."""
    frames = []
    for m in models:
        if config.get_model(m).orography_from is not None:
            continue
        path = io.fc_path(m, run, data_dir)
        if not path.exists() or not _has_null_heights(path):
            continue
        others = [r for r in io.list_fc_runs(m, data_dir) if r != run]
        others.sort(key=lambda r: (abs((r - run).total_seconds()), r > run))
        for r in others[:tries]:
            df = io.read_frame(io.fc_path(m, r, data_dir), schema.FC,
                               columns=["model", "station_id", "cell_lat", "cell_lon", "cell_elev_m"])
            h = cell_heights(df).dropna(subset=["cell_elev_m"])
            if len(h):
                log.info("match %s: %s cell heights taken from its run %s", io.run_tag(run), m, io.run_tag(r))
                frames.append(h)
                break
    return pd.concat(frames, ignore_index=True) if frames else None


def _needs_height_rebuild(models: Sequence[str], run: datetime, ppath: Path, data_dir: Path | None) -> bool:
    """True when a model with its own orography has FC rows of ``run`` without a cell height, another run of
    it has heights (match._own_height_sources), and over config.HEIGHT_GAP_REBUILD_SHARE of its T and Td pairs
    carry no_height: pairs built before the fix in borrow_orography."""
    gap = [m for m in models if config.get_model(m).orography_from is None and io.fc_exists(m, run, data_dir)
           and _has_null_heights(io.fc_path(m, run, data_dir))]
    if not gap or _own_height_sources(gap, run, data_dir) is None:
        return False
    t = pq.read_table(ppath, columns=["model", "variable", "qc_flag"],
                      filters=[("model", "in", gap), ("variable", "in", ["t2m", "td2m"])])
    if not t.num_rows:
        return False
    df = t.to_pandas()
    share = ((df["qc_flag"].astype("int64") & QC["no_height"]) != 0).groupby(df["model"]).mean()
    return bool((share > config.HEIGHT_GAP_REBUILD_SHARE).any())


def _has_null_heights(path: Path) -> bool:
    """Any missing cell_elev_m (null or NaN) in an FC file."""
    if "cell_elev_m" not in pq.read_schema(path).names:
        return True
    col = pq.read_table(path, columns=["cell_elev_m"]).column(0)
    return bool(pc.any(pc.is_null(col, nan_is_null=True)).as_py())


def _due_leads(run: datetime, now: datetime) -> list[int]:
    return [lead for lead in config.LEADS
            if run + timedelta(hours=lead + config.SCORE_DELAY_H) <= now]


def match_run(run: datetime, *, force: bool = False, data_dir: Path | None = None,
              now: datetime | None = None, select: SelectFn | None = None,
              obs_cache: ObsCache | None = None, stations: pd.DataFrame | None = None) -> int:
    """Build and write PAIRS for one run time; returns the rows written.

    Leads: those with run + lead + SCORE_DELAY_H <= now. Without ``force``, a lead already in the pairs
    file whose valid time is older than PROVISIONAL_DAYS is final and skipped, unless an FC file of the
    run is newer than the pairs file.
    """
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    run = run.astimezone(timezone.utc)
    if run.hour not in config.RUN_HOURS:
        return 0
    leads = _due_leads(run, now)
    if not leads:
        return 0
    models = [m for m in config.MODEL_IDS
              if run.hour in config.MODELS[m].scored_cycles() and io.fc_exists(m, run, data_dir)]
    if not models:
        return 0
    ppath = io.pairs_path(run, data_dir)
    stale_qc = ppath.exists() and not qc_rules_current(run, data_dir)
    if ppath.exists() and not force:
        fc_newer = any(io.fc_path(m, run, data_dir).stat().st_mtime > ppath.stat().st_mtime for m in models)
        if not fc_newer and _needs_height_rebuild(models, run, ppath, data_dir):
            log.info("match %s: rebuilt in full (a model's T and Td pairs had no cell height)", io.run_tag(run))
            fc_newer = True
        if not fc_newer:
            have = set(pq.read_table(ppath, columns=["lead_h"]).column("lead_h").to_pylist())
            final_before = now - timedelta(days=config.PROVISIONAL_DAYS)
            leads = [lead for lead in leads
                     if lead not in have or run + timedelta(hours=lead) > final_before]
    if not leads and not stale_qc:
        return 0
    if stations is None:
        stations = io.read_stations(data_dir)
    if not len(stations):
        log.warning("match %s: no stations yet; run `python -m mlb stations` first", io.run_tag(run))
        return 0
    cache = obs_cache or ObsCache(data_dir)
    win = timedelta(minutes=config.REPORT_WINDOW_MIN)
    unavail = run_unavailable(run, cache, stations)
    if stale_qc:
        refresh_run_qc(run, unavail, data_dir)
    if not leads:
        return 0
    black = qc.blacklisted(_read_station_qc(run, data_dir, qc.BLACKLIST.days))
    oro = _orography_sources(models, run, set(models), data_dir)
    own = _own_height_sources(models, run, data_dir)
    if own is not None:
        oro = own if oro is None else pd.concat([oro, own], ignore_index=True)
    # Leads go in chunks (config.MATCH_LEAD_CHUNK), so a full 40-lead run never sits in memory at once.
    # Every input of build_pairs is per lead (case = run, lead, station, variable), so chunking does not
    # change a single pair; the QC inputs above are per run and are computed once.
    written = 0
    step = max(1, int(config.MATCH_LEAD_CHUNK))
    for i in range(0, len(leads), step):
        part = leads[i:i + step]
        fc = pd.concat([io.read_fc(m, run, data_dir, leads=part) for m in models], ignore_index=True)
        fc = fc.loc[fc["lead_h"].isin(part) & fc["variable"].isin(config.PARAM_IDS)]
        if not len(fc):
            continue
        obs = cache.window(run + timedelta(hours=min(part)) - win,
                           run + timedelta(hours=max(part)) + win + timedelta(seconds=1))
        targets = fc[["station_id", "valid_time", "variable"]].drop_duplicates()
        obs_sel = select(obs, targets) if select is not None else choose_reports(obs, targets, stations=stations)
        pairs = build_pairs(fc, obs_sel, stations, blacklist=black, unavailable=unavail, orography_sources=oro)
        del fc, obs, obs_sel, targets
        if len(pairs):
            io.write_pairs(pairs, data_dir)
            written += len(pairs)
        del pairs
    if not written:
        return 0
    _write_station_qc(run, data_dir, step)
    _stamp_qc_rules(run, data_dir)
    log.info("match %s: %d rows, leads %s-%s", io.run_tag(run), written, min(leads), max(leads))
    return written


def run_unavailable(run: datetime, cache: "ObsCache", stations: pd.DataFrame) -> pd.DataFrame:
    """qc.unavailable for one run: the AVAILABILITY_DAYS before it, linked METAR counted for its SYNOP station.
    Each report type is judged only on the slots our archive holds for it (qc.feed_slots), so the
    archive's first day no longer clips the window (22 Dec 2026)."""
    start = run - timedelta(days=qc.AVAILABILITY_DAYS)
    obs = cache.window(start, run)
    out = qc.unavailable(obs, start, run, links=link_map(stations))
    held = qc.feed_slots(obs)
    if len(held):
        span = held.groupby("type")["slot"].agg(["min", "size"])
        log.info("match %s: availability judged on %s; %d station-parameters unavailable", io.run_tag(run),
                 ", ".join(f"{t} {int(r['size'])} slots from {r['min']:%Y-%m-%d %HZ}" for t, r in span.iterrows()),
                 len(out))
    return out


def qc_rules_current(run: datetime, data_dir: Path | None = None) -> bool:
    """True when the run's PAIRS file carries the current per-run QC rules (qc.QC_RULES_VERSION)."""
    path = io.qc_rules_stamp_path(run, data_dir)
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f) == {"qc_rules": qc.QC_RULES_VERSION}
    except (OSError, ValueError):
        return False


def _stamp_qc_rules(run: datetime, data_dir: Path | None) -> None:
    io.write_json_atomic({"qc_rules": qc.QC_RULES_VERSION}, io.qc_rules_stamp_path(run, data_dir))


def refresh_run_qc(run: datetime, unavail: pd.DataFrame, data_dir: Path | None = None) -> bool:
    """Rewrite the availability bits of a stored PAIRS file under the current rules, one row group at a
    time, and stamp it. Cheap next to a re-match (no forecast or report is read), and the same bits:
    the bit is per (station, variable) and so the same on every model row of a case. Returns True when
    a bit changed (the file is rewritten and its run is scored again, aggregate.run_is_scored)."""
    ppath = io.pairs_path(run, data_dir)
    if not ppath.exists():
        return False
    changed = io.rewrite_parquet_by_row_group(ppath, lambda t: qc.reflag_availability(t, unavail))
    _stamp_qc_rules(run, data_dir)
    log.info("match %s: availability bits %s under '%s'", io.run_tag(run),
             "rewritten" if changed else "unchanged", qc.QC_RULES_VERSION)
    return changed


def _write_station_qc(run: datetime, data_dir: Path | None, step: int) -> None:
    """station_qc_stats of the whole run, computed per lead chunk and summed (the stats are sums over
    cases, and a case lies in one lead), so the full pairs file is never read at once."""
    import pyarrow as pa
    ppath = io.pairs_path(run, data_dir)
    lead_list = sorted(set(pq.read_table(ppath, columns=["lead_h"]).column("lead_h").to_pylist()))
    cols = ["run_init", "lead_h", "station_id", "variable", "model", "obs", "fc_corr", "qc_flag"]
    frames = []
    for i in range(0, len(lead_list), step):
        part = io.read_frame(ppath, schema.PAIRS, columns=cols, filters=[("lead_h", "in", lead_list[i:i + step])])
        frames.append(qc.station_qc_stats(part))
    frames = [f for f in frames if len(f)]
    if not frames:
        return
    stats = pd.concat(frames, ignore_index=True).groupby(["station_id", "variable"], as_index=False)[
        ["n", "n_gross", "sum_dep"]].sum()
    stats["n"] = stats["n"].astype("int64")
    stats["n_gross"] = stats["n_gross"].astype("int64")
    io.write_table_atomic(pa.Table.from_pandas(stats[["station_id", "variable", "n", "n_gross", "sum_dep"]],
                                               preserve_index=False),
                          station_qc_dir(data_dir) / f"{io.run_tag(run)}.parquet")


def match_runs(runs: Sequence[datetime], *, force: bool = False, data_dir: Path | None = None,
               now: datetime | None = None) -> int:
    """CLI ``match`` target: build PAIRS for each run time, oldest first (so the rolling blacklist of a
    run sees the runs before it); returns the rows written. ``now`` is for tests and replays."""
    cache = ObsCache(data_dir)
    stations = io.read_stations(data_dir)
    total = 0
    for run in sorted(set(r.astimezone(timezone.utc) for r in runs)):
        total += match_run(run, force=force, data_dir=data_dir, now=now, obs_cache=cache, stations=stations)
    return total
