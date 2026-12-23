"""24 h rain: SYNOP truth, matching, daily contingency counts and window scores (dossier 6.1, 6.2, 6.10).

Truth. A station's 24 h total ending at 06 UTC, from its own SYNOP reports only and never from mixed periods
(dossier 6.2): its 24 h total reported at 06 UTC; else its two 12 h totals ending at 18 and 06 UTC; else its
four 6 h totals ending at 12, 18, 00 and 06 UTC. On the window ending 20 Dec 2026 06 UTC, at 1,185 stations
with both, the direct 24 h total and the sum of the two 12 h totals agreed within 0.15 mm at 95.8 % and within
1 mm at 99.7 %; at 336 stations the 24 h total and the four 6 h totals agreed within 0.15 mm at 99.7 %
(local archive, RECORD.md 22 Dec 2026). METAR carries almost no rain outside North America and our METAR
reader stores none, so only SYNOP stations ('S:' ids) have rain truth. A value the source marks suspect is
not used. Three checks, each counted on the board:

- gross: a total outside 0 <= x < 1000 mm [method-23] (Singapore Changi sent 1,469.9 mm as its 24 h total
  six times on 19 and 20 Dec 2026, a fill value);
- inconsistent: the station's own reports give two complete totals for the window (24 h, 2 x 12 h,
  4 x 6 h) that differ by more than max(RAIN_CONSISTENCY_MM, RAIN_CONSISTENCY_SHARE of the larger); or
  its total is smaller, by more than that, than the sum of its own shorter totals of one length (1, 3, 6
  or 12 h, complete or not) inside the window, which can only be a floor. Tivat sent 0.0 mm for the 24 h
  to 20 Dec 2026 06 UTC in the same report as 17.0 mm for the 12 h before, and 0.0 mm for the 24 h to
  22 Dec after 17 mm in the 6 h to 21 Dec 12 UTC (local archive and the SYNOP text from Ogimet, RECORD.md
  23 Dec 2026);
- unsupported: a total of at least RAIN_SUPPORT_MM that no station within RAIN_SUPPORT_KM and no model
  reaches a tenth of (RAIN_SUPPORT_SHARE), the models read in their newest forecast for the window (the
  00 UTC run at +30 h and the 12 UTC run at +42 h, reference_runs). Samarkand sent 690 mm in the 12 h to
  20 Dec 2026 06 UTC after 0 mm in the 12 h before (local archive, 22 Dec 2026). The rule follows the
  dossier's gross departure check (6.4 step 4), turned around so that one model that comes close keeps
  the value: a total no model and no neighbour comes near is taken as an error, not as a miss. It is
  decided once per station and window (support_check), so every run and lead is scored on the same
  totals: decided per run, Ponza's 258 mm to 21 Dec 2026 06 UTC was kept in the runs where one forecast
  came within a tenth and left out in the others (RECORD.md 23 Dec 2026).

The gross check also fails a total of exactly a code value (config.RAIN_CODE_VALUES_MM: 999.9 mm from
Billund and Aarhus, 21 and 22 Dec 2026). Only totals that pass gross and inconsistent count as neighbours.

Windows. A window is used only when at least config.RAIN_WINDOW_MIN_SHARE of the stations of the busiest
window compared have a truth for it (held_windows): windows from before our SYNOP archive began hold only a
few late reports, and each would count as a full run on the boards.

Matching. Nearest grid cell, no height correction (the forecast files, mlb.fc.rain). Inside one run and lead,
a station enters only when every model present has a forecast there (event equalisation, as for the other
boards).

Scores. An event is a 24 h total of at least the threshold (config.RAIN_THRESHOLDS_MM). Per run date, model,
region and lead: n, hits a (forecast and observed), false alarms b (forecast only) and misses c (observed
only); correct negatives d = n - a - b - c. Over a window the counts are summed, then

  ETS  = (a - a_r) / (a + b + c - a_r), a_r = (a + b)(a + c) / n            (equitable threat score)
  FBI  = (a + b) / (a + c)                                                   (frequency bias)
  SEDI = (ln F - ln H - ln(1 - F) + ln(1 - H)) / (ln F + ln H + ln(1 - F) + ln(1 - H)),
         H = a / (a + c), F = b / (b + d)                                   (dossier 6.1)

ETS 1 is perfect, 0 no better than chance; FBI 1 means the event is forecast as often as it happens. The
board ranks on ETS at config.RAIN_RANK_THRESHOLD_MM. Ties and the interval against IFS use the same
moving-block bootstrap over run dates as the other boards (config.BOOTSTRAP), resampling daily counts.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa

from mlb import config, io, schema
from mlb.fc import rain as fc_rain
from mlb.score import bootstrap

log = logging.getLogger("mlb.score.rain")

#: How the truth was built, in order of preference.
TRUTH_HOW = ("24h", "2x12h", "4x6h")
#: PAIRS_RAIN.qc bits; 0 means the case is used.
RAIN_QC = {"gross": 1, "inconsistent": 2, "unsupported": 4}
SUSPECT = schema.OBS_FLAGS["source_suspect"]
EPS = 1e-6
#: Half the 0.1 mm step of SYNOP totals: a total within this of a code value is that code value.
HALF_STEP_MM = 0.05
#: Report lengths read: those that tile the 24 h (stored SYNOP periods, local archive 16 to 20 Dec 2026:
#: 1, 3, 6, 12 and 24 h). 24, 12 and 6 h build the truth; all of them give floors.
PERIODS_H = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0)
#: Parquet schema metadata keys of a pairs file: the rain QC version it was made with, and the window-end
#: leads that were due when it was made (held or not).
QC_META = b"mlb_rain_qc"
LEADS_META = b"mlb_rain_leads"
MODELS_META = b"mlb_rain_models"
#: Window ends compared besides those at work, so that a full window is always among them.
RECENT_WINDOWS = 7

PAIRS_RAIN = pa.schema([
    pa.field("model", pa.string(), False), pa.field("run_init", pa.timestamp("s", tz="UTC"), False),
    pa.field("run_hour", pa.int8(), False), pa.field("lead_h", pa.int16(), False),
    pa.field("valid_time", pa.timestamp("s", tz="UTC"), False), pa.field("station_id", pa.string(), False),
    pa.field("fc", pa.float32(), False), pa.field("obs", pa.float32(), False), pa.field("truth", pa.string(), False),
    pa.field("qc", pa.int8(), False), pa.field("is_europe", pa.bool_(), False), pa.field("is_greece", pa.bool_(), False),
])
SUM_COLS = ("n", "hits", "false_alarms", "misses")
REJ_COLS = tuple(f"rej_{k}" for k in RAIN_QC)
RAIN_SUMS = pa.schema([
    pa.field("date", pa.date32(), False), pa.field("run_hour", pa.int8(), False), pa.field("model", pa.string(), False),
    pa.field("region", pa.string(), False), pa.field("lead_h", pa.int16(), False),
    pa.field("threshold_mm", pa.float32(), False), pa.field("n", pa.int32(), False),
    pa.field("hits", pa.int32(), False), pa.field("false_alarms", pa.int32(), False),
    pa.field("misses", pa.int32(), False), pa.field("sum_f", pa.float64(), False), pa.field("sum_o", pa.float64(), False),
    *(pa.field(c, pa.int32(), False) for c in REJ_COLS),
])


# --------------------------------------------------------------------------------------------------
# Truth
# --------------------------------------------------------------------------------------------------


def read_precip_obs(first: datetime, last: datetime, data_dir: Path | None = None) -> pd.DataFrame:
    """SYNOP precipitation rows (PERIODS_H) with obs_time in [first, last], not marked suspect."""
    p = io.read_obs(first, last + timedelta(seconds=1), data_dir, variables=["precip"])
    keep = ((p["source"] == "SYNOP") & p["period_h"].isin(list(PERIODS_H))
            & ((p["flags"].astype("int64") & SUSPECT) == 0) & np.isfinite(p["value"].astype("float64")))
    out = p.loc[keep, ["station_id", "obs_time", "period_h", "value"]].reset_index(drop=True)
    out["obs_time"] = pd.to_datetime(out["obs_time"], utc=True)
    return out


def rain_truth(obs: pd.DataFrame, ends: Iterable[datetime], stations: pd.DataFrame | None = None) -> pd.DataFrame:
    """station_id, valid_time, obs (mm), truth, qc, nb_max: the 24 h total ending at each of ``ends`` (06 UTC
    times; module docstring), one row per station and window. ``obs``: rows from read_precip_obs. qc carries
    the gross and inconsistent bits (RAIN_QC); nb_max is the largest total of another usable station within
    RAIN_SUPPORT_KM in the same window (NaN if none or no ``stations``), filled only for totals of at least
    RAIN_SUPPORT_MM.

    A report of period P at time t belongs to the window ending at the next 06 UTC when that end is a whole
    number of periods after t (6 h: 12, 18, 00 and 06 UTC; 12 h: 18 and 06 UTC; 24 h: 06 UTC). A window is
    built from one period length only, and only when all 24 / P parts are there."""
    cols = ["station_id", "valid_time", "obs", "truth", "qc", "nb_max"]
    want = pd.DatetimeIndex(sorted({pd.Timestamp(e).tz_convert("UTC") for e in ends}))
    empty = pd.DataFrame({"station_id": pd.Series(dtype="object"), "valid_time": pd.Series(dtype="datetime64[ns, UTC]"),
                          "obs": pd.Series(dtype="float64"), "truth": pd.Series(dtype="object"),
                          "qc": pd.Series(dtype="int8"), "nb_max": pd.Series(dtype="float64")})
    if not len(obs) or not len(want):
        return empty
    o = obs.drop_duplicates(subset=["station_id", "obs_time", "period_h"], keep="first")
    t = pd.to_datetime(o["obs_time"], utc=True)
    per = o["period_h"].astype("float64")
    ahead = (config.RAIN_WINDOW_END_HOUR - t.dt.hour) % 24
    on_grid = (t.dt.minute == 0) & (t.dt.second == 0) & ((ahead % per) == 0)
    o = o.assign(end=t + pd.to_timedelta(ahead, unit="h"), per=per).loc[on_grid]
    o = o.loc[o["end"].isin(want)]
    builds = {}
    for how, p in (("24h", 24.0), ("2x12h", 12.0), ("4x6h", 6.0)):
        g = o.loc[o["per"] == p].groupby(["station_id", "end"])["value"].agg(["sum", "size"])
        builds[how] = g.loc[g["size"] == int(24 // p), "sum"].astype("float64")
    allb = pd.concat(builds, axis=1)                       # one column per build, NaN where incomplete
    if not len(allb):
        return empty
    first = allb.bfill(axis=1).iloc[:, 0]                  # the preferred complete build
    how = allb.notna().idxmax(axis=1)
    hi, lo = allb.max(axis=1), allb.min(axis=1)
    tol = np.maximum(config.RAIN_CONSISTENCY_MM, config.RAIN_CONSISTENCY_SHARE * hi)
    inconsistent = (allb.notna().sum(axis=1) > 1) & ((hi - lo) > tol + EPS)
    # Floors: per report length, the sum of the reports there are (they never overlap); a total may not be
    # smaller than any of them by more than the tolerance.
    floor = (o.loc[o["per"] < 24.0].groupby(["station_id", "end", "per"])["value"].sum()
             .groupby(level=["station_id", "end"]).max().reindex(allb.index))
    ftol = np.maximum(config.RAIN_CONSISTENCY_MM, config.RAIN_CONSISTENCY_SHARE * floor)
    below = (floor - first) > ftol + EPS
    inconsistent = inconsistent | below.fillna(False).astype(bool)
    code = np.zeros(len(first), dtype=bool)
    for v in config.RAIN_CODE_VALUES_MM:
        code |= np.abs(first.to_numpy(dtype="float64") - v) < HALF_STEP_MM
    gross = ~((first >= 0) & (first < config.RAIN_MAX_MM)) | code
    out = pd.DataFrame({"obs": first, "truth": how,
                        "qc": (gross * RAIN_QC["gross"] + inconsistent * RAIN_QC["inconsistent"]).astype("int8")})
    out = out.reset_index().rename(columns={"end": "valid_time"})
    out["nb_max"] = np.nan
    if stations is not None and len(stations):
        out["nb_max"] = _neighbour_max(out, stations)
    n_g, n_i = int((out["qc"] & RAIN_QC["gross"] > 0).sum()), int((out["qc"] & RAIN_QC["inconsistent"] > 0).sum())
    if n_g or n_i:
        log.info("rain truth: %d of %d station windows fail the gross check (%d of them a code value), %d are "
                 "inconsistent (%d below their own shorter totals)", n_g, len(out), int(code.sum()), n_i,
                 int(below.fillna(False).sum()))
    return out[cols].sort_values(["valid_time", "station_id"]).reset_index(drop=True)


def _neighbour_max(truth: pd.DataFrame, stations: pd.DataFrame) -> np.ndarray:
    """For totals of at least RAIN_SUPPORT_MM: the largest total within RAIN_SUPPORT_KM of another station in
    the same window whose own total passes gross and inconsistent; NaN otherwise or if none."""
    res = np.full(len(truth), np.nan)
    pos = stations.drop_duplicates("station_id").set_index("station_id")[["lat", "lon"]]
    t = truth.join(pos, on="station_id")
    lat = np.radians(t["lat"].to_numpy(dtype="float64"))
    lon = np.radians(t["lon"].to_numpy(dtype="float64"))
    val = t["obs"].to_numpy(dtype="float64")
    has = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(val)
    usable = has & (t["qc"].to_numpy(dtype="int64") == 0)
    big = has & (val >= config.RAIN_SUPPORT_MM)
    when = t["valid_time"].to_numpy()
    for w in np.unique(when[big]):
        inw = when == w
        rows, cols = np.flatnonzero(inw & big), np.flatnonzero(inw & usable)
        if not len(cols):
            continue
        a = (np.sin((lat[cols][None, :] - lat[rows][:, None]) / 2) ** 2 + np.cos(lat[rows][:, None])
             * np.cos(lat[cols][None, :]) * np.sin((lon[cols][None, :] - lon[rows][:, None]) / 2) ** 2)
        km = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        km[rows[:, None] == cols[None, :]] = np.inf                     # never a station's own total
        near = km <= config.RAIN_SUPPORT_KM
        hi = np.where(near, val[cols][None, :], -np.inf).max(axis=1)
        sel = near.any(axis=1)
        res[rows[sel]] = hi[sel]
    return res


# --------------------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------------------


def due_leads(run: datetime, now: datetime) -> list[int]:
    """Window-end leads of the run whose window has closed SCORE_DELAY_H ago (any model)."""
    return [lead for lead in config.rain_leads(run.hour)
            if run + timedelta(hours=lead + config.SCORE_DELAY_H) <= now]


def held_windows(truth: pd.DataFrame, share: float = config.RAIN_WINDOW_MIN_SHARE) -> set[pd.Timestamp]:
    """Window ends with a truth at no fewer than ``share`` of the stations of the busiest window in ``truth``
    (config.RAIN_WINDOW_MIN_SHARE)."""
    if not len(truth):
        return set()
    n = truth.groupby("valid_time")["station_id"].nunique()
    return {pd.Timestamp(t) for t in n.index[n >= share * n.max()]}


def recent_ends(now: datetime, k: int = RECENT_WINDOWS) -> list[datetime]:
    """The ``k`` newest window ends (RAIN_WINDOW_END_HOUR) closed SCORE_DELAY_H before ``now``."""
    end = now.replace(hour=config.RAIN_WINDOW_END_HOUR, minute=0, second=0, microsecond=0)
    while end + timedelta(hours=config.SCORE_DELAY_H) > now:
        end -= timedelta(days=1)
    return [end - timedelta(days=i) for i in range(k)]


def reference_runs(end: datetime) -> list[tuple[datetime, int]]:
    """(run, lead) of the newest run of each run hour that forecasts the window ending at ``end``: for a
    window to 06 UTC, the 00 UTC run of the day before at +30 h and the 12 UTC run two days before at +42 h."""
    end = pd.Timestamp(end).to_pydatetime()
    out = []
    for h in config.RUN_HOURS:
        lead = config.rain_leads(h)[0]
        run = end - timedelta(hours=lead)
        if run.hour == h:
            out.append((run, lead))
    return out


def support_check(truth: pd.DataFrame, data_dir: Path | None = None) -> pd.DataFrame:
    """``truth`` with the unsupported bit set, once per station and window: a total of at least
    RAIN_SUPPORT_MM is supported when another usable station within RAIN_SUPPORT_KM (nb_max) or one model's
    forecast from the reference runs reaches RAIN_SUPPORT_SHARE of it. The same decision holds for every
    run and lead, so the truth does not depend on the forecast being judged."""
    if not len(truth):
        return truth
    t = truth.copy()
    o = t["obs"].astype("float64")
    need = o >= config.RAIN_SUPPORT_MM
    ref = pd.Series(np.nan, index=t.index, dtype="float64")
    for end, g in t.loc[need].groupby("valid_time"):
        ids = sorted(set(g["station_id"]))
        best: dict[str, float] = {}
        for run, lead in reference_runs(end):
            for m in config.RAIN_MODEL_IDS:
                if lead not in config.model_rain_leads(m, run.hour) or not fc_rain.rain_exists(m, run, data_dir):
                    continue
                f = io.read_frame(fc_rain.rain_path(m, run, data_dir), schema.FC,
                                  filters=[("station_id", "in", ids)])
                f = f.loc[f["lead_h"].astype(int) == lead]
                for sid, v in zip(f["station_id"], f["value"].astype("float64")):
                    if np.isfinite(v) and v > best.get(sid, -np.inf):
                        best[sid] = float(v)
        ref.loc[g.index] = g["station_id"].map(best).astype("float64")
    share = config.RAIN_SUPPORT_SHARE * o
    supported = (t["nb_max"].astype("float64") >= share) | (ref >= share)
    bad = need & ~supported
    t["qc"] = (t["qc"].astype("int64") | np.where(bad, RAIN_QC["unsupported"], 0)).astype("int8")
    if need.any():
        log.info("rain support: %d of %d totals of %.0f mm or more have no station or newest forecast near "
                 "them", int(bad.sum()), int(need.sum()), config.RAIN_SUPPORT_MM)
    return t


def build_rain_pairs(fc: pd.DataFrame, truth: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """PAIRS_RAIN rows: forecasts joined with truth on (station, valid time). A case (run, lead, station)
    is kept only when every model present at its (run, lead) has a forecast there (event equalisation);
    qc carries the truth's bits (rain_truth, support_check), the same in every run."""
    if not len(fc) or not len(truth):
        return pd.DataFrame({f.name: pd.Series(dtype="object") for f in PAIRS_RAIN})
    f = fc[["model", "run_init", "lead_h", "valid_time", "station_id", "value"]].rename(columns={"value": "fc"})
    f = f.assign(valid_time=pd.to_datetime(f["valid_time"], utc=True), run_init=pd.to_datetime(f["run_init"], utc=True))
    f = f.loc[np.isfinite(f["fc"].astype("float64"))]
    present = f.groupby(["run_init", "lead_h"])["model"].transform("nunique")
    t = truth.assign(valid_time=pd.to_datetime(truth["valid_time"], utc=True))
    p = f.assign(present=present).merge(t, on=["station_id", "valid_time"], how="inner")
    key = ["run_init", "lead_h", "station_id"]
    held = p.groupby(key)["model"].transform("nunique")
    p = p.loc[held == p["present"]].copy()
    if not len(p):          # every window of the run left out (held_windows): no cases, an empty file
        return pd.DataFrame({f.name: pd.Series(dtype="object") for f in PAIRS_RAIN})
    st = stations.drop_duplicates("station_id")[["station_id", "is_europe", "is_greece"]]
    p = p.merge(st, on="station_id", how="inner")
    p["run_hour"] = p["run_init"].dt.hour.astype("int8")
    p["is_europe"] = p["is_europe"].astype(bool)
    p["is_greece"] = p["is_greece"].astype(bool)
    return p[[f.name for f in PAIRS_RAIN]].sort_values(["lead_h", "station_id", "model"]).reset_index(drop=True)


def pairs_rain_path(run: datetime, data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).pairs_rain / f"{io.run_tag(run)}.parquet"


def rain_sums_path(day: date, data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).rain_sums / f"{day:%Y%m%d}.parquet"


def daily_rain_sums(pairs: pd.DataFrame, thresholds: Sequence[float] = config.RAIN_THRESHOLDS_MM) -> pd.DataFrame:
    """RAIN_SUMS rows of one run's pairs: per (model, region, lead, threshold), every model present at a
    lead included even with n = 0 in a region, so its run still counts. Counts use qc = 0 cases only; the
    rej_ columns count the cases each check left out (the same for every model of a lead)."""
    if not len(pairs):
        return pd.DataFrame({f.name: pd.Series(dtype="object") for f in RAIN_SUMS})
    p = pairs.copy()
    fcv, obv = p["fc"].astype("float64").to_numpy(), p["obs"].astype("float64").to_numpy()
    qcv = p["qc"].astype("int64").to_numpy()
    present = p[["run_init", "run_hour", "model", "lead_h"]].drop_duplicates()
    key = ["run_init", "model", "lead_h"]
    out = []
    for region in config.REGION_IDS:
        col = config.REGIONS[region].column
        mask = np.ones(len(p), bool) if col is None else p[col].to_numpy(bool)
        rej = pd.DataFrame({c: (qcv & bit) > 0 for c, bit in zip(REJ_COLS, RAIN_QC.values())})
        r_rej = pd.concat([p[key], rej], axis=1)[mask].groupby(key)[list(REJ_COLS)].sum().reset_index()
        for thr in thresholds:
            ok = mask & (qcv == 0)
            fe, oe = fcv >= thr - EPS, obv >= thr - EPS
            q = pd.DataFrame({"run_init": p["run_init"], "model": p["model"], "lead_h": p["lead_h"],
                              "hit": fe & oe, "fa": fe & ~oe, "miss": ~fe & oe, "f": fcv, "o": obv})[ok]
            g = q.groupby(key).agg(
                n=("hit", "size"), hits=("hit", "sum"), false_alarms=("fa", "sum"), misses=("miss", "sum"),
                sum_f=("f", "sum"), sum_o=("o", "sum")).reset_index()
            r = present.merge(g, on=key, how="left").merge(r_rej, on=key, how="left")
            r["region"], r["threshold_mm"] = region, float(thr)
            out.append(r)
    s = pd.concat(out, ignore_index=True)
    for c in (*SUM_COLS, *REJ_COLS):
        s[c] = s[c].fillna(0).astype("int32")
    for c in ("sum_f", "sum_o"):
        s[c] = s[c].fillna(0.0).astype("float64")
    s["date"] = pd.to_datetime(s["run_init"], utc=True).dt.date
    s["run_hour"] = s["run_hour"].astype("int8")
    s["lead_h"] = s["lead_h"].astype("int16")
    return s[[f.name for f in RAIN_SUMS]].sort_values(["date", "run_hour", "region", "threshold_mm", "lead_h",
                                                      "model"]).reset_index(drop=True)


def _write(df: pd.DataFrame, path: Path, sch: pa.Schema, meta: Mapping[bytes, bytes] | None = None) -> Path:
    table = pa.Table.from_pandas(df, schema=sch, preserve_index=False)
    if meta:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})
    return io.write_table_atomic(table, path)


def _with_rej(df: pd.DataFrame) -> pd.DataFrame:
    """RAIN_SUMS rows written before a check existed count 0 for it."""
    for c in REJ_COLS:
        if c not in df.columns:
            df[c] = 0
    return df


def write_rain_sums(sums: pd.DataFrame, run: datetime, data_dir: Path | None = None) -> Path | None:
    """Replace this run's rows (its run hour on its date) in the date's RAIN_SUMS file; with no rows left,
    the file is removed, so a run whose windows all left the sample keeps no old counts."""
    run = run.astimezone(timezone.utc)
    path = rain_sums_path(run.date(), data_dir)
    old = _with_rej(pd.read_parquet(path)) if path.exists() else None
    if old is not None and len(old):
        old = old.loc[old["run_hour"].astype(int) != run.hour]
    frames = [f for f in (old, sums) if f is not None and len(f)]
    if not frames:
        path.unlink(missing_ok=True)
        return None
    df = pd.concat(frames, ignore_index=True)
    return _write(df, path, RAIN_SUMS)


def rain_score_runs(runs: Sequence[datetime] | None = None, *, force: bool = False, data_dir: Path | None = None,
                    now: datetime | None = None) -> int:
    """CLI ``rain-score``: match and score the rain of each run (cheap: about 10^5 rows a run). A run is
    redone when a rain forecast file or an obs day file it uses is newer than its pairs file (the files of
    the newest forecasts that judge its big totals included, support_check), when a lead fell due since,
    when its pairs were made with another config.RAIN_QC_VERSION, or with ``force``. Only windows
    the archive holds are scored (held_windows). ``runs`` None: every run of the last config.RAIN_SCORE_DAYS days. Returns the pairs rows
    written."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if runs is None:
        start = (now - timedelta(days=config.RAIN_SCORE_DAYS)).replace(minute=0, second=0, microsecond=0)
        runs = [start + timedelta(hours=h) for h in range(0, int((now - start).total_seconds() // 3600) + 1)]
    runs = sorted({r.astimezone(timezone.utc) for r in runs if r.astimezone(timezone.utc).hour in config.RUN_HOURS})
    work = []
    for run in runs:
        leads = due_leads(run, now)
        models = [m for m in config.RAIN_MODEL_IDS if fc_rain.rain_exists(m, run, data_dir)]
        if not leads or not models:
            continue
        ppath = pairs_rain_path(run, data_dir)
        if ppath.exists() and not force:
            ends_ = [run + timedelta(hours=lead) for lead in leads]
            refs = [fc_rain.rain_path(m, r, data_dir) for e in ends_ for r, _ in reference_runs(e)
                    for m in config.RAIN_MODEL_IDS]
            newest = max([fc_rain.rain_path(m, run, data_dir).stat().st_mtime for m in models] +
                         [_obs_mtime(e, data_dir) for e in ends_] +
                         [p.stat().st_mtime for p in refs if p.exists()])
            if newest <= ppath.stat().st_mtime and set(_considered_leads(ppath)) >= set(leads) \
                    and set(_considered_models(ppath)) == set(models) and _stored_qc(ppath) == config.RAIN_QC_VERSION:
                continue
        work.append((run, leads, models))
    if not work:
        return 0
    stations = io.read_stations(data_dir)
    ends = sorted({run + timedelta(hours=lead) for run, leads, _ in work for lead in leads} | set(recent_ends(now)))
    obs = read_precip_obs(min(ends) - timedelta(hours=24), max(ends), data_dir)
    truth = rain_truth(obs, ends, stations)
    held = held_windows(truth)
    if len(truth):
        n = truth.groupby("valid_time")["station_id"].nunique()
        thin = {f"{pd.Timestamp(t):%d %b}": int(v) for t, v in n.items() if pd.Timestamp(t) not in held}
        if thin:
            log.info("rain windows left out, under %.0f%% of the %d stations of the busiest: %s",
                     100 * config.RAIN_WINDOW_MIN_SHARE, int(n.max()), thin)
        truth = truth.loc[truth["valid_time"].map(lambda t: pd.Timestamp(t) in held)]
    truth = support_check(truth, data_dir)
    written = 0
    # Rain files hold every station (about 11,700); only SYNOP stations with a truth are read (about 2,500).
    only = [("station_id", "in", sorted(set(truth["station_id"])))] if len(truth) else None
    for run, leads, models in work:
        fc = pd.concat([io.read_frame(fc_rain.rain_path(m, run, data_dir), schema.FC, filters=only) for m in models],
                       ignore_index=True)
        fc = fc.loc[fc["lead_h"].astype(int).isin(leads)]
        pairs = build_rain_pairs(fc, truth, stations)
        ppath = pairs_rain_path(run, data_dir)
        _write(pairs, ppath, PAIRS_RAIN, {QC_META: config.RAIN_QC_VERSION.encode(),
                                          LEADS_META: ",".join(str(x) for x in leads).encode(),
                                          MODELS_META: ",".join(models).encode()})
        write_rain_sums(daily_rain_sums(pairs), run, data_dir)
        written += len(pairs)
        bad = {k: int(((pairs["qc"].astype("int64") & b) > 0).sum()) for k, b in RAIN_QC.items()} if len(pairs) else {}
        log.info("rain %s: %d pairs (%s left out), leads %s, models %s", io.run_tag(run), len(pairs),
                 ", ".join(f"{v} {k}" for k, v in bad.items()) or "none", leads, models)
        for r in sample_cases(pairs, seed=int(io.run_tag(run))).itertuples(index=False):
            d = r._asdict()
            fcs = ", ".join(f"{m} {d[m]:.1f}" for m in models if m in d and np.isfinite(d[m]))
            log.info("rain %s %s: %s, 24 h to %s, +%d h: obs %.1f mm (%s, qc %d); %s", io.run_tag(run), d["kind"],
                     d["station_id"], pd.Timestamp(d["valid_time"]).strftime("%Y-%m-%d %HZ"), d["lead_h"],
                     d["obs"], d["truth"], d["qc"], fcs)
    return written


def sample_cases(pairs: pd.DataFrame, k: int = 3, seed: int = 0) -> pd.DataFrame:
    """A few cases of one run to read in the journal and check by hand: k used cases drawn at random
    (seeded, so a redone run shows the same ones), the wettest observed and the wettest forecast used
    case, and for each check the wettest case it left out (one that only this check left out where there
    is one; each station once). One row a case: its key, obs, truth, qc and one column a model, in mm."""
    if not len(pairs):
        return pd.DataFrame()
    key = ["lead_h", "valid_time", "station_id"]
    wide = pairs.pivot_table(index=key + ["obs", "truth", "qc"], columns="model", values="fc", aggfunc="first")
    wide = wide.reset_index()
    models = [c for c in wide.columns if c not in key + ["obs", "truth", "qc"]]
    used = wide.loc[wide["qc"] == 0]
    rng = np.random.default_rng(seed)
    picks = []
    if len(used):
        picks.append(used.iloc[np.sort(rng.choice(len(used), size=min(k, len(used)), replace=False))]
                     .assign(kind="random"))
        picks.append(used.loc[[used["obs"].idxmax()]].assign(kind="wettest obs"))
        picks.append(used.loc[[used[models].max(axis=1).idxmax()]].assign(kind="wettest forecast"))
    left = wide.loc[wide["qc"] != 0]
    seen: set[str] = set()
    for name, bit in RAIN_QC.items():
        q = left["qc"].astype("int64")
        has = ((q & bit) > 0) & ~left["station_id"].isin(seen)
        only = has & (q == bit)
        c = left.loc[only] if only.any() else left.loc[has]
        if len(c):
            pick = c.loc[[c["obs"].idxmax()]]
            seen.add(pick["station_id"].iloc[0])
            picks.append(pick.assign(kind=f"left out, {name}"))
    return pd.concat(picks, ignore_index=True)[["kind"] + key + ["obs", "truth", "qc"] + models]


def _obs_mtime(t: datetime, data_dir: Path | None) -> float:
    paths = [io.obs_path((t - timedelta(hours=h)).date(), data_dir) for h in (0, 24)]
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def _stored(ppath: Path, column: str) -> list:
    import pyarrow.parquet as pq
    return sorted(set(pq.read_table(ppath, columns=[column]).column(column).to_pylist()))


def _stored_leads(ppath: Path) -> list[int]:
    return _stored(ppath, "lead_h")


def _considered_leads(ppath: Path) -> list[int]:
    """The leads that were due when a pairs file was made (held or not); its stored leads for files made
    before this was recorded."""
    import pyarrow.parquet as pq
    v = (pq.read_schema(ppath).metadata or {}).get(LEADS_META)
    if v is None:
        return _stored_leads(ppath)
    return [int(x) for x in v.decode().split(",") if x]


def _considered_models(ppath: Path) -> list[str]:
    """The models whose rain files a pairs file was made from (a run with no cases stores none in its
    rows); its stored models for files made before this was recorded."""
    import pyarrow.parquet as pq
    v = (pq.read_schema(ppath).metadata or {}).get(MODELS_META)
    if v is None:
        return _stored(ppath, "model")
    return [x for x in v.decode().split(",") if x]


def _stored_qc(ppath: Path) -> str | None:
    """The rain QC version a pairs file was made with; None before versions were stored."""
    import pyarrow.parquet as pq
    v = (pq.read_schema(ppath).metadata or {}).get(QC_META)
    return v.decode() if v is not None else None


def read_rain_sums(first: date, last: date, data_dir: Path | None = None) -> pd.DataFrame:
    frames = []
    day = first
    while day <= last:
        path = rain_sums_path(day, data_dir)
        if path.exists():
            frames.append(_with_rej(pd.read_parquet(path)))
        day += timedelta(days=1)
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame({f.name: pd.Series(dtype="object") for f in RAIN_SUMS})
    s = pd.concat(frames, ignore_index=True)
    s["date"] = pd.to_datetime(s["date"]).dt.date
    return s


# --------------------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------------------


def ets(a: np.ndarray | float, b: np.ndarray | float, c: np.ndarray | float, n: np.ndarray | float):
    """Equitable threat score; NaN where undefined (n = 0, or no event forecast or observed)."""
    a, b, c, n = (np.asarray(x, dtype="float64") for x in (a, b, c, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        ar = (a + b) * (a + c) / n
        return (a - ar) / (a + b + c - ar)


def frequency_bias(a, b, c):
    a, b, c = (np.asarray(x, dtype="float64") for x in (a, b, c))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a + b) / (a + c)


def sedi(a, b, c, n):
    """Symmetric extremal dependence index; NaN where H or F is 0 or 1 (logarithms undefined)."""
    a, b, c, n = (np.asarray(x, dtype="float64") for x in (a, b, c, n))
    d = n - a - b - c
    with np.errstate(invalid="ignore", divide="ignore"):
        h, f = a / (a + c), b / (b + d)
        ok = (h > 0) & (h < 1) & (f > 0) & (f < 1)
        num = np.log(f) - np.log(h) - np.log(1 - f) + np.log(1 - h)
        den = np.log(f) + np.log(h) + np.log(1 - f) + np.log(1 - h)
        return np.where(ok, num / den, np.nan)


def _f(x) -> float | None:
    x = float(x)
    return None if not np.isfinite(x) else x


def window_counts(rows: pd.DataFrame, dates: Sequence[date]) -> dict[str, float]:
    r = rows.loc[rows["date"].isin(set(dates))]
    return {c: float(r[c].sum()) for c in (*SUM_COLS, "sum_f", "sum_o")}


def daily_counts(rows: pd.DataFrame, dates: Sequence[date]) -> dict[str, np.ndarray]:
    """Counts per date in ``dates`` order (0 where the model has no row)."""
    r = rows.set_index("date")
    return {c: np.array([float(r[c].get(d, 0.0)) if d in r.index else 0.0 for d in dates]) for c in SUM_COLS}


def resampled_ets_diff(x: Mapping[str, np.ndarray], y: Mapping[str, np.ndarray], key: Sequence[object]) -> \
        tuple[float | None, float | None]:
    """Moving-block bootstrap interval of ETS(x) - ETS(y), resampling run dates (config.BOOTSTRAP)."""
    n_days = len(x["n"])
    idx = bootstrap.block_indices(n_days, rng=bootstrap.rng_for(*key))
    sx = {c: x[c][idx].sum(axis=1) for c in SUM_COLS}
    sy = {c: y[c][idx].sum(axis=1) for c in SUM_COLS}
    diff = (ets(sx["hits"], sx["false_alarms"], sx["misses"], sx["n"])
            - ets(sy["hits"], sy["false_alarms"], sy["misses"], sy["n"]))
    diff = diff[np.isfinite(diff)]
    if len(diff) < 0.9 * len(idx):
        return None, None
    return bootstrap.percentile_interval(diff)
