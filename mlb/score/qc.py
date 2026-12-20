"""Quality control of matched cases, the same for every model (dossier 6.2 and 6.4).

QC is case-level: one case is (station_id, run_init, lead_h, variable), and every model row of a case
carries the same ``qc_flag`` bits (schema.QC_FLAGS). Pure functions on pandas frames; the matcher
(mlb.score.match) calls them and stores the bits in PAIRS.

Steps and where each rule comes from:

1. range            observation outside the record extremes. Limits are WeatherReal's
                    ``quality_control/algo/config.yaml`` (github.com/microsoft/WeatherReal-Benchmark,
                    read 20 Dec 2026), the code behind [method-28]; the paper (arxiv 2409.09371, read
                    20 Dec 2026, section 3.3.1) says they are "the global extreme values as reported by
                    the WMO", with station pressure 300-1100 hPa and wind >= 0.
1b. dry dewpoint    Td whose observed RH (from the same report's T) is below config.TD_MIN_RH_PCT gets
                    the bit ``range`` (proposal, review N2, 20 Dec 2026).
2. supersaturation  observed Td > T at the same station and valid time: both cases dropped [method-28].
3. spike            spike and persistence come from the observations module (mlb.obs.qc.qc_flags, bit
                    ``spike``), computed per OBS report in mlb.score.match.ObsCache and copied from the
                    chosen report; this module does not recompute them. Its range and
                    supersaturation bits are ORed with the ones here.
4. gross            |o - median of the models' f| > limit, never against one competitor [method-5]:
                    25 K, 15 m/s, and for dewpoint 20 g/kg of specific humidity (config.PARAMS).
5. blacklist        rolling: a station whose cases in the trailing window were often gross or whose
                    mean departure from the model median was large (proposal, BLACKLIST below) [method-6].
6. availability     a station needs config.STATION_AVAILABILITY of its synoptic reports in the trailing
                    window [method-6].
-   height          T and Td: any model cell >= config.MAX_HEIGHT_DIFF_M from the station (6.2).
-   no_height       T and Td with HEIGHT_CORRECTION on, and the station or a cell height unknown.
-   obs_flagged     the observation's source marked it suspect (OBS.flags source_suspect).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from mlb import config, schema

QC = schema.QC_FLAGS

#: Record-extreme limits (lower, upper) in archive units. WeatherReal config.yaml ``record`` block
#: (read 20 Dec 2026): t -89.2..57.8 degC, td -100.0..57.8 degC, ws 0..113.2 m/s, msl 870.0..1083.3 hPa,
#: sp 300.0..1100.0 hPa [method-28]. Keys are our variable ids.
RANGE_LIMITS: Mapping[str, tuple[float, float]] = MappingProxyType({
    "t2m": (-89.2, 57.8),
    "td2m": (-100.0, 57.8),
    "wspd10": (0.0, 113.2),
    "mslp": (870.0, 1083.3),
    "psta": config.STATION_PRESSURE_RANGE_HPA,
})


@dataclass(frozen=True)
class BlacklistSpec:
    """Rolling blacklist (proposal; dossier 6.4 step 5 gives the idea [method-6], not the numbers).

    Over the ``days`` before a run, a (station, variable) is blacklisted when it had at least
    ``min_cases`` checked cases and either the share of gross departures reached ``max_gross_share``
    or |mean(o - model median)| reached ``max_mean_departure[variable]``. The departure limits reuse
    the large-error thresholds 5 K and 4 m/s (ECMWF) and 5 hPa (WeatherReal) [method-29]; 5 K for
    dewpoint is a proposal with no source.
    """

    days: int = 30
    min_cases: int = 20
    max_gross_share: float = 0.10
    max_mean_departure: Mapping[str, float] = MappingProxyType(
        {"t2m": 5.0, "td2m": 5.0, "wspd10": 4.0, "mslp": 5.0})


BLACKLIST = BlacklistSpec()

#: Availability is checked over this many days before the run (the ranked window, dossier 6.6), clipped
#: to the start of the observation archive; with less than AVAILABILITY_MIN_DAYS of archive it is
#: skipped (proposal), so a new archive does not reject every station.
AVAILABILITY_DAYS = 30
AVAILABILITY_MIN_DAYS = 7
#: Synoptic hours whose reports count for availability: the valid times of 00/12 UTC runs with
#: 6-hourly leads (dossier 6.3).
SYNOPTIC_HOURS: tuple[int, ...] = (0, 6, 12, 18)

#: Flags that say the observation itself is unusable; cases with them are left out of the blacklist
#: statistics, which judge the station by its departures.
OBS_LEVEL_FLAGS = QC["range"] | QC["supersaturation"] | QC["obs_flagged"] | QC["height"] | QC["no_height"]

CASE_KEY = ["run_init", "lead_h", "station_id", "variable"]


# --------------------------------------------------------------------------------------------------
# Physics helpers
# --------------------------------------------------------------------------------------------------


def saturation_vapour_pressure_hpa(t_c: np.ndarray) -> np.ndarray:
    """e_w(t) = 6.112 exp(17.62 t / (243.12 + t)) hPa, WMO-No. 8 Annex 4.B formula 4.B.1 (the same
    coefficients as mlb.fc.base, read by the scaffold on 18 Dec 2026)."""
    t = np.asarray(t_c, dtype="float64")
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def standard_pressure_hpa(elev_m: np.ndarray) -> np.ndarray:
    """ICAO standard atmosphere pressure at height z: 1013.25 (1 - 2.25577e-5 z)^5.25588 hPa
    (troposphere form, 0.0065 K/m from 288.15 K). Unknown height gives 1013.25 hPa."""
    z = np.nan_to_num(np.asarray(elev_m, dtype="float64"), nan=0.0)
    return 1013.25 * (1.0 - 2.25577e-5 * z) ** 5.25588


def specific_humidity_gkg(td_c: np.ndarray, p_hpa: np.ndarray) -> np.ndarray:
    """Specific humidity in g/kg from dewpoint and pressure: q = 622 e / (p - 0.378 e), e = e_w(Td)
    (the standard relation with epsilon = 0.622; derived, no outside number beyond epsilon)."""
    e = saturation_vapour_pressure_hpa(td_c)
    return 622.0 * e / (np.asarray(p_hpa, dtype="float64") - 0.378 * e)


# --------------------------------------------------------------------------------------------------
# Single checks (each returns a boolean array or Series aligned with its input)
# --------------------------------------------------------------------------------------------------


def range_fails(variable: pd.Series, value: pd.Series) -> pd.Series:
    """True where the value lies outside RANGE_LIMITS of its variable (step 1)."""
    lo = variable.map(lambda v: RANGE_LIMITS.get(v, (-np.inf, np.inf))[0]).astype("float64")
    hi = variable.map(lambda v: RANGE_LIMITS.get(v, (-np.inf, np.inf))[1]).astype("float64")
    x = value.astype("float64")
    return (x < lo) | (x > hi) | x.isna()


def supersaturated(obs_sel: pd.DataFrame) -> pd.DataFrame:
    """(station_id, valid_time) where the chosen Td report exceeds the chosen T report (step 2).

    ``obs_sel`` has station_id, valid_time, variable, obs. Returns those two key columns.
    """
    t = obs_sel.loc[obs_sel["variable"] == "t2m", ["station_id", "valid_time", "obs"]]
    td = obs_sel.loc[obs_sel["variable"] == "td2m", ["station_id", "valid_time", "obs"]]
    both = t.merge(td, on=["station_id", "valid_time"], suffixes=("_t", "_td"))
    bad = both.loc[both["obs_td"].astype("float64") > both["obs_t"].astype("float64")]
    return bad[["station_id", "valid_time"]].drop_duplicates().reset_index(drop=True)


def relative_humidity_pct(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """RH = 100 e_w(Td) / e_w(T), per cent, with the WMO Magnus formula above (over water)."""
    return 100.0 * saturation_vapour_pressure_hpa(td_c) / saturation_vapour_pressure_hpa(t_c)


def too_dry(obs_sel: pd.DataFrame, rh_min: float | None = config.TD_MIN_RH_PCT) -> pd.DataFrame:
    """(station_id, valid_time) where the chosen T and Td reports give RH below ``rh_min`` per cent
    (config.TD_MIN_RH_PCT, a proposal: review N2, 20 Dec 2026). Only the Td case is to be
    rejected: the T of those reports agreed with the models in every case looked at."""
    cols = ["station_id", "valid_time"]
    if rh_min is None or not len(obs_sel):
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
    t = obs_sel.loc[obs_sel["variable"] == "t2m", ["station_id", "valid_time", "obs"]]
    td = obs_sel.loc[obs_sel["variable"] == "td2m", ["station_id", "valid_time", "obs"]]
    both = t.merge(td, on=cols, suffixes=("_t", "_td"))
    rh = relative_humidity_pct(both["obs_t"].to_numpy(dtype="float64"), both["obs_td"].to_numpy(dtype="float64"))
    return both.loc[rh < rh_min, cols].drop_duplicates().reset_index(drop=True)


def departure(variable: str, obs: pd.Series, fc_median: pd.Series, elev_m: pd.Series | None = None) -> pd.Series:
    """o - median(f) in the unit of the gross limit: g/kg of specific humidity for td2m (pressure
    from the standard atmosphere at the station height), the archive unit otherwise."""
    if variable == "td2m":
        p = standard_pressure_hpa(elev_m.to_numpy() if elev_m is not None else np.zeros(len(obs)))
        qo = specific_humidity_gkg(obs.to_numpy(dtype="float64"), p)
        qf = specific_humidity_gkg(fc_median.to_numpy(dtype="float64"), p)
        return pd.Series(qo - qf, index=obs.index)
    return obs.astype("float64") - fc_median.astype("float64")


def gross_fails(variable: str, obs: pd.Series, fc_median: pd.Series, elev_m: pd.Series | None = None) -> pd.Series:
    """True where |o - multi-model median| exceeds config.PARAMS[variable].gross_limit (step 4)."""
    limit = config.PARAMS[variable].gross_limit
    if limit is None:
        return pd.Series(False, index=obs.index)
    return departure(variable, obs, fc_median, elev_m).abs() > limit


def height_fails(dz: pd.Series) -> pd.Series:
    """True where |z_model - z_station| >= config.MAX_HEIGHT_DIFF_M (6.2 rule; null dz never fails)."""
    return dz.astype("float64").abs() >= config.MAX_HEIGHT_DIFF_M


# --------------------------------------------------------------------------------------------------
# Rolling station checks
# --------------------------------------------------------------------------------------------------


def station_qc_stats(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per (station_id, variable): cases checked, gross rejections and the sum of o - model median,
    from the PAIRS rows of one run. Cases with an observation-level flag are left out. Feeds the
    rolling blacklist (BLACKLIST). Columns: station_id, variable, n, n_gross, sum_dep."""
    cols = ["station_id", "variable", "n", "n_gross", "sum_dep"]
    if not len(pairs):
        return pd.DataFrame({c: pd.Series(dtype="float64" if c == "sum_dep" else "int64") if c not in
                             ("station_id", "variable") else pd.Series(dtype="object") for c in cols})
    p = pairs.loc[(pairs["qc_flag"].astype("int64") & OBS_LEVEL_FLAGS) == 0]
    case = p.groupby(CASE_KEY, observed=True).agg(
        obs=("obs", "first"), fmed=("fc_corr", "median"), qc=("qc_flag", "first")).reset_index()
    case["dep"] = case["obs"].astype("float64") - case["fmed"].astype("float64")
    case["gross"] = (case["qc"].astype("int64") & QC["gross"]) != 0
    out = case.groupby(["station_id", "variable"], observed=True).agg(
        n=("dep", "size"), n_gross=("gross", "sum"), sum_dep=("dep", "sum")).reset_index()
    out["n"] = out["n"].astype("int64")
    out["n_gross"] = out["n_gross"].astype("int64")
    return out[cols]


def blacklisted(stats: pd.DataFrame, spec: BlacklistSpec = BLACKLIST) -> pd.DataFrame:
    """(station_id, variable) pairs on the blacklist, from station_qc_stats rows of the trailing
    window (several runs, summed here)."""
    if not len(stats):
        return pd.DataFrame({"station_id": pd.Series(dtype="object"), "variable": pd.Series(dtype="object")})
    s = stats.groupby(["station_id", "variable"], observed=True)[["n", "n_gross", "sum_dep"]].sum().reset_index()
    s = s.loc[s["n"] >= spec.min_cases]
    share = s["n_gross"] / s["n"]
    mean_dep = (s["sum_dep"] / s["n"]).abs()
    limit = s["variable"].map(lambda v: spec.max_mean_departure.get(v, np.inf)).astype("float64")
    bad = (share >= spec.max_gross_share) | (mean_dep >= limit)
    return s.loc[bad, ["station_id", "variable"]].reset_index(drop=True)


def synoptic_slots(start: datetime, end: datetime) -> list[datetime]:
    """Synoptic times (SYNOPTIC_HOURS) with start <= t < end, aware UTC."""
    t = start.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    if t < start:
        t += timedelta(hours=1)
    out = []
    while t < end:
        if t.hour in SYNOPTIC_HOURS:
            out.append(t)
        t += timedelta(hours=1)
    return out


def slot_of(obs_time: pd.Series, window_min: int = config.REPORT_WINDOW_MIN) -> pd.Series:
    """The synoptic slot a report time belongs to (nearest 6-hourly time within ``window_min``), else NaT."""
    t = obs_time.dt.tz_convert("UTC")
    nearest = t.dt.round("6h")
    ok = (t - nearest).abs() <= pd.Timedelta(minutes=window_min)
    return nearest.where(ok)


def unavailable(obs: pd.DataFrame, start: datetime, end: datetime, *,
                archive_start: datetime | None = None, share: float = config.STATION_AVAILABILITY,
                min_days: int = AVAILABILITY_MIN_DAYS, links: Mapping[str, str] | None = None) -> pd.DataFrame:
    """(station_id, variable) pairs with under ``share`` of their synoptic reports in [start, end)
    (step 6, [method-6]). ``obs`` holds OBS rows (or slot-reduced rows with station_id, variable,
    obs_time). The window is clipped to ``archive_start``; under ``min_days`` of window, nothing fails.

    Only stations with at least one report of the variable in the window can be judged; a station
    with none has no cases to reject anyway.

    ``links`` ('M:ICAO' -> 'S:...', mlb.obs.select.link_map) counts a linked METAR site's reports as
    its SYNOP station's, as report choice does; without it a SYNOP station whose gaps its METAR fills
    was judged on its SYNOP alone (review C4, 20 Dec 2026).
    """
    if archive_start is not None and archive_start > start:
        start = archive_start
    if end - start < timedelta(days=min_days) or not len(obs):
        return pd.DataFrame({"station_id": pd.Series(dtype="object"), "variable": pd.Series(dtype="object")})
    expected = len(synoptic_slots(start, end))
    o = obs.loc[(obs["obs_time"] >= start) & (obs["obs_time"] < end), ["station_id", "variable", "obs_time"]]
    if links:
        o = o.assign(station_id=o["station_id"].map(lambda s: links.get(s, s)))
    slots = slot_of(o["obs_time"])
    o = o.assign(slot=slots).dropna(subset=["slot"])
    got = o.groupby(["station_id", "variable"], observed=True)["slot"].nunique().reset_index(name="got")
    bad = got.loc[got["got"] < share * expected]
    return bad[["station_id", "variable"]].reset_index(drop=True)


# --------------------------------------------------------------------------------------------------
# Counting
# --------------------------------------------------------------------------------------------------


def flag_names(bits: int) -> list[str]:
    """Names of the QC_FLAGS bits set in ``bits``."""
    return [name for name, bit in QC.items() if bits & bit]


def count_rejections(pairs: pd.DataFrame) -> dict[str, int]:
    """Cases (not model rows) carrying each QC bit; every QC_FLAGS name is present, zeros included.
    A case with two bits counts under both."""
    out = {name: 0 for name in QC}
    if not len(pairs):
        return out
    cases = pairs.drop_duplicates(subset=CASE_KEY)["qc_flag"].astype("int64").to_numpy()
    for name, bit in QC.items():
        out[name] = int(np.count_nonzero(cases & bit))
    return out


def any_flags(names: Iterable[str]) -> int:
    """Bitmask of the given QC_FLAGS names."""
    m = 0
    for n in names:
        m |= QC[n]
    return m
