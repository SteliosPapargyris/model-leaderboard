"""Scores from sufficient statistics, and the activity ratio from pairs (dossier 6.1, 6.7, 6.8, 6.9).

Every window score is computed from summed DAILY_SUMS columns, so squared errors are averaged over all
cases before the root is taken (WMO: "average squared errors first, then take the root" [method-9]).
Pure functions; no I/O.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from mlb import schema

#: DAILY_SUMS columns that add up across days.
SUM_COLUMNS: tuple[str, ...] = ("n", "sum_e", "sum_e2", "sum_abs_e", "sum_f", "sum_f2", "sum_o", "sum_o2",
                                "sum_fo", "n_large_err", "n_close")

#: Activity is computed only for stations with at least this many cases at the lead in the window
#: (proposal: fewer gives an unstable standard deviation; no source).
ACTIVITY_MIN_CASES = 10


def errors(f: np.ndarray | pd.Series, o: np.ndarray | pd.Series) -> np.ndarray:
    """e = f - o, rounded to 0.1 so float32 storage noise cannot move a value across a threshold
    (both inputs are 0.1-quantised, so the exact difference is too; schema.round01)."""
    fv = schema.round01(np.asarray(f, dtype="float64"))
    ov = schema.round01(np.asarray(o, dtype="float64"))
    return schema.round01(fv - ov)


def case_sums(f: np.ndarray | pd.Series, o: np.ndarray | pd.Series, large_error: float | None,
              close: float | None = None) -> dict[str, float | int | None]:
    """Sufficient statistics of one group of cases: the DAILY_SUMS value columns."""
    fv = schema.round01(np.asarray(f, dtype="float64"))
    ov = schema.round01(np.asarray(o, dtype="float64"))
    e = errors(fv, ov)
    return {
        "n": int(e.size), "sum_e": float(e.sum()), "sum_e2": float((e * e).sum()),
        "sum_abs_e": float(np.abs(e).sum()), "sum_f": float(fv.sum()), "sum_f2": float((fv * fv).sum()),
        "sum_o": float(ov.sum()), "sum_o2": float((ov * ov).sum()), "sum_fo": float((fv * ov).sum()),
        "n_large_err": None if large_error is None else int(np.count_nonzero(np.abs(e) > large_error)),
        "n_close": None if close is None else int(np.count_nonzero(np.abs(e) <= close)),
    }


def rmse(sum_e2: float, n: float) -> float | None:
    """sqrt(sum of e^2 / n): the mean of the squares first, then the root [method-9]."""
    return math.sqrt(sum_e2 / n) if n > 0 else None


def mae(sum_abs_e: float, n: float) -> float | None:
    return sum_abs_e / n if n > 0 else None


def bias(sum_e: float, n: float) -> float | None:
    """Mean of f - o."""
    return sum_e / n if n > 0 else None


def large_error_share(n_large: float | None, n: float) -> float | None:
    """Share of cases with |e| > the parameter's threshold [method-29]; None without a threshold."""
    if n_large is None or (isinstance(n_large, float) and math.isnan(n_large)) or n <= 0:
        return None
    return n_large / n


def close_share(n_close: float | None, n: float) -> float | None:
    """Share of cases with |e| at most the parameter's tolerance (config.ParamSpec.close); None without a count. A
    window holding a run date scored before the count existed sums to NaN, so it has no share rather than a low one."""
    return large_error_share(n_close, n)


def score(metric: str, sums: Mapping[str, float]) -> float | None:
    """The rank metric ('rmse' or 'mae', config.RANK_METRIC) from summed columns."""
    if metric == "rmse":
        return rmse(sums["sum_e2"], sums["n"])
    if metric == "mae":
        return mae(sums["sum_abs_e"], sums["n"])
    raise ValueError(f"unknown rank metric {metric!r}")


def numerator_column(metric: str) -> str:
    """The DAILY_SUMS column whose ratio to n gives the metric (before the root for RMSE)."""
    return {"rmse": "sum_e2", "mae": "sum_abs_e"}[metric]


def skill_pct(score_model: float | None, score_ref: float | None) -> float | None:
    """SS = 100 x (1 - score / score_ref) (dossier 6.8, after ECMWF TM 938). Positive: better than
    the reference."""
    if score_model is None or score_ref is None or score_ref <= 0:
        return None
    return 100.0 * (1.0 - score_model / score_ref)


def summarise(sums: Mapping[str, float], *, has_large: bool) -> dict[str, float | None]:
    """rmse, mae, bias, large_err_share and close_share from one set of summed columns."""
    n = sums["n"]
    return {
        "rmse": rmse(sums["sum_e2"], n), "mae": mae(sums["sum_abs_e"], n), "bias": bias(sums["sum_e"], n),
        "large_err_share": large_error_share(sums.get("n_large_err") if has_large else None, n),
        "close_share": close_share(sums.get("n_close"), n),
    }


def activity_ratio(cases: pd.DataFrame, *, min_cases: int = ACTIVITY_MIN_CASES) -> float | None:
    """Median over stations of sd(f) / sd(o) over time (dossier 6.9, proposal), for one model at one
    lead. ``cases`` has station_id, f and o (one row per run). Sample standard deviations (ddof=1);
    stations with fewer than ``min_cases`` rows or a constant observation are left out."""
    if not len(cases):
        return None
    g = cases.assign(f=cases["f"].astype("float64"), o=cases["o"].astype("float64")).groupby("station_id")
    st = pd.DataFrame({"n": g["o"].size(), "sf": g["f"].std(ddof=1), "so": g["o"].std(ddof=1)})
    st = st.loc[(st["n"] >= min_cases) & (st["so"] > 1e-9)]
    if not len(st):
        return None
    return float(np.median(st["sf"] / st["so"]))
