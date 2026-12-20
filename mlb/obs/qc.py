"""Observation QC (dossier 6.4 items 1 to 3): flags, never silent drops.

:func:`qc_flags` returns schema.QC_FLAGS bits for every OBS row; the scorer copies the bits of the
chosen report into PAIRS.qc_flag and leaves out flagged cases (dossier 6.4 item 8: publish rejection
counts, and look at a sample of rejected cases before launch).

1. **Range** [method-28]: station pressure 300 to 1100 hPa (config.STATION_PRESSURE_RANGE_HPA);
   precipitation and wind at least 0; cloud 0 to 8 oktas; direction 0 to 360 degrees. The dossier says
   the other limits come "from world records" but gives no numbers, and the records could not be
   re-read on 20 Dec 2026 (the WMO archive pages moved), so the limits in RANGES for temperature,
   dewpoint, wind speed and MSLP are a PROPOSAL, set wider than any plausible surface value. Precipitation:
   0 <= total < 1000 mm [method-23, "0 <= 24 h total < 1 m"].
2. **Supersaturation** [method-28]: dewpoint above temperature (after rounding to 0.1) flags BOTH the
   t2m and the td2m row of that report.
3. **Spike and persistence** [method-28], both under the bit ``spike``:
   - spike: the value differs from the report 3 h before AND the report 3 h after (each found within
     30 min of plus or minus 3 h) by more than SPIKE_LIMITS, both in the same direction; or, with
     only one neighbour, by more than twice the limit. The limits are a PROPOSAL to tune by eye on real
     data (dossier 10.3);
   - persistence: the same value in every report of the station for the last 24 h (at least
     PERSIST_MIN_REPORTS reports spanning at least 21 h), except zero rain, calm wind, and 0 or 8 oktas
     [method-28]. Values in whole degrees (METAR outside North America) are not checked: looked at on
     20 Dec 2026, the rule flagged 24 h of dewpoint 0 degC at Minsk (UMMS) and Bryansk (UUBC), which at
     whole-degree resolution can be real weather (proposal).
4. A value the source marks suspect (OBS flag ``source_suspect``) gets ``obs_flagged``.

Gross departure from the multi-model median (6.4 item 4), the blacklist (5) and availability (6) need
forecasts or a window of cases, so they belong to the scorer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config, schema

#: (low, high) inclusive physical limits per variable, archive units (see the module doc for sources).
RANGES: dict[str, tuple[float, float]] = {
    "t2m": (-90.0, 60.0),        # proposal
    "td2m": (-100.0, 40.0),      # proposal
    "wspd10": (0.0, 75.0),       # >= 0 [method-28]; upper limit proposal
    "wdir10": (0.0, 360.0),
    "mslp": (850.0, 1090.0),     # proposal
    "psta": config.STATION_PRESSURE_RANGE_HPA,  # [method-28]
    "rh2m": (0.0, 100.0),
    "precip": (0.0, 999.9),      # [method-23]
    "gust10": (0.0, 120.0),      # proposal
    "cloud_okta": (0.0, 8.0),    # [method-28]
}

#: 3-hour jump limits (proposal, dossier 10.3: tune on real data, checked by eye).
SPIKE_LIMITS: dict[str, float] = {"t2m": 10.0, "td2m": 10.0, "wspd10": 20.0, "mslp": 10.0}
SPIKE_STEP = pd.Timedelta(hours=3)
SPIKE_TOL = pd.Timedelta(minutes=30)

PERSIST_WINDOW = pd.Timedelta(hours=24)
PERSIST_MIN_SPAN = pd.Timedelta(hours=21)
PERSIST_MIN_REPORTS = 4
#: Variables checked for persistence and the values exempt from it [method-28].
PERSIST_EXEMPT: dict[str, tuple[float, ...]] = {
    "t2m": (), "td2m": (), "mslp": (), "wspd10": (0.0,), "precip": (0.0,), "cloud_okta": (0.0, 8.0)}

QC = schema.QC_FLAGS


def range_flags(obs: pd.DataFrame) -> np.ndarray:
    """``range`` bit where a value lies outside RANGES (pure)."""
    lo = obs["variable"].map(lambda v: RANGES.get(v, (-np.inf, np.inf))[0]).to_numpy(float)
    hi = obs["variable"].map(lambda v: RANGES.get(v, (-np.inf, np.inf))[1]).to_numpy(float)
    val = obs["value"].to_numpy(float)
    bad = (val < lo) | (val > hi) | ~np.isfinite(val)
    return np.where(bad, QC["range"], 0).astype(np.int64)


def supersaturation_flags(obs: pd.DataFrame) -> np.ndarray:
    """``supersaturation`` bit on both the t2m and td2m rows of a report with Td > T (pure)."""
    out = np.zeros(len(obs), dtype=np.int64)
    key = ["station_id", "obs_time", "source_detail"]
    t = obs.loc[obs["variable"] == "t2m", key + ["value"]]
    d = obs.loc[obs["variable"] == "td2m", key + ["value"]]
    if not len(t) or not len(d):
        return out
    m = t.merge(d, on=key, suffixes=("_t", "_d"))
    bad = m.loc[schema.round01(m["value_d"].astype(float)) > schema.round01(m["value_t"].astype(float)), key]
    if not len(bad):
        return out
    hit = obs[key].reset_index(drop=True).merge(bad.assign(_bad=True), on=key, how="left")["_bad"].fillna(False)
    sel = hit.to_numpy(bool) & obs["variable"].isin(["t2m", "td2m"]).to_numpy()
    out[sel] = QC["supersaturation"]
    return out


def _neighbour(series: pd.DataFrame, shift: pd.Timedelta) -> np.ndarray:
    """Value of the report nearest to obs_time + shift (within SPIKE_TOL), per station and variable."""
    left = series[["station_id", "variable", "obs_time"]].copy()
    left["_target"] = (left["obs_time"] + shift).dt.as_unit("ns")
    left["_i"] = np.arange(len(left))
    left = left.sort_values("_target")
    right = series[["station_id", "variable", "obs_time", "value"]].rename(columns={"obs_time": "_target"})
    right["_target"] = right["_target"].dt.as_unit("ns")
    right = right.sort_values("_target")
    m = pd.merge_asof(left, right, on="_target", by=["station_id", "variable"], tolerance=SPIKE_TOL,
                      direction="nearest")
    out = np.full(len(series), np.nan)
    out[m["_i"].to_numpy()] = m["value"].to_numpy(float)
    return out


def spike_flags(obs: pd.DataFrame) -> np.ndarray:
    """``spike`` bit for 3-hour spikes (see the module doc; pure). One feed at a time, so a SYNOP is
    compared with SYNOPs and a METAR with METARs of the same station."""
    out = np.zeros(len(obs), dtype=np.int64)
    sel = obs["variable"].isin(list(SPIKE_LIMITS)).to_numpy()
    if not sel.any():
        return out
    s = obs.loc[sel, ["station_id", "variable", "obs_time", "value", "source_detail"]].copy()
    s["station_id"] = s["station_id"] + "|" + s["source_detail"]
    s["obs_time"] = pd.to_datetime(s["obs_time"], utc=True).dt.as_unit("ns")
    s = s.reset_index(drop=True)
    prev = _neighbour(s, -SPIKE_STEP)
    nxt = _neighbour(s, SPIKE_STEP)
    lim = s["variable"].map(SPIKE_LIMITS).to_numpy(float)
    v = s["value"].to_numpy(float)
    dp, dn = v - prev, v - nxt
    both = np.isfinite(dp) & np.isfinite(dn)
    two_sided = both & (np.abs(dp) > lim) & (np.abs(dn) > lim) & (np.sign(dp) == np.sign(dn))
    one = np.where(np.isfinite(dp), np.abs(dp), np.where(np.isfinite(dn), np.abs(dn), 0.0))
    one_sided = ~both & (one > 2 * lim)
    out[np.nonzero(sel)[0][two_sided | one_sided]] = QC["spike"]
    return out


def persistence_flags(obs: pd.DataFrame) -> np.ndarray:
    """``spike`` bit where the last 24 h of a station's reports all carry the same value (pure)."""
    out = np.zeros(len(obs), dtype=np.int64)
    whole = (obs["flags"].to_numpy(np.int64) & schema.OBS_FLAGS["whole_degree"]) != 0
    sel = obs["variable"].isin(list(PERSIST_EXEMPT)).to_numpy() & ~whole
    if not sel.any():
        return out
    s = obs.loc[sel, ["station_id", "variable", "obs_time", "value", "source_detail"]].copy()
    s["_pos"] = np.nonzero(sel)[0]
    s["obs_time"] = pd.to_datetime(s["obs_time"], utc=True).dt.as_unit("ns")
    s["value"] = schema.round01(s["value"].astype(float))
    for (_, var, _), g in s.groupby(["station_id", "variable", "source_detail"], sort=False):
        if len(g) < PERSIST_MIN_REPORTS:
            continue
        g = g.sort_values("obs_time")
        t = g["obs_time"].dt.tz_localize(None).to_numpy("datetime64[ns]").astype(np.int64)
        v = g["value"].to_numpy(float)
        exempt = PERSIST_EXEMPT[var]
        start = np.searchsorted(t, t - PERSIST_WINDOW.value, side="left")
        for k in range(len(g)):
            j = start[k]
            if k - j + 1 < PERSIST_MIN_REPORTS or (t[k] - t[j]) < PERSIST_MIN_SPAN.value:
                continue
            window = v[j:k + 1]
            if np.all(window == v[k]) and v[k] not in exempt:
                out[g["_pos"].to_numpy()[k]] = QC["spike"]
    return out


def source_flags(obs: pd.DataFrame) -> np.ndarray:
    """``obs_flagged`` where the source marked the value suspect (OBS flag source_suspect)."""
    sus = (obs["flags"].to_numpy(np.int64) & schema.OBS_FLAGS["source_suspect"]) != 0
    return np.where(sus, QC["obs_flagged"], 0).astype(np.int64)


def qc_flags(obs: pd.DataFrame) -> pd.Series:
    """All observation QC bits for every row of ``obs`` (OBS form), aligned with its index.

    Pass at least 24 h of history before the first time of interest, or persistence cannot be judged.
    """
    if not len(obs):
        return pd.Series([], dtype="int64", index=obs.index, name="qc_flag")
    o = obs.reset_index(drop=True)
    bits = (range_flags(o) | supersaturation_flags(o) | spike_flags(o) | persistence_flags(o) | source_flags(o))
    return pd.Series(bits.astype(np.int64), index=obs.index, name="qc_flag")
