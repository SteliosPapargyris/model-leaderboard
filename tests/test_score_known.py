"""Known-answer tests for matching, homogenisation, metrics, ties and activity, on tiny hand-made
datasets. Every expected number is worked out by hand in the comments.

Base case (3 stations x 2 days x 2 models, 2 m temperature, lead 24 h, 00 UTC runs, no height
difference):

    day 1 obs  S1 10.0  S2 12.0  S3 8.0
          A    11.0     11.0     9.0    e = +1 -1 +1
          B    12.0     12.0     6.0    e = +2  0 -2
    day 2 obs  S1 5.0   S2 7.0   S3 3.0
          A    5.0      9.0      3.0    e =  0 +2  0
          B    4.0      7.0      6.0    e = -1  0 +3

    A: n 6, sum e 3, sum e^2 7, sum |e| 5 -> RMSE sqrt(7/6) = 1.080123, MAE 0.833333, bias 0.5
    B: n 6, sum e 2, sum e^2 18, sum |e| 8 -> RMSE sqrt(3) = 1.732051, MAE 1.333333, bias 0.333333
    The mean of the two daily RMSEs of A, (1 + sqrt(4/3)) / 2 = 1.077350, is NOT the window RMSE.
    Skill of B against A: 100 (1 - 1.732051 / 1.080123) = -60.357 %.

A = ifs025 (the reference, D6), B = aifs_single.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mlb import config, schema
from mlb.score import aggregate, bootstrap, match, metrics, qc, rank
from tests.conftest import utc

A, B = "ifs025", "aifs_single"
DAY1, DAY2 = utc(2026, 12, 1, 0), utc(2026, 12, 2, 0)
LEAD = 24
STATIONS3 = ["S:10001", "S:10002", "S:10003"]

OBS = {DAY1: [10.0, 12.0, 8.0], DAY2: [5.0, 7.0, 3.0]}
FC = {(A, DAY1): [11.0, 11.0, 9.0], (B, DAY1): [12.0, 12.0, 6.0],
      (A, DAY2): [5.0, 9.0, 3.0], (B, DAY2): [4.0, 7.0, 6.0]}


# --------------------------------------------------------------------------------------------------
# Builders shared with the other scoring tests
# --------------------------------------------------------------------------------------------------


def stations_frame(ids=STATIONS3, elev=None, europe=None, greece=None) -> pd.DataFrame:
    n = len(ids)
    return schema.validate_frame(pd.DataFrame({
        "station_id": list(ids), "wmo_id": [None] * n, "icao": [None] * n, "name": [f"test {i}" for i in ids],
        "lat": [40.0 + i for i in range(n)], "lon": [20.0 + i for i in range(n)],
        "elev_m": list(elev) if elev is not None else [100.0] * n, "country": ["GR"] * n,
        "is_europe": list(europe) if europe is not None else [True] * n,
        "is_greece": list(greece) if greece is not None else [True] * n,
        "station_type": ["manned"] * n, "source": ["dwd_synop_bufr"] * n}), schema.STATIONS)


def fc_frame(rows: list[dict]) -> pd.DataFrame:
    """FC rows from short dicts: model, run, lead, station, variable, value, cell_elev (default 100),
    cell_lat / cell_lon (default from the station number)."""
    out = []
    for r in rows:
        run = r["run"]
        k = int(r["station"][-1])
        out.append({
            "model": r["model"], "model_version": None, "run_init": run, "lead_h": r["lead"],
            "valid_time": run + timedelta(hours=r["lead"]), "station_id": r["station"],
            "variable": r.get("variable", "t2m"), "value": r["value"], "accum_h": None,
            "cell_lat": r.get("cell_lat", 40.0 + k), "cell_lon": r.get("cell_lon", 20.0 + k),
            "cell_elev_m": r.get("cell_elev", 100.0), "source_url": "https://example.invalid/test",
            "retrieved_at": run})
    return schema.validate_frame(pd.DataFrame(out), schema.FC)


def obs_frame(rows: list[dict]) -> pd.DataFrame:
    out = []
    for i, r in enumerate(rows):
        out.append({"station_id": r["station"], "obs_time": r["time"], "variable": r.get("variable", "t2m"),
                    "value": r["value"], "period_h": None, "source": r.get("source", "SYNOP"),
                    "source_detail": r.get("source_detail", "dwd_synop_bufr"), "flags": r.get("flags", 0),
                    "message_hash": f"{i:016x}"})
    return schema.validate_frame(pd.DataFrame(out), schema.OBS)


def base_case(drop: set[tuple[str, datetime, str]] = frozenset()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """FC and OBS frames of the module example; ``drop`` removes (model, run, station) FC rows."""
    fc_rows, obs_rows = [], []
    for run in (DAY1, DAY2):
        for i, st in enumerate(STATIONS3):
            obs_rows.append({"station": st, "time": run + timedelta(hours=LEAD), "value": OBS[run][i]})
            for m in (A, B):
                if (m, run, st) not in drop:
                    fc_rows.append({"model": m, "run": run, "lead": LEAD, "station": st, "value": FC[(m, run)][i]})
    return fc_frame(fc_rows), obs_frame(obs_rows)


def pairs_of(fc: pd.DataFrame, obs: pd.DataFrame, stations: pd.DataFrame | None = None, **kw) -> pd.DataFrame:
    st = stations if stations is not None else stations_frame()
    sel = match.select_reports(obs, fc[["station_id", "valid_time", "variable"]].drop_duplicates())
    return schema.validate_frame(match.build_pairs(fc, sel, st, **kw), schema.PAIRS)


def lead_rows(sums: pd.DataFrame, region: str = "global") -> pd.DataFrame:
    return sums.loc[(sums["region"] == region) & (sums["lead_h"] == LEAD)]


# --------------------------------------------------------------------------------------------------
# Metrics end to end: FC + OBS -> PAIRS -> DAILY_SUMS -> window scores
# --------------------------------------------------------------------------------------------------


def test_base_case_pairs_and_sums():
    fc, obs = base_case()
    pairs = pairs_of(fc, obs)
    assert len(pairs) == 12 and (pairs["qc_flag"] == 0).all()
    sums = schema.validate_frame(aggregate.daily_sums_from_pairs(pairs), schema.DAILY_SUMS)
    g = lead_rows(sums).groupby("model")[["n", "sum_e", "sum_e2", "sum_abs_e"]].sum()
    assert g.loc[A].tolist() == [6, 3.0, 7.0, 5.0]
    assert g.loc[B].tolist() == [6, 2.0, 18.0, 8.0]
    # daily rows: A day 1 has sum e^2 = 3, day 2 has 4
    a = lead_rows(sums).query("model == @A").sort_values("date")
    assert a["sum_e2"].tolist() == [3.0, 4.0]
    assert a["date"].tolist() == [date(2026, 12, 1), date(2026, 12, 2)]


def test_window_scores_average_squares_before_root():
    fc, obs = base_case()
    sums = aggregate.daily_sums_from_pairs(pairs_of(fc, obs))
    res = rank.score_lead(lead_rows(sums), [date(2026, 12, 1), date(2026, 12, 2)], models=[A, B],
                          eligible={A, B}, ranked_window=True, key=("t",))
    a, b = res.models[A], res.models[B]
    assert res.cases == 6
    assert a.rmse == pytest.approx(math.sqrt(7 / 6)) and a.rmse == pytest.approx(1.080123, abs=1e-6)
    assert a.rmse != pytest.approx((1 + math.sqrt(4 / 3)) / 2, abs=1e-4)  # mean of daily RMSEs: wrong
    assert a.mae == pytest.approx(5 / 6) and a.bias == pytest.approx(0.5)
    assert b.rmse == pytest.approx(math.sqrt(3)) and b.mae == pytest.approx(8 / 6) and b.bias == pytest.approx(2 / 6)
    assert a.skill_pct is None  # the reference itself
    assert b.skill_pct == pytest.approx(100 * (1 - math.sqrt(3) / math.sqrt(7 / 6)))
    assert b.skill_pct == pytest.approx(-60.357, abs=1e-3)
    assert a.rank == "1" and b.rank in ("2", "1=")
    assert a.runs == b.runs == 2


def test_large_error_share():
    # B's errors 2 0 -2 -1 0 3: with a 2.5 threshold one case (3) is large -> 1/6; with 5 K none.
    # The boundary is strict: |e| = 2 is not larger than 2.0.
    e_b = [2, 0, -2, -1, 0, 3]
    o = np.zeros(6)
    assert metrics.case_sums(np.array(e_b, float), o, 2.5)["n_large_err"] == 1
    assert metrics.case_sums(np.array(e_b, float), o, 2.0)["n_large_err"] == 1
    assert metrics.case_sums(np.array(e_b, float), o, 1.9)["n_large_err"] == 3
    assert metrics.case_sums(np.array(e_b, float), o, None)["n_large_err"] is None
    assert metrics.large_error_share(1, 6) == pytest.approx(1 / 6)
    # through the pipeline with the real t2m threshold (5 K): zero large errors, share 0.0
    fc, obs = base_case()
    res = rank.score_lead(lead_rows(aggregate.daily_sums_from_pairs(pairs_of(fc, obs))),
                          [date(2026, 12, 1), date(2026, 12, 2)], models=[A, B], eligible={A, B}, key=("t",))
    assert res.models[B].large_err_share == 0.0


def test_close_share():
    """The share of forecasts close to the measurement (the simple view of the page, 24 Dec 2026), by hand."""
    # B's errors 2 0 -2 -1 0 3: five of six are at most 2 off, the edge included; at most 1.9 off: three.
    e_b = np.array([2, 0, -2, -1, 0, 3], float)
    o = np.zeros(6)
    assert metrics.case_sums(e_b, o, None, 2.0)["n_close"] == 5
    assert metrics.case_sums(e_b, o, None, 1.9)["n_close"] == 3
    assert metrics.case_sums(e_b, o, 5.0)["n_close"] is None
    assert metrics.close_share(5, 6) == pytest.approx(5 / 6)
    assert metrics.close_share(None, 6) is None and metrics.close_share(float("nan"), 6) is None and metrics.close_share(0, 0) is None
    # through the pipeline with the real t2m tolerance of 2 °C: B 5 of 6
    fc, obs = base_case()
    days = [date(2026, 12, 1), date(2026, 12, 2)]
    rows = lead_rows(aggregate.daily_sums_from_pairs(pairs_of(fc, obs)))
    res = rank.score_lead(rows, days, models=[A, B], eligible={A, B}, key=("t",))
    assert res.models[B].close_share == pytest.approx(5 / 6)
    # one run date scored before the count existed: no share for the window, rather than one that is too low
    old = rows.copy()
    old["n_close"] = old["n_close"].astype("float64").where(old["date"] != days[0])
    assert rank.score_lead(old, days, models=[A, B], eligible={A, B}, key=("t",)).models[B].close_share is None
    assert rank.score_lead(rows.drop(columns="n_close"), days, models=[A, B], eligible={A, B}, key=("t",)).models[B].close_share is None


def test_plain_groups():
    """No clear difference by the close share (the simple view, 24 Dec 2026), 100 cases a day over 10 days."""
    n = np.full(10, 100.0)
    # A: 80 close every day. B: 89 and 69 in turn, 79 on average. C: 76 every day. D: 85 and 65 in turn, 75.
    close = {"a": np.full(10, 80.0), "b": np.tile([89.0, 69.0], 5), "c": np.full(10, 76.0), "d": np.tile([85.0, 65.0], 5)}
    # A less B is -2.3 or +4.3 over a 3-day block, so the interval holds zero: B goes with A. A less C is 4 every
    # day: C starts a group of its own, though B less C could be zero too (no chain). D goes with C.
    assert rank.plain_groups(close, n, list(close), ("x",)) == {"a": 1, "b": 1, "c": 2, "d": 2}
    # under 10 days with cases no groups, as the interval of so few days sets equal models apart far too often
    assert config.GROUP_MIN_DAYS == 10
    assert rank.plain_groups({k: v[:9] for k, v in close.items()}, n[:9], list(close), ("x",)) == {}
    assert rank.plain_groups(close, np.where(np.arange(10) == 4, 0.0, n), list(close), ("x",)) == {}   # one day without a case
    assert rank.plain_groups(close, np.zeros(10), list(close), ("x",)) == {} and rank.plain_groups({}, n, [], ("x",)) == {}
    # B at 78.6 on average and E at 78.5 every day both print 79 %: B goes with A, E starts the second group. A flag
    # per model could not say which of the two printed 79s stands in A's group; the numbers do.
    near = {"a": close["a"], "e": np.full(10, 78.5), "b": np.tile([88.6, 68.6], 5)}
    assert [round(float(v.mean())) for v in near.values()] == [80, 78, 79]
    assert rank.plain_groups(near, n, list(near), ("x",)) == {"a": 1, "b": 1, "e": 2}


def test_float32_storage_does_not_move_errors_across_threshold():
    # 5.1 and 0.1 are not exact in float32; e must still be exactly 5.0, not > 5.0
    f = np.array([5.1], dtype=np.float32)
    o = np.array([0.1], dtype=np.float32)
    s = metrics.case_sums(f, o, 5.0)
    assert s["sum_e"] == 5.0 and s["n_large_err"] == 0


# --------------------------------------------------------------------------------------------------
# Homogenisation
# --------------------------------------------------------------------------------------------------


def test_homogenisation_drops_case_missing_for_one_model():
    # B has no forecast for S3 on day 2: that case leaves BOTH models.
    # A without (S3, day 2, e=0): e = 1 -1 1 0 2 -> sum e^2 7, n 5 -> RMSE sqrt(1.4) = 1.183216
    # B without (S3, day 2, e=3): e = 2 0 -2 -1 0 -> sum e^2 9, n 5 -> RMSE sqrt(1.8) = 1.341641
    fc, obs = base_case(drop={(B, DAY2, "S:10003")})
    sums = aggregate.daily_sums_from_pairs(pairs_of(fc, obs))
    g = lead_rows(sums).groupby("model")[["n", "sum_e2"]].sum()
    assert g.loc[A].tolist() == [5, 7.0] and g.loc[B].tolist() == [5, 9.0]
    res = rank.score_lead(lead_rows(sums), [date(2026, 12, 1), date(2026, 12, 2)], models=[A, B],
                          eligible={A, B}, key=("t",))
    assert res.models[A].rmse == pytest.approx(1.183216, abs=1e-6)
    assert res.models[B].rmse == pytest.approx(1.341641, abs=1e-6)
    assert res.cases == 5


def test_homogenisation_drops_qc_flagged_case_for_every_model():
    # obs of S1 on day 1 marked suspect by its source: the case is flagged for A and B alike
    fc, obs = base_case()
    obs.loc[(obs["station_id"] == "S:10001") & (obs["obs_time"] == DAY1 + timedelta(hours=LEAD)), "flags"] = \
        schema.OBS_FLAGS["source_suspect"]
    pairs = pairs_of(fc, obs)
    flagged = pairs.loc[pairs["qc_flag"] != 0]
    assert sorted(flagged["model"]) == sorted([A, B])
    assert (flagged["qc_flag"] == schema.QC_FLAGS["obs_flagged"]).all()
    g = lead_rows(aggregate.daily_sums_from_pairs(pairs)).groupby("model")["n"].sum()
    assert g.loc[A] == g.loc[B] == 5


def test_missing_run_across_days_ranked_vs_below_the_line():
    # B misses the whole day-2 run.
    fc, obs = base_case(drop={(B, DAY2, s) for s in STATIONS3})
    sums = lead_rows(aggregate.daily_sums_from_pairs(pairs_of(fc, obs)))
    dates = [date(2026, 12, 1), date(2026, 12, 2)]
    # Both ranked: the common sample is day 1 only -> A sum e^2 3 / 3 -> 1.0; B 8 / 3 -> 1.632993
    both = rank.score_lead(sums, dates, models=[A, B], eligible={A, B}, key=("t",))
    assert both.common_dates == [date(2026, 12, 1)] and both.cases == 3
    assert both.models[A].rmse == pytest.approx(1.0) and both.models[B].rmse == pytest.approx(math.sqrt(8 / 3))
    # B below the line: A is scored on both days (sqrt(7/6)); B on its own day, unranked
    only_a = rank.score_lead(sums, dates, models=[A, B], eligible={A}, key=("t",))
    assert only_a.models[A].rmse == pytest.approx(math.sqrt(7 / 6)) and only_a.models[A].rank == "1"
    assert only_a.models[B].rank is None and only_a.models[B].runs == 1
    # B's skill is paired with A on day 1 only: 100 (1 - 1.632993 / 1.0) = -63.299
    assert only_a.models[B].skill_pct == pytest.approx(100 * (1 - math.sqrt(8 / 3)), abs=1e-6)


def test_eligibility_ninety_percent_of_runs():
    # 10 window dates at one lead: 9 present = 90% -> ranked; 8 present -> below the line
    dates = [date(2026, 11, 1) + timedelta(days=i) for i in range(10)]
    rows = pd.DataFrame({"model": [A] * 9 + [B] * 8, "lead_h": [LEAD] * 17,
                         "date": dates[:9] + dates[:8]})
    elig = rank.eligible_models(rows, {LEAD: dates}, [A, B], 0)
    assert elig == {A}


# --------------------------------------------------------------------------------------------------
# Height: lapse rate and the 500 m rule
# --------------------------------------------------------------------------------------------------


def test_height_correction_known_values():
    # dossier 6.2 example: cell 300 m above the station -> +1.95 K for T, +0.36 K for Td
    raw = pd.Series([10.0, 10.0, 10.0])
    dz = pd.Series([300.0, 300.0, 300.0])
    var = pd.Series(["t2m", "td2m", "wspd10"])
    out = match.height_correct(raw, dz, var, enabled=True)
    assert out.tolist() == pytest.approx([11.95, 10.36, 10.0])
    assert match.height_correct(raw, dz, var, enabled=False).tolist() == [10.0, 10.0, 10.0]
    assert match.height_correct(raw, pd.Series([np.nan] * 3), var, enabled=True).tolist() == [10.0, 10.0, 10.0]


def test_pairs_keep_raw_and_store_corrected():
    # station at 100 m, A's cell at 300 m: dz = +200 -> T +1.3 K (11.0 -> 12.3); raw kept at 11.0
    fc, obs = base_case()
    fc.loc[(fc["model"] == A), "cell_elev_m"] = 300.0
    pairs = pairs_of(fc, obs)
    row = pairs.loc[(pairs["model"] == A) & (pairs["station_id"] == "S:10001") & (pairs["run_init"] == DAY1)].iloc[0]
    assert row["fc_raw"] == pytest.approx(11.0) and row["fc_corr"] == pytest.approx(12.3)
    assert row["dz_m"] == pytest.approx(200.0)


@pytest.mark.parametrize("dz, flagged", [(499.9, False), (500.0, True), (-500.0, True), (-499.9, False)])
def test_500_m_rule_borders(dz, flagged):
    assert bool(qc.height_fails(pd.Series([dz])).iloc[0]) is flagged


def test_500_m_rule_drops_t_and_td_of_the_station_for_all_models_not_wind():
    st = stations_frame(elev=[0.0, 0.0, 0.0])
    rows, orows = [], []
    for var, base in (("t2m", 10.0), ("td2m", 5.0), ("wspd10", 3.0)):
        for i, s in enumerate(STATIONS3):
            orows.append({"station": s, "time": DAY1 + timedelta(hours=LEAD), "value": base, "variable": var})
            for m in (A, B):
                # only A's cell at S2 is 600 m above the station
                elev = 600.0 if (m == A and s == "S:10002") else 0.0
                rows.append({"model": m, "run": DAY1, "lead": LEAD, "station": s, "variable": var,
                             "value": base, "cell_elev": elev})
    pairs = pairs_of(fc_frame(rows), obs_frame(orows), st)
    h = schema.QC_FLAGS["height"]
    hit = pairs.loc[(pairs["qc_flag"] & h) != 0]
    assert set(hit["station_id"]) == {"S:10002"}
    assert set(hit["variable"]) == {"t2m", "td2m"}
    assert set(hit["model"]) == {A, B}
    assert len(hit) == 4  # 2 variables x 2 models
    # the 600 m model is not even the one whose sums move: B's cases at S2 are gone too
    sums = aggregate.daily_sums_from_pairs(pairs)
    n = sums.loc[(sums["region"] == "global")].groupby(["variable", "model"])["n"].sum()
    assert n.loc[("t2m", B)] == 2 and n.loc[("wspd10", B)] == 3


# --------------------------------------------------------------------------------------------------
# Ties and bootstrap
# --------------------------------------------------------------------------------------------------


def test_competition_ranks():
    assert rank.competition_ranks(["a", "b", "c"], [False, True, False]) == ["1", "1=", "3"]
    assert rank.competition_ranks(["a", "b", "c"], [False, False, True]) == ["1", "2", "2="]
    assert rank.competition_ranks(["a", "b", "c"], [False, True, True]) == ["1", "1=", "1="]
    assert rank.competition_ranks(["a"], [False]) == ["1"]


def _sums_rows(model: str, mse_by_day: list[float], n: int = 100) -> pd.DataFrame:
    days = [date(2026, 11, 1) + timedelta(days=i) for i in range(len(mse_by_day))]
    return pd.DataFrame({"model": model, "date": days, "lead_h": LEAD, "n": n,
                         "sum_e": 0.0, "sum_e2": [m * n for m in mse_by_day],
                         "sum_abs_e": [math.sqrt(m) * n for m in mse_by_day], "n_large_err": 0})


def test_tie_when_paired_interval_includes_zero():
    days30 = [date(2026, 11, 1) + timedelta(days=i) for i in range(30)]
    # A: MSE 1.0 every day. B: 0.9 and 1.1 alternating -> window MSE 1.0, RMSE equal; any resample
    # differs by a little either way, so the interval of RMSE_B - RMSE_A straddles zero -> "1="
    rows = pd.concat([_sums_rows(A, [1.0] * 30), _sums_rows(B, [0.9, 1.1] * 15)])
    res = rank.score_lead(rows, days30, models=[A, B], eligible={A, B}, key=("tie",))
    assert sorted([res.models[A].rank, res.models[B].rank]) == ["1", "1="]
    # B much worse every day (MSE 4 -> RMSE 2): a clear second
    rows = pd.concat([_sums_rows(A, [1.0] * 30), _sums_rows(B, [4.0] * 30)])
    res = rank.score_lead(rows, days30, models=[A, B], eligible={A, B}, key=("tie",))
    assert res.models[A].rank == "1" and res.models[B].rank == "2"
    assert res.models[B].skill_pct == pytest.approx(-100.0)
    # every resample gives RMSE 2 against 1: the interval collapses on -100 %
    assert res.models[B].skill_lo == pytest.approx(-100.0) and res.models[B].skill_hi == pytest.approx(-100.0)


def test_unranked_window_has_no_ranks_but_keeps_skill():
    days7 = [date(2026, 11, 1) + timedelta(days=i) for i in range(7)]
    rows = pd.concat([_sums_rows(A, [1.0] * 7), _sums_rows(B, [4.0] * 7)])
    res = rank.score_lead(rows, days7, models=[A, B], eligible={A, B}, ranked_window=False, key=("7d",))
    assert res.models[A].rank is None and res.models[B].rank is None
    assert res.models[B].skill_pct == pytest.approx(-100.0)


def test_no_interval_from_three_days_or_fewer():
    # 22 Dec 2026: AIGFS below the line with 2 of 7 days showed "+0.2 (+0.2 to +0.2)". With 3-day blocks
    # and 3 days or fewer every resample is the sample itself; the skill stays, the interval goes.
    days7 = [date(2026, 11, 1) + timedelta(days=i) for i in range(7)]
    mse_b = [4.0, 2.0, 9.0, 1.0]
    for n_b in (1, 2, 3, 4):
        rows = pd.concat([_sums_rows(A, [1.0] * 7), _sums_rows(B, mse_b[:n_b])])
        res = rank.score_lead(rows, days7, models=[A, B], eligible={A}, ranked_window=False, key=("7d", n_b))
        b = res.models[B]
        rmse_b = math.sqrt(sum(mse_b[:n_b]) / n_b)
        assert b.runs == n_b and b.skill_pct == pytest.approx(100.0 * (1.0 - rmse_b))
        if n_b <= config.BOOTSTRAP.block_days:
            assert b.skill_lo is None and b.skill_hi is None, n_b
        else:
            # 4 days: two blocks from starts 0 or 1 give 4 distinct resamples, MSE 3.5 to 4.75
            assert b.skill_lo < b.skill_pct < b.skill_hi
            assert b.skill_lo >= 100.0 * (1.0 - math.sqrt(4.75)) - 1e-9
            assert b.skill_hi <= 100.0 * (1.0 - math.sqrt(3.5)) + 1e-9
    # Greek boards keep days with no station checks (n = 0 for every model that day). 6 run dates with
    # checks on 1 of them collapse like 1 day: no interval. With checks on 4 the interval comes back.
    mse_6 = [4.0, 2.0, 9.0, 1.0, 6.0, 3.0]
    for with_checks, expect_iv in (([2], False), ([0, 2, 3, 5], True)):
        rows = pd.concat([_sums_rows(A, [1.0] * 7), _sums_rows(B, mse_6)], ignore_index=True)
        empty = ~rows["date"].isin([days7[k] for k in with_checks])
        rows.loc[empty, ["n", "sum_e2", "sum_abs_e"]] = 0
        res = rank.score_lead(rows, days7, models=[A, B], eligible={A}, ranked_window=False, key=("7d", 6))
        b = res.models[B]
        rmse_b = math.sqrt(sum(mse_6[k] for k in with_checks) / len(with_checks))
        assert b.runs == 6 and b.skill_pct == pytest.approx(100.0 * (1.0 - rmse_b))
        assert (b.skill_lo is not None and b.skill_lo < b.skill_hi) if expect_iv else (b.skill_lo is None), with_checks


def test_bootstrap_is_deterministic_and_paired():
    a = bootstrap.block_indices(30, rng=bootstrap.rng_for("board", 72))
    b = bootstrap.block_indices(30, rng=bootstrap.rng_for("board", 72))
    c = bootstrap.block_indices(30, rng=bootstrap.rng_for("board", 78))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.shape == (config.BOOTSTRAP.n_resamples, 30)
    assert a.min() >= 0 and a.max() <= 29
    # blocks of 3 consecutive days: positions 0-2, 3-5, ... step by one inside a block
    blocks = a[:, :30].reshape(-1, 10, 3)
    assert (np.diff(blocks, axis=2) == 1).all()
    rng = np.random.default_rng(5)
    num_a, num_b = rng.uniform(1, 2, 30) * 100, rng.uniform(1, 2, 30) * 100
    n = np.full(30, 100.0)
    one = bootstrap.paired_intervals((num_a, num_b), n, "rmse", key=("x",))
    two = bootstrap.paired_intervals((num_a, num_b), n, "rmse", key=("x",))
    assert one == two


def test_block_indices_short_series():
    idx = bootstrap.block_indices(2, rng=bootstrap.rng_for("short"))
    assert idx.shape == (config.BOOTSTRAP.n_resamples, 2) and (idx == [0, 1]).all()
    assert bootstrap.block_indices(0, rng=bootstrap.rng_for("none")).shape == (config.BOOTSTRAP.n_resamples, 0)


# --------------------------------------------------------------------------------------------------
# Activity ratio
# --------------------------------------------------------------------------------------------------


def test_activity_ratio_known_answer():
    # S1: f 1 2 3 (sd 1), o 2 4 6 (sd 2) -> 0.5
    # S2: f 1 3 5 (sd 2), o 1 2 3 (sd 1) -> 2.0
    # S3: f 2 2 2 (sd 0), o 1 2 3 (sd 1) -> 0.0
    # S4: o constant 4 4 4 -> left out (sd(o) = 0)
    # median of (0.5, 2.0, 0.0) = 0.5
    cases = pd.DataFrame({
        "station_id": ["S1"] * 3 + ["S2"] * 3 + ["S3"] * 3 + ["S4"] * 3,
        "f": [1, 2, 3, 1, 3, 5, 2, 2, 2, 1, 2, 3], "o": [2, 4, 6, 1, 2, 3, 1, 2, 3, 4, 4, 4]})
    assert metrics.activity_ratio(cases, min_cases=3) == pytest.approx(0.5)
    # with min_cases 4 nobody qualifies
    assert metrics.activity_ratio(cases, min_cases=4) is None


def test_skill_formula():
    assert metrics.skill_pct(0.9, 1.0) == pytest.approx(10.0)
    assert metrics.skill_pct(1.2, 1.0) == pytest.approx(-20.0)
    assert metrics.skill_pct(1.0, None) is None and metrics.skill_pct(1.0, 0.0) is None


def test_tie_chain_above_versus_leader():
    # Three models, 30 days of daily MSE. A: 1.00 every day. C ("gfs025"): 1.21 every day, so RMSE
    # 1.1 against 1.0 on every resample: C is always worse than A, never a tie with A.
    # B: 1.10 + noise of sd 0.8 (seed 3; window RMSE 1.099), in between and noisy, so the intervals
    # of B - A and C - B both straddle zero (about -0.05..0.20 and -0.10..0.14 when explored). "above": B ties A, C ties B -> chain "1", "1=", "1=".
    # "leader": C is tested against A (the group leader) -> "3".
    days30 = [date(2026, 11, 1) + timedelta(days=i) for i in range(30)]
    noise = np.random.default_rng(3).normal(0, 0.8, 30)
    b = list(np.clip(1.10 + noise, 0.2, None))
    rows = pd.concat([_sums_rows(A, [1.0] * 30), _sums_rows(B, b), _sums_rows("gfs025", [1.21] * 30)])
    models = [A, B, "gfs025"]
    above = rank.score_lead(rows, days30, models=models, eligible=set(models), key=("chain",), tie_compare="above")
    leader = rank.score_lead(rows, days30, models=models, eligible=set(models), key=("chain",), tie_compare="leader")
    order = sorted(models, key=lambda m: above.models[m].rmse)
    assert order[0] == A and order[2] == "gfs025"
    assert [above.models[m].rank for m in order] == ["1", "1=", "1="]
    assert [leader.models[m].rank for m in order] == ["1", "1=", "3"]
    with pytest.raises(ValueError):
        rank.score_lead(rows, days30, models=models, eligible=set(models), key=("chain",), tie_compare="x")
