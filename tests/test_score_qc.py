"""QC checks (dossier 6.4) and report choice (6.4 step 7), each on a hand-made case."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from mlb import config, schema
from mlb.score import match, qc
from tests.conftest import utc
from tests.test_score_known import (A, B, DAY1, LEAD, STATIONS3, fc_frame, obs_frame, pairs_of,
                                    stations_frame)

QCF = schema.QC_FLAGS
VT = DAY1 + timedelta(hours=LEAD)


def one_case(var: str, obs_value: float, fc_values: dict[str, float], station: str = "S:10001",
             **fc_kw) -> pd.DataFrame:
    fc = fc_frame([{"model": m, "run": DAY1, "lead": LEAD, "station": station, "variable": var, "value": v, **fc_kw}
                   for m, v in fc_values.items()])
    obs = obs_frame([{"station": station, "time": VT, "value": obs_value, "variable": var}])
    return pairs_of(fc, obs)


# --------------------------------------------------------------------------------------------------
# 1. range (WeatherReal record limits, read 20 Dec 2026)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("var, value, bad", [
    ("t2m", 57.8, False), ("t2m", 57.9, True), ("t2m", -89.2, False), ("t2m", -89.3, True),
    ("td2m", -100.0, False), ("td2m", 57.9, True),
    ("wspd10", 0.0, False), ("wspd10", -0.1, True), ("wspd10", 113.3, True),
    ("mslp", 1083.3, False), ("mslp", 1083.4, True), ("mslp", 869.9, True),
])
def test_range_limits(var, value, bad):
    assert bool(qc.range_fails(pd.Series([var]), pd.Series([value])).iloc[0]) is bad


def test_range_flag_reaches_every_model_row():
    p = one_case("t2m", 60.0, {A: 20.0, B: 21.0})
    assert (p["qc_flag"] & QCF["range"] != 0).all() and len(p) == 2


# --------------------------------------------------------------------------------------------------
# 2. supersaturation
# --------------------------------------------------------------------------------------------------


def test_supersaturation_drops_both_t_and_td():
    rows, orows = [], []
    for var, o in (("t2m", 10.0), ("td2m", 10.5)):
        orows.append({"station": "S:10001", "time": VT, "value": o, "variable": var})
        orows.append({"station": "S:10002", "time": VT, "value": 10.0, "variable": var})  # Td == T: fine
        for st in ("S:10001", "S:10002"):
            rows.append({"model": A, "run": DAY1, "lead": LEAD, "station": st, "variable": var, "value": o})
    pairs = pairs_of(fc_frame(rows), obs_frame(orows))
    sat = (pairs["qc_flag"] & QCF["supersaturation"]) != 0
    assert set(pairs.loc[sat, "station_id"]) == {"S:10001"}
    assert set(pairs.loc[sat, "variable"]) == {"t2m", "td2m"}


# --------------------------------------------------------------------------------------------------
# 4. gross departure from the multi-model median
# --------------------------------------------------------------------------------------------------


def test_gross_uses_the_median_not_one_competitor():
    # obs 10; models 10, 11, 50 -> median 11, departure 1 K: kept although one model is 40 K off
    p = one_case("t2m", 10.0, {"ifs025": 10.0, "aifs_single": 11.0, "gfs025": 50.0})
    assert (p["qc_flag"] == 0).all()
    # models 40, 41, 10 -> median 40, departure 30 K > 25 K: rejected for every model
    p = one_case("t2m", 10.0, {"ifs025": 40.0, "aifs_single": 41.0, "gfs025": 10.0})
    assert (p["qc_flag"] == QCF["gross"]).all()


def test_gross_wind_limit():
    # median of 16.0 and 16.5 is 16.25; |1.0 - 16.25| = 15.25 > 15 m/s -> gross
    assert (one_case("wspd10", 1.0, {A: 16.0, B: 16.5})["qc_flag"] == QCF["gross"]).all()
    # median of 16.0 and 15.0 is 15.5; departure 14.5 <= 15 -> kept
    assert (one_case("wspd10", 1.0, {A: 16.0, B: 15.0})["qc_flag"] == 0).all()


def test_mslp_has_no_gross_check():
    assert (one_case("mslp", 1000.0, {A: 1040.0, B: 1040.0})["qc_flag"] == 0).all()


def test_specific_humidity_known_values():
    # Td 20 degC at 1000 hPa: 17.62 * 20 / 263.12 = 1.33931, exp = 3.81653, e = 6.112 * 3.81653 = 23.327 hPa;
    # q = 622 * 23.327 / (1000 - 0.378 * 23.327) = 14509.4 / 991.18 = 14.638 g/kg
    q = qc.specific_humidity_gkg(np.array([20.0]), np.array([1000.0]))[0]
    assert q == pytest.approx(14.638, abs=0.001)
    assert qc.standard_pressure_hpa(np.array([0.0]))[0] == pytest.approx(1013.25)
    # 1000 m in the standard atmosphere: 898.7 hPa (ICAO table value 898.76)
    assert qc.standard_pressure_hpa(np.array([1000.0]))[0] == pytest.approx(898.75, abs=0.05)


def test_gross_dewpoint_in_g_per_kg():
    # obs Td 30 degC, model median -10 degC at sea level:
    # e(30) = 6.112 exp(1.93541) = 42.337 hPa, q = 622 * 42.337 / (1013.25 - 16.003) = 26.406 g/kg;
    # e(-10) = 6.112 exp(-0.755834) = 2.8703 hPa, q = 622 * 2.8703 / (1013.25 - 1.085) = 1.764 g/kg;
    # departure 24.64 g/kg > 20 -> gross. A 25 K departure in T terms would also fail, but
    # obs Td -10 against median -35 (25 K apart) is only 1.6 g/kg -> kept.
    dep = qc.departure("td2m", pd.Series([30.0]), pd.Series([-10.0]), pd.Series([0.0])).iloc[0]
    assert dep == pytest.approx(24.64, abs=0.01)
    assert bool(qc.gross_fails("td2m", pd.Series([30.0]), pd.Series([-10.0]), pd.Series([0.0])).iloc[0])
    assert not bool(qc.gross_fails("td2m", pd.Series([-10.0]), pd.Series([-35.0]), pd.Series([0.0])).iloc[0])


# --------------------------------------------------------------------------------------------------
# 5. blacklist and 6. availability
# --------------------------------------------------------------------------------------------------


def stats(n: int, n_gross: int, sum_dep: float, station: str = "S:10001", var: str = "t2m") -> pd.DataFrame:
    return pd.DataFrame({"station_id": [station], "variable": [var], "n": [n], "n_gross": [n_gross],
                         "sum_dep": [sum_dep]})


def test_blacklist_rules():
    assert len(qc.blacklisted(stats(20, 2, 0.0))) == 1       # gross share 0.10 >= 0.10
    assert len(qc.blacklisted(stats(20, 1, 0.0))) == 0       # 0.05
    assert len(qc.blacklisted(stats(19, 19, 0.0))) == 0      # under min_cases
    assert len(qc.blacklisted(stats(20, 0, 100.0))) == 1     # mean departure 5.0 K >= 5.0
    assert len(qc.blacklisted(stats(20, 0, 99.0))) == 0      # 4.95 K
    assert len(qc.blacklisted(stats(20, 0, -80.0, var="wspd10"))) == 1  # |-4.0| >= 4 m/s
    # summed over several runs
    two = pd.concat([stats(10, 1, 0.0), stats(10, 1, 0.0)])
    assert len(qc.blacklisted(two)) == 1


def test_blacklist_flag_in_pairs():
    fc, obs = (fc_frame([{"model": A, "run": DAY1, "lead": LEAD, "station": s, "value": 10.0} for s in STATIONS3]),
               obs_frame([{"station": s, "time": VT, "value": 10.0} for s in STATIONS3]))
    bl = pd.DataFrame({"station_id": ["S:10002"], "variable": ["t2m"]})
    p = pairs_of(fc, obs, blacklist=bl)
    assert p.set_index("station_id")["qc_flag"].to_dict() == {"S:10001": 0, "S:10002": QCF["blacklist"], "S:10003": 0}


def test_availability_ninety_percent_of_synoptic_reports():
    start, end = utc(2026, 11, 1), utc(2026, 12, 1)  # 30 days -> 120 synoptic times
    slots = qc.synoptic_slots(start, end)
    assert len(slots) == 120
    # four more stations at every slot: the feed is held throughout (qc.feed_slots, half the busiest slot)
    rows = [{"station": f"S:1009{i}", "time": t, "value": 1.0} for i in range(4) for t in slots]
    for st, k in (("S:10001", 108), ("S:10002", 107)):  # 108/120 = 0.90 passes, 107 fails
        rows += [{"station": st, "time": t + timedelta(minutes=10), "value": 1.0} for t in slots[:k]]
    obs = obs_frame(rows)
    bad = qc.unavailable(obs, start, end)
    assert bad.values.tolist() == [["S:10002", "t2m"]]
    # a report 31 min off its synoptic time does not count
    assert qc.slot_of(pd.Series([utc(2026, 11, 1, 6, 31)])).isna().all()
    # clipped to a 5-day archive: under AVAILABILITY_MIN_DAYS, nothing fails
    assert not len(qc.unavailable(obs, start, end, archive_start=end - timedelta(days=5)))


def test_count_rejections_counts_cases_not_rows():
    p = one_case("t2m", 60.0, {A: 20.0, B: 21.0})  # one case, two model rows, range
    counts = qc.count_rejections(p)
    assert counts["range"] == 1 and set(counts) == set(QCF)


# --------------------------------------------------------------------------------------------------
# heights unknown and borrowed orography
# --------------------------------------------------------------------------------------------------


def test_borrowed_orography_only_on_the_same_cell():
    # GEML has no orography and borrows AIFS's (config orography_from). At S1 the cells agree, at S2
    # GEML's cell is 0.25 deg away: no height -> no_height flag on T for every model of that case.
    rows = []
    for s in ("S:10001", "S:10002"):
        rows.append({"model": "aifs_single", "run": DAY1, "lead": LEAD, "station": s, "value": 10.0,
                     "cell_elev": 350.0})
        k = int(s[-1])
        rows.append({"model": "geml", "run": DAY1, "lead": LEAD, "station": s, "value": 10.0, "cell_elev": None,
                     "cell_lat": 40.0 + k + (0.25 if s == "S:10002" else 0.0)})
    obs = obs_frame([{"station": s, "time": VT, "value": 10.0} for s in ("S:10001", "S:10002")])
    p = pairs_of(fc_frame(rows), obs).set_index(["model", "station_id"])
    assert p.loc[("geml", "S:10001"), "dz_m"] == pytest.approx(250.0)  # 350 - 100
    assert p.loc[("geml", "S:10001"), "fc_corr"] == pytest.approx(10.0 + 0.0065 * 250, abs=0.05)
    assert pd.isna(p.loc[("geml", "S:10002"), "dz_m"])
    assert p.loc[("aifs_single", "S:10002"), "qc_flag"] == QCF["no_height"]
    assert p.loc[("aifs_single", "S:10001"), "qc_flag"] == 0


def test_unknown_station_height_flags_t_not_wind():
    st = stations_frame(elev=[None, 100.0, 100.0])
    fc = fc_frame([{"model": A, "run": DAY1, "lead": LEAD, "station": "S:10001", "variable": v, "value": 5.0}
                   for v in ("t2m", "wspd10")])
    obs = obs_frame([{"station": "S:10001", "time": VT, "value": 5.0, "variable": v} for v in ("t2m", "wspd10")])
    p = pairs_of(fc, obs, st).set_index("variable")
    assert p.loc["t2m", "qc_flag"] == QCF["no_height"] and p.loc["wspd10", "qc_flag"] == 0


# --------------------------------------------------------------------------------------------------
# report choice
# --------------------------------------------------------------------------------------------------


def test_select_reports_nearest_then_earlier():
    t12 = utc(2026, 12, 2, 0)
    obs = obs_frame([
        {"station": "S:10001", "time": t12 - timedelta(minutes=20), "value": 1.0},
        {"station": "S:10001", "time": t12 + timedelta(minutes=10), "value": 2.0},   # nearest
        {"station": "S:10001", "time": t12 + timedelta(minutes=25), "value": 3.0},
        {"station": "S:10002", "time": t12 - timedelta(minutes=10), "value": 4.0},   # tie: earlier wins
        {"station": "S:10002", "time": t12 + timedelta(minutes=10), "value": 5.0},
        {"station": "S:10003", "time": t12 + timedelta(minutes=31), "value": 6.0},   # outside 30 min
    ])
    targets = pd.DataFrame({"station_id": STATIONS3, "valid_time": [t12] * 3, "variable": ["t2m"] * 3})
    sel = match.select_reports(obs, targets).set_index("station_id")
    assert sel.loc["S:10001", "obs"] == pytest.approx(2.0)
    assert sel.loc["S:10002", "obs"] == pytest.approx(4.0)
    assert "S:10003" not in sel.index


def test_no_report_no_pair():
    fc = fc_frame([{"model": A, "run": DAY1, "lead": LEAD, "station": s, "value": 1.0} for s in STATIONS3])
    obs = obs_frame([{"station": "S:10001", "time": VT, "value": 1.0}])
    assert pairs_of(fc, obs)["station_id"].tolist() == ["S:10001"]


# --------------------------------------------------------------------------------------------------
# observation QC and report choice from the observations module (mlb.obs.qc, mlb.obs.select)
# --------------------------------------------------------------------------------------------------


def test_chosen_report_obs_qc_bits_reach_every_model_row():
    fc = fc_frame([{"model": m, "run": DAY1, "lead": LEAD, "station": "S:10001", "value": 10.0} for m in (A, B)])
    obs = obs_frame([{"station": "S:10001", "time": VT, "value": 10.0}]).assign(qc_obs=QCF["spike"])
    sel = match.choose_reports(obs, fc[["station_id", "valid_time", "variable"]].drop_duplicates())
    assert sel["qc_obs"].tolist() == [QCF["spike"]]
    p = match.build_pairs(fc, sel, stations_frame())
    assert (p["qc_flag"] == QCF["spike"]).all() and len(p) == 2


def test_choose_reports_falls_back_without_obs_select(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "mlb.obs.select", None)  # import now raises ImportError
    obs = obs_frame([{"station": "S:10001", "time": VT - timedelta(minutes=5), "value": 3.0}])
    targets = pd.DataFrame({"station_id": ["S:10001"], "valid_time": [VT], "variable": ["t2m"]})
    sel = match.choose_reports(obs, targets)
    assert sel["obs"].tolist() == [3.0] and sel["qc_obs"].tolist() == [0]


def test_match_run_flags_a_spike_found_by_obs_qc(tmp_path):
    """Through ObsCache and the observations module's spike rule: a 20 K jump at 00 UTC with normal
    reports at 21 and 03 UTC is a spike (limit 10 K in mlb.obs.qc, read 20 Dec 2026)."""
    from mlb import io
    d = tmp_path / "data"
    st = stations_frame(ids=["S:10001"])
    io.write_stations(st, d)
    run = utc(2026, 12, 1, 0)
    vt = run + timedelta(hours=LEAD)
    rows = [{"station": "S:10001", "time": vt + timedelta(hours=h), "value": v}
            for h, v in ((-6, 10.0), (-3, 10.0), (0, 30.0), (3, 10.0), (6, 10.0))]
    io.write_obs(obs_frame(rows), d)
    fc = fc_frame([{"model": m, "run": run, "lead": LEAD, "station": "S:10001", "value": 12.0} for m in (A, B)])
    # FC files need all leads only for fetchers; the matcher takes what is stored
    for m in (A, B):
        io.write_fc(fc.loc[fc["model"] == m], data_dir=d)
    n = match.match_runs([run], data_dir=d, now=utc(2026, 12, 20))
    assert n == 2
    p = io.read_pairs([run], d)
    assert (p["qc_flag"] & QCF["spike"] != 0).all()
