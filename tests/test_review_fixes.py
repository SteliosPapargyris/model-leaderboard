"""Tests for the fixes from the numbers review and the code review (20 Dec 2026).

Each test names the finding it covers. Known answers are worked out by hand in the comments.
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from mlb import config, io, schema
from mlb.export import json_export
from mlb.fc import aigfs
from mlb.obs import synop_dwd as s
from mlb.obs import stations as st
from mlb.score import aggregate, qc, rank
from tests.conftest import utc
from tests.test_fc_noaa_cira import FakeSession
from tests.test_score_known import A, B, DAY1, LEAD, fc_frame, obs_frame, pairs_of

QCF = schema.QC_FLAGS
VT = DAY1 + timedelta(hours=LEAD)


# --------------------------------------------------------------------------------------------------
# review C1: a run is skipped only on its own scored stamp
# --------------------------------------------------------------------------------------------------


def _pairs(run: datetime, leads: list[int]) -> pd.DataFrame:
    rows = []
    for m in ("ifs025", "gfs025"):
        for lead in leads:
            rows.append(dict(model=m, run_init=run, run_hour=run.hour, lead_h=lead,
                             valid_time=run + timedelta(hours=lead), station_id="S:10001", variable="t2m",
                             fc_raw=10.0, fc_corr=10.0, obs=9.0, obs_time=run + timedelta(hours=lead),
                             dz_m=0.0, qc_flag=0, is_europe=True, is_greece=False))
    return pd.DataFrame(rows)


def test_12z_run_rescored_after_00z_run_of_same_date(tmp_path):
    r00 = utc(2026, 12, 18, 0)
    r12 = r00 + timedelta(hours=12)
    io.write_pairs(_pairs(r00, [6]), tmp_path)
    io.write_pairs(_pairs(r12, [6]), tmp_path)
    assert aggregate.score_runs([r00, r12], data_dir=tmp_path) == 12   # 2 runs x 2 models x 3 regions
    time.sleep(0.02)
    io.write_pairs(_pairs(r00, [12]), tmp_path)   # match adds lead 12 to both runs
    io.write_pairs(_pairs(r12, [12]), tmp_path)
    # both runs, leads 6 and 12, and for the 12 UTC run the yardstick "no change" (24 Dec 2026): the 00 UTC run at
    # +12 h holds its start reports, 2 leads x 3 regions
    assert aggregate.score_runs([r00, r12], data_dir=tmp_path) == 24 + 6
    sums = io.read_daily_sums(r00.date(), r00.date(), tmp_path)
    g = sums.loc[sums["region"] == "global"]
    assert sorted(g.loc[g["run_hour"] == 12, "lead_h"].unique()) == [6, 12]   # was [6] before the fix
    assert aggregate.score_runs([r00, r12], data_dir=tmp_path) == 0    # nothing changed: both skipped
    assert aggregate.run_is_scored(r12, tmp_path)


def test_no_change_yardstick(tmp_path):
    """24 Dec 2026: the forecast "no change" is each station's report at the start of the run, by hand. Start, 2 Dec
    00 UTC: 10.0, 12.0 and a report that failed a check. A day later: 11.5, 7.0 and 3.0. So it misses by -1.5, within
    2 °C, and by +5.0, on 2 of the 3 stations the models are scored on."""
    def rows(run, lead, obs, bad=()):
        return pd.DataFrame([dict(model=m, run_init=run, run_hour=run.hour, lead_h=lead, valid_time=run + timedelta(hours=lead),
                                  station_id=f"S:1000{k}", variable="t2m", fc_raw=9.0, fc_corr=9.0, obs=o,
                                  obs_time=run + timedelta(hours=lead), dz_m=0.0, qc_flag=QCF["range"] if k in bad else 0,
                                  is_europe=True, is_greece=k == 1)
                             for m in ("ifs025", "gfs025") for k, o in enumerate(obs, start=1)])
    run = utc(2026, 12, 2, 0)
    io.write_pairs(rows(run, 24, [11.5, 7.0, 3.0]), tmp_path)
    assert aggregate.score_runs([run], data_dir=tmp_path) == 6       # no earlier run: no yardstick, 2 models x 3 regions
    io.write_pairs(rows(run - timedelta(hours=24), 24, [11.0, 12.0, 8.0]), tmp_path)
    io.write_pairs(rows(run - timedelta(hours=12), 12, [10.0, 12.0, 90.0], bad=(3,)), tmp_path)
    assert aggregate.start_reports(run, tmp_path)["start"].tolist() == [10.0, 12.0]          # the nearer run is used
    assert aggregate.score_runs([run], force=True, data_dir=tmp_path) == 9
    s = io.read_daily_sums(run.date(), run.date(), tmp_path).set_index(["region", "model"])
    y = s.loc[("global", config.NO_CHANGE)]
    assert (y["n"], y["n_close"], y["sum_abs_e"], y["sum_e"]) == (2, 1, 6.5, 3.5)
    assert s.loc[("global", "ifs025"), "n"] == 3
    assert s.loc[("greece", config.NO_CHANGE), ["n", "n_close"]].tolist() == [1, 1]
    # on a board only where it covers 80 % of the shared station checks: 2 of 3 is too few
    g = s.loc[["global"]].reset_index().query("model == @config.NO_CHANGE")
    assert json_export.no_change_scores(g, [run.date()], 3) == (None, None)
    assert json_export.no_change_scores(g, [run.date()], 2) == (0.5, 3.25)
    assert json_export.no_change_scores(g, [], 0) == (None, None)


def test_sums_of_an_older_layout_are_scored_once_more(tmp_path):
    """24 Dec 2026: the daily sums got a new column, n_close. A file without it still reads and merges, and every run
    the boards can use is scored once more, also those past the job's own 31 days, which the +240 h window needs."""
    old_run, new_run, too_old = utc(2026, 11, 18, 0), utc(2026, 12, 24, 0), utc(2026, 10, 1, 0)
    for r in (old_run, new_run, too_old):
        io.write_pairs(_pairs(r, [6]), tmp_path)
    assert aggregate.score_runs([old_run, new_run, too_old], data_dir=tmp_path) == 18   # 3 runs x 2 models x 3 regions
    # put the files and stamps back to the layout of before
    for r in (old_run, new_run, too_old):
        p = io.daily_sums_path(r.date(), tmp_path)
        t = pq.read_table(p)
        pq.write_table(t.drop_columns(["n_close"]), p)
        stamp = io.scored_stamp_path(r, tmp_path)
        v = json.loads(stamp.read_text())
        v.pop("sums")
        io.write_json_atomic(v, stamp)
    s = io.read_daily_sums(old_run.date(), old_run.date(), tmp_path)
    assert len(s) == 6 and s["n_close"].isna().all()
    assert aggregate.stale_runs(new_run, tmp_path) == [old_run, new_run]   # 1 Oct is out of every board's reach
    assert aggregate.score_runs([new_run], data_dir=tmp_path) == 12        # the run asked for and the old one
    s = io.read_daily_sums(old_run.date(), old_run.date(), tmp_path)
    # every forecast is 1.0 off (10 against 9), so all n are within 2
    assert (s.loc[s["region"] == "global", "n_close"] == s.loc[s["region"] == "global", "n"]).all()
    assert aggregate.score_runs([new_run], data_dir=tmp_path) == 0
    assert aggregate.stale_runs(new_run, tmp_path) == []


# --------------------------------------------------------------------------------------------------
# review C2 and F5: demo until a model can be ranked; runs_in_window <= window; demo runs
# --------------------------------------------------------------------------------------------------


def _complete_sums(start: date, now: datetime, models: list[str], run_hour: int = 0) -> pd.DataFrame:
    rows = []
    d = start
    while d <= now.date():
        for m in models:
            for lead in config.MODELS[m].leads_for(run_hour):
                if aggregate.run_time(d, run_hour) + timedelta(hours=lead + config.SCORE_DELAY_H) <= now:
                    rows.append(dict(date=d, run_hour=run_hour, model=m, variable="t2m", region="global",
                                     lead_h=lead, n=10, sum_e=1.0, sum_e2=10.0 + models.index(m),
                                     sum_abs_e=5.0, sum_f=0.0, sum_f2=0.0, sum_o=0.0, sum_o2=0.0, sum_fo=0.0,
                                     n_large_err=0))
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def test_demo_lasts_until_a_model_is_eligible():
    """Archive from 1 Nov, every model complete. Before the fix, 30 Nov to 2 Dec gave ranked boards with
    no ranked model and runs_in_window up to 33 of 30 (the review simulation)."""
    models = json_export.board_models("t2m", 0)
    w = config.WINDOWS[0]
    seen = []
    for day in range(28, 36):
        now = datetime(2026, 11, 1, 12, tzinfo=timezone.utc) + timedelta(days=day)
        b = json_export.build_board(_complete_sums(date(2026, 11, 1), now, models), param="t2m",
                                    region="global", run_hour=0, window=w, now=now, generated_at="x")
        n_ranked = sum(m["ranked"] for m in b["models"])
        assert b["runs_in_window"] <= w.days
        assert b["demo"] or n_ranked > 0          # never a ranked board with nobody ranked
        assert b["ranked"] == (not b["demo"])
        seen.append(b["demo"])
    assert seen[0] and not seen[-1]               # it does switch to ranked


def test_ranking_needs_the_reference_and_three_models():
    """22 Dec 2026: the live dewpoint board (Global, 00 UTC) ranked GFS alone, because GFS was the only model
    with 90 % of its runs; IFS had 28 and AIFS 21 of 30 at +24 h. A full window stays a preview until
    config.MIN_RANKED_MODELS models pass, the reference IFS among them."""
    models = json_export.board_models("t2m", 0)
    w = config.WINDOWS[0]
    now = datetime(2026, 11, 1, 12, tzinfo=timezone.utc) + timedelta(days=36)

    def board(complete: list[str]) -> dict:
        return json_export.build_board(_complete_sums(date(2026, 11, 1), now, complete), param="t2m",
                                       region="global", run_hour=0, window=w, now=now, generated_at="x")

    alone = board(["gfs025"])                                   # the live case: one model passes
    assert alone["demo"] and not alone["ranked"] and not any(m["ranked"] for m in alone["models"])
    assert "fewer than 3 models" in alone["notes"][0] and "IFS 0.25" in alone["notes"][0]
    no_ref = board(["gfs025", "gdps", "geml", "cira_graphcast_gfs"])   # four pass, but not the reference
    assert no_ref["demo"] and not no_ref["ranked"]
    three = board(["ifs025", "gfs025", "gdps"])                 # the reference and two more: ranked
    assert three["ranked"] and not three["demo"]
    assert {m["model"] for m in three["models"] if m["ranked"]} == {"ifs025", "gfs025", "gdps"}


def test_board_names_each_leads_own_window():
    """22 Dec 2026: a 7-day board read "7 days, 6 Dec to 22 Dec", the span over every lead. Each lead's window
    is its own 7 run dates: at +240 h they end 10 days before those at +6 h."""
    w7 = next(w for w in config.WINDOWS if w.days == 7)
    now = datetime(2026, 12, 22, 9, 5, tzinfo=timezone.utc)
    b = json_export.build_board(_complete_sums(date(2026, 11, 20), now, ["ifs025", "gfs025", "gdps"]), param="t2m",
                                region="global", run_hour=0, window=w7, now=now, generated_at="x")
    schema.validate_board(b)
    spans = dict(zip(b["leads"], b["lead_runs"]))
    for lead, (d0, d1) in spans.items():
        assert (date.fromisoformat(d1) - date.fromisoformat(d0)).days == 6, lead
        assert [d0, d1] == [x.isoformat() for x in aggregate.lead_window(0, lead, 7, now)[::6]]
    assert (date.fromisoformat(spans[6][1]) - date.fromisoformat(spans[240][1])).days == 10
    assert b["first_run"] <= spans[240][0] and spans[6][1] <= b["last_run"]
    bad = dict(b, lead_runs=b["lead_runs"][:-1])
    with pytest.raises(schema.SchemaError):
        schema.validate_board(bad)


def test_demo_runs_count_is_the_common_sample():
    """code/review N5: the 'runs' of a model in the demo's common sample is the common sample's count.
    21 Dec 2026: ICON with 1 of IFS's 3 runs (33% < 50%) is not in that sample; it is shown on its
    own run and named in the note, and IFS keeps its 3 runs."""
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    rows = []
    for d, ms in ((date(2026, 12, 17), ["ifs025"]), (date(2026, 12, 18), ["ifs025"]),
                  (date(2026, 12, 19), ["ifs025", "icon"])):
        for m in ms:
            rows.append(dict(date=d, run_hour=12, model=m, variable="t2m", region="global", lead_h=6, n=5,
                             sum_e=0.0, sum_e2=5.0, sum_abs_e=5.0, sum_f=0.0, sum_f2=0.0, sum_o=0.0, sum_o2=0.0,
                             sum_fo=0.0, n_large_err=0))
    b = json_export.build_board(pd.DataFrame(rows), param="t2m", region="global", run_hour=12,
                                window=config.WINDOWS[0], now=now, generated_at="x")
    assert b["demo"]
    runs = {m["model"]: m["runs"][0] for m in b["models"] if m["model"] in ("ifs025", "icon")}
    assert runs == {"ifs025": 3, "icon": 1}
    assert config.MODELS["icon"].name in b["notes"][0] and "shorter record" in b["notes"][0]


def test_demo_common_sample_when_every_model_has_the_same_record():
    """N5 still holds inside the sample: two models with the same 2 runs, one case missing for ICON on a
    date -> both on the same dates, 'runs' 2 each."""
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    rows = []
    for d in (date(2026, 12, 18), date(2026, 12, 19)):
        for m in ("ifs025", "icon"):
            rows.append(dict(date=d, run_hour=12, model=m, variable="t2m", region="global", lead_h=6, n=5,
                             sum_e=0.0, sum_e2=5.0, sum_abs_e=5.0, sum_f=0.0, sum_f2=0.0, sum_o=0.0, sum_o2=0.0,
                             sum_fo=0.0, n_large_err=0))
    b = json_export.build_board(pd.DataFrame(rows), param="t2m", region="global", run_hour=12,
                                window=config.WINDOWS[0], now=now, generated_at="x")
    runs = {m["model"]: m["runs"][0] for m in b["models"] if m["model"] in ("ifs025", "icon")}
    assert runs == {"ifs025": 2, "icon": 2}
    assert "shorter record" not in b["notes"][0]


def test_shared_days_count_days_with_checks():
    """23 Dec 2026: the page's day counts. A shared run date with no station check (n = 0, as on the Greek
    boards) is a run, not a day scored; shared_days counts only days with checks."""
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    rows = []
    for d, n in ((date(2026, 12, 18), 5), (date(2026, 12, 19), 0)):
        for m in ("ifs025", "icon"):
            rows.append(dict(date=d, run_hour=12, model=m, variable="t2m", region="global", lead_h=6, n=n,
                             sum_e=0.0, sum_e2=float(n), sum_abs_e=float(n), sum_f=0.0, sum_f2=0.0, sum_o=0.0,
                             sum_o2=0.0, sum_fo=0.0, n_large_err=0))
    b = json_export.build_board(pd.DataFrame(rows), param="t2m", region="global", run_hour=12,
                                window=config.WINDOWS[0], now=now, generated_at="x")
    schema.validate_board(b)
    assert {m["model"]: m["runs"][0] for m in b["models"] if m["model"] in ("ifs025", "icon")} == {"ifs025": 2, "icon": 2}
    assert b["shared_days"][0] == 1 and len(b["shared_days"]) == len(b["leads"])
    # a model's own count of days scored leaves out the date with no check too (fix check, 23 Dec 2026)
    assert {m["model"]: m["days"][0] for m in b["models"] if m["model"] in ("ifs025", "icon")} == {"ifs025": 1, "icon": 1}


def test_own_days_below_the_line_count_days_with_checks():
    """Fix check P2, 23 Dec 2026: a model below the line on 2 run dates, only one of them with station checks,
    is scored on one day; "days" says 1 where "runs" says 2. The page showed "3 of 7 days" in such a case."""
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    rows = []
    for k in range(7):
        d = date(2026, 12, 13) + timedelta(days=k)
        for m in ("ifs025", "aifs_single", "gfs025") + (("icon",) if k >= 5 else ()):
            n = 5 if k in (0, 2, 4, 6) else 0
            rows.append(dict(date=d, run_hour=0, model=m, variable="mslp", region="greece", lead_h=6, n=n,
                             sum_e=0.0, sum_e2=float(n), sum_abs_e=float(n), sum_f=0.0, sum_f2=0.0, sum_o=0.0,
                             sum_o2=0.0, sum_fo=0.0, n_large_err=0))
    w = config.WindowSpec("7d", 7, False, "7 days")
    b = json_export.build_board(pd.DataFrame(rows), param="mslp", region="greece", run_hour=0, window=w, now=now,
                                generated_at="x")
    schema.validate_board(b)
    icon = next(m for m in b["models"] if m["model"] == "icon")
    i = b["leads"].index(6)
    assert not icon["in_sample"][i] and icon["runs"][i] == 2 and icon["days"][i] == 1
    assert b["shared_days"][i] == 3   # the window at +6 h is 14 to 20 Dec: checks on 15, 17 and 19 Dec


def test_runs_in_window_is_written_with_the_preview_rule_off(monkeypatch):
    """Fix check code/N6, 23 Dec 2026: the page caps day counts by runs_in_window, so the board carries it
    whether or not previews are on."""
    monkeypatch.setattr(config, "DEMO_UNTIL_FULL_WINDOW", False)
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    rows = [dict(date=date(2026, 12, 18), run_hour=12, model="ifs025", variable="t2m", region="global", lead_h=6,
                 n=5, sum_e=0.0, sum_e2=5.0, sum_abs_e=5.0, sum_f=0.0, sum_f2=0.0, sum_o=0.0, sum_o2=0.0,
                 sum_fo=0.0, n_large_err=0)]
    b = json_export.build_board(pd.DataFrame(rows), param="t2m", region="global", run_hour=12,
                                window=config.WINDOWS[0], now=now, generated_at="x")
    schema.validate_board(b)
    assert b["runs_in_window"] == 1 and "demo" not in b


def test_shared_days_on_a_full_board_are_the_common_dates():
    """On a board that is not a preview, "runs" is each model's own count: 30 for a model with every run, while
    the models above the line are scored on the 29 dates they all share. shared_days gives the 29."""
    models = json_export.board_models("t2m", 0)
    now = datetime(2026, 11, 1, 12, tzinfo=timezone.utc) + timedelta(days=35)
    sums = _complete_sums(date(2026, 11, 1), now, models)
    w = config.WINDOWS[0]
    gap = json_export.window_dates(0, w.days, now)[6][3]
    sums = sums.loc[~((sums["model"] == models[1]) & (sums["lead_h"] == 6) & (sums["date"] == gap))]
    b = json_export.build_board(sums, param="t2m", region="global", run_hour=0, window=w, now=now, generated_at="x")
    schema.validate_board(b)
    assert not b["demo"]
    i = b["leads"].index(6)
    runs = {m["model"]: m["runs"][i] for m in b["models"] if m["in_sample"][i]}
    assert runs[models[1]] == w.days - 1 and runs[models[0]] == w.days
    assert b["shared_days"][i] == w.days - 1


def test_runs_in_window_counts_per_lead():
    dates = {6: [date(2026, 12, 1), date(2026, 12, 2)], 240: [date(2026, 11, 22), date(2026, 11, 23)]}
    sums = pd.DataFrame({"lead_h": [6, 6, 240, 240], "n": [1, 1, 1, 1],
                         "date": [date(2026, 12, 1), date(2026, 12, 2), date(2026, 11, 22), date(2026, 11, 23)]})
    assert json_export.runs_in_window(sums, dates) == 2   # was 4: dates of different leads added up


# --------------------------------------------------------------------------------------------------
# review N1: placeholder corrections with T = Td = 273.15 K and nothing else
# --------------------------------------------------------------------------------------------------

BASE = [("blockNumber", 30), ("stationNumber", 252), ("stationType", 1), ("year", 2026), ("month", 12),
        ("day", 19), ("hour", 12), ("minute", 0), ("latitude", 58.4), ("longitude", 112.7)]


def test_placeholder_t_td_is_dropped():
    p = s.parse_subset(BASE + [("airTemperature", 273.15), ("dewpointTemperature", 273.15)])
    assert p["values"]["t2m"] is None and p["values"]["td2m"] is None
    # a real 0.0 / 0.0 report with wind or pressure is kept (45 such subsets on 19 to 20 Dec)
    q = s.parse_subset(BASE + [("airTemperature", 273.15), ("dewpointTemperature", 273.15), ("windSpeed", 3.6)])
    assert q["values"]["t2m"] == 0.0 and q["values"]["td2m"] == 0.0


def test_placeholder_correction_never_replaces_the_original():
    """Mamakan 30252, 19 Dec 12 UTC: original -28.4 / -30.8 degC, two corrections with only T = Td = 0."""
    t = utc(2026, 12, 19, 12)
    orig = s.parse_subset(BASE + [("airTemperature", 244.75), ("dewpointTemperature", 242.35),
                                  ("pressureReducedToMeanSeaLevel", 102700.0)])
    corr = s.parse_subset(BASE + [("airTemperature", 273.15), ("dewpointTemperature", 273.15)])
    reps = [s.SubsetReport(**orig, update_seq=0, message_hash="0" * 16, order=(1, 0, 1)),
            s.SubsetReport(**corr, update_seq=1, message_hash="1" * 16, order=(2, 0, 1)),
            s.SubsetReport(**corr, update_seq=2, message_hash="2" * 16, order=(2, 1, 1))]
    df = s.reports_to_obs(reps).set_index("variable")
    assert df.at["t2m", "value"] == pytest.approx(-28.4) and df.at["td2m", "value"] == pytest.approx(-30.8)
    assert df.at["t2m", "flags"] == 0
    assert s.placeholder_hashes(reps) == {"1" * 16, "2" * 16}


# --------------------------------------------------------------------------------------------------
# review N2: dewpoint with an impossible observed relative humidity
# --------------------------------------------------------------------------------------------------


def test_relative_humidity_known_answer():
    # e(20) = 6.112 exp(352.4 / 263.12) = 6.112 x 3.81653 = 23.327 hPa
    # e(-20) = 6.112 exp(-352.4 / 223.12) = 6.112 x 0.206095 = 1.25965 hPa; RH = 5.400 %
    assert qc.relative_humidity_pct(np.array([20.0]), np.array([-20.0]))[0] == pytest.approx(5.400, abs=0.005)


def test_too_dry_flags_td_only():
    """Kolding 06108: T 5.9, Td -53.9 degC gives RH 0.44 %, rejected. Catalina KAVX in offshore flow,
    T 21, Td -14 degC gives RH 8.4 %: kept (KLAX, KNTD and KCRQ were dry too that day)."""
    rows, orows = [], []
    for stn, t, td in (("S:10001", 5.9, -53.9), ("S:10002", 21.0, -14.0)):
        for var, o in (("t2m", t), ("td2m", td)):
            orows.append({"station": stn, "time": VT, "value": o, "variable": var})
            for m in (A, B):
                rows.append({"model": m, "run": DAY1, "lead": LEAD, "station": stn, "variable": var, "value": o})
    p = pairs_of(fc_frame(rows), obs_frame(orows))
    bad = p.loc[(p["qc_flag"] & QCF["range"]) != 0, ["station_id", "variable"]].drop_duplicates()
    assert bad.values.tolist() == [["S:10001", "td2m"]]


# --------------------------------------------------------------------------------------------------
# review C4: availability counts a linked METAR's reports for its SYNOP station
# --------------------------------------------------------------------------------------------------


def test_availability_uses_linked_metar():
    start, end = utc(2026, 11, 1), utc(2026, 11, 11)   # 10 days, 40 synoptic times
    slots = qc.synoptic_slots(start, end)
    rows = [{"station": "S:16716", "time": t, "value": 1.0} for t in slots if t.hour in (0, 12)]
    rows += [{"station": "S:16999", "time": t, "value": 1.0} for t in slots]  # SYNOP feed held at every slot
    rows += [{"station": "M:LGAV", "time": t, "value": 1.0, "source": "METAR",
              "source_detail": "awc_metar_cache"} for t in slots]
    obs = obs_frame(rows)
    assert ["S:16716", "t2m"] in qc.unavailable(obs, start, end).values.tolist()          # SYNOP alone: 50 %
    assert not len(qc.unavailable(obs, start, end, links={"M:LGAV": "S:16716"}))


# --------------------------------------------------------------------------------------------------
# review N3 and F4, review C3: station heights and WIGOS twins
# --------------------------------------------------------------------------------------------------


def test_clean_height_and_feet():
    assert st.clean_height(9999) is None and st.clean_height(float("nan")) is None
    assert st.clean_height(-388.0) == -388.0
    # KEOD: 593 ft = 593 x 0.3048 = 180.7 m, DEM 177 m -> converted
    assert st.feet_to_m_if_feet(593.0, 177.0) == (180.7, True)
    # KC24: 8680 ft = 2645.7 m, DEM 2637 m -> converted
    assert st.feet_to_m_if_feet(8680.0, 2637.0) == (2645.7, True)
    # KDEN 1656 m, DEM 1645 m: a metre value, left alone
    assert st.feet_to_m_if_feet(1656.0, 1645.0) == (1656.0, False)
    # Rome Urbe LIQI-like case: 2138 m against a DEM of 1666 m; as feet 651.7 m: no match, left alone
    assert st.feet_to_m_if_feet(2138.0, 1666.0) == (2138.0, False)
    assert st.feet_to_m_if_feet(593.0, None) == (593.0, False)
    # Vestmannaeyjar 04048: 118 m, its rounded position is in the sea (DEM 0 m); 118 ft = 36.0 m would
    # match a loose tolerance, but a DEM under 30 m is never used
    assert st.feet_to_m_if_feet(118.0, 0.0) == (118.0, False)


def _synop(rows):
    return pd.DataFrame(rows, columns=["station_id", "wmo_id", "wigos_id", "name", "lat", "lon", "elev_m",
                                       "station_type", "last_seen"])


def _awc(icao, wmo, lat, lon, elev, country="US"):
    return {"icaoId": icao, "wmoId": wmo, "site": icao, "lat": lat, "lon": lon, "elev": elev,
            "country": country, "siteType": ["METAR"]}


def test_catalogue_heights_and_twins():
    t = pd.Timestamp("2026-12-19 12:00", tz="UTC")
    syn = _synop([
        ("S:13272", "13272", None, "BEOGRAD", 44.8184, 20.3091, None, "manned", t),     # no SYNOP height
        ("S:80342", "80342", None, "PASTO", 1.3964, -77.2911, 9999.0, "manned", t),    # missing code
        ("S:40180", "40180", None, "BEN-GURION", 32.0, 34.8833, 41.0, "manned", t),
        ("S:0-376-0-180", None, "0-376-0-180", "Lod", 32.005, 34.8833, 41.0, "automatic", t),     # 0.56 km
        ("S:40183", "40183", None, "JERUSALEM", 31.7700, 35.2200, 810.0, "manned", t),
        ("S:0-376-0-551", None, "0-376-0-551", "Givat Ram", 31.7700, 35.1930, 770.0, "automatic", t),  # 2.6 km
    ])
    recs = [_awc("LYBE", "13272", 44.8184, 20.3091, 93.0, "RS"), _awc("KEOD", None, 36.5682, -87.4808, 593.0)]
    cat, rep = st.build_catalogue(syn, recs, dem={"M:KEOD": 177.0})
    schema.validate_frame(cat, schema.STATIONS)
    row = cat.set_index("station_id")
    assert row.at["S:13272", "elev_m"] == 93.0 and row.at["S:13272", "source"].endswith(";elev_from_awc")
    assert pd.isna(row.at["S:80342", "elev_m"])
    assert row.at["M:KEOD", "elev_m"] == pytest.approx(180.7) and row.at["M:KEOD", "source"].endswith("elev_feet_to_m")
    assert "S:0-376-0-180" not in row.index and "S:0-376-0-551" in row.index
    assert rep["wigos_twins"] == ["S:0-376-0-180"]


# --------------------------------------------------------------------------------------------------
# review C5: AIGFS lists NOMADS only for runs it still needs, and not every pass
# --------------------------------------------------------------------------------------------------


def test_aigfs_stored_runs_are_never_listed(tmp_path):
    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=30)
    f = aigfs.make_fetcher("aigfs", session=FakeSession({}), data_dir=tmp_path)
    day = since.replace(hour=0, minute=0, second=0, microsecond=0)
    while day <= now:
        for h in f.spec.scored_cycles():
            run = day.replace(hour=h)
            if run >= since and run + timedelta(hours=f.spec.delay_h[0]) <= now:
                p = io.fc_path("aigfs", run, tmp_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"")
        day += timedelta(days=1)
    f.available_runs(since)
    assert f.session.calls == []          # nothing to list: not even the prod root


def test_aigfs_waiting_run_listed_once_per_interval(tmp_path):
    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=30)
    days = sorted({(now - timedelta(days=k)).strftime("%Y%m%d") for k in range(3)})
    root = "".join(f'<A HREF="aigfs.{d}/">aigfs.{d}/</A>\n' for d in days).encode()
    sess = FakeSession({f"{aigfs.NOMADS_PROD}/": root})   # run listings are 404: runs stay "waiting"
    aigfs.make_fetcher("aigfs", session=sess, data_dir=tmp_path).available_runs(since)
    first = len(sess.calls)
    assert first >= 1
    aigfs.make_fetcher("aigfs", session=sess, data_dir=tmp_path).available_runs(since)   # a new pass
    assert len(sess.calls) == first        # within LIST_MIN_INTERVAL: no new requests


def test_demo_sample_keeps_a_model_a_few_days_short():
    """21 Dec 2026, the server's t2m board at +72 h: IFS 26 days, GFS 29, AIFS 20, ICON 2. At 0.9 of the best,
    IFS (the reference) was put apart. At 0.5 (Stelios, option A) IFS and AIFS share the group, ICON does not.
    Known answer: the group's dates are AIFS's 20, every model in it shows 20 runs; ICON shows its own 2."""
    now = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    days = [date(2026, 11, 20) + timedelta(days=k) for k in range(29)]
    have = {"gfs025": days, "ifs025": days[3:], "aifs_single": days[9:], "icon": days[-5:-3]}
    rows = []
    for m, ds in have.items():
        for d in ds:
            rows.append(dict(date=d, run_hour=0, model=m, variable="t2m", region="global", lead_h=72, n=5,
                             sum_e=0.0, sum_e2=5.0, sum_abs_e=5.0, sum_f=0.0, sum_f2=0.0, sum_o=0.0, sum_o2=0.0,
                             sum_fo=0.0, n_large_err=0))
    s = pd.DataFrame(rows)
    assert rank.demo_sample_at_lead(s, days, list(have)) == {"gfs025", "ifs025", "aifs_single"}
    b = json_export.build_board(s, param="t2m", region="global", run_hour=0, window=config.WINDOWS[0],
                                now=now, generated_at="x")
    assert b["demo"]
    i = b["leads"].index(72)
    runs = {m["model"]: m["runs"][i] for m in b["models"] if m["model"] in have}
    assert runs == {"gfs025": 20, "ifs025": 20, "aifs_single": 20, "icon": 2}
    flags = {m["model"]: m["in_sample"][i] for m in b["models"] if m["model"] in have}
    assert flags == {"gfs025": True, "ifs025": True, "aifs_single": True, "icon": False}
    assert not any(m["in_sample"][b["leads"].index(24)] for m in b["models"])  # no rows at +24 h
    note = b["notes"][0]
    assert config.MODELS["icon"].name in note and config.MODELS["ifs025"].name not in note
    assert config.MODELS["aifs_single"].name not in note
