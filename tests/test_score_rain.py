"""24 h rain scoring (mlb.score.rain) and rain boards (mlb.export.rain_board), with answers worked out by hand.

The example: ten stations, every window the same totals OBS (mm). IFS forecasts them exactly, GFS half of
them, AIFS 1.5 mm more. At 1 mm (6 events in 10):
  IFS  a 6, b 0, c 0: a_r = 6 x 6 / 10 = 3.6, ETS = (6 - 3.6) / (6 - 3.6) = 1
  GFS  forecasts 0.5 at station 9 (observed 1.0): a 5, b 0, c 1: a_r = 5 x 6 / 10 = 3, ETS = 2 / 3, FBI 5 / 6
  AIFS every station at 1.5 mm or more: a 6, b 4, c 0: a_r = 10 x 6 / 10 = 6, ETS = 0, FBI 10 / 6
At 10 mm (3 events): IFS 1; GFS hits only the 60 mm (30 forecast): a 1, c 2, a_r = 0.3, ETS = 0.7 / 2.7;
AIFS 1. ETS keeps its value when every count is multiplied by the same number, so days and leads summed
give the same scores.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mlb import config, io, schema
from mlb.export import rain_board
from mlb.fc import rain as fc_rain
from mlb.score import rain as srain
from tests.test_score_known import stations_frame

OBS = [0.0, 0.5, 2.0, 12.0, 60.0, 0.0, 3.0, 0.0, 15.0, 1.0]
IDS = [f"S:{10000 + i}" for i in range(10)] + ["S:10010", "S:10011"]   # the last two fail checks
FORECAST = {"ifs025": lambda o: o, "gfs025": lambda o: 0.5 * o, "aifs_single": lambda o: o + 1.5}
RUNS = [datetime(2026, 12, d, 0, tzinfo=timezone.utc) for d in range(1, 14)]
NOW = datetime(2026, 12, 23, 9, tzinfo=timezone.utc)
#: Every lead of a 5-day window inside the 13 runs: +30 h holds 9 to 13 Dec, +222 h 1 to 5 Dec.
BOARD_NOW = datetime(2026, 12, 14, 9, tzinfo=timezone.utc)


def _obs_rows(sid: str, end: datetime, period: float, values: list[float]) -> list[dict]:
    k = int(24 // period)
    return [{"station_id": sid, "obs_time": end - timedelta(hours=period * i), "variable": "precip",
             "value": float(v), "period_h": period, "source": "SYNOP", "source_detail": "dwd_synop_bufr",
             "flags": 0, "message_hash": f"{abs(hash((sid, end, period, i))):016x}"}
            for i, v in zip(range(k), values)]


def _write_case(data_dir) -> None:
    st = stations_frame(ids=IDS, europe=[True] * 6 + [False] * 6, greece=[True] * 3 + [False] * 9)
    io.write_stations(st, data_dir)
    ends = sorted({r + timedelta(hours=lead) for r in RUNS for lead in config.rain_leads(0)})
    rows = []
    for end in ends:
        for sid, v in zip(IDS, OBS):
            rows += _obs_rows(sid, end, 24.0, [v])
        rows += _obs_rows("S:10010", end, 24.0, [1469.9])                  # gross
        rows += _obs_rows("S:10011", end, 24.0, [0.0])                     # inconsistent with its 12 h totals
        rows += _obs_rows("S:10011", end, 12.0, [1.0, 2.0])
    io.write_obs(schema.validate_frame(pd.DataFrame(rows), schema.OBS), data_dir)
    truth = dict(zip(IDS, OBS + [1469.9, 0.0]))
    for model, f in FORECAST.items():
        for run in RUNS:
            out = []
            for lead in config.model_rain_leads(model, 0):
                for sid in IDS:
                    out.append({"model": model, "model_version": None, "run_init": run, "lead_h": lead,
                                "valid_time": run + timedelta(hours=lead), "station_id": sid, "variable": "precip",
                                "value": f(truth[sid]), "accum_h": 24.0, "cell_lat": 40.0, "cell_lon": 20.0,
                                "cell_elev_m": None, "source_url": "https://example.invalid/r", "retrieved_at": run})
            fc_rain.write_rain(schema.validate_frame(pd.DataFrame(out), schema.FC), data_dir)


@pytest.fixture
def scored(data_dir):
    _write_case(data_dir)
    n = srain.rain_score_runs(now=NOW, data_dir=data_dir)
    return data_dir, n


def test_scores_known_answer():
    assert srain.ets(6, 0, 0, 10) == pytest.approx(1.0)
    assert srain.ets(5, 0, 1, 10) == pytest.approx(2 / 3)
    assert srain.ets(6, 4, 0, 10) == pytest.approx(0.0)
    assert srain.ets(1, 0, 2, 10) == pytest.approx(0.7 / 2.7)
    assert srain.frequency_bias(5, 0, 1) == pytest.approx(5 / 6)
    # SEDI with H = 10 / 15 and F = 5 / 85, from its formula
    h, f = 10 / 15, 5 / 85
    want = (np.log(f) - np.log(h) - np.log(1 - f) + np.log(1 - h)) / (np.log(f) + np.log(h) + np.log(1 - f) + np.log(1 - h))
    assert srain.sedi(10, 5, 5, 100) == pytest.approx(want)
    assert np.isnan(srain.sedi(6, 0, 0, 10))                     # F = 0: undefined
    assert np.isnan(srain.ets(0, 0, 0, 0))


def test_truth_prefers_24h_never_mixes_and_flags():
    end = datetime(2026, 12, 20, 6, tzinfo=timezone.utc)
    rows = (_obs_rows("S:1", end, 24.0, [5.0]) + _obs_rows("S:1", end, 12.0, [2.0, 3.0])       # agree: 24 h used
            + _obs_rows("S:2", end, 6.0, [1.0, 1.0, 1.0, 1.0])                                # four 6 h parts
            + _obs_rows("S:3", end, 12.0, [4.0]) + _obs_rows("S:3", end - timedelta(hours=12), 6.0, [1.0, 1.0])  # mixed
            + _obs_rows("S:4", end, 24.0, [0.0]) + _obs_rows("S:4", end, 12.0, [0.0, 3.0])       # 3 mm apart
            + _obs_rows("S:5", end, 24.0, [1469.9]))
    obs = pd.DataFrame(rows)[["station_id", "obs_time", "period_h", "value"]]
    t = srain.rain_truth(obs, [end]).set_index("station_id")
    assert t.loc["S:1", ["obs", "truth", "qc"]].tolist() == [5.0, "24h", 0]
    assert t.loc["S:2", ["obs", "truth", "qc"]].tolist() == [4.0, "4x6h", 0]
    assert "S:3" not in t.index                                   # a 12 h and two 6 h totals are never mixed
    assert t.loc["S:4", "qc"] == srain.RAIN_QC["inconsistent"]
    assert t.loc["S:5", "qc"] == srain.RAIN_QC["gross"]


def _rain_file(data_dir, model: str, run: datetime, lead: int, values: dict[str, float]) -> None:
    rows = [{"model": model, "model_version": None, "run_init": run, "lead_h": lead,
             "valid_time": run + timedelta(hours=lead), "station_id": sid, "variable": "precip", "value": v,
             "accum_h": 24.0, "cell_lat": 40.0, "cell_lon": 20.0, "cell_elev_m": None,
             "source_url": "https://example.invalid/r", "retrieved_at": run} for sid, v in values.items()]
    fc_rain.write_rain(schema.validate_frame(pd.DataFrame(rows), schema.FC), data_dir)


def test_unsupported_needs_a_neighbour_or_a_model(data_dir):
    end = pd.Timestamp("2026-12-20 06:00Z")
    st = pd.DataFrame({"station_id": ["S:00001", "S:00002", "S:00003"], "lat": [39.6, 39.9, 39.6], "lon": [66.9, 67.3, 60.0],
                       "is_europe": False, "is_greece": False})
    truth = pd.DataFrame({"station_id": ["S:00001", "S:00002", "S:00003"], "valid_time": end, "obs": [690.0, 0.2, 150.0],
                          "truth": "2x12h", "qc": np.int8(0)})
    truth["nb_max"] = srain._neighbour_max(truth, st)
    assert truth["nb_max"].tolist()[:1] == [0.2] and np.isnan(truth["nb_max"][2])   # S:3 is 600 km away
    run = datetime(2026, 12, 19, 0, tzinfo=timezone.utc)                         # +30 h ends at the window's end
    assert srain.reference_runs(end) == [(run, 30), (datetime(2026, 12, 18, 12, tzinfo=timezone.utc), 42)]
    _rain_file(data_dir, "ifs025", run, 30, {"S:00001": 1.0, "S:00002": 0.0, "S:00003": 10.0})
    _rain_file(data_dir, "gfs025", run, 30, {"S:00001": 2.0, "S:00002": 0.0, "S:00003": 16.0})
    q = srain.support_check(truth, data_dir).set_index("station_id")["qc"]
    assert q["S:00001"] == srain.RAIN_QC["unsupported"]               # 690 mm: neighbour 0.2 mm, wettest model 2 mm
    assert q["S:00002"] == 0
    assert q["S:00003"] == 0                                          # 150 mm: one model gives 16 mm, over a tenth


def test_support_is_one_decision_for_every_run(data_dir):
    """Ponza's case: judged per run, a total was kept where that run came near it and left out elsewhere.
    Now the newest forecasts decide, the same for every run."""
    end = datetime(2026, 12, 21, 6, tzinfo=timezone.utc)
    truth = pd.DataFrame({"station_id": ["S:00001", "S:00002", "S:00003"], "valid_time": pd.Timestamp(end),
                          "obs": [258.0, 150.0, 5.0], "truth": "2x12h", "qc": np.int8(0), "nb_max": np.nan})
    newest = {(datetime(2026, 12, 20, 0, tzinfo=timezone.utc), 30, "ifs025"): {"S:00001": 10.0, "S:00002": 20.0, "S:00003": 5.0},
              (datetime(2026, 12, 19, 12, tzinfo=timezone.utc), 42, "gfs025"): {"S:00001": 20.0, "S:00002": 0.0, "S:00003": 5.0}}
    older = datetime(2026, 12, 17, 0, tzinfo=timezone.utc)                     # +102 h: near S:1, dry at S:2
    for (run, lead, model), v in newest.items():
        _rain_file(data_dir, model, run, lead, v)
    _rain_file(data_dir, "ifs025", older, 102, {"S:00001": 38.0, "S:00002": 0.0, "S:00003": 5.0})
    t = srain.support_check(truth, data_dir)
    assert t.set_index("station_id")["qc"].tolist() == [srain.RAIN_QC["unsupported"], 0, 0]
    st = stations_frame(ids=["S:00001", "S:00002", "S:00003"])
    for run, lead in [(older, 102), (datetime(2026, 12, 20, 0, tzinfo=timezone.utc), 30)]:
        fc = io.read_frame(fc_rain.rain_path("ifs025", run, data_dir), schema.FC)
        p = srain.build_rain_pairs(fc, t, st).set_index("station_id")["qc"]
        assert p["S:00001"] == srain.RAIN_QC["unsupported"] and p["S:00002"] == 0, (run, p.to_dict())


def test_rain_score_end_to_end(scored):
    data_dir, n = scored
    pairs = pd.read_parquet(srain.pairs_rain_path(RUNS[0], data_dir))
    assert n > 0 and len(pairs) == 3 * 12 * len(config.rain_leads(0))
    assert set(pairs.loc[pairs["qc"] == 0, "station_id"]) == set(IDS[:10])
    sums = srain.read_rain_sums(RUNS[0].date(), RUNS[-1].date(), data_dir)
    g = sums.loc[(sums["region"] == "global") & (sums["threshold_mm"] == 1.0) & (sums["lead_h"] == 30)
                 & (sums["date"] == RUNS[0].date())].set_index("model")
    assert g.loc["ifs025", ["n", "hits", "false_alarms", "misses"]].tolist() == [10, 6, 0, 0]
    assert g.loc["gfs025", ["n", "hits", "false_alarms", "misses"]].tolist() == [10, 5, 0, 1]
    assert g.loc["aifs_single", ["n", "hits", "false_alarms", "misses"]].tolist() == [10, 6, 4, 0]
    assert g.loc["ifs025", ["rej_gross", "rej_inconsistent", "rej_unsupported"]].tolist() == [1, 1, 0]
    e = sums.loc[(sums["region"] == "europe") & (sums["threshold_mm"] == 1.0) & (sums["lead_h"] == 30)
                 & (sums["date"] == RUNS[0].date())]
    assert (e["n"] == 6).all()
    # a second pass with nothing new writes nothing
    assert srain.rain_score_runs(now=NOW, data_dir=data_dir) == 0


def test_rain_board_ranks_on_ets(scored, monkeypatch):
    data_dir, _ = scored
    sums = srain.read_rain_sums(RUNS[0].date(), RUNS[-1].date(), data_dir)
    w = config.WindowSpec("5d", 5, True, "5 days")
    # 5 days are too few for the groups of the simple view (config.GROUP_MIN_DAYS); lowered here to test the groups
    few = rain_board.build_rain_board(sums, region="global", run_hour=0, window=w, now=BOARD_NOW, generated_at="x")
    assert {g for x in few["models"] for k in ("ets1_group", "ets10_group") for g in x[k]} == {None}
    monkeypatch.setattr(config, "GROUP_MIN_DAYS", 5)
    b = rain_board.build_rain_board(sums, region="global", run_hour=0, window=w, now=BOARD_NOW, generated_at="x")
    schema.validate_rain_board(b)
    assert not b["demo"] and b["ranked"]
    m = {x["model"]: x for x in b["models"]}
    i = b["leads"].index(222)
    assert b["runs_in_window"] == 5 and b["lead_runs"][i] == ["2026-12-01", "2026-12-05"]
    assert b["shared_days"][i] == 5
    assert all(x["days"][i] == 5 for x in b["models"] if x["runs"][i])   # own dates with a total, 23 Dec 2026
    assert b["cases"][i] == 5 * 10 and b["events"]["1"][i] == 5 * 6 and b["events"]["10"][i] == 5 * 3
    assert m["ifs025"]["ets1"][i] == pytest.approx(1.0)
    assert m["gfs025"]["ets1"][i] == pytest.approx(2 / 3, abs=1e-3)
    assert m["aifs_single"]["ets1"][i] == pytest.approx(0.0, abs=1e-3)
    assert m["gfs025"]["ets10"][i] == pytest.approx(0.7 / 2.7, abs=1e-3)
    assert m["gfs025"]["fbi1"][i] == pytest.approx(5 / 6, abs=0.01)
    assert m["gfs025"]["ets_diff"][i] == pytest.approx(2 / 3 - 1, abs=1e-3)
    # the plain shares of the simple view (24 Dec 2026), from the counts of test_rain_score_end_to_end: per run 10
    # station days, 6 with rain. IFS right on all; GFS misses one; AIFS says rain on 4 dry ones.
    assert [m[k]["caught1"][i] for k in ("ifs025", "gfs025", "aifs_single")] == [1.0, 0.83, 1.0]
    assert [m[k]["false1"][i] for k in ("ifs025", "gfs025", "aifs_single")] == [0.0, 0.0, 0.4]
    assert m["gfs025"]["caught10"][i] == 0.33 and m["gfs025"]["false10"][i] == 0.0    # 1 of 3 totals of 10 mm
    assert m["icon"]["false1"][i] is None and m["icon"]["caught1"][i] is None
    # the groups with no clear difference, by ETS: the same difference every day, so three groups at 1 mm; at 10 mm
    # AIFS forecasts the same 3 totals as IFS and no other, and GFS 1 of 3
    assert [m[k]["ets1_group"][i] for k in ("ifs025", "gfs025", "aifs_single", "icon")] == [1, 2, 3, None]
    assert [m[k]["ets10_group"][i] for k in ("ifs025", "gfs025", "aifs_single", "icon")] == [1, 2, 1, None]
    assert [m[k]["ets10"][i] for k in ("ifs025", "aifs_single")] == [1.0, 1.0]
    # a 3-day sample is under the limit
    b3 = rain_board.build_rain_board(sums, region="global", run_hour=0, window=config.WindowSpec("3d", 3, True, "3 days"),
                                     now=BOARD_NOW, generated_at="x")
    assert b3["shared_days"][i] == 3 and {x["ets1_group"][i] for x in b3["models"]} == {None}
    assert [m[k]["rank"][i] for k in ("ifs025", "gfs025", "aifs_single")] == ["1", "2", "3"]
    assert m["icon"]["ranked"] is False and m["icon"]["ets1"][i] is None
    assert b["qc_rejected"] == {"gross": 9 * 5, "inconsistent": 9 * 5, "unsupported": 0}
    assert b["mean_obs"][i] == pytest.approx(np.mean(OBS), abs=0.01)


def test_rain_board_is_a_demo_until_the_window_is_full(scored):
    data_dir, _ = scored
    sums = srain.read_rain_sums(RUNS[0].date(), RUNS[-1].date(), data_dir)
    w = config.WINDOWS[0]                                         # 30 days: 13 runs only
    b = rain_board.build_rain_board(sums, region="global", run_hour=0, window=w, now=NOW, generated_at="x")
    schema.validate_rain_board(b)
    assert b["demo"] and not b["ranked"] and all(r is None for x in b["models"] for r in x["rank"])
    assert "Demo, not ranked" in b["notes"][0]


def test_sample_cases_for_the_journal(scored):
    data_dir, _ = scored
    pairs = pd.read_parquet(srain.pairs_rain_path(RUNS[0], data_dir))
    a = srain.sample_cases(pairs, seed=2026120100)
    b = srain.sample_cases(pairs, seed=2026120100)
    pd.testing.assert_frame_equal(a, b)                                  # seeded: the same cases each time
    assert a["kind"].tolist() == (["random"] * 3 + ["wettest obs", "wettest forecast"]
                                  + ["left out, gross", "left out, inconsistent"])
    wet = a.loc[a["kind"] == "wettest obs"].iloc[0]
    assert wet["station_id"] == "S:10004" and wet["obs"] == 60.0 and wet["ifs025"] == 60.0
    assert wet["gfs025"] == 30.0 and wet["aifs_single"] == 61.5
    assert (a.loc[a["kind"] == "random", "qc"] == 0).all()
    assert a.loc[a["kind"].str.startswith("left out"), "station_id"].tolist() == ["S:10010", "S:10011"]
    assert srain.sample_cases(pairs.iloc[:0]).empty


def test_code_value_fails_gross_and_supports_nobody():
    end = datetime(2026, 12, 22, 6, tzinfo=timezone.utc)
    rows = (_obs_rows("S:06104", end, 24.0, [999.9]) + _obs_rows("S:06070", end, 24.0, [999.9])
            + _obs_rows("S:06060", end, 24.0, [1.7]))
    obs = pd.DataFrame(rows)[["station_id", "obs_time", "period_h", "value"]]
    st = pd.DataFrame({"station_id": ["S:06104", "S:06070", "S:06060"], "lat": [55.74, 56.31, 56.30],
                       "lon": [9.17, 10.63, 9.12], "is_europe": True, "is_greece": False})   # 108 and 62 km apart
    t = srain.rain_truth(obs, [end], st).set_index("station_id")
    assert t.loc["S:06104", "qc"] == srain.RAIN_QC["gross"] and t.loc["S:06070", "qc"] == srain.RAIN_QC["gross"]
    assert t.loc["S:06060", "qc"] == 0
    assert t.loc["S:06104", "nb_max"] == pytest.approx(1.7)      # the other 999.9 is not a neighbour
    near = srain.rain_truth(pd.DataFrame(_obs_rows("S:1", end, 24.0, [999.8]))[obs.columns], [end])
    assert near["qc"].tolist() == [0]                             # only the code value itself


def test_a_24h_total_may_not_be_below_its_own_shorter_totals():
    end = datetime(2026, 12, 20, 6, tzinfo=timezone.utc)
    rows = (_obs_rows("S:13457", end, 24.0, [0.0]) + _obs_rows("S:13457", end, 12.0, [17.0])      # Tivat, 20 Dec
            + _obs_rows("S:13457", end - timedelta(hours=18), 6.0, [3.0])
            + _obs_rows("S:12756", end, 24.0, [14.8]) + _obs_rows("S:12756", end, 1.0, [0.5] * 12 + [0.75] * 12)
            + _obs_rows("S:3", end, 24.0, [5.0]) + _obs_rows("S:3", end - timedelta(hours=6), 6.0, [6.9])
            + _obs_rows("S:4", end, 24.0, [5.0]) + _obs_rows("S:4", end - timedelta(hours=6), 6.0, [7.1])
            + _obs_rows("S:5", end, 24.0, [40.0]) + _obs_rows("S:5", end, 3.0, [6.0] * 8))
    obs = pd.DataFrame(rows)[["station_id", "obs_time", "period_h", "value"]]
    qc = srain.rain_truth(obs, [end]).set_index("station_id")["qc"]
    inc = srain.RAIN_QC["inconsistent"]
    assert qc["S:13457"] == inc                    # 0.0 mm against 17.0 mm in the 12 h before
    assert qc["S:12756"] == 0                      # 24 hourly totals sum to 15.0 mm, within 2 mm of 14.8
    assert qc["S:3"] == 0 and qc["S:4"] == inc     # a 6 h total 1.9 mm, then 2.1 mm, above the 24 h total
    assert qc["S:5"] == 0                          # eight 3 h totals sum to 48 mm: 8 mm over, inside 25 %


def test_rain_qc_version_change_redoes_every_run(scored, monkeypatch):
    data_dir, _ = scored
    path = srain.pairs_rain_path(RUNS[0], data_dir)
    assert srain._stored_qc(path) == config.RAIN_QC_VERSION
    assert srain.rain_score_runs(now=NOW, data_dir=data_dir) == 0
    monkeypatch.setattr(config, "RAIN_QC_VERSION", "a later version")
    assert srain.rain_score_runs(now=NOW, data_dir=data_dir) > 0
    assert srain._stored_qc(path) == "a later version"
    sums = srain.read_rain_sums(RUNS[0].date(), RUNS[-1].date(), data_dir)
    assert set(srain.REJ_COLS) <= set(sums.columns)


def test_sums_written_before_a_check_existed_read_as_zero(data_dir):
    s = srain._with_rej(pd.DataFrame({"n": [3], "rej_gross": [1]}))
    assert s[list(srain.REJ_COLS)].iloc[0].tolist() == [1, 0, 0]


def test_a_thin_window_is_left_out_and_not_redone_every_pass(scored):
    data_dir, _ = scored
    # one more window, before the others, with a single station: like late reports from before the archive
    thin_end = RUNS[0] + timedelta(hours=6)                              # 1 Dec 06Z: no run reaches it
    early = RUNS[0] - timedelta(days=2)                                 # a run whose +54 h window is 1 Dec 06Z
    io.write_obs(schema.validate_frame(pd.DataFrame(_obs_rows("S:10003", thin_end, 24.0, [12.0])), schema.OBS),
                 data_dir)
    out = []
    for lead in config.model_rain_leads("ifs025", 0):
        for sid in IDS:
            out.append({"model": "ifs025", "model_version": None, "run_init": early, "lead_h": lead,
                        "valid_time": early + timedelta(hours=lead), "station_id": sid, "variable": "precip",
                        "value": 12.0, "accum_h": 24.0, "cell_lat": 40.0, "cell_lon": 20.0, "cell_elev_m": None,
                        "source_url": "https://example.invalid/r", "retrieved_at": early})
    fc_rain.write_rain(schema.validate_frame(pd.DataFrame(out), schema.FC), data_dir)
    t = srain.rain_truth(srain.read_precip_obs(thin_end - timedelta(hours=24), RUNS[-1] + timedelta(days=10), data_dir),
                         [thin_end, RUNS[0] + timedelta(hours=30)])
    assert srain.held_windows(t) == {pd.Timestamp(RUNS[0] + timedelta(hours=30))}   # 1 of 12 stations: not held
    assert srain.rain_score_runs(now=NOW, data_dir=data_dir) > 0
    p = pd.read_parquet(srain.pairs_rain_path(early, data_dir))
    assert pd.Timestamp(thin_end) not in set(pd.to_datetime(p["valid_time"], utc=True))
    assert 54 in srain._considered_leads(srain.pairs_rain_path(early, data_dir))
    assert srain.rain_score_runs(now=NOW, data_dir=data_dir) == 0       # the thin window does not loop


def test_recent_ends_are_closed_windows():
    now = datetime(2026, 12, 23, 7, 30, tzinfo=timezone.utc)
    assert srain.recent_ends(now, 2) == [datetime(2026, 12, 22, 6, tzinfo=timezone.utc),
                                         datetime(2026, 12, 21, 6, tzinfo=timezone.utc)]
    assert srain.recent_ends(now + timedelta(minutes=30), 1) == [datetime(2026, 12, 23, 6, tzinfo=timezone.utc)]


def test_a_run_left_with_no_cases_keeps_no_old_counts(tmp_path):
    run = datetime(2026, 12, 1, 0, tzinfo=timezone.utc)
    row = {"date": run.date(), "run_hour": 0, "model": "ifs025", "region": "global", "lead_h": 30,
           "threshold_mm": 1.0, "n": 7, "hits": 1, "false_alarms": 0, "misses": 0, "sum_f": 7.0, "sum_o": 7.0,
           "rej_gross": 0, "rej_inconsistent": 0, "rej_unsupported": 0}
    srain.write_rain_sums(pd.DataFrame([row]), run, tmp_path)
    srain.write_rain_sums(pd.DataFrame([{**row, "run_hour": 12}]), run.replace(hour=12), tmp_path)
    srain.write_rain_sums(srain.daily_rain_sums(pd.DataFrame()), run, tmp_path)       # 00Z now empty
    assert set(srain.read_rain_sums(run.date(), run.date(), tmp_path)["run_hour"].astype(int)) == {12}
    srain.write_rain_sums(srain.daily_rain_sums(pd.DataFrame()), run.replace(hour=12), tmp_path)
    assert len(srain.read_rain_sums(run.date(), run.date(), tmp_path)) == 0


def test_a_late_newest_forecast_redoes_the_runs_it_judges(data_dir):
    ids = ["S:00001", "S:00002", "S:00003"]
    io.write_stations(stations_frame(ids=ids), data_dir)
    end = datetime(2026, 12, 21, 6, tzinfo=timezone.utc)
    rows = []
    for sid, v in zip(ids, [258.0, 5.0, 5.0]):
        rows += _obs_rows(sid, end, 24.0, [v])
    io.write_obs(schema.validate_frame(pd.DataFrame(rows), schema.OBS), data_dir)
    older = datetime(2026, 12, 17, 0, tzinfo=timezone.utc)
    _rain_file(data_dir, "ifs025", older, 102, {"S:00001": 38.0, "S:00002": 5.0, "S:00003": 5.0})
    now = datetime(2026, 12, 21, 9, tzinfo=timezone.utc)
    assert srain.rain_score_runs(now=now, data_dir=data_dir) > 0
    path = srain.pairs_rain_path(older, data_dir)
    assert pd.read_parquet(path).set_index("station_id")["qc"]["S:00001"] == srain.RAIN_QC["unsupported"]
    assert srain.rain_score_runs(now=now, data_dir=data_dir) == 0       # nothing new: nothing redone
    newest = datetime(2026, 12, 20, 0, tzinfo=timezone.utc)             # its +30 h ends at the window's end
    _rain_file(data_dir, "ifs025", newest, 30, {"S:00001": 30.0, "S:00002": 5.0, "S:00003": 5.0})
    later = path.stat().st_mtime + 10
    os.utime(fc_rain.rain_path("ifs025", newest, data_dir), (later, later))
    assert srain.rain_score_runs(now=now, data_dir=data_dir) > 0
    assert pd.read_parquet(path).set_index("station_id")["qc"]["S:00001"] == 0   # 30 mm reaches a tenth


def test_a_run_with_every_window_left_out_has_no_cases(data_dir):
    """The server crashed here on 23 Dec 2026 (pandas: 'station_id' is both an index level and a column
    label) when a back-filled run reached only windows from before the archive."""
    end = pd.Timestamp("2026-12-21 06:00Z")
    truth = pd.DataFrame({"station_id": ["S:00001"], "valid_time": end, "obs": [5.0], "truth": "24h",
                          "qc": np.int8(0), "nb_max": np.nan})
    fc = pd.DataFrame({"model": "ifs025", "run_init": pd.Timestamp("2026-12-10 00:00Z"), "lead_h": 222,
                       "valid_time": pd.Timestamp("2026-12-19 06:00Z"), "station_id": ["S:00001"], "value": [3.0]})
    p = srain.build_rain_pairs(fc, truth, stations_frame(ids=["S:00001"]))
    assert len(p) == 0 and list(p.columns) == [f.name for f in srain.PAIRS_RAIN]
    run = datetime(2026, 12, 10, 0, tzinfo=timezone.utc)
    srain._write(p, srain.pairs_rain_path(run, data_dir), srain.PAIRS_RAIN)       # an empty file is written
    assert len(pd.read_parquet(srain.pairs_rain_path(run, data_dir))) == 0
    assert srain.write_rain_sums(srain.daily_rain_sums(p), run, data_dir) is None


def test_a_run_with_every_window_left_out_is_not_redone_every_pass(scored):
    data_dir, _ = scored
    thin_end = RUNS[0] + timedelta(hours=6)                              # 1 Dec 06Z: one station
    io.write_obs(schema.validate_frame(pd.DataFrame(_obs_rows("S:10003", thin_end, 24.0, [12.0])), schema.OBS),
                 data_dir)
    early = datetime(2026, 11, 22, 0, tzinfo=timezone.utc)              # +222 h ends at 1 Dec 06Z
    _rain_file(data_dir, "ifs025", early, 222, {sid: 12.0 for sid in IDS})
    srain.rain_score_runs(now=NOW, data_dir=data_dir)                   # no crash
    path = srain.pairs_rain_path(early, data_dir)
    assert path.exists() and len(pd.read_parquet(path)) == 0
    assert srain._considered_models(path) == ["ifs025"]
    before = path.stat().st_mtime_ns
    srain.rain_score_runs(now=NOW, data_dir=data_dir)
    assert path.stat().st_mtime_ns == before                           # not made again
