"""End to end on a synthetic world written through mlb.io: FC for all nine models, OBS, STATIONS ->
match_runs -> score_runs -> build_site, with independent recomputes of the published numbers.

The world (all values made up, deterministic from a seed): stations on a 0.25 deg grid cell centre
offset, a smooth "truth" per station and hour, observations = truth + 0.3 noise, forecasts = truth +
a model bias + noise growing with lead. Models without orography share AIFS's (or ICON's) cell
centres, as config.orography_from expects.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlb import cli, config, io, schema
from mlb.export import json_export
from mlb.score import aggregate, match, metrics, qc

#: (bias, error sd at 24 h) per model, made up.
PROFILE = {"ifs025": (0.1, 1.0), "aifs_single": (-0.1, 0.9), "gfs025": (0.3, 1.2), "aigfs": (0.2, 1.0),
           "icon": (0.0, 1.1), "aicon": (0.1, 1.0), "gdps": (0.4, 1.3), "geml": (-0.2, 1.05),
           "cira_graphcast_gfs": (0.2, 1.1)}
VAR_SCALE = {"t2m": 1.0, "td2m": 1.2, "wspd10": 0.6, "mslp": 1.5}


def station_table(n: int) -> pd.DataFrame:
    ids = [f"S:{10000 + k}" for k in range(1, n + 1)]
    lat = [35.0 + 1.9 * k + 0.07 for k in range(n)]
    lon = [19.0 + 1.3 * k + 0.06 for k in range(n)]
    return schema.validate_frame(pd.DataFrame({
        "station_id": ids, "wmo_id": [i[2:] for i in ids], "icao": [None] * n, "name": ids,
        "lat": lat, "lon": lon, "elev_m": [40.0 * k for k in range(n)], "country": ["GR"] * n,
        "is_europe": [True] * n, "is_greece": [k < n // 2 for k in range(n)],
        "station_type": ["manned"] * n, "source": ["dwd_synop_bufr"] * n}), schema.STATIONS)


def cell(model: str, lat: float, lon: float) -> tuple[float, float]:
    grid = config.MODELS[model].grid
    if model in ("icon", "aicon"):
        return round(lat, 2) + 0.01, round(lon, 2) + 0.01
    step = 0.15 if "0.15" in grid else 0.25
    return round(lat / step) * step, round(lon / step) * step


def truth(n_st: int, hours: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Truth per variable, shape (stations, hours); ``hours`` = hours since 2026-01-01."""
    rng = np.random.default_rng(seed)
    k = np.arange(n_st)[:, None]
    h = hours[None, :].astype(float)
    walk = np.cumsum(rng.normal(0, 0.4, (n_st, hours.size)), axis=1)
    t = 8 + 6 * np.sin(2 * np.pi * h / 24 + k) + 3 * np.sin(2 * np.pi * h / 168) + 0.3 * walk
    td = t - 3 - np.abs(rng.normal(0, 1.5, t.shape))
    ws = np.abs(4 + 2 * np.sin(2 * np.pi * h / 30 + k) + rng.normal(0, 0.8, t.shape))
    p = 1013 + 10 * np.sin(2 * np.pi * h / 120 + k) + 0.5 * walk
    return {"t2m": t, "td2m": td, "wspd10": ws, "mslp": p}


EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_world(data_dir: Path, *, start: date, days: int, n_stations: int = 6, seed: int = 7,
               missing: dict[str, set[date]] | None = None) -> pd.DataFrame:
    """Write STATIONS, OBS and FC for runs at 00 and 12 UTC on ``days`` dates from ``start``.
    ``missing[model]`` lists run dates the model skips. Returns the station table."""
    missing = missing or {}
    st = station_table(n_stations)
    io.write_stations(st, data_dir)
    t0 = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    hours = np.arange(int((t0 - EPOCH).total_seconds() // 3600), int((t0 - EPOCH).total_seconds() // 3600)
                      + 24 * (days + 11))
    tr = truth(n_stations, hours, seed)
    h0 = int(hours[0])
    rng = np.random.default_rng(seed + 1)
    # observations at the four synoptic hours, 10 minutes early, plus a farther report to be ignored
    orows = []
    for j, hh in enumerate(hours):
        when = EPOCH + timedelta(hours=int(hh))
        if when.hour % 6:
            continue
        for k, sid in enumerate(st["station_id"]):
            for var in VAR_SCALE:
                v = tr[var][k, j] + rng.normal(0, 0.3)
                orows.append((sid, when - timedelta(minutes=10), var, v))
                orows.append((sid, when + timedelta(minutes=25), var, v + 5.0))
    o = pd.DataFrame(orows, columns=["station_id", "obs_time", "variable", "value"])
    o["value"] = np.where(o["variable"] == "wspd10", o["value"].clip(lower=0), o["value"])
    o = o.assign(period_h=None, source="SYNOP", source_detail="dwd_synop_bufr", flags=0,
                 message_hash=[f"{i:016x}" for i in range(len(o))])
    io.write_obs(o, data_dir)
    for d in range(days):
        day = start + timedelta(days=d)
        for hour in config.RUN_HOURS:
            run = datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)
            for m in config.MODEL_IDS:
                spec = config.MODELS[m]
                if hour not in spec.scored_cycles() or day in missing.get(m, set()):
                    continue
                bias, sd = PROFILE[m]
                mrng = np.random.default_rng([seed, config.MODEL_IDS.index(m), d, hour])
                rows = []
                for lead in spec.leads_for(hour):
                    j = int((run - EPOCH).total_seconds() // 3600) + lead - h0
                    for k, srow in enumerate(st.itertuples()):
                        clat, clon = cell(m, srow.lat, srow.lon)
                        elev = None if spec.orography is None else srow.elev_m + 30.0
                        for var in spec.variables:
                            v = tr[var][k, j] + bias * VAR_SCALE[var] + mrng.normal(0, sd * VAR_SCALE[var]) * math.sqrt(lead / 24)
                            if var == "wspd10":
                                v = max(v, 0.0)
                            rows.append((m, run, lead, run + timedelta(hours=lead), srow.station_id, var, v,
                                         clat, clon, elev))
                f = pd.DataFrame(rows, columns=["model", "run_init", "lead_h", "valid_time", "station_id", "variable",
                                                "value", "cell_lat", "cell_lon", "cell_elev_m"])
                f = f.assign(model_version=None, accum_h=None, source_url="https://example.invalid/synthetic",
                             retrieved_at=run)
                io.write_fc(f, data_dir=data_dir)
    return st


# --------------------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------------------

START = date(2026, 12, 1)
NOW = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("world") / "data"
    make_world(d, start=START, days=4, n_stations=6, missing={"aigfs": {date(2026, 12, 3)}})
    runs = [datetime(START.year, START.month, START.day, h, tzinfo=timezone.utc) + timedelta(days=i)
            for i in range(4) for h in config.RUN_HOURS]
    assert match.match_runs(runs, data_dir=d, now=NOW) > 0
    assert aggregate.score_runs(runs, data_dir=d) > 0
    return d


def test_pairs_are_valid_and_case_level(world):
    pairs = io.read_pairs(io.list_pairs_runs(world), world)
    schema.validate_frame(pairs, schema.PAIRS)
    # the +25 min reports (5 K off) must never be chosen: obs within 0.3-noise of truth, so the
    # chosen report is the -10 min one; every obs_time is 10 minutes before its valid time
    assert ((pairs["valid_time"] - pairs["obs_time"]) == pd.Timedelta(minutes=10)).all()
    # qc_flag identical over the models of each case
    assert (pairs.groupby(qc.CASE_KEY)["qc_flag"].nunique() == 1).all()
    # leads past now + delay are absent: run 4 Dec 12 UTC + 240 h = 14 Dec 12 UTC <= now - 2 h -> present
    assert pairs["lead_h"].max() == 240
    # borrowed orography: AIGFS, GEML, CIRA got AIFS's cell height (station + 30 m), AICON got ICON's
    for m in ("aigfs", "geml", "cira_graphcast_gfs", "aicon"):
        assert pairs.loc[pairs["model"] == m, "dz_m"].round(1).eq(30.0).all(), m


def test_daily_sums_are_homogenised(world):
    sums = io.read_daily_sums(START, START + timedelta(days=3), world)
    schema.validate_frame(sums, schema.DAILY_SUMS)
    key = ["date", "run_hour", "variable", "region", "lead_h"]
    assert (sums.groupby(key)["n"].nunique() == 1).all()
    # AIGFS skipped 3 Dec: no rows for it on that date, other models present
    d3 = sums.loc[sums["date"] == date(2026, 12, 3)]
    assert "aigfs" not in set(d3["model"]) and "ifs025" in set(d3["model"])
    # ICON stops at 180 h on 00/12 UTC runs
    assert sums.loc[sums["model"] == "icon", "lead_h"].max() == 180


def test_window_rmse_recomputed_from_pairs(world, monkeypatch):
    """Independent route: the board RMSE of one model and lead, recomputed by brute force from
    PAIRS (homogeneous cases of the dates in the window), equals the exported value. Demo boards are
    switched off here, so this checks the below-the-line path a full archive takes."""
    monkeypatch.setattr(config, "DEMO_UNTIL_FULL_WINDOW", False)
    out = json_export.build_site(now=NOW, data_dir=world)
    manifest = json.loads((out / "manifest.json").read_text())
    entry = next(b for b in manifest["boards"] if b["param"] == "t2m" and b["region"] == "global"
                 and b["run_hour"] == 0 and b["window"] == "30d")
    board = json.loads((out / entry["file"]).read_text())
    lead = 48
    i = board["leads"].index(lead)
    pairs = io.read_pairs(io.list_pairs_runs(world), world)
    p = pairs.loc[aggregate.homogeneous_mask(pairs)]
    p = p.loc[(p["variable"] == "t2m") & (p["lead_h"] == lead) & (p["run_hour"] == 0)]
    dates = set(aggregate.lead_window(0, lead, 30, NOW))
    p = p.loc[p["run_init"].dt.date.isin(dates)]
    for bm in board["models"]:
        sub = p.loc[p["model"] == bm["model"]]
        if not len(sub):
            continue
        # every model is below the line (4 of 30 runs), so it is scored on its own runs
        e = sub["fc_corr"].astype(float).round(1) - sub["obs"].astype(float).round(1)
        assert bm["rmse"][i] == pytest.approx(math.sqrt((e ** 2).mean()), abs=6e-4), bm["model"]
        assert bm["bias"][i] == pytest.approx(e.mean(), abs=6e-4)
        assert bm["ranked"] is False and bm["rank"][i] is None
    assert board["cases"][i] == 0  # nobody ranked -> no common sample


def test_demo_board_common_sample_recomputed_from_pairs(world):
    """Demo boards (window holds fewer runs than its days): never ranked, a 'Demo, not ranked' note,
    and the models with at least half of the best model's run dates scored at a lead on the run
    dates they all share; a model with a shorter record on its own dates (21 Dec 2026). Independent route:
    brute force from PAIRS."""
    out = json_export.build_site(now=NOW, data_dir=world)
    manifest = json.loads((out / "manifest.json").read_text())
    entry = next(b for b in manifest["boards"] if b["param"] == "t2m" and b["region"] == "global"
                 and b["run_hour"] == 0 and b["window"] == "30d")
    board = json.loads((out / entry["file"]).read_text())
    schema.validate_board(board)
    assert board["demo"] is True and board["ranked"] is False
    assert board["notes"][0].startswith("Demo, not ranked: this window holds ")
    pairs = io.read_pairs(io.list_pairs_runs(world), world)
    p = pairs.loc[aggregate.homogeneous_mask(pairs)]
    p = p.loc[(p["variable"] == "t2m") & (p["run_hour"] == 0)]
    in_window = set()
    for lead in config.LEADS:
        dates = set(aggregate.lead_window(0, lead, 30, NOW))
        in_window |= set(p.loc[(p["lead_h"] == lead) & p["run_init"].dt.date.isin(dates), "run_init"].dt.date)
    assert board["runs_in_window"] == len(in_window) < 30
    # Per lead, from PAIRS (runs with any row, QC or not): a model is in the common sample when it has at least
    # half the run dates of the best model at that lead; else it is scored on its own dates.
    allp = pairs.loc[(pairs["variable"] == "t2m") & (pairs["run_hour"] == 0)]
    short_any: set[str] = set()
    for lead in config.LEADS:
        dates = set(aggregate.lead_window(0, lead, 30, NOW))
        qa = allp.loc[(allp["lead_h"] == lead) & allp["run_init"].dt.date.isin(dates)]
        cnt = qa.groupby("model")["run_init"].apply(lambda x: x.dt.date.nunique()).to_dict()
        if cnt:
            short_any |= {m for m, c in cnt.items() if c < config.DEMO_SAMPLE_MIN_SHARE * max(cnt.values())}
    assert short_any == set()  # AIGFS skips one date of 4 in this world: 75%, still in the group
    assert "shorter record" not in board["notes"][0]
    for lead in (48, 240):
        i = board["leads"].index(lead)
        dates = set(aggregate.lead_window(0, lead, 30, NOW))
        qa = allp.loc[(allp["lead_h"] == lead) & allp["run_init"].dt.date.isin(dates)]
        cnt = qa.groupby("model")["run_init"].apply(lambda x: x.dt.date.nunique()).to_dict()
        sample = {m for m, c in cnt.items() if c >= config.DEMO_SAMPLE_MIN_SHARE * max(cnt.values())}
        q = p.loc[(p["lead_h"] == lead) & p["run_init"].dt.date.isin(dates)]
        by_model = {m: set(g["run_init"].dt.date) for m, g in q.groupby("model")}
        common = set.intersection(*(by_model[m] for m in by_model if m in sample))
        assert common
        n_cases = None
        for bm in board["models"]:
            if bm["model"] not in by_model:
                assert bm["rmse"][i] is None
                continue
            use = common if bm["model"] in sample else by_model[bm["model"]]
            sub = q.loc[(q["model"] == bm["model"]) & q["run_init"].dt.date.isin(use)]
            e = sub["fc_corr"].astype(float).round(1) - sub["obs"].astype(float).round(1)
            assert bm["rmse"][i] == pytest.approx(math.sqrt((e ** 2).mean()), abs=6e-4), (bm["model"], lead)
            assert bm["ranked"] is False and bm["rank"][i] is None
            assert bm["skill_lo"][i] is None and bm["skill_hi"][i] is None  # no interval on a demo board
            if bm["model"] in sample:
                n_cases = len(sub) if n_cases is None else n_cases
                assert len(sub) == n_cases  # homogenised: the same cases for every model of the sample
            assert bm["in_sample"][i] is (bm["model"] in sample)  # the page's like-for-like group
        assert board["cases"][i] == n_cases


def test_activity_duckdb_matches_pandas(world):
    """Independent route: the DuckDB activity equals metrics.activity_ratio on the same cases."""
    act = json_export.pairs_numbers(NOW, world, min_cases=3)[0]
    pairs = io.read_pairs(io.list_pairs_runs(world), world)
    p = pairs.loc[aggregate.homogeneous_mask(pairs)]
    checked = 0
    for model, lead in (("ifs025", 24), ("aicon", 120), ("gdps", 240)):
        dates = set(aggregate.lead_window(0, lead, 30, NOW))
        sub = p.loc[(p["model"] == model) & (p["lead_h"] == lead) & (p["variable"] == "t2m") &
                    (p["run_hour"] == 0) & p["run_init"].dt.date.isin(dates)]
        want = metrics.activity_ratio(sub.rename(columns={"fc_corr": "f", "obs": "o"}), min_cases=3)
        got = act.loc[(act["win"] == "30d") & (act["run_hour"] == 0) & (act["variable"] == "t2m") &
                      (act["lead_h"] == lead) & (act["model"] == model) & (act["region"] == "global"), "activity"]
        assert want is not None and len(got) == 1
        assert got.iloc[0] == pytest.approx(want, rel=1e-9)
        checked += 1
    assert checked == 3


def test_usual_duckdb_matches_pandas(world):
    """Independent route for the yardstick "without a forecast": each station's mean over the other days, in pandas."""
    usual = json_export.pairs_numbers(NOW, world, min_cases=3)[2]
    pairs = io.read_pairs(io.list_pairs_runs(world), world)
    p = pairs.loc[aggregate.homogeneous_mask(pairs)].drop_duplicates(["run_init", "lead_h", "station_id", "variable"])
    checked = 0
    for var, lead, region in (("t2m", 24, "global"), ("wspd10", 120, "europe"), ("mslp", 240, "global")):
        dates = set(aggregate.lead_window(0, lead, 30, NOW))
        q = p.loc[(p["lead_h"] == lead) & (p["variable"] == var) & (p["run_hour"] == 0) & p["run_init"].dt.date.isin(dates)]
        want = {}
        for _, g in q.groupby("station_id"):
            obs = g["obs"].astype(float).round(1).tolist()
            for k, (o, day, eu) in enumerate(zip(obs, g["run_init"].dt.date, g["is_europe"])):
                if len(obs) < 3 or (region == "europe" and not eu):
                    continue
                others = obs[:k] + obs[k + 1:]
                miss = abs(sum(others) / len(others) - o)
                n, total = want.get(day, (0, 0.0))
                want[day] = (n + 1, total + miss)
        got = usual.loc[(usual["win"] == "30d") & (usual["run_hour"] == 0) & (usual["variable"] == var) &
                        (usual["lead_h"] == lead) & (usual["region"] == region)].set_index("date")
        assert want and set(got.index) == set(want)
        for day, (n, total) in want.items():
            assert got.loc[day, "n"] == n and got.loc[day, "sum_abs_e"] == pytest.approx(total, abs=0.051 * n)
            checked += n
    assert checked > 50


def test_miss_sizes_match_pandas(world):
    """The sizes of the misses that the simple view's dots stand for (25 Dec 2026), counted by DuckDB per run date,
    against pandas on the cases of the scores (aggregate.homogeneous_mask); and their number and close share against the
    daily sums."""
    misses = json_export.pairs_numbers(NOW, world, min_cases=3)[3]
    pairs = io.read_pairs(io.list_pairs_runs(world), world)
    p = pairs.loc[aggregate.homogeneous_mask(pairs)]
    sums = io.read_daily_sums(*aggregate.date_span(NOW, 30), world)
    sums = sums.assign(date=pd.to_datetime(sums["date"]).dt.date)
    checked = 0
    for var, lead, region, model in (("t2m", 24, "global", "ifs025"), ("wspd10", 120, "europe", "gfs025"), ("mslp", 240, "global", "aifs_single")):
        dates = aggregate.lead_window(0, lead, 30, NOW)
        q = p.loc[(p["lead_h"] == lead) & (p["variable"] == var) & (p["run_hour"] == 0) & (p["model"] == model) &
                  p["run_init"].dt.date.isin(dates) & (p["is_europe"] | (region == "global"))]
        e = np.rint(10 * (q["fc_corr"].astype(float).round(1) - q["obs"].astype(float).round(1))).astype(int)
        got = misses.total(variable=var, run_hour=0, lead_h=lead, model=model, region=region, dates=dates)
        want = np.bincount(e.clip(-200, 200) + 200, minlength=401)
        assert len(q) and (got == want).all()
        s = sums.loc[(sums["variable"] == var) & (sums["run_hour"].astype(int) == 0) & (sums["lead_h"].astype(int) == lead) &
                     (sums["model"] == model) & (sums["region"] == region) & sums["date"].isin(dates)]
        near = round(10 * config.PARAMS[var].close)
        assert (int(got.sum()), int(got[200 - near:201 + near].sum())) == (int(s["n"].sum()), int(s["n_close"].sum()))
        checked += len(q)
    assert checked > 50


def test_export_files_contract_and_sizes(world):
    out = json_export.build_site(now=NOW, data_dir=world)
    assert out == config.data_paths(world).site_build / "data"
    manifest = json.loads((out / "manifest.json").read_text())
    schema.validate_manifest(manifest)
    per_param = len(config.REGION_IDS) * len(config.RUN_HOURS) * len(config.WINDOWS)
    assert len(manifest["boards"]) == (len(config.PARAM_IDS) + bool(config.RAIN_BOARDS)) * per_param
    for b in manifest["boards"]:
        raw = (out / b["file"]).read_bytes()
        assert json_export.digest(raw) == b["file"].rsplit(".", 2)[1]
        board = json.loads(raw)
        (schema.validate_rain_board if b["param"] == config.RAIN_ID else schema.validate_board)(board)
        assert len(raw) < json_export.BOARD_SIZE_TARGET
    files = sorted(p.name for p in (out / "boards").glob("*.json"))
    assert len(files) == len(manifest["boards"])
    assert (out / manifest["stations_file"]).exists()
    # same inputs, same moment: identical bytes and names (bootstrap seeded, no clock inside)
    again = json_export.build_site(now=NOW, data_dir=world)
    assert json.loads((again / "manifest.json").read_text())["boards"] == manifest["boards"]


def test_cli_match_score_export(world, capsys):
    assert cli.main(["--data", str(world), "score", "--run", "2026120100"]) == 0
    assert cli.main(["--data", str(world), "export", "--now", "2026-12-15T12:00Z"]) == 0
    assert "site_build" in capsys.readouterr().out


def test_rematch_is_idempotent(world):
    run = datetime(2026, 12, 2, 0, tzinfo=timezone.utc)
    before = io.read_pairs([run], world)
    match.match_runs([run], data_dir=world, now=NOW, force=True)
    after = io.read_pairs([run], world)
    pd.testing.assert_frame_equal(before.sort_values(list(schema.KEYS["pairs"])).reset_index(drop=True),
                                  after.sort_values(list(schema.KEYS["pairs"])).reset_index(drop=True))
    # without force and with every lead final (valid time older than 5 days), nothing is redone
    assert match.match_runs([run], data_dir=world, now=NOW + timedelta(days=30)) == 0


def test_lead_chunks_known_answers():
    """Contiguous, near-equal, covering: 40 leads in 4 ranges of 10; 5 leads in 2 ranges of 3 and 2."""
    leads = list(range(6, 241, 6))
    assert json_export.lead_chunks(leads, 4) == [(6, 60), (66, 120), (126, 180), (186, 240)]
    assert json_export.lead_chunks(leads, 1) == [(6, 240)]
    assert json_export.lead_chunks([6, 12, 18, 24, 30], 2) == [(6, 18), (24, 30)]
    assert json_export.lead_chunks([6, 12], 5) == [(6, 6), (12, 12)]


def test_pairs_numbers_same_in_one_or_four_lead_ranges(world):
    """22 Dec 2026: the export's pairs query split by lead range gives the same activity and QC counts as one
    range per run hour and parameter (independent route: the old split), dtypes included. QC counts exactly;
    activity to 1e-12 (DuckDB's parallel stddev sums in a different order: differences near 1e-15)."""
    ka = ["win", "run_hour", "variable", "lead_h", "model", "region"]
    kq = ["win", "run_hour", "variable", "region"]
    a1, q1, u1, m1 = json_export.pairs_numbers(NOW, world, min_cases=2, lead_chunks_n=1)
    a4, q4, u4, m4 = json_export.pairs_numbers(NOW, world, min_cases=2, lead_chunks_n=4)
    assert m1._c and m1._c.keys() == m4._c.keys()
    assert all(m1._c[k].keys() == m4._c[k].keys() and all((m1._c[k][d] == m4._c[k][d]).all() for d in m1._c[k]) for k in m1._c)
    ku = ["win", "run_hour", "variable", "lead_h", "region", "date"]
    assert len(u1)
    pd.testing.assert_frame_equal(u1.sort_values(ku).reset_index(drop=True), u4.sort_values(ku).reset_index(drop=True),
                                  check_exact=True)   # counted in whole tenths (24 Dec 2026)
    assert len(a1) and a1["activity"].notna().any() and len(q1)
    pd.testing.assert_frame_equal(a1.sort_values(ka).reset_index(drop=True),
                                  a4.sort_values(ka).reset_index(drop=True), check_exact=False, rtol=1e-12)
    pd.testing.assert_frame_equal(q1.sort_values(kq).reset_index(drop=True),
                                  q4.sort_values(kq).reset_index(drop=True), check_exact=True)
