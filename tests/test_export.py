"""JSON export: board and manifest shapes, ranks on a full 30-day window, below-the-line models,
version-break marks, content-hashed names, size budget and clean-up. Daily sums are synthetic and
written straight through io.write_daily_sums, so a whole 30-day window runs in seconds."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mlb import config, io, schema
from mlb.export import graphics, json_export
from mlb.score import aggregate

NOW = datetime(2026, 8, 20, 9, tzinfo=timezone.utc)
#: model -> RMSE at 24 h (made up); grows with sqrt(lead / 24)
LEVEL = {"ifs025": 1.00, "aifs_single": 0.90, "gfs025": 1.30, "aigfs": 1.00, "icon": 1.10, "aicon": 1.02,
         "gdps": 1.40, "geml": 1.05, "cira_graphcast_gfs": 1.20}


def synthetic_sums(now: datetime, *, days: int = 45, n: int = 200, skip: dict[str, set[int]] | None = None,
                   params=("t2m",), seed: int = 3) -> pd.DataFrame:
    """DAILY_SUMS rows for the run dates before ``now``; ``skip[model]`` = day offsets it misses."""
    skip = skip or {}
    rng = np.random.default_rng(seed)
    rows = []
    last = now.date()
    for k in range(days):
        day = last - timedelta(days=k)
        for h in config.RUN_HOURS:
            for param in params:
                large = config.PARAMS[param].large_error
                for m in config.models_for_param(param):
                    if k in skip.get(m, set()):
                        continue
                    for lead in config.MODELS[m].leads_for(h):
                        mse = (LEVEL[m] ** 2) * (lead / 24) * rng.uniform(0.85, 1.15)
                        for region in config.REGION_IDS:
                            nn = n if region == "global" else n // 4
                            rows.append({"date": day, "run_hour": h, "model": m, "variable": param,
                                         "region": region, "lead_h": lead, "n": nn, "sum_e": 0.1 * nn,
                                         "sum_e2": mse * nn, "sum_abs_e": 0.8 * math.sqrt(mse) * nn,
                                         "sum_f": 10.0 * nn, "sum_f2": 110.0 * nn, "sum_o": 10.0 * nn,
                                         "sum_o2": 110.0 * nn, "sum_fo": 100.0 * nn,
                                         "n_large_err": None if large is None else int(0.01 * nn),
                                         "n_close": int(0.7 * nn)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    d = tmp_path_factory.mktemp("export") / "data"
    sums = synthetic_sums(NOW, skip={"aigfs": set(range(0, 30, 3))})  # AIGFS misses 1 run date in 3
    io.write_daily_sums(sums, d)
    out = json_export.build_site(now=NOW, data_dir=d)
    return d, out, json.loads((out / "manifest.json").read_text())


def load_board(out, manifest, **sel):
    entry = next(b for b in manifest["boards"] if all(b[k] == v for k, v in sel.items()))
    return json.loads((out / entry["file"]).read_text()), entry


def test_manifest_contract(site):
    _, out, manifest = site
    schema.validate_manifest(manifest)
    assert manifest["reference_model"] == "ifs025" and manifest["leads"] == list(config.LEADS)
    assert manifest["default"] == {"param": "t2m", "region": "global", "run_hour": 0, "window": "30d", "lead_h": 72}
    assert [m["id"] for m in manifest["models"]] == list(config.MODEL_IDS)
    assert len(manifest["boards"]) == 48 + (12 if config.RAIN_BOARDS else 0)   # 12 rain boards
    # claim ids never reach the page
    text = json.dumps(manifest)
    assert "[ai-" not in text and "[nwp-" not in text and "[obs-" not in text
    assert manifest["stations_file"] is None  # no station table in this data root
    # dossier 8.4 proposes <= 5 KB; the schema contract (48 board entries, 9 models with credits)
    # gives about 15 KB raw here, about 3 KB gzipped (measured 20 Dec 2026). Guard against growth.
    raw = (out / "manifest.json").read_bytes()
    assert len(raw) < 20_000
    import gzip
    assert len(gzip.compress(raw, 9)) < 5_000


def test_board_ranks_ties_and_below_the_line(site):
    _, out, manifest = site
    board, entry = load_board(out, manifest, param="t2m", region="global", run_hour=0, window="30d")
    schema.validate_board(board)
    by = {m["model"]: m for m in board["models"]}
    assert list(by) == list(config.models_for_param("t2m"))
    i = board["leads"].index(72)
    # AIGFS misses day offsets 0, 3, ..., 27 before 20 Aug. The 72 h window of 00 UTC runs is
    # 19 Jul - 17 Aug (offsets 3..32), which holds 9 of them: 21 of 30 runs -> below the line
    assert aggregate.lead_window(0, 72, 30, NOW)[-1] == date(2026, 8, 17)
    assert by["aigfs"]["ranked"] is False and by["aigfs"]["rank"][i] is None
    assert by["aigfs"]["runs"][i] == 21 and by["aigfs"]["rmse"][i] is not None
    # the like-for-like group of a ranked board is its ranked models: AIGFS (below the line) is out
    assert {m for m, v in by.items() if v["in_sample"][i]} == set(by) - {"aigfs"}
    # everyone else ranked; AIFS (0.90) first, GDPS (1.40) last, as built
    ranked = {m: v for m, v in by.items() if v["ranked"]}
    assert set(ranked) == set(by) - {"aigfs"}
    assert by["aifs_single"]["rank"][i] == "1"
    labels = [v["rank"][i] for v in ranked.values()]
    assert by["gdps"]["rank"][i] in (str(len(ranked)), *[f"{k}=" for k in range(1, len(ranked))])
    assert all(l is not None for l in labels)
    # reference has no skill; skill sits inside its interval
    assert by["ifs025"]["skill_pct"][i] is None and by["ifs025"]["skill_lo"][i] is None
    for m, v in ranked.items():
        if m != "ifs025":
            assert v["skill_lo"][i] <= v["skill_pct"][i] <= v["skill_hi"][i]
    # RMSE about LEVEL * sqrt(3) at 72 h, within the +-15 % daily noise
    assert by["aifs_single"]["rmse"][i] == pytest.approx(0.90 * math.sqrt(3), rel=0.08)
    # ICON stops at 180 h: None from 186 h on, not ranked there
    j = board["leads"].index(186)
    assert by["icon"]["rmse"][j] is None and by["icon"]["rank"][j] is None and by["icon"]["runs"][j] == 0
    assert by["ifs025"]["rank"][j] is not None
    # the close share and its groups (24 Dec 2026): all alike here, 0.7, so one group with no clear difference; no
    # group for the model below the line
    assert {v["close_share"][i] for v in by.values()} == {0.7}
    assert {v["close_group"][i] for v in ranked.values()} == {1}
    assert by["aigfs"]["close_group"][i] is None and by["icon"]["close_group"][j] is None and by["icon"]["close_share"][j] is None
    # homogenised case count: 30 runs x n 200
    assert board["cases"][i] == 30 * 200
    assert board["runs_expected"] == [30] * 40
    assert entry["last_run"] == board["last_run"]


def test_usual_by_hand(tmp_path):
    """The yardstick "without a forecast" (24 Dec 2026): each station's average of the window's other days. One station
    with 10, 12 and 14 °C on three days, so it would have said 13, 12 and 11: misses of 3, 0 and 3, one within 2 °C. A
    second station with one report has no other day, and a report that failed a check counts nowhere."""
    rows = []
    for k, obs in enumerate((10.0, 12.0, 14.0)):
        run = NOW.replace(hour=0) - timedelta(days=k + 2)
        for m in ("ifs025", "gfs025"):
            for st, o, flag in (("S:10001", obs, 0), ("S:10002", 5.0, 0 if k == 0 else 1)):
                rows.append(dict(model=m, run_init=run, run_hour=0, lead_h=24, valid_time=run + timedelta(hours=24), station_id=st,
                                 variable="t2m", fc_raw=9.0, fc_corr=9.0, obs=o, obs_time=run + timedelta(hours=24), dz_m=0.0,
                                 qc_flag=flag, is_europe=True, is_greece=False))
    io.write_pairs(pd.DataFrame(rows), tmp_path)
    _, _, usual, misses = json_export.pairs_numbers(NOW, tmp_path, min_cases=2)
    u = usual.loc[(usual["win"] == "30d") & (usual["region"] == "europe")].sort_values("date")
    assert u[["n", "n_close", "sum_abs_e"]].to_numpy().tolist() == [[1, 0, 3.0], [1, 1, 0.0], [1, 0, 3.0]]
    assert not (usual["region"] == "greece").any()
    dates = list(u["date"])
    assert json_export.usual_scores(u, dates, 3) == (pytest.approx(1 / 3), pytest.approx(2.0))
    assert json_export.usual_scores(u, dates[:1], 1) == (0.0, 3.0)                    # only the days the models share
    assert json_export.usual_scores(u, dates, 6) == (None, None)                      # half of their checks: too few
    assert json_export.usual_scores(u, [], 0) == json_export.usual_scores(pd.DataFrame(), dates, 3) == (None, None)
    # the same misses with their signs, in tenths: 13 for 10 °C, 12 for 12, 11 for 14; and the models' 9 °C, on the
    # four checks of the three days (the second station's 5 °C once)
    key = dict(variable="t2m", run_hour=0, lead_h=24, region="europe", dates=dates)
    sizes = lambda c: {int(i) - graphics.CLIP: int(c[i]) for i in np.flatnonzero(c)}
    assert sizes(misses.total(model="usual", window="30d", **key)) == {-30: 1, 0: 1, 30: 1}
    assert sizes(misses.total(model="ifs025", **key)) == {-50: 1, -30: 1, -10: 1, 40: 1}
    assert not misses.total(model="ifs025", **{**key, "region": "greece"}).any() and not misses.total(model="icon", **key).any()
    assert not len(json_export.pairs_numbers(NOW, tmp_path)[2])                       # 3 days: under the 10 a station needs


def test_usual_stands_apart_from_the_models():
    """The yardstick fills its own key of a board and changes nothing else (24 Dec 2026)."""
    sums = synthetic_sums(NOW)
    ref = sums.loc[(sums["model"] == "ifs025") & (sums["region"] == "global") & (sums["run_hour"] == 0)]
    usual = ref.assign(win="30d", n_close=(0.3 * ref["n"]).astype(int), sum_abs_e=4.0 * ref["n"])
    kw = dict(param="t2m", region="global", run_hour=0, window=config.WINDOWS[0], now=NOW, generated_at="x")
    a, b = json_export.build_board(sums, **kw), json_export.build_board(sums, usual=usual, **kw)
    schema.validate_board(b)
    assert set(a["usual"]["close_share"]) == {None}
    i = b["leads"].index(72)
    assert (b["usual"]["close_share"][i], b["usual"]["mae"][i]) == (0.3, 4.0)
    assert {k: v for k, v in a.items() if k != "usual"} == {k: v for k, v in b.items() if k != "usual"}


def test_window_dates_and_provisional(site):
    _, out, manifest = site
    board, _ = load_board(out, manifest, param="t2m", region="global", run_hour=12, window="30d")
    # now = 20 Aug 09 UTC. 12 UTC run + 6 h + 2 h: 20 Aug 12 UTC would be scored at 20 Aug 20 UTC,
    # so the newest is 19 Aug. 00 UTC run of 20 Aug + 8 h = 08 UTC <= 09 UTC: included.
    assert aggregate.lead_window(12, 6, 30, NOW)[-1] == date(2026, 8, 19)
    assert aggregate.lead_window(0, 6, 30, NOW)[-1] == date(2026, 8, 20)
    # 240 h: 10 Aug 00 UTC + 242 h = 20 Aug 02 UTC <= 09 UTC
    assert aggregate.lead_window(0, 240, 30, NOW)[-1] == date(2026, 8, 10)
    # 12 UTC, 240 h: 10 Aug 12 UTC + 242 h = 20 Aug 14 UTC > now -> 9 Aug
    assert aggregate.lead_window(12, 240, 30, NOW)[-1] == date(2026, 8, 9)
    # provisional = valid time after now - 5 d = 15 Aug 09 UTC.
    # 12 UTC, 6 h: valid d 18 UTC; d = 15..19 Aug -> 5. 12 UTC, 240 h: valid d + 10 d 12 UTC;
    # d = 5..9 Aug (15 Aug 12 UTC is after 09 UTC) -> 5.
    assert board["provisional_runs"][board["leads"].index(6)] == 5
    assert board["provisional_runs"][board["leads"].index(240)] == 5


def test_lead_window_boundary():
    now = datetime(2026, 8, 20, 8, tzinfo=timezone.utc)
    assert aggregate.lead_window(0, 6, 3, now) == [date(2026, 8, 18), date(2026, 8, 19), date(2026, 8, 20)]
    now = datetime(2026, 8, 20, 7, 59, tzinfo=timezone.utc)
    assert aggregate.lead_window(0, 6, 3, now)[-1] == date(2026, 8, 19)


def test_seven_day_window_is_unranked(site):
    _, out, manifest = site
    board, _ = load_board(out, manifest, param="t2m", region="europe", run_hour=0, window="7d")
    assert board["ranked"] is False and board["window_days"] == 7
    assert all(not m["ranked"] and all(r is None for r in m["rank"]) for m in board["models"])
    by = {m["model"]: m for m in board["models"]}
    assert by["aifs_single"]["skill_pct"][board["leads"].index(24)] is not None


def test_version_break_marked_inside_window(site):
    _, out, manifest = site
    # AIGFS v1.1 from 27 Jul 2026 12 UTC (config.VERSION_BREAKS) lies inside the window ending 19 Aug
    board, _ = load_board(out, manifest, param="t2m", region="global", run_hour=0, window="30d")
    by = {m["model"]: m for m in board["models"]}
    assert by["aigfs"]["version_break"] is True and by["ifs025"]["version_break"] is False
    # but not inside the 7-day window
    board7, _ = load_board(out, manifest, param="t2m", region="global", run_hour=0, window="7d")
    assert {m["model"]: m for m in board7["models"]}["aigfs"]["version_break"] is False


def test_empty_boards_are_valid(site):
    _, out, manifest = site
    board, _ = load_board(out, manifest, param="mslp", region="greece", run_hour=12, window="30d")
    schema.validate_board(board)
    assert board["first_run"] is None and all(c == 0 for c in board["cases"])
    assert all(v is None for m in board["models"] for v in m["rmse"])
    assert board["qc_rejected"] == {k: 0 for k in schema.QC_FLAGS}


def test_board_size_budget_and_hash(site):
    _, out, manifest = site
    for b in manifest["boards"]:
        raw = (out / b["file"]).read_bytes()
        assert len(raw) < json_export.BOARD_SIZE_TARGET, (b["file"], len(raw))
        assert hashlib.sha256(raw).hexdigest()[:10] in b["file"]
    full, _ = load_board(out, manifest, param="t2m", region="global", run_hour=0, window="30d")
    assert len(json_export.encode(full)) > 10_000  # a full 9-model board is not trivially small


def test_old_files_cleaned_but_previous_manifest_kept(site, tmp_path):
    d, out, manifest = site
    stray = out / "boards" / "t2m_global_00z_30d.0000000000.json"
    stray.write_text("{}")
    prev = set(b["file"] for b in manifest["boards"])
    # a new build at a later moment changes some boards; files of the previous manifest stay,
    # the stray file referenced by no manifest goes
    out2 = json_export.build_site(now=NOW + timedelta(hours=12), data_dir=d)
    m2 = json.loads((out2 / "manifest.json").read_text())
    assert not stray.exists()
    for f in prev | {b["file"] for b in m2["boards"]}:
        assert (out2 / f).exists()


def test_json_helpers():
    assert json_export.rnd(float("nan"), 3) is None and json_export.rnd(None, 1) is None
    assert json_export.rnd(-0.0001, 3) == 0.0 and str(json_export.rnd(-0.0001, 3)) == "0.0"
    with pytest.raises(ValueError):
        json_export.encode({"x": float("nan")})
    assert json_export.public_text("CC BY 4.0 [ai-21, nwp-18]") == "CC BY 4.0"
    assert json_export.public_text("box [nwp-24] (proposal)") == "box (proposal)"


def test_stations_json_missing_name_is_null():
    """Real catalogue (20 Dec 2026): 107 stations have no name; the export failed on NaN until fixed."""
    import numpy as np
    import pandas as pd

    from mlb.export import json_export
    st = pd.DataFrame({"station_id": ["S:16716", "M:KXYZ"], "name": ["ATHENS", np.nan], "lat": [37.9, 40.0],
                       "lon": [23.9, -75.0], "elev_m": [94.0, np.nan], "country": [None, "US"],
                       "station_type": ["manned", "unknown"], "is_europe": [True, False],
                       "is_greece": [True, False]})
    out = json_export.stations_json(st, "2026-12-20T10:00:00Z")
    assert out["rows"][1][1] is None and out["rows"][1][4] is None and out["rows"][0][5] is None
    json_export.encode(out)  # no NaN reaches the JSON


def test_pick_default_lead():
    from mlb import config
    from mlb.export import json_export
    n = len(config.LEADS)
    assert json_export.pick_default_lead(None) == 72
    assert json_export.pick_default_lead([5] * n) == 72          # a full archive keeps day 3
    assert json_export.pick_default_lead([0] * n) == 72          # nothing scored: keep the default
    short = [5 if lead <= 48 else 0 for lead in config.LEADS]    # the 20 Dec demo: leads 6 to 48
    assert json_export.pick_default_lead(short) == 24            # longest headline lead with cases
    tiny = [5 if lead <= 18 else 0 for lead in config.LEADS]
    assert json_export.pick_default_lead(tiny) == 18             # no headline lead: longest with cases


def test_published_files_are_world_readable(tmp_path):
    """mkstemp makes 0600 files; a web server running as another user could not read them."""
    from mlb.export import json_export
    path = json_export.write_bytes_atomic(tmp_path / "boards" / "x.json", b"{}")
    assert path.stat().st_mode & 0o777 == 0o644
