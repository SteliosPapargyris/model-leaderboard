"""Station data for the graphics of the simple view (mlb.export.graphics, 25 Dec 2026): the text code, the hundred typical
misses, the day chosen, the files by hand, and that a failure there never holds back the boards."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mlb import config, io, schema
from mlb.export import graphics as g
from mlb.export import json_export
from mlb.score import aggregate
from mlb.score import rain as srain

NOW = datetime(2026, 8, 20, 15, tzinfo=timezone.utc)
DAY = datetime(2026, 8, 20, 12, tzinfo=timezone.utc)      # the newest day of the 12 UTC runs: 12 UTC + 2 h is past
#: station -> what it measured, tenths of a degree
MEASURED = {"M:LGAV": 312, "S:16622": 255, "S:01001": -34}


def station_table() -> pd.DataFrame:
    rows = [("M:LGAV", "Athens/Venizelos Intl", 37.9364, 23.9445, "GR", True, True),
            ("S:01001", "JAN MAYEN", 70.9331, -8.6667, None, True, False),
            ("S:16622", "THESSALONIKI (AIRPOR", 40.52, 22.97, "GR", True, True),
            ("S:94767", "SYDNEY AIRPORT AMO", -33.9465, 151.1731, None, False, False)]
    df = pd.DataFrame(rows, columns=["station_id", "name", "lat", "lon", "country", "is_europe", "is_greece"])
    return df.assign(elev_m=10.0, wmo_id=None, icao=None, station_type="unknown", source="test")


def pair_rows(run: datetime, lead: int, model: str, miss: dict[str, int], *, flags: dict[str, int] | None = None,
              measured: dict[str, int] | None = None, variable: str = "t2m") -> list[dict]:
    out = []
    for st, e in miss.items():
        o = (measured or MEASURED)[st]
        out.append(dict(model=model, run_init=run, run_hour=run.hour, lead_h=lead, valid_time=run + timedelta(hours=lead),
                        station_id=st, variable=variable, fc_raw=(o + e) / 10, fc_corr=(o + e) / 10, obs=o / 10,
                        obs_time=run + timedelta(hours=lead), dz_m=0.0, qc_flag=(flags or {}).get(st, 0),
                        is_europe=True, is_greece=st != "S:01001"))
    return out


def write_day(d, valid: datetime = DAY, days=range(1, 11), **kw) -> None:
    for k in days:
        run = valid - timedelta(days=k)
        rows = pair_rows(run, 24 * k, "ifs025", {"M:LGAV": k, "S:16622": -20 - k, "S:01001": 3 * k}, **kw)
        rows += pair_rows(run, 24 * k, "aifs_single", {"M:LGAV": 0, "S:16622": 20, "S:01001": -160}, **kw)
        if k <= 5:  # a model whose forecasts end after five days
            rows += pair_rows(run, 24 * k, "gfs025", {"M:LGAV": 7, "S:16622": 7, "S:01001": 7}, **kw)
        io.write_pairs(pd.DataFrame(rows), d)


# ---------------------------------------------------------------- text code


def test_codes_need_no_escape_and_come_back():
    assert len({*g._CODES.tolist()}) == 91 and not {34, 92, 32} & set(g._CODES.tolist())
    text = g.encode_levels(np.arange(91), np.ones(91, dtype=bool))
    assert json.dumps(text) == f'"{text}"'
    assert g.decode_levels(text, g.MISS_LEVELS) == list(g.MISS_LEVELS)
    assert g.decode_levels(g.encode_levels(np.array([45, 0]), np.array([True, False])), g.MISS_LEVELS) == [0, None]
    v = np.array([-1000, -999, 0, 312, 7280, 9999])
    held = np.array([True, True, True, True, True, False])
    assert g.decode_tenths(g.encode_tenths(v, held, -1000), -1000) == [-1000, -999, 0, 312, 7280, None]


@pytest.mark.parametrize("limit", [20, 25])
def test_a_miss_keeps_its_side_of_the_limit(limit):
    e = np.arange(-300, 301)
    back = np.array(g.MISS_LEVELS)[g.miss_steps(e, limit)]
    assert ((np.abs(e) <= limit) == (np.abs(back) <= limit)).all()
    assert (np.sign(back) * np.sign(e) >= 0).all() and back[300] == 0
    near = np.abs(e) <= 50
    assert np.abs(back - e)[near].max() <= 2 and np.abs(back - e)[np.abs(e) <= 150].max() <= 3
    assert back.max() == 150 and (np.diff(back) >= 0).all()


def test_rain_steps_never_reach_the_next_threshold():
    mm10 = np.arange(0, 12000)
    back = np.array(g.RAIN_LEVELS)[g.rain_steps(mm10)]
    assert (back <= mm10).all()
    for t in config.RAIN_THRESHOLDS_MM:
        assert ((back >= 10 * t) == (mm10 >= 10 * t)).all()


def test_the_page_reads_the_code_the_same_way(tmp_path):
    """The two lines of JavaScript the page decodes with, run in node on every character."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    text = " " + g.encode_levels(np.arange(91), np.ones(91, dtype=bool))
    js = ("const L=" + json.dumps(list(g.MISS_LEVELS)) + ",t=" + json.dumps(text) + ";"
          "console.log(JSON.stringify([...t].map((_,i)=>{const c=t.charCodeAt(i);return c===32?null:L[c>92?c-36:c-35]})))")
    out = subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [None, *g.MISS_LEVELS]


# ---------------------------------------------------------------- the hundred misses


def counts_of(sizes: dict[int, int]) -> np.ndarray:
    c = np.zeros(2 * g.CLIP + 1, dtype="int64")
    for e, n in sizes.items():
        c[e + g.CLIP] = n
    return c


def test_hundred_by_hand():
    # 200 cases: 120 within 2.0 (60 at -1.0, 60 at +2.0), 60 too low (-3.0), 20 too high (15 at +2.1, 5 at +9.0)
    c = counts_of({-30: 60, -10: 60, 20: 60, 21: 15, 90: 5})
    dots = g.hundred(c, 60, 20)
    assert len(dots) == 100 and dots == sorted(dots)
    assert [dots.count(x) for x in (-30, -10, 20, 21, 90)] == [30, 30, 30, 8, 2]     # 10 too high: 7.5 and 2.5 of them
    # the printed number wins over the cases' own share, which only rounding can move
    assert sum(abs(x) <= 20 for x in g.hundred(c, 61, 20)) == 61
    text = g.spread_text(c, 0.6, 2.0)
    back = g.decode_levels(text, g.MISS_LEVELS)
    assert len(text) == 100 and sum(abs(x) <= 20 for x in back) == 60 and back.count(22) == 8   # 2.1 is shown as 2.2, outside
    assert g.spread_text(c, None, 2.0) is None and g.spread_text(counts_of({}), 0.6, 2.0) is None
    assert g.hundred(counts_of({0: 5}), 100, 20) == [0] * 100
    # shares the cases cannot give (a stale count) make no picture rather than a wrong one
    assert g.spread_text(counts_of({0: 5}), 0.9, 2.0) is None


# ---------------------------------------------------------------- the day


def test_newest_day_waits_for_its_reports():
    a, b, c = (DAY - timedelta(days=k) for k in (2, 1, 0))
    assert g.newest_day({a: 1000, b: 990, c: 800}) == c
    assert g.newest_day({a: 1000, b: 990, c: 799}) == b
    assert g.newest_day({a: 0, b: 0, c: 0}) is None and g.newest_day({}) is None


def read(files: dict[str, bytes], name: str) -> dict:
    return json.loads(files[name])


def test_day_by_hand(data_dir):
    write_day(data_dir)
    days = g.day_boards(NOW, data_dir)
    assert [(d.param, d.run_hour, d.valid) for d in days] == [("t2m", 12, DAY)]
    files = g.day_files(days, station_table())
    assert sorted(files) == ["names.json", "places.json", "t2m_12.json", "t2m_12_aifs_single.json", "t2m_12_gfs025.json",
                             "t2m_12_ifs025.json", "t2m_12_t0.json"]
    places, names, head = read(files, "places.json"), read(files, "names.json"), read(files, "t2m_12.json")
    assert places["n"] == 3 and places["region"] == "313"                                # sorted by id, Jan Mayen second
    assert g.decode_coordinates(places["lat"]).tolist() == [37.94, 70.93, 40.52]
    assert g.decode_coordinates(places["lon"]).tolist() == [23.94, -8.67, 22.97]
    assert names == {"schema_version": 1, "names": ["Athens/Venizelos Intl", "Jan Mayen", "Thessaloniki"], "country": ["GR", None, "GR"]}
    assert head["valid"] == "2026-08-20T12:00:00Z" and head["leads"] == [24 * k for k in range(1, 11)] and head["limit"] == 20
    assert head["models"] == ["ifs025", "aifs_single", "gfs025"]
    assert g.decode_tenths(head["obs"], head["zero"]) == [312, -34, 255]
    ifs, gfs, aifs = (read(files, f"t2m_12_{m}.json")["miss"] for m in ("ifs025", "gfs025", "aifs_single"))
    at = lambda text: g.decode_levels(text, head["levels"])
    assert at(ifs[0]) == [0, 2, -22] and at(ifs[9]) == [10, 30, -30]     # k, 3k and -20-k tenths; 2.1 stays outside 2.0
    assert at(gfs[4]) == [6, 6, 6] and gfs[5:] == [None] * 5
    assert at(aifs[0]) == [0, -150, 20]                                   # 16.0 too cold is shown as 15 or more
    town = read(files, "t2m_12_t0.json")
    assert town["at"] == [0, 1, 2]
    assert [g.decode_tenths(t, head["zero"])[1] for t in town["fc"]["ifs025"]] == [-34 + 3 * k for k in range(1, 11)]
    assert g.decode_tenths(town["fc"]["aifs_single"][0], head["zero"])[1] == -194 and town["fc"]["gfs025"][9] is None


def test_day_uses_the_cases_of_the_scores(data_dir):
    """A report that failed a check, or a station one model does not hold, is in neither; and the counts equal the daily
    sums, which another code path makes."""
    run = DAY - timedelta(days=1)
    rows = pair_rows(run, 24, "ifs025", {"M:LGAV": 1, "S:16622": 30, "S:01001": 5}, flags={"S:01001": 1})
    rows += pair_rows(run, 24, "gfs025", {"M:LGAV": 25, "S:01001": 5}, flags={"S:01001": 1})
    io.write_pairs(pd.DataFrame(rows), data_dir)
    aggregate.score_run(run, data_dir=data_dir)
    (day,) = g.day_boards(NOW, data_dir)
    assert day.miss["ifs025", 24].to_dict() == {"M:LGAV": 1} and day.miss["gfs025", 24].to_dict() == {"M:LGAV": 25}
    sums = io.read_daily_sums(run.date(), run.date(), data_dir)
    sums = sums.assign(date=pd.to_datetime(sums["date"]).dt.date)
    assert g.check_day(day, sums) == (2, 0)
    assert g.check_day(day, sums.assign(n=sums["n"] + 1)) == (2, 2)
    old = sums.assign(n_close=pd.array([pd.NA] * len(sums), dtype="Int32"))      # sums from before 24 Dec 2026
    assert g.check_day(day, old) == (2, 0)


def test_a_half_empty_newest_day_is_passed_over(data_dir):
    write_day(data_dir, valid=DAY - timedelta(days=1), days=(1,))
    io.write_pairs(pd.DataFrame(pair_rows(DAY - timedelta(days=1), 24, "ifs025", {"M:LGAV": 1})), data_dir)
    (day,) = g.day_boards(NOW, data_dir)
    assert day.valid == DAY - timedelta(days=1)


def test_day_of_rain(data_dir):
    end = datetime(2026, 8, 20, 6, tzinfo=timezone.utc)
    for lead in (30, 54):
        run = end - timedelta(hours=lead)
        rows = [dict(model=m, run_init=run, run_hour=0, lead_h=lead, valid_time=end, station_id=st, fc=fc, obs=obs, truth="24h",
                     qc=qc, is_europe=True, is_greece=True)
                for m, fc in (("ifs025", 0.96), ("aifs_single", 12.34)) for st, obs, qc in (("S:16622", 1.0, 0), ("S:01001", 999.0, 1))]
        srain._write(pd.DataFrame(rows), srain.pairs_rain_path(run, data_dir), srain.PAIRS_RAIN)
    day = g.day_rain(NOW, data_dir)
    assert day.valid == end and day.leads == config.rain_leads(0) and day.obs.to_dict() == {"S:16622": 10}
    files = g.day_files([day], station_table())
    head = read(files, "precip24_00.json")
    assert head["limit"] is None and g.decode_tenths(head["obs"], head["zero"]) == [10]
    fc = read(files, "precip24_00_ifs025.json")["fc"]
    assert [g.decode_levels(t, head["levels"]) if t else None for t in fc[:3]] == [[9], [9], None]   # 0.96 mm is no rain day
    assert g.decode_tenths(read(files, "precip24_00_t0.json")["fc"]["aifs_single"][1], head["zero"]) == [123]


@pytest.mark.parametrize("name, plain", [
    ("Athens/Venizelos Intl", "Athens/Venizelos Intl"), ("THESSALONIKI (AIRPOR", "Thessaloniki"),
    ("HERAKLION (AIRPORT)", "Heraklion (Airport)"), ("ATHINAI/HELLINIKON", "Athinai/Hellinikon"),
    ("RIO DE JANEIRO AWS", "Rio de Janeiro AWS"), ("SAINT-DENIS D'ORAN", "Saint-Denis D'oran"), ("", None), (None, None),
    (float("nan"), None), ("ÅLESUND  IV", "Ålesund IV"), ("(AIRPORT", "(Airport")])
def test_plain_names(name, plain):
    assert g.plain_name(name) == plain


# ---------------------------------------------------------------- the export


def export(d, now=NOW):
    out = json_export.build_site(now=now, data_dir=d)
    return out, json.loads((out / "manifest.json").read_text())


def test_export_names_the_folder_and_keeps_only_two(data_dir):
    write_day(data_dir)
    io.write_stations(station_table(), data_dir)
    out, m1 = export(data_dir)
    schema.validate_manifest(m1)
    first = m1["graphics"]["dir"]
    assert m1["graphics"]["days"] == [{"param": "t2m", "run_hour": 12, "valid": "2026-08-20T12:00:00Z"}]
    assert g.folder_digest({p.name: p.read_bytes() for p in (out / first).iterdir()}) == first.split("/")[1]
    assert all(p.stat().st_mode & 0o777 == 0o644 for p in (out / first).iterdir()) and (out / first).stat().st_mode & 0o777 == 0o755
    (out / "graphics" / ".new.stopped").mkdir()
    assert export(data_dir)[1]["graphics"]["dir"] == first                       # nothing changed, nothing new
    assert not (out / "graphics" / ".new.stopped").exists()
    write_day(data_dir, measured={**MEASURED, "M:LGAV": 300})
    second = export(data_dir)[1]["graphics"]["dir"]
    write_day(data_dir, measured={**MEASURED, "M:LGAV": 290})
    third = export(data_dir)[1]["graphics"]["dir"]
    assert sorted(p.name for p in (out / "graphics").iterdir()) == sorted(x.split("/")[1] for x in (second, third))


def test_a_failure_leaves_the_boards_and_the_last_folder(data_dir, monkeypatch, caplog):
    write_day(data_dir)
    io.write_stations(station_table(), data_dir)
    _, m1 = export(data_dir)
    monkeypatch.setattr(g, "day_files", lambda *a: 1 / 0)
    out, m2 = export(data_dir, NOW + timedelta(minutes=30))
    assert m2["graphics"] == m1["graphics"] and m2["generated_at"] != m1["generated_at"] and (out / m2["graphics"]["dir"]).is_dir()
    assert "could not be made" in caplog.text
    shutil.rmtree(out / m1["graphics"]["dir"])
    assert "graphics" not in export(data_dir, NOW + timedelta(minutes=60))[1]


def test_board_spread_agrees_with_the_printed_share(data_dir):
    """Real code paths end to end: pairs -> daily sums -> board. On every board and whole-day lead time as many dots lie
    within the limit as the page prints, too low and too high ones on their sides."""
    rng = np.random.default_rng(5)
    ids = [f"S:{16600 + i}" for i in range(40)]
    st = pd.DataFrame({"station_id": ids, "name": ids, "lat": 38.0, "lon": 23.0, "country": "GR", "is_europe": True, "is_greece": True,
                       "elev_m": 1.0, "wmo_id": None, "icao": None, "station_type": "unknown", "source": "test"})
    io.write_stations(st, data_dir)
    for k in range(1, 14):
        run = DAY - timedelta(days=k)
        rows = []
        measured = {s: int(x) for s, x in zip(ids, rng.normal(200, 40, 40))}
        for m, sd in (("ifs025", 18), ("aifs_single", 14), ("gfs025", 25)):
            for lead in (24, 48):
                rows += pair_rows(run, lead, m, {s: int(x) for s, x in zip(ids, rng.normal(3, sd, 40))}, measured=measured)
        io.write_pairs(pd.DataFrame(rows), data_dir)
        aggregate.score_run(run, data_dir=data_dir)
    out, man = export(data_dir)
    seen = 0
    for b in man["boards"]:
        if b["param"] != "t2m" or b["run_hour"] != 12 or b["region"] == "global":
            continue
        board = json.loads((out / b["file"]).read_text())
        schema.validate_board(board)
        sp = board["spread"]
        assert sp["leads"] == [24 * k for k in range(1, 11)]
        for m in board["models"]:
            for j, lead in enumerate(sp["leads"]):
                i = board["leads"].index(lead)
                text = sp["models"][m["model"]][j]
                assert (text is None) == (not m["in_sample"][i] or m["close_share"][i] is None)
                if text:
                    v = g.decode_levels(text, sp["levels"])
                    assert sum(abs(x) <= 20 for x in v) == round(100 * m["close_share"][i]) and v == sorted(v)
                    assert abs(sum(v) / 1000 - m["bias"][i]) < 0.12
                    seen += 1
        i = board["leads"].index(24)
        if board["usual"]["close_share"][i] is not None:
            v = g.decode_levels(sp["usual"][0], sp["levels"])
            assert sum(abs(x) <= 20 for x in v) == round(100 * board["usual"]["close_share"][i])
            seen += 1
    assert seen >= 2 * 2 * 3 * 2 + 2
