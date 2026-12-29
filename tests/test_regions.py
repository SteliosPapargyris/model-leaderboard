"""The best model of every region (mlb.export.regions, 29 Dec 2026): the grid, the counts, and when a region has a winner."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mlb import config, io
from mlb.export import graphics as g
from mlb.export import json_export
from mlb.export import regions as r
from tests.test_graphics import pair_rows, station_table

NOW = datetime(2026, 8, 20, 15, tzinfo=timezone.utc)


@pytest.mark.parametrize("n", sorted(r.GRIDS.values()))
def test_the_grid_covers_the_earth_once(n):
    middle, corners = r.grid(n)
    assert len(middle) == 10 * n * n + 2
    assert sorted({len(c) for c in corners}) == [5, 6] and sum(len(c) == 5 for c in corners) == 12
    # flat areas of the regions, blown up to the sphere, add up to it, and none is much larger than the rest
    area = np.array([0.5 * abs(sum(np.cross(a, b) @ m for a, b in zip(c, np.roll(c, -1, axis=0)))) for m, c in zip(middle, corners)])
    assert abs(area.sum() / (4 * np.pi) - 1) < 0.02
    assert area.max() / area.min() < 2.2
    # a point belongs to the region whose corners surround it: its nearest middle
    rng = np.random.default_rng(1)
    p = rng.normal(size=(400, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    for q, i in zip(p, np.argmax(p @ middle.T, axis=1)):
        c = corners[i]
        side = [np.cross(a, b) @ q for a, b in zip(c, np.roll(c, -1, axis=0))]
        assert min(side) > -1e-9 or max(side) < 1e-9


def daily(rng, p, cases, days, alike=0.0):
    """Close forecasts per model and day: chance p of each model, and a day that is easy or hard for all."""
    hard = rng.normal(0, alike, size=days)
    return np.array([[rng.binomial(cases, min(1, max(0, x + h))) for h in hard] for x in p], dtype="float64")


def test_a_winner_is_ahead_of_every_other_model():
    n = np.full((4, 13), 100.0)
    k = np.zeros((3, 4, 13))
    k[:, 0] = [[90] * 13, [80] * 13, [70] * 13]                         # clear
    k[:, 1] = [[80] * 13, [80] * 13, [70] * 13]                         # two in front
    k[:, 2] = [[80] * 13, [75] * 13, [100, 40] * 6 + [97]]             # the third is behind, but not on every day
    k[:, 3] = [[90] * 13, [80] * 13, [70] * 13]
    n[3, 9:] = 0
    k[:, 3, 9:] = 0                                                      # 9 days: too few
    assert r.winners(n, k, key=("t",)).tolist() == [0, -1, -1, -1]
    # the order of the models and the other regions change nothing
    assert r.winners(n[:1], k[[2, 1, 0]][:, :1], key=("t",)).tolist() == [2]


def test_equal_models_rarely_have_a_winner():
    rng = np.random.default_rng(3)
    n = np.full((600, 13), 40.0)
    k = np.stack([daily(rng, [0.7] * 7, 40, 13, 0.08) for _ in range(600)], axis=1)
    assert np.mean(r.winners(n, k, key=("same",)) >= 0) < 0.08
    k = np.stack([daily(rng, [0.7] * 6 + [0.9], 40, 13, 0.05) for _ in range(200)], axis=1)
    assert np.mean(r.winners(n[:200], k, key=("one",)) == 6) > 0.9


def slow_winners(n, k, key):
    """The rule as it is written down: the interval of every difference in every region, by the quantile itself."""
    from mlb.score import bootstrap
    idx = bootstrap.block_indices(n.shape[1], rng=bootstrap.rng_for(*key, n.shape[1]))
    out = []
    for c in range(k.shape[1]):
        best = k[:, c].sum(axis=1).argmax()
        with np.errstate(invalid="ignore", divide="ignore"):
            lo = [np.nanquantile((k[best, c] - k[m, c])[idx].sum(axis=1) / n[c][idx].sum(axis=1), (1 - config.BOOTSTRAP.level) / 2)
                  for m in range(len(k)) if m != best]
        out.append(best if (n[c] > 0).sum() >= config.GROUP_MIN_DAYS and min(lo) > 0 else -1)
    return out


@pytest.mark.parametrize("days", [10, 13, 30])
def test_the_quick_way_gives_the_winners_of_the_slow_one(days):
    rng = np.random.default_rng(days)
    n = rng.integers(0, 40, size=(150, days)).astype("float64")
    n[::7, : days // 3] = 0                                              # some with days without cases
    p = np.clip(0.75 + np.linspace(0, 0.12, 5)[:, None, None] * rng.integers(0, 3, size=(1, 150, 1)) + rng.normal(0, 0.05, (5, 150, days)), 0, 1)
    k = rng.binomial(n.astype(int)[None].repeat(5, 0), p).astype("float64")
    got = r.winners(n, k, key=("same", days)).tolist()
    assert got == slow_winners(n, k, ("same", days))
    assert 5 < sum(x >= 0 for x in got) < 145


def test_the_counts_stay_small():
    """29 Dec 2026: kept as tables with Python dates they took over 1 GB on the server, and the export ran out of its hour."""
    c = r.RegionCounts(station_table())
    q = pd.MultiIndex.from_product([list(r.GRIDS), [24, 48], ["ifs025", "geml"], pd.date_range("2026-08-01", periods=13), range(300)],
                                   names=["grid", "lead_h", "model", "d", "cell"]).to_frame(index=False).assign(n=9, k=7, st=6)
    q.loc[q["model"] == "geml", "k"] = 5
    c.add(q, variable="t2m", run_hour=12)
    assert sum(v.nbytes for x in c._c.values() for v in x.values()) <= 24 * len(q)
    dates = [d.date() for d in pd.date_range("2026-08-03", periods=4)][::-1]                # not in order, not all
    cells, st, n, k = c.of("t2m", 12, 48, ["geml", "ifs025"], dates, "near")
    assert len(cells) == 300 and (st == 6).all() and n.shape == (300, 4) and (n == 9).all()
    assert (k[0] == 5).all() and (k[1] == 7).all()
    assert len(c.of("t2m", 12, 48, ["geml"], [], "near")[0]) == 0 and len(c.of("mslp", 0, 24, ["geml"], dates, "far")[0]) == 0


def test_the_whole_map_takes_seconds():
    """What the server does for one weather, hour and day ahead, 80 times per export: it has to stay far under a second."""
    import time
    rng = np.random.default_rng(4)
    n = rng.integers(5, 60, size=(820, 30)).astype("float64")
    k = rng.binomial(n.astype(int)[None].repeat(9, 0), 0.8).astype("float64")
    t = time.process_time()
    r.winners(n, k, key=("time",))
    assert time.process_time() - t < 10


def test_from_pairs_to_the_files(tmp_path):
    """Two regions in the tests' station list hold too few stations; with more of them the files say who won where."""
    base = station_table()
    many = [base]
    for j in range(6):  # stations round Athens and round Sydney
        for k in (0, 3):
            row = base.iloc[[k]].copy()
            row["station_id"] = f"M:X{k}{j}A"
            row["lat"] += 0.1 * j
            many.append(row)
    st = pd.concat(many, ignore_index=True)
    io.write_stations(st, tmp_path)
    here = [s for s in st["station_id"] if s.startswith("M:X")]
    measured = {s: 200 for s in here}
    for d in range(1, 15):
        run = datetime(2026, 8, 20, 12, tzinfo=timezone.utc) - timedelta(days=d)
        rows = []
        for m, north, south in (("ifs025", 5, 90), ("aifs_single", 90, 5), ("gfs025", 60, 60)):
            rows += pair_rows(run, 24, m, {s: north if s.startswith("M:X0") else south for s in here}, measured=measured)
        io.write_pairs(pd.DataFrame(rows), tmp_path)
        from mlb.score import aggregate
        aggregate.score_run(run, data_dir=tmp_path)
    out = json_export.build_site(out_dir=tmp_path / "site", now=NOW, data_dir=tmp_path)
    M = json.loads((out / "manifest.json").read_text())
    assert M["graphics"]["regions"] == [{"param": "t2m", "run_hour": 12}]
    folder = out / M["graphics"]["dir"]
    cells = json.loads((folder / "cells.json").read_text())["grids"]
    f = json.loads((folder / "regions_t2m_12.json").read_text())
    assert f["leads"][0] == 24 and f["days"][0] == 14 and f["grids"]["far"]["best"][1] is None
    for name in r.GRIDS:
        c, x = cells[name], f["grids"][name]
        lat = g.decode_coordinates(c["lat"])
        assert c["n"] == 2 and len(g.decode_coordinates(c["clat"])) == sum(map(int, c["corners"]))
        won = [None if ch == " " else f["models"][g.decode_levels(ch, range(91))[0]] for ch in x["best"][0]]
        assert {(la > 0): m for la, m in zip(lat, won)} == {True: "ifs025", False: "aifs_single"}
        assert g.decode_tenths(x["stations"][0], 0) == [6, 6]
        shares = {m: g.decode_tenths(x["share"][m][0], 0) for m in f["models"]}
        assert sorted(shares["ifs025"]) == [0, 1000] and shares["gfs025"] == [0, 0]


def test_the_regions_are_checked_against_the_board(tmp_path, caplog):
    """Shares that two decimals cannot hold pass (29 Dec 2026: the board's rounded ones raised 79 false alarms of 80 on the
    first live run); a station that is in the pairs but not on the list, and a share that is off, are named."""
    from mlb.score import aggregate
    base = station_table()
    st = pd.concat([base.iloc[[0]].assign(station_id=f"M:Y{j}AA", lat=lambda x, j=j: x["lat"] + 0.1 * j) for j in range(7)], ignore_index=True)
    io.write_stations(st, tmp_path)
    here = list(st["station_id"])
    for d in range(1, 13):
        run = datetime(2026, 8, 20, 12, tzinfo=timezone.utc) - timedelta(days=d)
        rows = []
        for m, close in (("ifs025", 5), ("aifs_single", 3), ("gfs025", 2 if d % 2 else 1)):
            rows += pair_rows(run, 24, m, {s: 5 if j < close else 90 for j, s in enumerate(here)}, measured={s: 200 for s in here})
        io.write_pairs(pd.DataFrame(rows), tmp_path)
        aggregate.score_run(run, data_dir=tmp_path)
    json_export.build_site(out_dir=tmp_path / "a", now=NOW, data_dir=tmp_path)
    assert (tmp_path / "a" / "data").is_dir() and "do not give" not in caplog.text
    io.write_stations(st.iloc[1:], tmp_path)
    json_export.build_site(out_dir=tmp_path / "b", now=NOW, data_dir=tmp_path)
    assert "t2m 12 +24 h: the regions together do not give the numbers of the board: 72 cases of 84" in caplog.text
    # the same counts against a share that is half a point off
    counts = r.RegionCounts(st)
    json_export.pairs_numbers(NOW, tmp_path, areas=counts)
    dates = [(NOW - timedelta(days=d)).date() for d in range(1, 13)]
    key = dict(variable="t2m", run_hour=12, lead=24)
    assert r.check(counts, r.Sample(["ifs025"], dates, 84, {"ifs025": 5 / 7}), **key) == ""
    assert r.check(counts, r.Sample(["ifs025"], dates, 84, {"ifs025": 5 / 7 + 0.005}), **key) == "share of ifs025 off by -0.0050"
