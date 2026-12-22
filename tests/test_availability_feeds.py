"""Station availability judged per report type, on the slots our archive holds for it (qc.feed_slots).

Known answer from the live archive (RECORD.md, 22 Dec 2026): METAR back-filled from 20 Nov 2026, SYNOP
held only from 19 Dec 2026 (DWD keeps about 24 h). Under one window start for both, a SYNOP station
with every report since 19 Dec failed until the 16 Jan 2027 run.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pyarrow as pa

from mlb import io, schema
from mlb.score import match, qc
from tests.conftest import utc
from tests.test_score_known import A, B, DAY1, LEAD, STATIONS3, fc_frame, obs_frame, pairs_of, stations_frame

QCF = schema.QC_FLAGS
METAR_START = utc(2026, 11, 20)
SYNOP_START = utc(2026, 12, 19, 18)


def _rows(stations, slots, source="SYNOP"):
    return [{"station": s, "time": t + timedelta(minutes=10), "value": 1.0, "source": source}
            for s in stations for t in slots]


def _archive(until):
    """Ten METAR sites from 20 Nov, ten SYNOP stations from 19 Dec 18Z, plus S:20001 (every SYNOP
    slot) and S:20002 (only 00 and 12 UTC), as in the live archive of 22 Dec 2026."""
    metar = qc.synoptic_slots(METAR_START, until)
    synop = qc.synoptic_slots(SYNOP_START, until)
    rows = _rows([f"M:K{i:03d}" for i in range(10)], metar, "METAR")
    rows += _rows([f"S:3{i:04d}" for i in range(10)], synop)
    rows += _rows(["S:20001"], synop)
    rows += _rows(["S:20002"], [t for t in synop if t.hour in (0, 12)])
    return obs_frame(rows)


def test_synop_station_not_failed_for_the_archive_start():
    run = utc(2026, 12, 22, 12)
    obs = _archive(run)
    held = qc.feed_slots(obs.loc[obs["obs_time"] >= run - timedelta(days=30)])
    span = held.groupby("type")["slot"].agg(["min", "size"])
    assert span.loc["SYNOP", "min"] == SYNOP_START and span.loc["SYNOP", "size"] == 11  # 19 Dec 18Z to 22 Dec 06Z
    assert span.loc["METAR", "size"] == 120                                            # the whole window
    # 11 SYNOP slots < 7 days x 4: no SYNOP station is judged yet; every METAR site passes
    assert not len(qc.unavailable(obs, run - timedelta(days=30), run))
    # the rule before 22 Dec (window clipped at the archive's first day) failed S:20001 on these data
    whole = obs.loc[obs["source"] == "SYNOP"]
    expected_old = len(qc.synoptic_slots(run - timedelta(days=30), run))
    assert whole.loc[whole["station_id"] == "S:20001", "obs_time"].nunique() < 0.9 * expected_old


def test_synop_stations_judged_once_seven_days_held():
    run = utc(2026, 12, 27, 0)  # SYNOP slots 19 Dec 18Z to 26 Dec 18Z: 29 >= 28
    obs = _archive(run)
    bad = qc.unavailable(obs, run - timedelta(days=30), run)
    assert bad.values.tolist() == [["S:20002", "t2m"]]  # half its slots; S:20001 (all of them) passes


def test_feed_outage_is_not_held_against_stations():
    start, end = utc(2026, 11, 1), utc(2026, 12, 1)
    slots = qc.synoptic_slots(start, end)
    outage = set(slots[40:48])                  # two days in which our METAR feed held almost nothing
    alive = [t for t in slots if t not in outage]
    rows = _rows([f"M:K{i:03d}" for i in range(10)], alive, "METAR")
    rows += _rows(["M:K000"], slots[40:41], "METAR")  # one site got through: 1 of 10, under half
    rows += _rows(["M:K200"], alive[:96], "METAR")    # 96 of the 112 held slots: under 90 %, still fails
    obs = obs_frame(rows)
    held = qc.feed_slots(obs)
    assert len(held) == 112 and not (set(held["slot"]) & outage)
    assert qc.unavailable(obs, start, end).values.tolist() == [["M:K200", "t2m"]]


def test_stray_old_reports_do_not_open_the_feed():
    start, end = utc(2026, 11, 1), utc(2026, 12, 1)
    slots = qc.synoptic_slots(start, end)
    rows = _rows([f"S:3{i:04d}" for i in range(10)], slots[80:])  # SYNOP held from day 20
    rows += _rows(["S:39998", "S:39999"], slots[8:9])           # two stray reports on day 2
    held = qc.feed_slots(obs_frame(rows))
    assert held["slot"].min() == slots[80] and len(held) == 40


def test_linked_station_judged_where_both_feeds_are_held():
    """A SYNOP station whose linked METAR reports half the time: judged only where both feeds are held."""
    run = utc(2026, 12, 22, 12)
    metar = qc.synoptic_slots(METAR_START, run)
    synop = qc.synoptic_slots(SYNOP_START, run)
    rows = _rows([f"M:K{i:03d}" for i in range(10)], metar, "METAR")
    rows += _rows([f"S:3{i:04d}" for i in range(10)], synop)
    rows += _rows(["M:LGAV"], metar[::2], "METAR") + _rows(["S:16716"], synop)
    obs = obs_frame(rows)
    links = {"M:LGAV": "S:16716"}
    assert not len(qc.unavailable(obs, run - timedelta(days=30), run, links=links))
    # from 27 Dec both feeds hold 29 slots; the station has all of them through its SYNOP
    run2 = utc(2026, 12, 27, 0)
    rows2 = _rows([f"M:K{i:03d}" for i in range(10)], qc.synoptic_slots(METAR_START, run2), "METAR")
    rows2 += _rows([f"S:3{i:04d}" for i in range(10)], qc.synoptic_slots(SYNOP_START, run2))
    rows2 += _rows(["M:LGAV"], qc.synoptic_slots(METAR_START, run2)[::2], "METAR")
    rows2 += _rows(["S:16716"], qc.synoptic_slots(SYNOP_START, run2))
    assert not len(qc.unavailable(obs_frame(rows2), run2 - timedelta(days=30), run2, links=links))


# --------------------------------------------------------------------------------------------------
# The one-time rewrite of stored pairs
# --------------------------------------------------------------------------------------------------


def _three_station_pairs(unavailable):
    rows, orows = [], []
    for st in STATIONS3:
        for var in ("t2m", "wspd10"):
            orows.append({"station": st, "time": DAY1 + timedelta(hours=LEAD), "value": 5.0, "variable": var})
            for m in (A, B):
                rows.append({"model": m, "run": DAY1, "lead": LEAD, "station": st, "variable": var, "value": 5.5})
    return pairs_of(fc_frame(rows), obs_frame(orows), unavailable=unavailable)


def test_reflag_gives_the_bits_build_pairs_gives():
    u1 = pd.DataFrame({"station_id": ["S:10001", "S:10002"], "variable": ["t2m", "wspd10"]})
    u2 = pd.DataFrame({"station_id": ["S:10003"], "variable": ["t2m"]})
    old, want = _three_station_pairs(u1), _three_station_pairs(u2)
    got = qc.reflag_availability(pa.Table.from_pandas(old, preserve_index=False), u2).to_pandas()
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True), check_dtype=False)
    assert (want["qc_flag"] & QCF["availability"] != 0).sum() == 2        # S:10003 t2m, both models
    # the same set again: nothing to change
    assert qc.reflag_availability(pa.Table.from_pandas(want, preserve_index=False), u2) is None


def test_match_run_rewrites_old_pairs_once(tmp_path, monkeypatch):
    d = tmp_path / "data"
    io.write_stations(stations_frame(), d)
    run = DAY1
    io.write_obs(obs_frame([{"station": s, "time": run + timedelta(hours=LEAD), "value": 5.0} for s in STATIONS3]), d)
    fc = fc_frame([{"model": m, "run": run, "lead": LEAD, "station": s, "value": 5.5} for m in (A, B) for s in STATIONS3])
    for m in (A, B):
        io.write_fc(fc.loc[fc["model"] == m], data_dir=d)
    later = run + timedelta(days=20)                       # every lead final
    assert match.match_runs([run], data_dir=d, now=later) == 6
    assert match.qc_rules_current(run, d)
    p0 = io.read_pairs([run], d)
    assert (p0["qc_flag"] == 0).all()
    # a new rule version whose availability set holds S:10002: the stored file is rewritten once
    monkeypatch.setattr(qc, "QC_RULES_VERSION", "test rules")
    monkeypatch.setattr(match, "run_unavailable", lambda r, c, s: pd.DataFrame(
        {"station_id": ["S:10002"], "variable": ["t2m"]}))
    assert not match.qc_rules_current(run, d)
    match.match_runs([run], data_dir=d, now=later)
    p1 = io.read_pairs([run], d)
    flagged = p1.loc[(p1["qc_flag"] & QCF["availability"]) != 0, "station_id"].unique().tolist()
    assert flagged == ["S:10002"] and match.qc_rules_current(run, d)
    cols = [c for c in p1.columns if c != "qc_flag"]
    pd.testing.assert_frame_equal(p1[cols], p0[cols])       # nothing else moved
    mtime = io.pairs_path(run, d).stat().st_mtime_ns
    match.match_runs([run], data_dir=d, now=later)          # stamped: no second rewrite
    assert io.pairs_path(run, d).stat().st_mtime_ns == mtime
