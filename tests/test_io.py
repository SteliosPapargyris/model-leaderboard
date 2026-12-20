"""Parquet helpers: file names, atomic writes, idempotent merges."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from mlb import io, schema
from tests.conftest import utc
from tests.test_schema import fc_frame, pairs_frame, sums_frame

RUN = utc(2026, 12, 17, 0)


def obs_rows(values=(5.0, 6.0), times=(utc(2026, 12, 17, 23, 50), utc(2026, 12, 18, 0, 0))) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame({
        "station_id": ["M:LGAV"] * n, "obs_time": list(times), "variable": ["t2m"] * n, "value": list(values),
        "period_h": [None] * n, "source": ["METAR"] * n, "source_detail": ["awc_metar_cache"] * n,
        "flags": [0] * n, "message_hash": ["0123456789abcdef"] * n,
    })


def test_run_and_day_tags():
    assert io.run_tag(RUN) == "2026121700"
    assert io.run_tag(datetime(2026, 12, 17, 14, tzinfo=timezone(timedelta(hours=2)))) == "2026121712"
    assert io.parse_run_tag("2026121712") == utc(2026, 12, 17, 12)
    assert io.day_tag(date(2026, 12, 7)) == "20261207"
    with pytest.raises(ValueError):
        io.run_tag(datetime(2026, 12, 17))
    with pytest.raises(ValueError):
        io.run_tag(utc(2026, 12, 17, 0, 30))


def test_paths(data_dir):
    assert io.fc_path("aicon", RUN, data_dir) == data_dir / "fc" / "aicon" / "2026121700.parquet"
    assert io.provenance_path("aicon", RUN, data_dir).name == "2026121700.prov.json"
    assert io.obs_path(date(2026, 12, 17), data_dir) == data_dir / "obs" / "20261217.parquet"
    assert io.pairs_path(RUN, data_dir) == data_dir / "pairs" / "2026121700.parquet"
    assert io.daily_sums_path(date(2026, 12, 17), data_dir) == data_dir / "scores" / "daily_sums" / "20261217.parquet"
    with pytest.raises(KeyError):
        io.fc_path("pangu", RUN, data_dir)
    assert io.globs(data_dir)["fc"].endswith("fc/*/*.parquet")


def test_obs_split_by_utc_day_and_merge_keeps_newest(data_dir):
    paths = io.write_obs(obs_rows(), data_dir)
    assert [p.name for p in paths] == ["20261217.parquet", "20261218.parquet"]
    io.write_obs(obs_rows(), data_dir)  # same rows again: no duplicates
    io.write_obs(obs_rows(values=(5.4,), times=(utc(2026, 12, 17, 23, 50),)), data_dir)  # a correction
    got = io.read_obs(utc(2026, 12, 17), utc(2026, 12, 19), data_dir)
    assert len(got) == 2 and got["value"].tolist() == pytest.approx([5.4, 6.0])
    # half-open window and filters
    assert len(io.read_obs(utc(2026, 12, 17), utc(2026, 12, 18), data_dir)) == 1
    assert len(io.read_obs(utc(2026, 12, 17), utc(2026, 12, 19), data_dir, variables=["td2m"])) == 0
    assert len(io.read_obs(utc(2026, 12, 1), utc(2026, 12, 2), data_dir)) == 0


def test_fc_written_once(data_dir):
    path = io.write_fc(fc_frame(), data_dir=data_dir)
    assert path == io.fc_path("ifs025", RUN, data_dir) and io.fc_exists("ifs025", RUN, data_dir)
    assert io.write_fc(fc_frame(), data_dir=data_dir) is None
    changed = fc_frame().assign(value=7.0)
    assert io.write_fc(changed, force=True, data_dir=data_dir) == path
    assert io.read_fc("ifs025", RUN, data_dir)["value"].tolist() == pytest.approx([7.0, 7.0])
    assert io.list_fc_runs("ifs025", data_dir) == [RUN]
    assert io.list_fc_runs("gdps", data_dir) == []
    with pytest.raises(schema.SchemaError, match="duplicate"):
        io.write_fc(pd.concat([fc_frame(), fc_frame()]), force=True, data_dir=data_dir)
    with pytest.raises(schema.SchemaError, match="one model"):
        io.write_fc(pd.concat([fc_frame(), fc_frame().assign(model="icon")]), force=True, data_dir=data_dir)


def test_no_temporary_files_are_left(data_dir):
    io.write_fc(fc_frame(), data_dir=data_dir)
    io.write_obs(obs_rows(), data_dir)
    leftovers = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix != ".parquet"]
    assert leftovers == []


def test_pairs_partition_replace(data_dir):
    first = pd.concat([pairs_frame(), pairs_frame().assign(station_id="S:16716")], ignore_index=True)
    lead12 = pairs_frame().assign(lead_h=12, valid_time=RUN + timedelta(hours=12))
    io.write_pairs(pd.concat([first, lead12], ignore_index=True), data_dir)
    assert len(io.read_pairs([RUN], data_dir)) == 6
    # re-matching lead 6 with one station left removes the other station's old lead-6 rows
    io.write_pairs(pairs_frame(), data_dir)
    got = io.read_pairs([RUN], data_dir)
    assert len(got) == 4
    assert set(got.loc[got["lead_h"] == 6, "station_id"]) == {"M:LGAV"}
    assert (got["lead_h"] == 12).sum() == 2
    assert io.list_pairs_runs(data_dir) == [RUN]
    # rows come back sorted by the key
    assert got[list(schema.KEYS["pairs"])].equals(got[list(schema.KEYS["pairs"])].sort_values(list(schema.KEYS["pairs"])).reset_index(drop=True))


def test_daily_sums_partition_replace(data_dir):
    two_regions = pd.concat([sums_frame(), sums_frame().assign(region="global", n=9)], ignore_index=True)
    io.write_daily_sums(two_regions, data_dir)
    io.write_daily_sums(sums_frame().assign(n=3), data_dir)  # recomputed: only the greece row this time
    got = io.read_daily_sums(date(2026, 12, 16), date(2026, 12, 18), data_dir)
    assert got[["region", "n"]].values.tolist() == [["greece", 3]]
    other_lead = sums_frame().assign(lead_h=12)
    io.write_daily_sums(other_lead, data_dir)
    assert len(io.read_daily_sums(date(2026, 12, 17), date(2026, 12, 17), data_dir)) == 2


def test_stations_round_trip(stations, data_dir):
    io.write_stations(stations, data_dir)
    got = io.read_stations(data_dir)
    assert got["station_id"].tolist() == sorted(stations["station_id"])
    assert got.loc[got["station_id"] == "M:LGAV", "lat"].item() == 37.9364
    with pytest.raises(schema.SchemaError, match="duplicate"):
        io.write_stations(pd.concat([stations, stations]), data_dir)
    assert len(io.read_stations(data_dir / "elsewhere")) == 0


def test_pairs_arrow_merge_equals_pandas_merge(data_dir, tmp_path, monkeypatch):
    """The Arrow partition replace (memory-light, 20 Dec 2026) writes the same table as the pandas path."""
    import pyarrow.parquet as pq
    rows = []
    for lead in (6, 12, 18):
        for sid in ("M:LGAV", "S:16716", "S:16648"):
            rows.append(pairs_frame().assign(lead_h=lead, valid_time=RUN + timedelta(hours=lead), station_id=sid))
    full = pd.concat(rows, ignore_index=True)
    redo = full.loc[(full["lead_h"] == 12) & (full["station_id"] != "S:16648")].assign(obs=lambda x: x["obs"] + 1)

    def write(d):
        for lead in (18, 6, 12):  # out of order on purpose
            io.write_pairs(full.loc[full["lead_h"] == lead], d)
        io.write_pairs(redo, d)
        return pq.read_table(io.pairs_path(RUN, d))

    arrow = write(tmp_path / "arrow")
    monkeypatch.setitem(io.merge_frame.__globals__, "_merge_arrow", None)
    plain = write(tmp_path / "plain")
    dropped = int(((full["lead_h"] == 12) & (full["station_id"] == "S:16648")).sum())
    assert dropped > 0 and arrow.num_rows == len(full) - dropped  # those rows went with their partition
    assert arrow.equals(plain)
