"""Schemas, rounding and the JSON export contract."""

from __future__ import annotations

import copy
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from mlb import config, schema
from tests.conftest import utc

RUN = utc(2026, 12, 17, 0)


def fc_frame(n_leads: int = 2) -> pd.DataFrame:
    rows = []
    for lead in config.LEADS[:n_leads]:
        rows.append({
            "model": "ifs025", "model_version": None, "run_init": RUN, "lead_h": lead,
            "valid_time": RUN + timedelta(hours=lead), "station_id": "M:LGAV", "variable": "t2m",
            "value": 4.86257, "accum_h": None, "cell_lat": 38.0, "cell_lon": 24.0, "cell_elev_m": 65.5557,
            "source_url": "https://example.invalid/f.grib2#bytes=0-9", "retrieved_at": utc(2026, 12, 18, 9),
        })
    return pd.DataFrame(rows)


def obs_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "station_id": ["S:16716", "M:LGAV"], "obs_time": [utc(2026, 12, 17, 6), utc(2026, 12, 17, 5, 50)],
        "variable": ["t2m", "t2m"], "value": [5.04, 5.0], "period_h": [None, None],
        "source": ["SYNOP", "METAR"], "source_detail": ["dwd_synop_bufr", "awc_metar_cache"],
        "flags": [0, schema.OBS_FLAGS["whole_degree"]], "message_hash": ["0123456789abcdef", "fedcba9876543210"],
    })


def pairs_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "model": ["ifs025", "aifs_single"], "run_init": [RUN, RUN], "run_hour": [0, 0], "lead_h": [6, 6],
        "valid_time": [RUN + timedelta(hours=6)] * 2, "station_id": ["M:LGAV"] * 2, "variable": ["t2m"] * 2,
        "fc_raw": [4.9, 5.3], "fc_corr": [5.1, 5.5], "obs": [5.0, 5.0], "obs_time": [utc(2026, 12, 17, 5, 50)] * 2,
        "dz_m": [-28.4, -28.4], "qc_flag": [0, 0], "is_europe": [True] * 2, "is_greece": [True] * 2,
    })


def sums_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "date": [date(2026, 12, 17)], "run_hour": [0], "model": ["ifs025"], "variable": ["t2m"],
        "region": ["greece"], "lead_h": [6], "n": [2], "sum_e": [0.1], "sum_e2": [0.05], "sum_abs_e": [0.3],
        "sum_f": [10.0], "sum_f2": [50.0], "sum_o": [9.9], "sum_o2": [49.0], "sum_fo": [49.5], "n_large_err": [0],
        "n_close": [2],
    })


@pytest.mark.parametrize("x, expected", [
    (14.24, 14.2), (14.25, 14.3), (-14.25, -14.3), (-0.04, 0.0), (0.05, 0.1), (-0.05, -0.1),
    (0.15, 0.2), (0.25, 0.3), (2.0, 2.0), (1013.249, 1013.2), (-73.78, -73.8),
    # float noise from a conversion must not decide the half (seen live at KJFK, AIGFS 20 Dec 00Z +12 h):
    (272.8 - 273.15, -0.4), (float(np.float32(6.35)), 6.4), (284.5 - 273.15, 11.4),
])
def test_round01_known_answers(x, expected):
    got = schema.round01(x)
    assert got == expected
    assert not (got == 0 and np.signbit(got))  # never -0.0


def test_round01_arrays_series_and_nan():
    arr = schema.round01(np.array([1.26, np.nan, -2.35]))
    assert arr[0] == 1.3 and np.isnan(arr[1]) and arr[2] == -2.4
    s = schema.round01(pd.Series([0.04, 0.06], index=[5, 7], name="v"))
    assert s.tolist() == [0.0, 0.1] and s.index.tolist() == [5, 7] and s.name == "v"


def test_float32_storage_round_trips_through_round01():
    t = schema.to_table(fc_frame(), schema.FC)
    stored = t.column("value").to_pylist()
    assert stored[0] != 4.9  # float32 cannot hold 4.9 exactly
    assert schema.round01(stored[0]) == 4.9
    assert schema.round01(t.column("cell_elev_m").to_pylist()[0]) == 65.6


def test_every_table_validates_and_keeps_its_types():
    for frame, sch in ((fc_frame(), schema.FC), (obs_frame(), schema.OBS), (pairs_frame(), schema.PAIRS),
                       (sums_frame(), schema.DAILY_SUMS)):
        t = schema.to_table(frame, sch)
        assert t.schema.equals(sch, check_metadata=False)
        assert t.schema.metadata == sch.metadata
        back = schema.validate_frame(frame, sch)
        assert list(back.columns) == sch.names


def test_keys_and_names():
    assert schema.KEYS["fc"] == ("model", "run_init", "lead_h", "station_id", "variable", "accum_h")
    assert schema.KEYS["obs"] == ("station_id", "obs_time", "variable", "period_h")
    assert schema.KEYS["pairs"] == ("model", "run_init", "lead_h", "station_id", "variable")
    assert schema.KEYS["daily_sums"] == ("date", "run_hour", "model", "variable", "region", "lead_h")
    assert schema.KEYS["stations"] == ("station_id",)
    assert {schema.schema_name(s) for s in schema.SCHEMAS.values()} == set(schema.SCHEMAS)
    for s in schema.SCHEMAS.values():
        assert all(doc for doc in schema.column_docs(s).values())


def test_missing_and_extra_columns():
    with pytest.raises(schema.SchemaError, match="missing columns"):
        schema.to_table(fc_frame().drop(columns=["cell_lat"]), schema.FC)
    with pytest.raises(schema.SchemaError, match="unexpected columns"):
        schema.to_table(fc_frame().assign(extra=1), schema.FC)


def test_nulls_in_non_nullable_column():
    df = fc_frame()
    df.loc[0, "value"] = np.nan
    with pytest.raises(schema.SchemaError, match="null"):
        schema.to_table(df, schema.FC)


def test_naive_times_are_refused():
    df = fc_frame()
    df["run_init"] = [datetime(2026, 12, 17, 0)] * len(df)
    with pytest.raises(schema.SchemaError, match="timezone"):
        schema.to_table(df, schema.FC)
    df = fc_frame()
    df["valid_time"] = pd.to_datetime(df["valid_time"]).dt.tz_localize(None)
    with pytest.raises(schema.SchemaError, match="naive"):
        schema.to_table(df, schema.FC)


def test_vocabulary_patterns_and_bounds():
    with pytest.raises(schema.SchemaError, match="not allowed"):
        schema.to_table(fc_frame().assign(model="ifs_hres"), schema.FC)
    with pytest.raises(schema.SchemaError, match="not allowed"):
        schema.to_table(fc_frame().assign(variable="temperature"), schema.FC)
    with pytest.raises(schema.SchemaError, match="do not match"):
        schema.to_table(fc_frame().assign(station_id="LGAV"), schema.FC)
    with pytest.raises(schema.SchemaError, match="above"):
        schema.to_table(fc_frame().assign(cell_lat=91.0), schema.FC)
    with pytest.raises(schema.SchemaError, match="not allowed"):
        schema.to_table(obs_frame().assign(source_detail="ogimet"), schema.OBS)
    # PAIRS hold board parameters only
    with pytest.raises(schema.SchemaError, match="not allowed"):
        schema.to_table(pairs_frame().assign(variable="rh2m"), schema.PAIRS)


def test_station_id_forms():
    import re
    ok = ["S:16716", "S:0-20000-0-16716", "M:LGAV", "M:K1A0"]
    bad = ["16716", "S:1671", "M:lgav", "M:LGAVX", "X:LGAV"]
    assert all(re.fullmatch(schema.STATION_ID_PATTERN, s) for s in ok)
    assert not any(re.fullmatch(schema.STATION_ID_PATTERN, s) for s in bad)


def test_valid_time_and_run_hour_invariants():
    df = fc_frame()
    df.loc[1, "valid_time"] = df.loc[1, "valid_time"] + timedelta(hours=1)
    with pytest.raises(schema.SchemaError, match="valid_time"):
        schema.to_table(df, schema.FC)
    with pytest.raises(schema.SchemaError, match="run_hour"):
        schema.to_table(pairs_frame().assign(run_hour=12), schema.PAIRS)


def test_empty_frames():
    for s in schema.SCHEMAS.values():
        e = schema.empty_frame(s)
        assert len(e) == 0 and list(e.columns) == s.names
        assert schema.to_table(e, s).num_rows == 0


def test_daily_sums_date_must_be_a_date():
    df = sums_frame()
    df["date"] = [datetime(2026, 12, 17, tzinfo=timezone.utc)]
    t = schema.to_table(df, schema.DAILY_SUMS)  # aware datetime -> its UTC date
    assert t.column("date").to_pylist() == [date(2026, 12, 17)]
    df["date"] = [datetime(2026, 12, 17)]
    with pytest.raises(schema.SchemaError):
        schema.to_table(df, schema.DAILY_SUMS)


def test_flags_are_distinct_bits():
    for flags in (schema.OBS_FLAGS, schema.QC_FLAGS):
        bits = list(flags.values())
        assert all(b and (b & (b - 1)) == 0 for b in bits) and len(set(bits)) == len(bits)
    assert schema.QC_OK == 0


def test_iso_utc():
    assert schema.iso_utc(utc(2026, 12, 18)) == "2026-12-18T00:00:00Z"
    assert schema.iso_utc(datetime(2026, 12, 18, 2, tzinfo=timezone(timedelta(hours=2)))) == "2026-12-18T00:00:00Z"
    with pytest.raises(schema.SchemaError):
        schema.iso_utc(datetime(2026, 12, 18))


def test_board_and_manifest_examples_validate():
    schema.validate_board(schema.BOARD_EXAMPLE, leads=None)
    schema.validate_manifest(schema.MANIFEST_EXAMPLE)
    with pytest.raises(schema.SchemaError, match="config.LEADS"):
        schema.validate_board(schema.BOARD_EXAMPLE)  # the example has 3 leads, real boards 40


def test_board_example_skill_is_consistent_with_its_rmse():
    ref, other = schema.BOARD_EXAMPLE["models"]
    for r, o, s in zip(ref["rmse"], other["rmse"], other["skill_pct"]):
        assert round(100 * (1 - o / r), 1) == s


def test_board_validation_catches_errors():
    b = copy.deepcopy(schema.BOARD_EXAMPLE)
    b["models"][0]["rmse"] = b["models"][0]["rmse"][:2]
    with pytest.raises(schema.SchemaError, match="rmse"):
        schema.validate_board(b, leads=None)
    b = copy.deepcopy(schema.BOARD_EXAMPLE)
    b["models"][0]["rank"][0] = "first"
    with pytest.raises(schema.SchemaError, match="bad rank"):
        schema.validate_board(b, leads=None)
    b = copy.deepcopy(schema.BOARD_EXAMPLE)
    b["extra"] = 1
    with pytest.raises(schema.SchemaError, match="unexpected"):
        schema.validate_board(b, leads=None)
    m = copy.deepcopy(schema.MANIFEST_EXAMPLE)
    del m["boards"][0]["file"]
    with pytest.raises(schema.SchemaError):
        schema.validate_manifest(m)


def test_board_path_template():
    name = schema.BOARD_PATH_TEMPLATE.format(param="t2m", region="global", run_hour=0, window="30d",
                                             digest="3f9a1c07be")
    assert name == "boards/t2m_global_00z_30d.3f9a1c07be.json"
    assert name == schema.MANIFEST_EXAMPLE["boards"][0]["file"]


def test_schema_types_of_key_columns():
    assert schema.FC.field("run_init").type == pa.timestamp("s", tz="UTC")
    assert schema.FC.field("value").type == pa.float32()
    assert schema.PAIRS.field("lead_h").type == pa.int16()
    assert schema.DAILY_SUMS.field("date").type == pa.date32()
