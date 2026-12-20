"""Observation QC flags: range, supersaturation, spike and persistence (dossier 6.4 items 1 to 3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from mlb import schema
from mlb.obs import rows_to_frame
from mlb.obs.qc import qc_flags

T0 = datetime(2026, 12, 19, 0, tzinfo=timezone.utc)
QC = schema.QC_FLAGS


def r(hours: float, value: float, var: str = "t2m", sid: str = "S:16716", flags: int = 0) -> dict:
    return {"station_id": sid, "obs_time": T0 + timedelta(hours=hours), "variable": var, "value": value,
            "period_h": None, "source": "SYNOP", "source_detail": "dwd_synop_bufr", "flags": flags,
            "message_hash": "0" * 16}


def test_range_flags() -> None:
    df = rows_to_frame([r(0, 61.0), r(0, 15.0, "td2m"), r(0, 243.1, "wspd10"), r(0, 1095.3, "mslp"),
                        r(0, 250.0, "psta"), r(0, 1013.0, "psta"), r(0, -0.5, "wspd10", sid="S:16622")])
    f = qc_flags(df).tolist()
    assert f == [QC["range"], 0, QC["range"], QC["range"], QC["range"], 0, QC["range"]]


def test_supersaturation_flags_both() -> None:
    df = rows_to_frame([r(0, 10.0), r(0, 10.2, "td2m"), r(0, 5.0, sid="S:16622"), r(0, 5.0, "td2m", sid="S:16622")])
    f = qc_flags(df).tolist()
    assert f == [QC["supersaturation"], QC["supersaturation"], 0, 0]    # Td = T is allowed


def test_spike_two_sided_and_one_sided() -> None:
    df = rows_to_frame([r(0, 10.0), r(3, 25.0), r(6, 11.0),                       # +15 then -14: spike
                        r(0, 10.0, sid="S:1"), r(3, 21.0, sid="S:1"), r(6, 22.0, sid="S:1"),   # a step, not a spike
                        r(0, 10.0, sid="S:2"), r(3, 31.0, sid="S:2")])            # one neighbour, 21 > 2 x 10
    f = qc_flags(df).tolist()
    assert f[1] == QC["spike"] and f[0] == 0 and f[2] == 0
    assert f[3:6] == [0, 0, 0]
    assert f[7] == QC["spike"]


def test_persistence_and_exemptions() -> None:
    same_t = [r(h, 7.0) for h in range(0, 25, 3)]                   # 9 reports, 24 h, all 7.0
    calm = [r(h, 0.0, "wspd10") for h in range(0, 25, 3)]          # calm is exempt
    short = [r(h, 5.0, sid="S:2") for h in range(0, 13, 3)]        # 12 h only
    df = rows_to_frame(same_t + calm + short)
    f = qc_flags(df).tolist()
    assert f[len(same_t) - 1] == QC["spike"] and f[0] == 0
    assert set(f[len(same_t):len(same_t) + len(calm)]) == {0}
    assert set(f[len(same_t) + len(calm):]) == {0}


def test_source_suspect_maps_to_obs_flagged() -> None:
    df = rows_to_frame([r(0, 10.0, flags=schema.OBS_FLAGS["source_suspect"])])
    assert qc_flags(df).tolist() == [QC["obs_flagged"]]


def test_qc_on_frames_read_back_from_the_archive(data_dir) -> None:
    """Parquet gives second-unit times; QC must work on them as on fresh frames."""
    from mlb import io
    df = rows_to_frame([r(0, 10.0), r(3, 25.0), r(6, 11.0)])
    io.write_obs(df, data_dir)
    back = io.read_obs(T0, T0 + timedelta(days=1), data_dir)
    assert qc_flags(back).tolist() == [0, QC["spike"], 0]


def test_whole_degree_values_skip_persistence() -> None:
    whole = schema.OBS_FLAGS["whole_degree"]
    df = rows_to_frame([r(h, 0.0, "td2m", flags=whole) for h in range(0, 25, 3)])
    assert set(qc_flags(df).tolist()) == {0}
