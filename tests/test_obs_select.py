"""Report choice (dossier 6.4 item 7) and the OBS archive merge rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from mlb import io, schema
from mlb.obs import new_rows, obs_rows, rows_to_frame, write_new_obs
from mlb.obs.select import select_reports

T = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)


def row(sid: str, minutes: float, value: float, src: str = "awc_metar_cache", var: str = "t2m",
        flags: int = 0, h: str = "0" * 16) -> dict:
    return {"station_id": sid, "obs_time": T + timedelta(minutes=minutes), "variable": var, "value": value,
            "period_h": None, "source": "SYNOP" if src == "dwd_synop_bufr" else "METAR",
            "source_detail": src, "flags": flags, "message_hash": h}


def test_synop_before_metar_then_nearest_then_before() -> None:
    obs = rows_to_frame([row("S:16716", 0, 15.9, "dwd_synop_bufr"), row("M:LGAT", -10, 16.0),
                         row("M:LGAV", -10, 16.0), row("M:LGAV", 20, 17.0), row("M:LGAV", 10, 18.0),
                         row("M:LGAV", -40, 1.0), row("M:LGKR", 30, 9.0), row("M:LGKR", -30, 8.0)])
    stations = pd.DataFrame({"station_id": ["S:16716"], "icao": ["LGAT"]})
    out = select_reports(obs, [T], stations=stations).set_index("station_id")
    assert out.at["S:16716", "value"] == 15.9 and out.at["S:16716", "source_detail"] == "dwd_synop_bufr"
    assert out.at["M:LGAV", "value"] == 16.0                     # -10 and +10 tie: the earlier one
    assert out.at["M:LGKR", "value"] == 8.0                      # +-30 min, both in the window
    assert "M:LGAT" not in out.index                             # linked: folded into S:16716


def test_metar_fills_a_missing_synop_and_window_edges() -> None:
    obs = rows_to_frame([row("M:LGAT", 25, 16.0), row("S:16716", -45, 15.0, "dwd_synop_bufr")])
    stations = pd.DataFrame({"station_id": ["S:16716"], "icao": ["LGAT"]})
    out = select_reports(obs, [T], stations=stations)
    assert len(out) == 1 and out.iloc[0]["station_id"] == "S:16716" and out.iloc[0]["value"] == 16.0
    assert out.iloc[0]["report_station_id"] == "M:LGAT" and out.iloc[0]["dt_min"] == 25
    assert len(select_reports(obs, [T], window_min=20, stations=stations)) == 0


def test_period_variables_are_not_chosen_and_variables_kept_apart() -> None:
    r = row("S:16716", 0, 2.0, "dwd_synop_bufr", var="precip")
    r["period_h"] = 6.0
    obs = rows_to_frame([r, row("S:16716", 0, 1023.2, "dwd_synop_bufr", var="mslp"),
                         row("S:16716", 0, 15.9, "dwd_synop_bufr")])
    out = select_reports(obs, [T, T + timedelta(hours=6)], variables=None)
    assert sorted(out["variable"]) == ["mslp", "t2m"]


# --- archive merge ---------------------------------------------------------------------------------


def test_write_new_obs_is_idempotent_and_respects_corrections(data_dir) -> None:
    a = rows_to_frame([row("S:16716", 0, 15.9, "dwd_synop_bufr", h="a" * 16)])
    assert write_new_obs(a, data_dir) == 1
    assert write_new_obs(a, data_dir) == 0                        # same key, value and hash: a repeat
    corr = rows_to_frame([row("S:16716", 0, 15.5, "dwd_synop_bufr", flags=schema.OBS_FLAGS["corrected"], h="b" * 16)])
    assert write_new_obs(corr, data_dir) == 1
    late_original = rows_to_frame([row("S:16716", 0, 15.9, "dwd_synop_bufr", h="c" * 16)])
    assert write_new_obs(late_original, data_dir) == 0            # never undoes a correction
    got = io.read_obs(T - timedelta(hours=1), T + timedelta(hours=1), data_dir)
    assert got["value"].tolist() == [15.5]


def test_backfill_never_overwrites_live_rows(data_dir) -> None:
    live = rows_to_frame([row("M:LGAV", -10, 16.0, h="d" * 16)])
    write_new_obs(live, data_dir)
    arch = rows_to_frame([row("M:LGAV", -10, 16.0, "iem_asos", h="e" * 16), row("M:LGAV", 20, 17.0, "iem_asos")])
    assert write_new_obs(arch, data_dir, prefer_existing=True) == 1
    got = io.read_obs(T - timedelta(hours=1), T + timedelta(hours=1), data_dir).sort_values("obs_time")
    assert got["source_detail"].tolist() == ["awc_metar_cache", "iem_asos"]


def test_obs_rows_skip_missing_and_expand_periods() -> None:
    rows = obs_rows("S:16716", T, {"t2m": 15.9, "td2m": None, "precip": [(0.0, 1.0), (2.0, 6.0)]},
                    source="SYNOP", source_detail="dwd_synop_bufr", message_hash="f" * 16)
    df = rows_to_frame(rows)
    schema.validate_frame(df, schema.OBS)
    assert sorted(zip(df["variable"], df["period_h"].fillna(-1))) == [("precip", 1.0), ("precip", 6.0), ("t2m", -1)]


def test_new_rows_pure_on_empty_archive() -> None:
    a = rows_to_frame([row("S:16716", 0, 15.9, "dwd_synop_bufr")])
    assert len(new_rows(a, schema.empty_frame(schema.OBS))) == 1
