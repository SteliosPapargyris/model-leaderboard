"""DWD SYNOP BUFR: splitting, a known-answer decode of a real message, subset semantics, de-duplication."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mlb import schema
from mlb.obs import synop_dwd as s

FIX = Path(__file__).parent / "fixtures" / "obs"
BUFR = FIX / "dwd_synop_20261219T1200_greece.bufr"


def utc(*a: int) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)


# --- listing and splitting ---------------------------------------------------------------------------


def test_parse_listing_skips_latest_and_sorts() -> None:
    html = ('<a href="Z__C_EDZW_20261219090403_bda01%2Csynop_bufr_999999_999999__MW_063.bin">x</a>\n'
            '<a href="Z__C_EDZW_latest_bda01%2Csynop_bufr_999999_999999__MW_XXX.bin">y</a>\n'
            '<a href="Z__C_EDZW_20261219085902_bda01%2Csynop_bufr_999999_999999__MW_062.bin">z</a>\n'
            '<a href="gda01-synop-202612200832.txt">t</a>')
    files = s.parse_listing(html)
    assert [n for n, _ in files] == ["Z__C_EDZW_20261219085902_bda01,synop_bufr_999999_999999__MW_062.bin",
                                     "Z__C_EDZW_20261219090403_bda01,synop_bufr_999999_999999__MW_063.bin"]
    assert files[0][1] == utc(2026, 12, 19, 8, 59, 2)


def test_split_bufr_skips_garbage_and_broken_messages() -> None:
    msg = BUFR.read_bytes()
    broken = b"BUFR\x00\x00\x30\x04" + b"\x00" * 20          # length 48 but no 7777 where it should be
    blob = b"junk" + msg + broken + msg
    parts = s.split_bufr(blob)
    assert parts[0] == msg and parts[-1] == msg
    assert None in parts
    assert sum(p is not None for p in parts) == 2


# --- known answer: a real message ------------------------------------------------------------------


def test_decode_real_message_known_answer() -> None:
    """Message 65 of DWD file Z__C_EDZW_20261219120601_..._MW_094.bin (fetched 20 Dec 2026), 7 Greek
    subsets at 12 UTC on 19 Dec 2026. Athens 16716 checked by hand against the same report as text on
    OGIMET (fetched 20 Dec 2026): ``AAXX 19124 16716 26/// /9904 10159 20101 30181 40232 52004 333
    60005``: T 15.9 degC (10159), Td 10.1 (20101), station pressure 1018.1 hPa (30181), MSLP 1023.2
    (40232), wind variable at 4 kt = 2.06 m/s (/9904 with iw = 4), no rain in the last hour (60005)."""
    reps = {r.station_id: r for r in s.decode_message(BUFR.read_bytes())}
    assert sorted(reps) == ["S:16622", "S:16641", "S:16682", "S:16716", "S:16743", "S:16749", "S:16754"]
    a = reps["S:16716"]
    assert a.obs_time == utc(2026, 12, 19, 12)
    assert a.name == "ATHINAI (AIRPORT)"
    assert a.station_type == "automatic"
    assert a.lat == pytest.approx(37.9, abs=1e-4) and a.lon == pytest.approx(23.73333, abs=1e-4)
    assert a.elev_m == pytest.approx(28.0)
    v = a.values
    assert v["t2m"] == pytest.approx(15.9) and v["td2m"] == pytest.approx(10.1)
    assert v["mslp"] == pytest.approx(1023.2) and v["psta"] == pytest.approx(1018.1)
    assert v["wspd10"] == pytest.approx(2.1)            # 4 kt reported, BUFR carries 2.1 m/s
    assert v["wdir10"] is None                           # direction 0 with wind = variable (dd 99)
    assert v["precip"] == [(0.0, 1.0)]
    assert a.update_seq == 0
    assert reps["S:16622"].station_type == "manned"
    assert reps["S:16641"].values["precip"] == [(9.0, 6.0)]


def test_rows_from_real_message_are_valid_obs() -> None:
    df = s.reports_to_obs(s.decode_message(BUFR.read_bytes()))
    schema.validate_frame(df, schema.OBS)
    athens = df[df["station_id"] == "S:16716"].set_index("variable")["value"]
    assert athens["t2m"] == pytest.approx(15.9)
    assert set(df["source"]) == {"SYNOP"} and set(df["source_detail"]) == {"dwd_synop_bufr"}
    # message hash = sha256(message bytes + subset number), first 16 hex characters
    from mlb.obs import report_hash
    assert df.loc[df["station_id"] == "S:16622", "message_hash"].iloc[0] == report_hash(BUFR.read_bytes(), "1")


# --- subset semantics (synthetic) ------------------------------------------------------------------


BASE = [("blockNumber", 16), ("stationNumber", 716), ("stationOrSiteName", "X"), ("stationType", 1),
        ("year", 2026), ("month", 12), ("day", 19), ("hour", 12), ("minute", 0),
        ("latitude", 37.9), ("longitude", 23.73), ("heightOfStationGroundAboveMeanSeaLevel", 28.0)]


def test_parse_subset_units_and_first_occurrence() -> None:
    pairs = BASE + [("airTemperature", 289.05), ("dewpointTemperature", 273.20), ("windSpeed", 7.4),
                    ("windDirection", 150), ("pressureReducedToMeanSeaLevel", 102320.0),
                    ("cloudCoverTotal", 88.0), ("airTemperature", 0.1)]
    p = s.parse_subset(pairs)
    assert p["station_id"] == "S:16716" and p["wmo_id"] == "16716" and p["station_type"] == "manned"
    assert p["values"]["t2m"] == pytest.approx(15.9)          # 289.05 - 273.15, the first occurrence
    assert p["values"]["td2m"] == pytest.approx(0.05)         # kept to 0.01 ...
    assert schema.round01(p["values"]["td2m"]) == 0.1        # ... so the half rounds up, not to 0.0
    assert p["values"]["mslp"] == pytest.approx(1023.2)
    assert p["values"]["cloud_okta"] == 7.0                   # 88 % / 12.5 = 7.04
    assert p["values"]["wdir10"] == 150


def test_parse_subset_precip_periods() -> None:
    pairs = BASE + [("timePeriod", -1), ("totalPrecipitationOrTotalWaterEquivalent", 0.4),
                    ("timePeriod", -6), ("totalPrecipitationOrTotalWaterEquivalent", 2.0),
                    ("timePeriod", -10), ("totalPrecipitationOrTotalWaterEquivalent", 5.0),   # 10 h: not kept
                    ("totalPrecipitationPast24Hours", 3.5), ("timePeriod", -3),
                    ("totalPrecipitationOrTotalWaterEquivalent", -0.1)]                        # trace
    p = s.parse_subset(pairs)
    assert p["values"]["precip"] == [(0.4, 1.0), (0.0, 3.0), (2.0, 6.0), (3.5, 24.0)]


def test_parse_subset_needs_id_and_time_and_reads_wigos() -> None:
    no_time = [(k, v) for k, v in BASE if k != "hour"] + [("hour", None)]
    assert s.parse_subset(no_time) is None
    wigos = [("blockNumber", None), ("stationNumber", None), ("wigosIdentifierSeries", 0),
             ("wigosIssuerOfIdentifier", 348), ("wigosIssueNumber", 1), ("wigosLocalIdentifierCharacter", "23714")]
    wigos += [(k, v) for k, v in BASE if k not in ("blockNumber", "stationNumber")]
    p = s.parse_subset(wigos)
    assert p["station_id"] == "S:0-348-1-23714" and p["wmo_id"] is None


def test_percent_to_okta_and_obscured() -> None:
    assert [s.percent_to_okta(x) for x in (0, 13, 25, 38, 50, 63, 75, 88, 100)] == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert s.percent_to_okta(113) is None


def _rep(sid: str, t: datetime, values: dict, usn: int = 0, order: tuple = (0, 0, 1), wmo: str = "16716") -> s.SubsetReport:
    return s.SubsetReport(station_id=sid, wmo_id=wmo, wigos_id=None, name=None, lat=1.0, lon=1.0, elev_m=1.0,
                          station_type="manned", obs_time=t, values=values, update_seq=usn,
                          message_hash=f"{order[0]:04x}{order[1]:04x}{order[2]:04x}{usn:04x}", order=order)


def test_german_minute_rule() -> None:
    assert s.keep_report(_rep("S:10384", utc(2026, 12, 19, 12, 0), {}, wmo="10384"))
    assert not s.keep_report(_rep("S:10384", utc(2026, 12, 19, 12, 10), {}, wmo="10384"))
    assert s.keep_report(_rep("S:16716", utc(2026, 12, 19, 12, 30), {}))


def test_dedupe_correction_then_completeness_then_latest() -> None:
    t = utc(2026, 12, 19, 12)
    full = {"t2m": 15.9, "td2m": 10.1, "wspd10": 2.0, "mslp": 1023.2}
    part = {"t2m": 16.0}
    corr = {"t2m": 15.5}
    df = s.reports_to_obs([_rep("S:16716", t, full, order=(1, 0, 1)), _rep("S:16716", t, part, order=(2, 0, 1)),
                           _rep("S:16716", t, corr, usn=1, order=(0, 0, 1))])
    t2m = df[df["variable"] == "t2m"].iloc[0]
    assert t2m["value"] == 15.5                                           # the correction wins
    assert t2m["flags"] == schema.OBS_FLAGS["corrected"] | schema.OBS_FLAGS["duplicate_resolved"]
    td = df[df["variable"] == "td2m"].iloc[0]
    assert td["value"] == 10.1 and td["flags"] == 0                       # only the full report had it
    df2 = s.reports_to_obs([_rep("S:16716", t, full, order=(1, 0, 1)), _rep("S:16716", t, part, order=(2, 0, 1))])
    assert df2.loc[df2["variable"] == "t2m", "value"].iloc[0] == 15.9     # complete beats later
    same = s.reports_to_obs([_rep("S:16716", t, part, order=(1, 0, 1)), _rep("S:16716", t, part, order=(2, 0, 1))])
    assert len(same) == 1 and same["flags"].iloc[0] == 0                  # identical repeat: no flag
