"""METAR parsing (known answers), the AWC cache file, the IEM request and CSV, unit conversions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlb import schema
from mlb.obs import metar_awc as a
from mlb.obs import metar_iem as iem

FIX = Path(__file__).parent / "fixtures" / "obs"


def utc(*x: int) -> datetime:
    return datetime(*x, tzinfo=timezone.utc)


def test_lgav_known_answer() -> None:
    """IEM text of LGAV at 11:50 UTC on 19 Dec 2026 (fetched 20 Dec 2026); IEM's own columns gave
    tmpf 60.80 (= 16.0 degC) and dwpf 50.00 (= 10.0 degC). 6 kt x 1852/3600 = 3.0867 m/s."""
    m = a.parse_metar("LGAV 191150Z 21006KT 170V240 9999 FEW025 BKN070 16/10 Q1023 NOSIG")
    assert (m.icao, m.day, m.hour, m.minute) == ("LGAV", 19, 11, 50)
    assert m.t2m == 16.0 and m.td2m == 10.0 and m.whole_degree
    assert m.wspd10 == pytest.approx(3.0867, abs=1e-4) and m.wdir10 == 210.0 and m.wind_converted
    assert m.mslp is None                      # Q1023 is QNH and is never used as MSLP


def test_tgroup_and_slp_known_answer() -> None:
    """PAEH in the AWC cache of 20 Dec 2026 08:49 UTC; AWC's columns: temp_c -9.3, dewpoint -16.0,
    sea_level_pressure_mb 1016.4, wind 8 kt."""
    m = a.parse_metar("METAR PAEH 200755Z AUTO 10008KT 10SM SCT048 M09/M16 A2997 RMK AO2 SLP164 T10931160;")
    assert m.t2m == -9.3 and m.td2m == -16.0 and not m.whole_degree
    assert m.mslp == 1016.4
    assert m.wspd10 == pytest.approx(8 * 1852 / 3600)


def test_other_forms() -> None:
    mps = a.parse_metar("SPECI URKA 200848Z AUTO 16008MPS 130V270 9999 // NSC 12/07 Q1022 RMK QFE762/1016")
    assert mps.wspd10 == 8.0 and not mps.wind_converted and mps.t2m == 12.0 and mps.td2m == 7.0
    kmp = a.parse_metar("KMHP 200830Z AUTO 00000KT 7SM HZ CLR 00/ A3015 RMK AO2 T1003////")
    assert kmp.t2m == -0.3 and kmp.td2m is None and kmp.wspd10 == 0.0 and kmp.wdir10 == 0.0
    ensl = a.parse_metar("METAR ENSL 200820Z AUTO 20012KT 9999 FEW007/// BKN030/// 10/// Q0991 W08/S4")
    assert ensl.t2m == 10.0 and ensl.td2m is None
    vrb = a.parse_metar("LGTS 191150Z VRB03KT CAVOK 09/06 Q1022")
    assert vrb.wdir10 is None and vrb.wspd10 == pytest.approx(3 * 1852 / 3600)
    kmh = a.parse_metar("XXXX 191150Z 27036KMH 9999 M01/M05 Q1000")
    assert kmh.wspd10 == pytest.approx(10.0) and kmh.t2m == -1.0 and kmh.td2m == -5.0
    p = a.parse_metar("XXXX 191150Z 270P99KT 9999 10/05 Q1000")
    assert p.wspd10 is None
    cor = a.parse_metar("COR EGLL 191120Z AUTO 19012KT 9999 09/06 Q0979 NOSIG")
    assert cor.corrected and cor.icao == "EGLL"
    assert a.parse_metar("LGAV 191150Z NIL").nil
    trend = a.parse_metar("LGAV 191150Z 21006KT 9999 16/10 Q1023 TEMPO 05/04")
    assert trend.t2m == 16.0                    # a group after TEMPO is not read


def test_slp_rule() -> None:
    assert a.slp_hpa("992") == 999.2 and a.slp_hpa("062") == 1006.2 and a.slp_hpa("500") == 950.0
    assert a.slp_hpa("499") == 1049.9


def test_metar_rows_flags_and_time_check() -> None:
    rows = a.metar_obs_rows("LGAV 191150Z 21006KT 9999 16/10 Q1023", utc(2026, 12, 19, 11, 50), source_detail="awc_metar_cache")
    df = pd.DataFrame(rows)
    got = {r["variable"]: r for r in rows}
    assert set(got) == {"t2m", "td2m", "wspd10", "wdir10"}
    assert got["t2m"]["flags"] == schema.OBS_FLAGS["whole_degree"]
    assert got["wspd10"]["flags"] == schema.OBS_FLAGS["converted"]
    assert got["t2m"]["station_id"] == "M:LGAV" and got["t2m"]["source"] == "METAR"
    assert a.metar_obs_rows("LGAV 191150Z 21006KT 9999 16/10 Q1023", utc(2026, 12, 19, 12, 50),
                            source_detail="awc_metar_cache") == []
    assert len(df) == 4
    same = a.metar_obs_rows("METAR LGAV 191150Z 21006KT 9999 16/10 Q1023=", utc(2026, 12, 19, 11, 50),
                            source_detail="iem_asos")
    assert same[0]["message_hash"] == rows[0]["message_hash"]     # AWC and IEM forms hash alike


def test_awc_cache_extract_agrees_with_awc_columns() -> None:
    """Independent route: our parser against AWC's own decoded columns, on 59 real lines."""
    cache = a.read_cache_csv((FIX / "awc_metars_cache_20261220T0849_extract.csv.gz").read_bytes())
    assert len(cache) == 59
    parsed = [a.parse_metar(t) for t in cache["raw_text"]]
    t = np.array([p.t2m if p and p.t2m is not None else np.nan for p in parsed])
    slp = np.array([p.mslp if p and p.mslp is not None else np.nan for p in parsed])
    ws = np.array([p.wspd10 if p and p.wspd10 is not None else np.nan for p in parsed])
    ok_t = ~np.isnan(t) & cache["temp_c"].notna().to_numpy()
    assert ok_t.sum() > 50 and np.allclose(t[ok_t], cache["temp_c"].to_numpy()[ok_t], atol=0.05)
    ok_p = ~np.isnan(slp) & cache["sea_level_pressure_mb"].notna().to_numpy()
    assert ok_p.sum() >= 15 and np.allclose(slp[ok_p], cache["sea_level_pressure_mb"].to_numpy()[ok_p], atol=0.05)
    ok_w = ~np.isnan(ws) & cache["wind_speed_kt"].notna().to_numpy()
    assert np.all(np.abs(ws[ok_w] / a.KT_TO_MS - cache["wind_speed_kt"].to_numpy()[ok_w]) < 0.6)
    obs = a.cache_to_obs(cache)
    schema.validate_frame(obs, schema.OBS)
    lgav = obs[obs["station_id"] == "M:LGAV"]
    assert len(lgav) and (lgav.loc[lgav["variable"] == "t2m", "flags"] & 1).all()


def test_iem_request_and_csv() -> None:
    p = iem.request_params(utc(2026, 12, 18), utc(2026, 12, 19))
    assert p["sts"] == "2026-12-18T00:00:00Z" and p["ets"] == "2026-12-19T00:00:00Z"
    assert p["data"] == "metar" and "station" not in p and p["report_type"] == "3,4"
    with pytest.raises(ValueError):
        iem.request_params(utc(2026, 12, 18), utc(2026, 12, 19, 1))
    text = ("station,valid,metar\n"
            "LGAV,2026-12-19 11:50,LGAV 191150Z 21006KT 170V240 9999 FEW025 BKN070 16/10 Q1023 NOSIG\n"
            "EGLL,2026-12-19 11:50,COR EGLL 191150Z AUTO 21008KT 150V250 9999 NCD 10/06 Q0978 TEMPO SHRA\n")
    df = iem.parse_csv(text)
    assert df["obs_time"].tolist() == [pd.Timestamp("2026-12-19 11:50", tz="UTC")] * 2
    obs = iem.to_obs(df, station_ids=["M:LGAV"])
    assert set(obs["station_id"]) == {"M:LGAV"} and set(obs["source_detail"]) == {"iem_asos"}
    assert iem.day_windows(utc(2026, 12, 18, 6), utc(2026, 12, 20)) == [
        (utc(2026, 12, 18, 6), utc(2026, 12, 19)), (utc(2026, 12, 19), utc(2026, 12, 20))]
