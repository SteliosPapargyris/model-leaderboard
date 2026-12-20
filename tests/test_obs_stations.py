"""Station catalogue: region tagging edge cases, the explicit lists against AWC countries, linking."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mlb import schema
from mlb.obs import stations as st

FIX = Path(__file__).parent / "fixtures" / "obs"

# ISO 3166 alpha-2 codes of countries counted as European in the module doc (edge cases included).
EUROPEAN = set("AL AD AT BY BE BA BG HR CY CZ DK EE FO FI FR DE GI GR GG HU IS IE IM IT JE XK LV LI LT LU "
               "MT MD MC ME NL MK NO PL PT RO RU SM RS SK SI ES SJ SE CH TR UA GB VA".split())


@pytest.mark.parametrize("sid,wmo,icao,lat,lon,europe,greece", [
    ("S:16716", "16716", None, 37.9, 23.73, True, True),              # Athens SYNOP
    ("M:LGAV", None, "LGAV", 37.936, 23.945, True, True),              # Athens METAR, no WMO id in AWC
    ("M:EQYG", None, "EQYG", 35.53, 24.15, True, False),               # Souda Bay (US Navy, Crete): not LG
    ("M:GECE", "60320", "GECE", 35.893, -5.306, False, False),         # Ceuta: Spain, but Africa
    ("M:LLBG", None, "LLBG", 32.0, 34.87, False, False),               # Israel, and south of 34 N
    ("M:LLHA", None, "LLHA", 34.5, 35.0, False, False),                # an Israeli id inside the box
    ("M:LTBA", None, "LTBA", 40.98, 28.82, True, False),               # Istanbul: Turkey in (edge 1)
    ("S:17609", "17609", None, 34.88, 33.63, True, False),             # Larnaca: Cyprus in (edge 2)
    ("M:UGTB", None, "UGTB", 41.67, 44.95, False, False),              # Tbilisi: Georgia out (edge 3)
    ("S:37545", "37545", None, 41.75, 44.77, False, False),
    ("S:37171", "37171", None, 43.43, 39.9, True, False),              # Sochi: Russia in
    ("S:04339", "04339", None, 70.48, -21.95, False, False),           # Ittoqqortoormiit: Greenland out
    ("S:04030", "04030", None, 64.13, -21.9, True, False),             # Reykjavik in
    ("S:04802", "04802", None, 64.87, -23.58, True, False),            # Icelandic road station range
    ("M:LPPD", None, "LPPD", 37.74, -25.70, False, False),             # Azores: west of 25 W
    ("M:GCLP", None, "GCLP", 27.93, -15.39, False, False),             # Canaries: south of 34 N
    ("M:ENSB", None, "ENSB", 78.25, 15.47, False, False),              # Svalbard: north of 72 N
    ("S:01001", "01001", None, 70.94, -8.67, True, False),             # Jan Mayen in
    ("M:UMKK", None, "UMKK", 54.89, 20.59, True, False),               # Kaliningrad in
    ("M:UUEE", None, "UUEE", 55.97, 37.41, True, False),               # Moscow in
    ("M:URWA", None, "URWA", 46.28, 48.01, False, False),              # Astrakhan: east of 45 E
    ("M:DTTA", None, "DTTA", 36.85, 10.23, False, False),              # Tunis out
    ("S:0-348-1-23714", None, None, 47.69, 17.63, True, False),        # WIGOS, Hungary
    ("S:0-376-0-180", None, None, 34.2, 34.88, False, False),          # WIGOS, Israel (moved into the box)
    ("S:16599", "16599", None, 38.0, 24.0, True, False),               # just below the Greek range
    ("S:16800", "16800", None, 38.0, 24.0, True, False),               # just above it
    ("M:KJFK", None, "KJFK", 40.64, -73.78, False, False),
])
def test_region_edge_cases(sid: str, wmo: str | None, icao: str | None, lat: float, lon: float,
                           europe: bool, greece: bool) -> None:
    assert st.is_european(sid, wmo, icao, lat, lon) is europe
    assert st.is_greek(wmo, icao) is greece


def test_box_bounds_inclusive() -> None:
    assert st.in_europe_box(34.0, -25.0) and st.in_europe_box(72.0, 45.0)
    assert not st.in_europe_box(33.99, 10) and not st.in_europe_box(50, 45.01)


def test_lists_agree_with_awc_countries() -> None:
    """Independent route: every listed ICAO prefix and whole WMO block maps only to European countries
    in AWC's metadata (saved 20 Dec 2026), except places the box removes anyway (SJ Svalbard north of
    72 N, CV Cape Verde, FK the Falklands under EG, PM Saint Pierre under LF)."""
    data = json.loads((FIX / "awc_station_countries_20261220.json").read_text())
    outside_box = {"SJ", "CV", "FK", "PM"}
    for prefix in st.EUROPE_ICAO_PREFIXES:
        countries = set(data["icao_prefix"].get(prefix, {}))
        assert countries - EUROPEAN - outside_box == set(), (prefix, countries)
    for block in st.EUROPE_WMO_BLOCKS:
        countries = set(data["wmo_block"].get(block, {}))
        assert countries - EUROPEAN - outside_box == set(), (block, countries)
    # and the prefixes left out really are non-European (or Ceuta and Melilla, edge case 5)
    for prefix in ("LL", "UG", "UD", "UB", "BG", "DA", "DT", "GM", "HE", "HL", "OS", "OJ", "GE"):
        countries = set(data["icao_prefix"].get(prefix, {}))
        assert countries <= (set(countries) - EUROPEAN) | {"ES"}, prefix


def test_haversine_known_answer() -> None:
    # one degree of latitude on a 6371 km sphere: 6371 * pi / 180 = 111.195 km
    assert st.haversine_km(37.0, 23.0, 38.0, 23.0) == pytest.approx(111.195, abs=1e-3)


def _synop(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["station_id", "wmo_id", "wigos_id", "name", "lat", "lon", "elev_m",
                                       "station_type", "last_seen"])


def _awc(icao: str, wmo: str | None, lat: float, lon: float, elev: float | None, country: str = "GR") -> dict:
    return {"icaoId": icao, "wmoId": wmo, "site": icao, "lat": lat, "lon": lon, "elev": elev,
            "country": country, "siteType": ["METAR"]}


def test_linking_rules() -> None:
    t = pd.Timestamp("2026-12-19 12:00", tz="UTC")
    syn = _synop([("S:16622", "16622", None, "THESS", 40.5289, 22.97, 8.0, "manned", t),
                  ("S:16716", "16716", None, "ATH", 37.9, 23.7333, 28.0, "automatic", t),
                  ("S:16643", "16643", None, "AKTION", 38.6167, 20.7667, 4.0, "manned", t)])
    recs = [_awc("LGTS", "16622", 40.52, 22.97, 4.0),          # WMO id match
            _awc("LGAT", None, 37.905, 23.735, 40.0),           # 0.6 km, 12 m: linked by distance
            _awc("LGXX", None, 37.905, 23.735, 200.0),          # same place, 172 m higher: not linked
            _awc("LGPZ", "16643", 38.921, 20.761, 3.0),         # WMO match but 34 km apart: guard
            _awc("LGAV", None, 37.936, 23.945, 83.0)]           # 19 km away: separate station
    links = st.link_metar_to_synop(syn, st.metar_frame(recs))
    assert links == {"LGTS": "S:16622", "LGAT": "S:16716"}
    cat, rep = st.build_catalogue(syn, recs)
    schema.validate_frame(cat, schema.STATIONS)
    row = cat.set_index("station_id")
    assert row.at["S:16716", "icao"] == "LGAT" and row.at["S:16716", "source"] == "dwd_synop_bufr;awc_metar_cache"
    assert row.at["S:16716", "elev_m"] == 28.0                       # SYNOP height preferred
    assert "M:LGAT" not in row.index and "M:LGTS" not in row.index
    assert {"M:LGXX", "M:LGPZ", "M:LGAV"} <= set(row.index)
    assert row["is_greece"].all() and rep["linked"] == 2


def test_bad_awc_latitude_is_dropped() -> None:
    assert len(st.metar_frame([_awc("ABCD", None, -99.99, 10.0, 5.0)])) == 0
