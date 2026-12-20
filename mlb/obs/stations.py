"""The station catalogue: DATA/stations/stations.parquet (schema.STATIONS), the CLI target ``stations``.

Inputs:

- SYNOP: the station metadata the DWD poller saw in the international SYNOP BUFR [obs-21] (WMO or
  WIGOS id, name, lat, lon, station height, BUFR 0 02 001 station type), kept in
  DATA/stations/synop_meta.parquet by mlb.obs.synop_dwd. If that store is empty, one DWD poll fills it.
- METAR: AWC's station metadata, https://aviationweather.gov/data/cache/stations.cache.json.gz
  (probed 20 Dec 2026: 9,968 records with icaoId, wmoId for 3,913, lat, lon, elev, ISO country,
  siteType); records with a 4-character ICAO id and 'METAR' in siteType are kept.

Linking (task brief, 20 Dec 2026): a METAR site is linked to a SYNOP station when AWC gives the same
WMO id (and the two positions are within LINK_WMO_MAX_KM, a sanity guard), or else when the two are
within 2 km and their heights within 50 m. SYNOP is preferred: a linked METAR site gets no row of its
own; its ICAO id is written into the SYNOP row's ``icao`` column, so mlb.obs.select can use its METARs
as the fallback for that station, and ``source`` lists both feeds. A SYNOP station takes at most one
METAR site (the WMO-id match, else the nearest); further METAR sites close to it stay separate rows.

Regions (task brief, 20 Dec 2026; the box is config.EUROPE_BOX since integration on 20 Dec 2026):

- **Greece:** WMO id 16600 to 16799, or ICAO prefix LG.
- **Europe:** inside 34 to 72 N and 25 W to 45 E (bounds inclusive) AND a European identifier: an
  ICAO prefix in EUROPE_ICAO_PREFIXES, a WMO block in EUROPE_WMO_BLOCKS (whole blocks) or a WMO range in
  EUROPE_WMO_RANGES (shared blocks), or a WIGOS issuer in EUROPE_WIGOS_ISSUERS. Either identifier
  suffices for a linked station.

How the lists were checked (probed 20 Dec 2026): every 2-letter ICAO prefix and WMO block was compared
with the ISO country AWC gives for the stations carrying it (tests/test_obs_stations.py re-runs this
on a saved extract), and shared blocks were split by the station names in the DWD BUFR.

Edge cases chosen (each is one entry in a list below, so it is easy to flip):

1. **Turkey is in** (ICAO LT, WMO 17000-17599): a European country by WMO Regional Association VI and
   ICAO's EUR region; most of its stations lie in Asia Minor. Proposal; Stelios may drop it.
2. **Cyprus is in** (LC, 17600-17699): an EU member, though south-east of the Bosporus.
3. **Georgia, Armenia and Azerbaijan are out** (UG, UD, UB; WMO 37480-37999 except Russia's 37663):
   south of the Caucasus watershed, conventionally Asia. Russia's North Caucasus (37001-37479) is in.
4. **Israel and Palestine are out** (LL, LV; WIGOS issuer 376): Middle East, though ICAO puts them in
   the L block.
5. **North Africa is out:** Morocco, Algeria, Tunisia, Libya, Egypt (GM, DA, DT, HL, HE; WMO blocks
   60 and 62), and Spain's Ceuta and Melilla (ICAO GE, WMO 60xxx), which lie in Africa.
6. **Greenland is out** (BG; WMO 04200-04499): North America, though Ittoqqortoormiit (70.5 N, 22 W) is
   inside the box. Iceland (BI; 04000-04199 and 04800-04999, names checked) is in.
7. **Atlantic islands:** the Azores (west of 25 W), Madeira and the Canaries (south of 34 N) fall
   outside the box; Jan Mayen (Norway, 70.9 N, 8.7 W) and the Faroes are in.
8. **Russia, Ukraine, Belarus, Moldova and the Baltic states are in** up to 45 E (ICAO UU, UL, UW, UR,
   UM, UK; WMO blocks 22, 26, 27, 33, 34); Kaliningrad (UMKK) is in. Kazakhstan (UA, WMO 35, 36)
   is out; its western stations lie east of 45 E anyway.
9. **Svalbard** (ENSB, 78 N) is north of the box. **Kosovo** (BK) is in. **US military fields** with
   ICAO prefix EQ (Souda Bay EQYG in Crete, Rota EQYR in Spain, Sigonella EQYS in Sicily, per AWC) are
   in, being inside European countries; EQYG is not tagged Greek, because the Greece rule names LG only.
10. **Gibraltar** (LX, 08495) and **Malta** (LM, 16597) are in.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from mlb import config, io, schema
from mlb.obs import synop_dwd
from mlb.obs.metar_awc import fetch_station_meta
from mlb.util.http import PoliteSession

log = logging.getLogger("mlb.obs.stations")

EUROPE_LAT = (config.EUROPE_BOX[0], config.EUROPE_BOX[1])
EUROPE_LON = (config.EUROPE_BOX[2], config.EUROPE_BOX[3])

#: ICAO 2-letter prefixes of European countries (see the module doc for the edge cases).
EUROPE_ICAO_PREFIXES: frozenset[str] = frozenset({
    # E: northern Europe
    "EB", "ED", "EE", "EF", "EG", "EH", "EI", "EK", "EL", "EN", "EP", "EQ", "ES", "ET", "EV", "EY",
    # L: southern Europe (not LL Israel, not LV Palestine); LT Turkey and LC Cyprus are edge cases 1-2
    "LA", "LB", "LC", "LD", "LE", "LF", "LG", "LH", "LI", "LJ", "LK", "LM", "LN", "LO", "LP", "LQ", "LR",
    "LS", "LT", "LU", "LW", "LX", "LY", "LZ",
    # B: Iceland and Kosovo (not BG Greenland)
    "BI", "BK",
    # U: Ukraine, Belarus with Kaliningrad, European Russia (not UG, UD, UB, UA)
    "UK", "UM", "UU", "UL", "UW", "UR",
})

#: WMO blocks whose stations are all in European countries (AWC countries, probed 20 Dec 2026):
#: 01 NO; 02 SE FI; 03 GB IE GG JE IM; 06 BE NL DK FO LU CH; 07 FR; 08 ES PT GI (and CV, south of the
#: box); 10 DE; 11 AT CZ SK; 12 PL HU; 13 AL BA MK RS ME; 14 HR SI BA; 15 BG RO; 16 IT MT GR;
#: 22 RU; 26 EE LV LT RU BY; 27 RU; 33 UA BY MD; 34 UA RU.
EUROPE_WMO_BLOCKS: frozenset[str] = frozenset({
    "01", "02", "03", "06", "07", "08", "10", "11", "12", "13", "14", "15", "16", "22", "26", "27", "33", "34"})

#: Inclusive WMO id ranges inside shared blocks.
EUROPE_WMO_RANGES: tuple[tuple[int, int, str], ...] = (
    (4000, 4199, "Iceland (AWC: IS 04013-04089; BUFR names Icelandic)"),
    (4800, 4999, "Iceland, road and automatic stations (BUFR names Icelandic, e.g. 04802 Frodarheidi)"),
    (17000, 17599, "Turkey (AWC: TR 17022-17370), edge case 1"),
    (17600, 17699, "Cyprus (AWC: CY 17600-17609), edge case 2"),
    (37000, 37479, "Russia, North Caucasus (AWC: RU; BUFR names Anapa ... Gunib)"),
)

#: WIGOS issuers of stations with no WMO id, seen in the DWD BUFR on 20 Dec 2026 (issuer numbers
#: match ISO 3166 numeric country codes; each checked against the station names): 348 Hungary
#: (16 stations, e.g. Gyor Egyetem), 246 Finland (10, e.g. Lahti Sopenkorpi), 578 Norway (1, Troll
#: airfield in Antarctica, outside the box). 376 Israel (84, e.g. Lod Airport) is not European.
EUROPE_WIGOS_ISSUERS: frozenset[int] = frozenset({348, 246, 578})
#: The same issuers as ISO alpha-2, for the country column.
WIGOS_ISSUER_COUNTRY: dict[int, str] = {348: "HU", 246: "FI", 578: "NO", 376: "IL"}

GREECE_WMO = (16600, 16799)
GREECE_ICAO_PREFIX = "LG"

LINK_KM = 2.0
LINK_DZ_M = 50.0
LINK_WMO_MAX_KM = 25.0

#: Plausible station heights, metres. Above Everest (8,849 m) is a missing-value code: Pasto 80342
#: arrives with 9999 in the DWD BUFR (review N3, 20 Dec 2026). Below -450 m is off the Dead
#: Sea shore (Sedom 40193 is -388 m in the BUFR).
HEIGHT_RANGE_M = (-450.0, 8900.0)
FEET_PER_M = 1.0 / 0.3048
#: A height is taken as feet when, read as feet, it lies within max(FEET_MATCH_M, FEET_MATCH_REL x DEM)
#: of a DEM height of at least FEET_MIN_DEM_M, while the raw value differs from it by more than
#: FEET_MIN_DIFF_M (review N3: 16 US AWC stations, e.g. KEOD 593 -> 180.7 m against a DEM
#: height of 177 m; KC24 8680 -> 2645.7 m against 2637 m). The DEM floor keeps out coastal stations
#: whose rounded position falls in the sea: Vestmannaeyjar 04048 (118 m, DEM 0 m) and Hodeidah OYHD
#: (115, DEM 10 m) matched a 50 m tolerance by chance. Checked on 20 Dec 2026 against the DEM height of
#: every catalogue station: the rule picks exactly the 16 stations the review found.
FEET_MATCH_M = 25.0
FEET_MATCH_REL = 0.10
FEET_MIN_DEM_M = 30.0
FEET_MIN_DIFF_M = 100.0

EARTH_RADIUS_KM = 6371.0


# --------------------------------------------------------------------------------------------------
# Pure rules
# --------------------------------------------------------------------------------------------------


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> Any:
    """Great-circle distance on a sphere of radius 6371 km."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def in_europe_box(lat: float, lon: float) -> bool:
    return EUROPE_LAT[0] <= lat <= EUROPE_LAT[1] and EUROPE_LON[0] <= lon <= EUROPE_LON[1]


def wmo_is_european(wmo_id: str | None) -> bool:
    if not wmo_id or not re.fullmatch(r"\d{5}", wmo_id):
        return False
    if wmo_id[:2] in EUROPE_WMO_BLOCKS:
        return True
    n = int(wmo_id)
    return any(lo <= n <= hi for lo, hi, _ in EUROPE_WMO_RANGES)


def icao_is_european(icao: str | None) -> bool:
    return bool(icao) and icao[:2] in EUROPE_ICAO_PREFIXES  # type: ignore[index]


def wigos_issuer(station_id: str) -> int | None:
    """The issuer number of a WIGOS station id 'S:0-348-1-23714' (348), else None."""
    m = re.fullmatch(r"S:\d+-(\d+)-\d+-[A-Za-z0-9]+", station_id)
    return int(m.group(1)) if m else None


def is_greek(wmo_id: str | None, icao: str | None) -> bool:
    if wmo_id and re.fullmatch(r"\d{5}", wmo_id) and GREECE_WMO[0] <= int(wmo_id) <= GREECE_WMO[1]:
        return True
    return bool(icao) and icao.startswith(GREECE_ICAO_PREFIX)  # type: ignore[union-attr]


def is_european(station_id: str, wmo_id: str | None, icao: str | None, lat: float, lon: float) -> bool:
    if not in_europe_box(lat, lon):
        return False
    issuer = wigos_issuer(station_id)
    return wmo_is_european(wmo_id) or icao_is_european(icao) or (issuer in EUROPE_WIGOS_ISSUERS)


def tag_regions(df: pd.DataFrame) -> pd.DataFrame:
    """Set is_europe and is_greece from station_id, wmo_id, icao, lat and lon (returns a copy)."""
    out = df.copy()
    def none(x: Any) -> Any:
        return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else x
    out["is_europe"] = [is_european(s, none(w), none(i), float(la), float(lo)) for s, w, i, la, lo in
                        zip(out["station_id"], out["wmo_id"], out["icao"], out["lat"], out["lon"])]
    out["is_greece"] = [is_greek(none(w), none(i)) for w, i in zip(out["wmo_id"], out["icao"])]
    return out


# --------------------------------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------------------------------


def metar_frame(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """AWC station records -> METAR candidates (icao, awc_wmo, name, lat, lon, elev_m, country)."""
    rows = []
    for r in records:
        icao = r.get("icaoId")
        if not icao or not re.fullmatch(r"[A-Z0-9]{4}", str(icao)) or "METAR" not in (r.get("siteType") or []):
            continue
        lat, lon = r.get("lat"), r.get("lon")
        if lat is None or lon is None or not -90.0 <= float(lat) <= 90.0 or not -180.0 <= float(lon) <= 360.0:
            continue  # probed 20 Dec 2026: one AWC record has lat -99.99
        wmo = str(r["wmoId"]) if r.get("wmoId") else None
        country = r.get("country")
        rows.append({"icao": str(icao), "awc_wmo": wmo if wmo and re.fullmatch(r"\d{5}", wmo) else None,
                     "name": r.get("site"), "lat": float(lat), "lon": ((float(lon) + 180.0) % 360.0) - 180.0,
                     "elev_m": None if r.get("elev") is None else float(r["elev"]),
                     "country": country if isinstance(country, str) and re.fullmatch(r"[A-Z]{2}", country) else None})
    return pd.DataFrame(rows, columns=["icao", "awc_wmo", "name", "lat", "lon", "elev_m", "country"])


def awc_wmo_country(records: Iterable[dict[str, Any]]) -> dict[str, str]:
    """WMO id -> ISO country from every AWC record that has both (METAR or not)."""
    out = {}
    for r in records:
        w, c = r.get("wmoId"), r.get("country")
        if w and isinstance(c, str) and re.fullmatch(r"[A-Z]{2}", c) and re.fullmatch(r"\d{5}", str(w)):
            out[str(w)] = c
    return out


def link_metar_to_synop(synop: pd.DataFrame, metar: pd.DataFrame) -> dict[str, str]:
    """ICAO -> SYNOP station_id for linked pairs (pure; rules in the module doc)."""
    links: dict[str, str] = {}
    taken: set[str] = set()
    if not len(synop) or not len(metar):
        return links
    by_wmo = {w: i for i, w in zip(synop.index, synop["wmo_id"]) if isinstance(w, str)}
    slat, slon = synop["lat"].to_numpy(float), synop["lon"].to_numpy(float)
    selev = pd.to_numeric(synop["elev_m"], errors="coerce").to_numpy(float)
    sid = synop["station_id"].to_numpy()
    # pass 1: WMO id given by AWC
    for _, m in metar.iterrows():
        w = m["awc_wmo"]
        if isinstance(w, str) and w in by_wmo:
            i = by_wmo[w]
            d = float(haversine_km(m["lat"], m["lon"], synop.at[i, "lat"], synop.at[i, "lon"]))
            if d <= LINK_WMO_MAX_KM and synop.at[i, "station_id"] not in taken:
                links[m["icao"]] = synop.at[i, "station_id"]
                taken.add(synop.at[i, "station_id"])
    # pass 2: distance and height, nearest first
    cands = []
    for _, m in metar.iterrows():
        if m["icao"] in links or m["elev_m"] is None or pd.isna(m["elev_m"]):
            continue
        near = np.abs(slat - m["lat"]) < 0.05
        if not near.any():
            continue
        idx = np.nonzero(near)[0]
        d = haversine_km(m["lat"], m["lon"], slat[idx], slon[idx])
        for j, dist in zip(idx, np.atleast_1d(d)):
            if dist <= LINK_KM and np.isfinite(selev[j]) and abs(selev[j] - m["elev_m"]) <= LINK_DZ_M:
                cands.append((float(dist), m["icao"], sid[j]))
    for dist, icao, s in sorted(cands):
        if icao in links or s in taken:
            continue
        links[icao] = s
        taken.add(s)
    return links


def clean_height(x: Any) -> float | None:
    """A station height in metres, or None when missing or outside HEIGHT_RANGE_M (e.g. 9999)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or not HEIGHT_RANGE_M[0] <= v <= HEIGHT_RANGE_M[1]:
        return None
    return v


def feet_to_m_if_feet(elev: float | None, dem_m: float | None) -> tuple[float | None, bool]:
    """(height, converted): the height in metres, converted from feet when the DEM says it was feet
    (rule: FEET_MATCH_M and FEET_MIN_DIFF_M). Unchanged when either value is missing (pure)."""
    if elev is None or dem_m is None or not math.isfinite(dem_m) or dem_m < FEET_MIN_DEM_M:
        return elev, False
    as_m = elev / FEET_PER_M
    if abs(elev - dem_m) > FEET_MIN_DIFF_M and abs(as_m - dem_m) <= max(FEET_MATCH_M, FEET_MATCH_REL * dem_m):
        return round(as_m, 1), True
    return elev, False


def wigos_twins(synop: pd.DataFrame) -> set[str]:
    """WIGOS-only SYNOP stations that repeat a WMO-numbered station: within LINK_KM and LINK_DZ_M of it.

    Code review F3 (20 Dec 2026): Israel sends 13 stations twice, once with a WMO number and once with
    only a national WIGOS id (e.g. S:0-376-0-180 and S:40180, Lod), with equal values in 89 of 90
    reports; scored twice, they doubled those sites' weight. Checked on the 20 Dec archive: all 13
    pairs found by this rule agree in at least 96 % of their common reports, and the nearest WIGOS-only
    station it leaves alone (Jerusalem Givat Ram, 2.6 km from 40183) agrees in 1 of 58."""
    if not len(synop):
        return set()
    wmo = synop.loc[synop["wmo_id"].notna()]
    wig = synop.loc[synop["wmo_id"].isna()]
    if not len(wmo) or not len(wig):
        return set()
    lat, lon = wmo["lat"].to_numpy(float), wmo["lon"].to_numpy(float)
    z = pd.to_numeric(wmo["elev_m"], errors="coerce").to_numpy(float)
    out = set()
    for sid, la, lo, ze in zip(wig["station_id"], wig["lat"], wig["lon"], pd.to_numeric(wig["elev_m"], errors="coerce")):
        d = haversine_km(la, lo, lat, lon)
        near = (d <= LINK_KM) & np.isfinite(z) & (np.abs(z - ze) <= LINK_DZ_M) if math.isfinite(ze) else np.zeros(len(z), bool)
        if near.any():
            out.add(sid)
    return out


def build_catalogue(synop_meta: pd.DataFrame, awc_records: list[dict[str, Any]], *,
                    dem: Mapping[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The STATIONS frame and a small report (pure: no I/O).

    Heights (review N3 and F4, 20 Dec 2026): the SYNOP height, else the linked METAR site's
    AWC height (source gets 'elev_from_awc'); impossible values (clean_height) count as missing; a
    height that the DEM (``dem``, station_id -> metres, from mlb.obs.dem) shows to be in feet is
    converted (source gets 'elev_feet_to_m'). WIGOS-only duplicates of WMO stations are left out
    (wigos_twins)."""
    dem = dem or {}
    metar = metar_frame(awc_records)
    wmo_country = awc_wmo_country(awc_records)
    synop = synop_meta.dropna(subset=["lat", "lon"]).drop_duplicates("station_id", keep="last").reset_index(drop=True)
    synop["elev_m"] = [clean_height(x) for x in synop["elev_m"]]
    synop["elev_m"] = pd.to_numeric(synop["elev_m"], errors="coerce")
    twins = wigos_twins(synop)
    synop = synop.loc[~synop["station_id"].isin(twins)].reset_index(drop=True)
    if len(metar):
        metar["elev_m"] = pd.to_numeric(pd.Series([clean_height(x) for x in metar["elev_m"]], index=metar.index,
                                                  dtype="object"), errors="coerce")
    links = link_metar_to_synop(synop, metar)
    icao_of = {s: i for i, s in links.items()}
    metar_by_icao = metar.set_index("icao")
    rows = []
    for _, s in synop.iterrows():
        icao = icao_of.get(s["station_id"])
        country = None
        if icao is not None:
            country = metar_by_icao.at[icao, "country"]
        if country is None and isinstance(s["wmo_id"], str):
            country = wmo_country.get(s["wmo_id"])
        if country is None:
            country = WIGOS_ISSUER_COUNTRY.get(wigos_issuer(s["station_id"]) or -1)
        name = s["name"]
        if isinstance(name, str):
            name = name.replace("\ufffd", "?").strip() or None
        source = synop_dwd.SOURCE_ID + (";awc_metar_cache" if icao else "")
        elev = clean_height(s["elev_m"])
        if elev is None and icao is not None:
            elev = clean_height(metar_by_icao.at[icao, "elev_m"])
            if elev is not None:
                source += ";elev_from_awc"
        elev, ft = feet_to_m_if_feet(elev, dem.get(s["station_id"]))
        if ft:
            source += ";elev_feet_to_m"
        rows.append({"station_id": s["station_id"], "wmo_id": s["wmo_id"] if isinstance(s["wmo_id"], str) else None,
                     "icao": icao, "name": name, "lat": float(s["lat"]), "lon": float(s["lon"]),
                     "elev_m": elev, "country": country,
                     "station_type": s["station_type"] if s["station_type"] in ("automatic", "manned", "hybrid") else "unknown",
                     "source": source})
    for _, m in metar.iterrows():
        if m["icao"] in links:
            continue
        sid = f"M:{m['icao']}"
        elev, ft = feet_to_m_if_feet(clean_height(m["elev_m"]), dem.get(sid))
        rows.append({"station_id": sid, "wmo_id": m["awc_wmo"], "icao": m["icao"], "name": m["name"],
                     "lat": m["lat"], "lon": m["lon"], "elev_m": elev, "country": m["country"],
                     "station_type": "unknown", "source": "awc_metar_cache" + (";elev_feet_to_m" if ft else "")})
    df = pd.DataFrame(rows)
    df = df.drop_duplicates("station_id", keep="first")
    df = tag_regions(df)
    df = df[list(schema.STATIONS.names)]
    report = {"synop": len(synop), "metar_candidates": len(metar), "linked": len(links),
              "rows": len(df), "europe": int(df["is_europe"].sum()), "greece": int(df["is_greece"].sum()),
              "wigos_twins": sorted(twins), "no_height": int(df["elev_m"].isna().sum()),
              "elev_from_awc": int(df["source"].str.contains("elev_from_awc").sum()),
              "elev_feet_to_m": int(df["source"].str.contains("elev_feet_to_m").sum())}
    return df.reset_index(drop=True), report


def build_stations(*, force: bool = False, data_dir: Path | None = None,
                   session: PoliteSession | None = None) -> Path:
    """Build or refresh DATA/stations/stations.parquet; return its path (CLI ``stations``).

    Without ``force`` the stations of the previous catalogue that are not seen now are kept (a station
    silent for a day is not dropped); with ``force`` the catalogue is rebuilt from the current inputs.
    """
    session = session or PoliteSession()
    meta = synop_dwd.read_meta(data_dir)
    if not len(meta):
        log.info("no SYNOP metadata yet: polling DWD once")
        synop_dwd.poll_dwd(data_dir=data_dir)
        meta = synop_dwd.read_meta(data_dir)
    records = fetch_station_meta(session)
    cat, report = build_catalogue(meta, records)
    if config.STATION_DEM_CHECK:
        from mlb.obs import dem as dem_mod
        heights = dem_mod.dem_heights(cat, data_dir=data_dir)
        cat, report = build_catalogue(meta, records, dem=heights)
    if not force:
        old = io.read_stations(data_dir)
        if len(old):
            linked_icaos = set(cat["icao"].dropna())
            keep = old[~old["station_id"].isin(cat["station_id"])]
            keep = keep[~keep["station_id"].isin(report["wigos_twins"])]
            keep = keep[~(keep["station_id"].str.startswith("M:") & keep["icao"].isin(linked_icaos))]
            if len(keep):
                cat = pd.concat([cat, keep], ignore_index=True)
    log.info("stations: %s", report)
    return io.write_stations(cat, data_dir)
