"""Tests of the DWD (ICON, AICON) and ECCC (GDPS, GEML) fetchers.

Offline tests serve the real, cut-down messages and listings in tests/fixtures/fc_dwd_eccc (see SOURCE.txt)
through a fake session. Known answers come from expected.json, computed from the full files by routes
independent of mlb.fc (brute-force haversine for ICON, ecCodes find_nearest for the regular grids).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import eccodes
import numpy as np
import pandas as pd
import pytest

from mlb import config, io
from mlb.fc import base, dwd, eccc
from mlb.util.http import NotFound

from conftest import FIXTURES, utc

FX = FIXTURES / "fc_dwd_eccc"
EXPECTED = json.loads((FX / "expected.json").read_text())
RUN = utc(2026, 12, 20, 0)
LEADS = (6, 12)


class FakeSession:
    """Serves bytes and listings by URL; anything else is NotFound. Records every URL asked for."""

    def __init__(self, files: dict[str, bytes] | None = None, pages: dict[str, str] | None = None) -> None:
        self.files = dict(files or {})
        self.pages = dict(pages or {})
        self.asked: list[str] = []

    def get_bytes(self, url: str, byte_range: tuple[int, int | None] | None = None, **_: object) -> bytes:
        self.asked.append(url)
        if url not in self.files:
            raise NotFound("not in fixture", url=url, status=404)
        data = self.files[url]
        if byte_range is None:
            return data
        start, end = byte_range
        return data[start:None if end is None else end + 1]   # a range past the end is cut (RFC 9110 14.1.2)

    def get_text(self, url: str, **_: object) -> str:
        self.asked.append(url)
        if url not in self.pages:
            raise NotFound("not in fixture", url=url, status=404)
        return self.pages[url]


def _stations() -> pd.DataFrame:
    pts = EXPECTED["points"]
    return pd.DataFrame({
        "station_id": [p[0] for p in pts], "wmo_id": [None] * 3, "icao": [p[0][2:] for p in pts],
        "name": ["test point"] * 3, "lat": [p[1] for p in pts], "lon": [p[2] for p in pts],
        "elev_m": [0.0] * 3, "country": [None] * 3, "is_europe": [True, False, False],
        "is_greece": [True, False, False], "station_type": ["unknown"] * 3, "source": ["test"] * 3})


GRID_URL = dwd.GRID_FILE_URLS[26]


def _dwd_files(grid_file: bool = True) -> dict[str, bytes]:
    files = {GRID_URL: (FX / "dwd/grid_mini.nc").read_bytes()} if grid_file else {}
    for p in (FX / "dwd").glob("*.grib2"):
        feed, rest = p.stem.split("_", 1)
        var, step = rest.rsplit("_", 1)
        files[dwd.file_url(feed, var, RUN, int(step))] = p.read_bytes()
    return files


def _eccc_files(day_offset: int = 0) -> dict[str, bytes]:
    files = {}
    for p in (FX / "eccc").glob("*.grib2"):
        model, rest = p.stem.split("_", 1)
        var_level, step = rest.rsplit("_", 1)
        files[eccc.file_urls(eccc.PRODUCTS[model], RUN, int(step), var_level)[day_offset]] = p.read_bytes()
    return files


@pytest.fixture(autouse=True)
def _fresh_caches():
    base.clear_lookup_cache()
    dwd._GRIDS.clear()
    yield
    base.clear_lookup_cache()
    dwd._GRIDS.clear()


def _check_against_expected(df: pd.DataFrame, key: str, leads: tuple[str, ...] = ("6", "12")) -> int:
    exp = EXPECTED[key]
    model = key.split("_grib16")[0]
    n = 0
    for sid, by_lead in exp.items():
        for lead, row in by_lead.items():
            if lead not in leads:
                continue
            got = df[(df.station_id == sid) & (df.lead_h == int(lead))].set_index("variable")
            for var in config.get_model(model).variables:
                assert got.loc[var, "value"] == pytest.approx(row[var], abs=1e-3), (model, sid, lead, var)
                assert got.loc[var, "cell_lat"] == pytest.approx(row["cell_lat"], abs=1e-4)
                assert got.loc[var, "cell_lon"] == pytest.approx(row["cell_lon"], abs=1e-4)
                if row["cell_elev_m"] is None:
                    assert np.isnan(got.loc[var, "cell_elev_m"])
                else:
                    assert got.loc[var, "cell_elev_m"] == pytest.approx(row["cell_elev_m"], abs=0.01)
                n += 1
    return n


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


def test_dwd_urls_and_names():
    assert dwd.file_url("icon", "T_2M", RUN, 6) == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/T_2M/r/2026-12-20T00:00/s/PT006H00M.grib2")
    assert dwd.parse_step_file("PT180H00M.grib2") == 180
    assert dwd.parse_step_file("PT001H30M.grib2") is None
    assert dwd.parse_step_file("index.html") is None
    assert dwd.parse_run_folder("2026-12-20T12:00") == utc(2026, 12, 20, 12)
    assert dwd.parse_run_folder("s") is None


def test_parse_listing_real_pages():
    runs = dwd.parse_listing((FX / "listings/dwd_icon_T_2M_r.html").read_text())
    assert runs == ["2026-12-19T06:00", "2026-12-19T12:00", "2026-12-19T18:00", "2026-12-20T00:00",
                    "2026-12-20T06:00"]
    steps = [dwd.parse_step_file(n) for n in dwd.parse_listing(
        (FX / "listings/dwd_icon_T_2M_r_20261220T00_s.html").read_text())]
    # ICON 00 UTC: hourly to 78 h, then 3-hourly to 180 h (probed 20 Dec 2026): 79 + 34 files.
    assert steps[:3] == [0, 1, 2] and steps[-1] == 180 and len(steps) == 79 + 34
    assert set(config.LEADS[:30]) <= set(steps)
    aicon = [dwd.parse_step_file(n) for n in dwd.parse_listing(
        (FX / "listings/dwd_aicon_T_2M_r_20261220T00_s.html").read_text())]
    assert aicon == list(range(0, 181, 3))
    hours = dwd.parse_listing((FX / "listings/eccc_20261219_gdps15.html").read_text())
    assert hours == ["00", "12"]


def test_eccc_names():
    gdps, geml = eccc.PRODUCTS["gdps"], eccc.PRODUCTS["geml"]
    assert eccc.file_urls(gdps, RUN, 6, "AirTemp_AGL-2m") == [
        "https://dd.weather.gc.ca/20261220/WXO-DD/model_gdps/15km/00/006/"
        "20261220T00Z_MSC_GDPS_AirTemp_AGL-2m_LatLon0.15_PT006H.grib2",
        "https://dd.weather.gc.ca/20261221/WXO-DD/model_gdps/15km/00/006/"
        "20261220T00Z_MSC_GDPS_AirTemp_AGL-2m_LatLon0.15_PT006H.grib2"]
    name = eccc.file_name(geml, utc(2026, 12, 19, 12), 240, "WindU_AGL-10m")
    assert name == "20261219T12Z_MSC_GDPS-GEML_WindU_AGL-10m_LatLon0.25_PT240H.grib2"
    assert eccc.parse_file_name(name) == (utc(2026, 12, 19, 12), "MSC_GDPS-GEML", "WindU_AGL-10m", "LatLon0.25", 240)
    assert eccc.parse_file_name("20261219T12Z_MSC_GDPS_AirTemp_AGL-2m_LatLon0.15_PT006H.grib2")[1:3] == (
        "MSC_GDPS", "AirTemp_AGL-2m")
    assert eccc.parse_file_name("20261220T00Z_MSC_GDPS-Analysis_IICECONC_SFC_RLatLon0.09x0.09_PT000H.nc") is None


def test_needed_fields_and_derive():
    assert dwd.needed_fields(config.get_model("icon")) == ("t2m", "td2m", "u10", "v10", "mslp")
    assert dwd.needed_fields(config.get_model("aicon")) == ("t2m", "rh2m", "u10", "v10", "mslp")
    assert dwd.needed_fields(config.get_model("gdps")) == ("t2m", "td2m", "u10", "v10", "mslp")
    assert dwd.needed_fields(config.get_model("geml")) == ("t2m", "u10", "v10", "mslp")
    aicon = config.get_model("aicon")
    vals = {"t2m": np.array([20.0]), "rh2m": np.array([50.0]), "u10": np.array([3.0]), "v10": np.array([-4.0]),
            "mslp": np.array([1013.2])}
    assert dwd.derive("wspd10", aicon, vals)[0] == pytest.approx(5.0)
    # Td(20 degC, 50 %) = 9.2552 degC: same known answer as tests/test_fc_base.py.
    assert dwd.derive("td2m", aicon, vals)[0] == pytest.approx(9.2552, abs=1e-4)
    assert dwd.derive("mslp", aicon, vals)[0] == 1013.2
    assert dwd.derive("td2m", aicon, {"t2m": np.array([1.0])}) is None


def test_check_message():
    keys = {"dataDate": 20261220, "dataTime": 0, "stepRange": "6", "shortName": "2t"}
    dwd.check_message(keys, run=RUN, lead_h=6, short_names={"2t"}, what="x")
    dwd.check_message({**keys, "stepRange": "0m"}, run=RUN, lead_h=0, short_names={"2t"}, what="x")
    with pytest.raises(dwd.FieldMismatch, match="step"):
        dwd.check_message(keys, run=RUN, lead_h=12, short_names={"2t"}, what="x")
    with pytest.raises(dwd.FieldMismatch, match="20261220"):
        dwd.check_message(keys, run=utc(2026, 12, 20, 12), lead_h=6, short_names={"2t"}, what="x")
    with pytest.raises(dwd.FieldMismatch, match="shortName"):
        dwd.check_message(keys, run=RUN, lead_h=6, short_names={"2d"}, what="x")


def test_make_fetcher_wiring():
    for model_id, cls in (("icon", dwd.DwdFetcher), ("aicon", dwd.DwdFetcher), ("gdps", eccc.EcccFetcher),
                          ("geml", eccc.EcccFetcher)):
        f = base.make_fetcher(model_id, session=FakeSession())
        assert isinstance(f, cls) and f.model_id == model_id
        assert f.leads_for(RUN) == tuple(range(6, (180 if cls is dwd.DwdFetcher else 240) + 1, 6))
    with pytest.raises(ValueError):
        dwd.make_fetcher("gdps")
    with pytest.raises(ValueError):
        eccc.make_fetcher("icon")


# --------------------------------------------------------------------------------------------------
# DWD fetch_run on real (cut) messages
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["icon", "aicon"])
def test_dwd_fetch_run_known_answers(model_id, data_dir):
    session = FakeSession(_dwd_files())
    f = dwd.make_fetcher(model_id, session=session, data_dir=data_dir)
    df = f.fetch_run(RUN, _stations(), LEADS)
    assert len(df) == 3 * 2 * 4
    assert _check_against_expected(df, model_id) == 24
    assert set(df["model"]) == {model_id}
    assert (df["valid_time"] - df["run_init"]).dt.total_seconds().div(3600).eq(df["lead_h"]).all()
    # provenance: 5 fields x 2 leads + 3 GRIB invariants + 2 exact-centre ranges, each with url and sha256
    assert len(f.provenance_records) == 15
    assert sum(1 for r in f.provenance_records if "byte_range" in r) == 2
    assert all(len(r["sha256"]) == 64 for r in f.provenance_records)
    first = df[(df.variable == "wspd10")].iloc[0]
    assert first["source_url"].endswith("/U_10M/r/2026-12-20T00:00/s/PT006H00M.grib2")
    # AICON reads the cell centres from the icon tree (the aicon tree has none)
    assert any("/m/icon/p/CLAT/" in u for u in session.asked)


def test_dwd_lookup_and_invariants_cached_on_disk(data_dir):
    stations = _stations()
    dwd.make_fetcher("icon", session=FakeSession(_dwd_files()), data_dir=data_dir).fetch_run(RUN, stations, (6,))
    folder = data_dir / "grids" / "icon_invariants" / dwd.KNOWN_GRID_UUID
    assert len(list(folder.glob("*.grib2"))) == 3 and (folder / dwd.EXACT_FILE).exists()
    assert list((data_dir / "grids" / "icon").glob("*.npz"))
    base.clear_lookup_cache()
    dwd._GRIDS.clear()
    files = {u: b for u, b in _dwd_files(grid_file=False).items()
             if "/CLAT/" not in u and "/CLON/" not in u and "/HSURF/" not in u}
    session = FakeSession(files)
    df = dwd.make_fetcher("icon", session=session, data_dir=data_dir).fetch_run(RUN, stations, (6,))
    assert len(df) == 12 and not any("/CLAT/" in u or u == GRID_URL for u in session.asked)
    _check_against_expected(df[df.lead_h == 6], "icon", leads=("6",))


def test_dwd_falls_back_to_grib_centres_then_remaps(data_dir):
    stations = _stations()
    df = dwd.make_fetcher("icon", session=FakeSession(_dwd_files(grid_file=False)), data_dir=data_dir).fetch_run(
        RUN, stations, LEADS)
    assert _check_against_expected(df, "icon_grib16") == 24
    # the grid server is back: the next fetch reads the exact centres and re-maps (another lookup key)
    base.clear_lookup_cache()
    dwd._GRIDS.clear()
    df2 = dwd.make_fetcher("icon", session=FakeSession(_dwd_files()), data_dir=data_dir).fetch_run(RUN, stations, LEADS)
    assert _check_against_expected(df2, "icon") == 24


def _grid_file(tmp_path: Path, *, uuid: str = "a27b8de6-18c4-11e4-820a-b5b098c6a5c0", reverse: bool = False,
               version: int = 2) -> bytes:
    from scipy.io import netcdf_file
    src = netcdf_file(FX / "dwd/grid_mini.nc", "r", mmap=False)
    clat, clon = src.variables["clat"][:].copy(), src.variables["clon"][:].copy()
    src.close()
    path = tmp_path / f"grid_v{version}.nc"
    with netcdf_file(path, "w", version=version) as nc:
        nc.uuidOfHGrid = uuid
        nc.number_of_grid_used = np.int32(26)
        nc.createDimension("cell", clat.size)
        for name, vals in (("clon", clon), ("clat", clat)):
            var = nc.createVariable(name, "d", ("cell",))
            var.units = "radian"
            var[:] = vals[::-1] if reverse else vals
    return path.read_bytes()


@pytest.mark.parametrize("bad", ["uuid", "order"])
def test_dwd_bad_grid_file_is_refused(bad, data_dir, tmp_path):
    files = _dwd_files()
    files[GRID_URL] = (_grid_file(tmp_path, uuid="ffffffff-18c4-11e4-820a-b5b098c6a5c0") if bad == "uuid"
                       else _grid_file(tmp_path, reverse=True))
    df = dwd.make_fetcher("icon", session=FakeSession(files), data_dir=data_dir).fetch_run(RUN, _stations(), LEADS)
    assert _check_against_expected(df, "icon_grib16") == 24
    assert not (data_dir / "grids" / "icon_invariants" / dwd.KNOWN_GRID_UUID / dwd.EXACT_FILE).exists()


def test_parse_netcdf3_header_real_grid_file():
    """Known answer: the first 8,488 bytes of icon_grid_0026_R03B07_G.nc (read 20 Dec 2026)."""
    head = (FX / "dwd/grid0026_header.bin").read_bytes()
    h = dwd.parse_netcdf3_header(head)
    assert h.version == 2
    assert h.attrs["uuidOfHGrid"] == "a27b8de6-18c4-11e4-820a-b5b098c6a5c0"
    assert h.attrs["number_of_grid_used"] == (26,)
    assert ("cell", 2949120) in h.dims
    assert (h.variables["clon"].begin, h.variables["clat"].begin) == (8488, 23601448)
    assert h.variables["clat"].nc_type == 6 and h.variables["clat"].dims == (("cell", 2949120),)
    assert h.variables["clat"].vsize == 8 * 2949120 and h.variables["clat"].attrs["units"] == "radian"
    with pytest.raises(dwd.IncompleteHeader):
        dwd.parse_netcdf3_header(head[:1000])
    with pytest.raises(ValueError):
        dwd.parse_netcdf3_header(b"GRIB" + head[4:])


@pytest.mark.parametrize("version", [1, 2])
def test_parse_netcdf3_header_scipy_files(version, tmp_path):
    data = _grid_file(tmp_path, version=version)
    h = dwd.parse_netcdf3_header(data)
    assert h.version == version
    var = h.variables["clat"]
    vals = np.frombuffer(data[var.begin:var.begin + 8 * 2000], ">f8")
    from scipy.io import netcdf_file
    with netcdf_file(FX / "dwd/grid_mini.nc", "r", mmap=False) as nc:
        assert np.array_equal(vals, nc.variables["clat"][:])


def test_check_exact_against_grib():
    lat = np.array([10.0, 20.0]); lon = np.array([179.999, -30.0])
    assert dwd.check_exact_against_grib(lat, lon, lat + 0.002, np.array([-179.999, -30.003])) == pytest.approx(0.003)
    with pytest.raises(ValueError, match="differ"):
        dwd.check_exact_against_grib(lat, lon, lat[::-1], lon)


def test_dwd_grid_change_is_not_silent(data_dir):
    files = _dwd_files()
    url = dwd.file_url("icon", "T_2M", RUN, 6)
    h = eccodes.codes_new_from_message(files[url])
    eccodes.codes_set(h, "uuidOfHGrid", "0123456789abcdef0123456789abcdef")
    files[url] = eccodes.codes_get_message(h)
    eccodes.codes_release(h)
    f = dwd.make_fetcher("icon", session=FakeSession(files), data_dir=data_dir)
    with pytest.raises(NotFound, match="0123456789abcdef"):
        f.fetch_run(RUN, _stations(), (6,))


def test_dwd_wrong_step_is_caught(data_dir):
    files = _dwd_files()
    files[dwd.file_url("icon", "PMSL", RUN, 12)] = files[dwd.file_url("icon", "PMSL", RUN, 6)]
    f = dwd.make_fetcher("icon", session=FakeSession(files), data_dir=data_dir)
    with pytest.raises(dwd.FieldMismatch, match="step"):
        f.fetch_run(RUN, _stations(), LEADS)


def test_dwd_run_gone_raises_not_found(data_dir):
    f = dwd.make_fetcher("icon", session=FakeSession(), data_dir=data_dir)
    with pytest.raises(NotFound):
        f.fetch_run(RUN, _stations(), LEADS)


def test_dwd_partial_run_leaves_cells_missing(data_dir):
    files = {u: b for u, b in _dwd_files().items() if not u.endswith("/PMSL/r/2026-12-20T00:00/s/PT012H00M.grib2")}
    f = dwd.make_fetcher("icon", session=FakeSession(files), data_dir=data_dir)
    df = f.fetch_run(RUN, _stations(), LEADS)
    assert base.missing_cells(df, "icon", LEADS) == [(12, "mslp")]


def test_dwd_fetch_and_store_writes_contract_rows(data_dir):
    f = dwd.make_fetcher("aicon", session=FakeSession(_dwd_files()), data_dir=data_dir)
    path = base.fetch_and_store("aicon", RUN, max_lead=12, data_dir=data_dir, fetcher=f, stations=_stations())
    assert path is not None and path.exists()
    back = io.read_fc("aicon", RUN, data_dir=data_dir)
    assert len(back) == 24
    athens = back[(back.station_id == "M:LGAV") & (back.lead_h == 6)].set_index("variable")["value"]
    # stored values are rounded to 0.1 (dossier 5.9)
    assert athens["t2m"] == pytest.approx(round(EXPECTED["aicon"]["M:LGAV"]["6"]["t2m"], 1), abs=1e-4)
    prov = json.loads(io.provenance_path("aicon", RUN, data_dir).read_text())
    assert len(prov["records"]) == 15


def _dwd_pages(feed: str, complete: bool = True) -> dict[str, str]:
    r = (FX / "listings/dwd_icon_T_2M_r.html").read_text()
    s = (FX / f"listings/dwd_{feed}_T_2M_r_20261220T00_s.html").read_text()
    spec = config.get_model(feed)
    pages = {f"{dwd.BASE_URL}/{feed}/p/{spec.native['t2m']}/r/": r}
    for fid in dwd.needed_fields(spec):
        page = s if complete or fid != "mslp" else s.replace("PT180H00M.grib2", "PT999H00M.grib2")
        pages[f"{dwd.BASE_URL}/{feed}/p/{spec.native[fid]}/r/2026-12-20T00:00/s/"] = page
    return pages


@pytest.mark.parametrize("feed", ["icon", "aicon"])
def test_dwd_available_runs(feed):
    f = dwd.make_fetcher(feed, session=FakeSession(pages=_dwd_pages(feed)))
    # 19 Dec 12 UTC is listed but its step folder is not served (as when files are gone): excluded;
    # 06 and 18 UTC runs are not scored cycles.
    assert f.available_runs(utc(2026, 12, 19, 0)) == [RUN]
    assert f.available_runs(utc(2026, 12, 20, 1)) == []
    g = dwd.make_fetcher(feed, session=FakeSession(pages=_dwd_pages(feed, complete=False)))
    assert g.available_runs(utc(2026, 12, 19, 0)) == []


# --------------------------------------------------------------------------------------------------
# ECCC fetch_run on real (cropped) messages
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_id,inside", [("gdps", "M:LGAV"), ("geml", "M:CYOW")])
def test_eccc_fetch_run_known_answers(model_id, inside, data_dir):
    session = FakeSession(_eccc_files())
    f = eccc.make_fetcher(model_id, session=session, data_dir=data_dir)
    df = f.fetch_run(RUN, _stations(), LEADS)
    nvar = len(config.get_model(model_id).variables)
    assert set(df["station_id"]) == {inside}        # the crop holds one test point; the others are off-grid
    assert len(df) == 2 * nvar
    assert _check_against_expected(df, model_id) == 2 * nvar
    want_prov = 2 * len(eccc.needed_fields(config.get_model(model_id))) + (1 if model_id == "gdps" else 0)
    assert len(f.provenance_records) == want_prov
    assert all(u.startswith("https://dd.weather.gc.ca/20261220/WXO-DD/") for u in df["source_url"])


def test_eccc_next_day_folder_is_tried(data_dir):
    session = FakeSession(_eccc_files(day_offset=1))
    df = eccc.make_fetcher("geml", session=session, data_dir=data_dir).fetch_run(RUN, _stations(), (6,))
    assert len(df) == 3 and df["source_url"].str.contains("/20261221/WXO-DD/").all()


def test_eccc_missing_orography_leaves_elevation_null(data_dir):
    files = {u: b for u, b in _eccc_files().items() if "GeopotentialHeight" not in u}
    df = eccc.make_fetcher("gdps", session=FakeSession(files), data_dir=data_dir).fetch_run(RUN, _stations(), (6,))
    assert len(df) == 4 and df["cell_elev_m"].isna().all()


def test_eccc_run_gone_raises_not_found(data_dir):
    with pytest.raises(NotFound):
        eccc.make_fetcher("gdps", session=FakeSession(), data_dir=data_dir).fetch_run(RUN, _stations(), LEADS)


def _eccc_pages(model_id: str, drop: str | None = None) -> dict[str, str]:
    tree, tag = {"gdps": ("model_gdps/15km", "gdps15"), "geml": ("model_gdps-geml/25km", "geml25")}[model_id]
    root = f"https://dd.weather.gc.ca/20261219/WXO-DD/{tree}/"
    last = (FX / f"listings/eccc_20261219_{tag}_12_240.html").read_text()
    if drop:
        last = last.replace(drop, "Removed_For_Test")
    return {root: (FX / f"listings/eccc_20261219_{tag}.html").read_text(), root + "12/240/": last}


@pytest.mark.parametrize("model_id", ["gdps", "geml"])
def test_eccc_available_runs(model_id):
    f = eccc.make_fetcher(model_id, session=FakeSession(pages=_eccc_pages(model_id)))
    f.now = lambda: utc(2026, 12, 19, 23)
    # 12 UTC lists every needed file at +240 h; the 00/240 listing is not served, so 00 UTC is out.
    assert f.available_runs(utc(2026, 12, 19, 0)) == [utc(2026, 12, 19, 12)]
    assert f.available_runs(utc(2026, 12, 19, 13)) == []
    g = eccc.make_fetcher(model_id, session=FakeSession(pages=_eccc_pages(model_id, drop="Pressure_MSL")))
    g.now = f.now
    assert g.available_runs(utc(2026, 12, 19, 0)) == []


# --------------------------------------------------------------------------------------------------
# Live (MLB_NETWORK=1): one lead of the newest run, three points
# --------------------------------------------------------------------------------------------------


@pytest.mark.network
@pytest.mark.parametrize("model_id", ["icon", "aicon", "gdps", "geml"])
def test_live_one_lead(model_id, data_dir):
    """Downloads about 18 MB (ICON, AICON), 6 MB (GDPS) or 8 MB (GEML)."""
    f = base.make_fetcher(model_id, data_dir=data_dir)
    runs = f.available_runs(datetime.now(timezone.utc) - pd.Timedelta(hours=36))
    assert runs, f"{model_id}: no complete run in the last 36 h"
    df = f.fetch_run(runs[-1], _stations(), (6,))
    assert len(df) == 3 * len(f.spec.variables)
    assert df["value"].notna().all()
