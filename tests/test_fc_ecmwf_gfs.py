"""ECMWF (IFS 0.25, AIFS Single) and GFS 0.25 fetchers.

Offline tests use the real indexes, listings and two real GRIB records of run 2026-12-19 00 UTC in
tests/fixtures/fc_ecmwf_gfs (see SOURCES.txt there), plus small synthetic GRIB files on a 10 deg grid
whose fields are simple functions of the cell position, so every expected value is worked out by hand.
Tests marked ``network`` read the same run live and run only with MLB_NETWORK=1.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

import eccodes
import numpy as np
import pandas as pd
import pytest

from mlb import config, io
from mlb.fc import base, ecmwf, gfs
from mlb.util.grib import parse_ecmwf_index, parse_noaa_idx, read_messages
from mlb.util.grid import RegularGrid
from mlb.util.http import HttpError, NotFound
from tests.conftest import FIXTURES, utc

FX = FIXTURES / "fc_ecmwf_gfs"
RUN = utc(2026, 12, 19, 0)
S3 = ecmwf.MIRRORS[0]
PORTAL = ecmwf.MIRRORS[1]

#: Athens airport (task brief), Denver and Sydney airports (AWC cache, stations_36.csv).
THREE = pd.DataFrame({"station_id": ["M:LGAV", "M:KDEN", "M:YSSY"],
                      "lat": [37.9364, 39.8466, -33.9460], "lon": [23.9445, -104.6562, 151.1730]})


def stations36() -> pd.DataFrame:
    return pd.read_csv(FX / "stations_36.csv")


# --------------------------------------------------------------------------------------------------
# A fake PoliteSession: files by URL (whole bytes, or {offset: bytes} for sparse real files), S3
# listings generated from the file names, and per-host failures.
# --------------------------------------------------------------------------------------------------


class FakeSession:
    def __init__(self, files: Mapping[str, Any], *, fail_hosts: Sequence[str] = (), listing_only: Sequence[str] = ()):
        self.files = dict(files)
        self.listing_only = set(listing_only)   # names that appear in listings but have no bytes
        self.fail_hosts = set(fail_hosts)
        self.calls: list[tuple[str, str]] = []

    def _check(self, url: str) -> None:
        if urlsplit(url).hostname in self.fail_hosts:
            raise HttpError("transient status", url=url, status=503)

    def get_text(self, url: str, params: Mapping[str, Any] | None = None, **_: Any) -> str:
        self.calls.append(("text", url))
        self._check(url)
        if params and params.get("list-type") == "2":
            return self._listing(url.rstrip("/"), str(params.get("prefix", "")))
        body = self.files.get(url)
        if not isinstance(body, (bytes, str)):
            raise NotFound("not found", url=url, status=404)
        return body.decode() if isinstance(body, bytes) else body

    def _listing(self, bucket: str, prefix: str) -> str:
        names = sorted({u[len(bucket) + 1:] for u in list(self.files) + list(self.listing_only)
                        if u.startswith(bucket + "/" + prefix)})
        contents = "".join(f"<Contents><Key>{escape(n)}</Key><Size>1</Size></Contents>" for n in names)
        return ('<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/'
                f'2006-03-01/"><Prefix>{escape(prefix)}</Prefix><KeyCount>{len(names)}</KeyCount>'
                f"<IsTruncated>false</IsTruncated>{contents}</ListBucketResult>")

    def fetch_ranges(self, url: str, ranges: Sequence[tuple[int, int | None]], **_: Any) -> list[bytes]:
        self.calls.append(("ranges", url))
        self._check(url)
        body = self.files.get(url)
        if body is None:
            raise NotFound("not found", url=url, status=404)
        out = []
        for start, end in ranges:
            if isinstance(body, bytes):
                out.append(body[start:None if end is None else end + 1])
                continue
            for off, blob in body.items():   # sparse: one stored segment must hold the whole range
                stop = off + len(blob) - 1 if end is None else end
                if off <= start and stop <= off + len(blob) - 1:
                    out.append(blob[start - off:stop - off + 1])
                    break
            else:
                raise AssertionError(f"range {start}-{end} not in sparse fixture of {url}")
        return out


# --------------------------------------------------------------------------------------------------
# Synthetic GRIB files on a 10 deg global grid. Cell values (worked out by hand in the tests):
#   2t  = 273.15 + lat/10 + lon/100 + step/10   K  -> degC: lat/10 + lon/100 + step/10
#   2d  = 2t - 3 K
#   10u = lat/10 m/s, 10v = 3 m/s                  -> speed sqrt((lat/10)^2 + 9)
#   msl = 101325 + 10 lon Pa                       -> hPa: 1013.25 + lon/10
#   z   = 10 (lat + 90) g m2 s-2                    -> height 10 (lat + 90) m
# Nearest cells: Athens (40, 20), Denver (40, -100), Sydney (-30, 150).
# --------------------------------------------------------------------------------------------------

G = 9.80665


def grid10(lon0: float) -> RegularGrid:
    return RegularGrid(90.0, lon0, -10.0, 10.0, 19, 36)


def field(fn: Callable[[np.ndarray, np.ndarray], np.ndarray], lon0: float) -> np.ndarray:
    g = grid10(lon0)
    lat, lon = np.meshgrid(g.lats(), g.lons(), indexing="ij")
    return np.asarray(fn(lat, lon), dtype="float64").reshape(-1)


def message(short: str, values: np.ndarray, *, lon0: float, step: int, centre: str, run: datetime = RUN) -> bytes:
    h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(h, "centre", centre)
        for k, v in dict(Ni=36, Nj=19, latitudeOfFirstGridPointInDegrees=90, latitudeOfLastGridPointInDegrees=-90,
                         longitudeOfFirstGridPointInDegrees=lon0, longitudeOfLastGridPointInDegrees=(lon0 + 350) % 360,
                         iDirectionIncrementInDegrees=10, jDirectionIncrementInDegrees=10, iScansNegatively=0,
                         jScansPositively=0).items():
            eccodes.codes_set(h, k, v)
        eccodes.codes_set(h, "dataDate", int(f"{run:%Y%m%d}"))
        eccodes.codes_set(h, "dataTime", run.hour * 100)
        eccodes.codes_set(h, "shortName", short)
        eccodes.codes_set(h, "step", step)
        eccodes.codes_set(h, "bitsPerValue", 24)
        eccodes.codes_set_values(h, values)
        return eccodes.codes_get_message(h)
    finally:
        eccodes.codes_release(h)


def ec_values(short: str, step: int, lon0: float = 180.0) -> np.ndarray:
    fns = {
        "2t": lambda la, lo: 273.15 + la / 10 + lo / 100 + step / 10,
        "2d": lambda la, lo: 270.15 + la / 10 + lo / 100 + step / 10,
        "10u": lambda la, lo: la / 10,
        "10v": lambda la, lo: 3.0 + 0 * la,
        "msl": lambda la, lo: 101325 + 10 * lo,
        "prmsl": lambda la, lo: 101325 + 10 * lo,
        "z": lambda la, lo: 10 * (la + 90) * G,
        "orog": lambda la, lo: 10 * (la + 90) + 0 * lo,
    }
    return field(fns[short], lon0)


def ecmwf_file(model_id: str, step: int, *, run: datetime = RUN) -> tuple[bytes, str]:
    """One synthetic step file plus its JSON index; it also holds decoys that must not be chosen:
    a pressure-level z record, and (at step 0) a 2t record with step 3, as the real IFS 0h index has."""
    recs: list[tuple[dict[str, str], bytes]] = []

    def add(short: str, s: int, levtype: str = "sfc", levelist: str | None = None) -> None:
        meta = {"domain": "g", "date": f"{run:%Y%m%d}", "time": f"{run:%H}00", "expver": "0001",
                "class": "od", "type": "fc", "stream": "oper", "step": str(s), "levtype": levtype, "param": short}
        if levelist:
            meta["levelist"] = levelist
        recs.append((meta, message(short, ec_values(short, s), lon0=180.0, step=s, centre="ecmf", run=run)))

    if step == 0:
        add("z", 0, "pl", "500")
        add("z", 0)
        add("2t", 3)
        add("2t", 0)
    else:
        add("z", step, "pl", "500")
        for short in ("msl", "10u", "10v", "2t", "2d"):
            add(short, step)
    data, lines, off = b"", [], 0
    for meta, blob in recs:
        lines.append(json.dumps({**meta, "_offset": off, "_length": len(blob)}))
        data += blob
        off += len(blob)
    return data, "\n".join(lines) + "\n"


def ecmwf_files(model_id: str, steps: Sequence[int] = (0, 6, 12), mirror: str = S3) -> dict[str, bytes | str]:
    files: dict[str, bytes | str] = {}
    for s in steps:
        data, index = ecmwf_file(model_id, s)
        files[ecmwf.file_url(mirror, model_id, RUN, s, "grib2")] = data
        files[ecmwf.file_url(mirror, model_id, RUN, s, "index")] = index
    return files


GFS_RECORDS = {  # .idx "VAR:level" -> shortName of the synthetic message
    "PRMSL:mean sea level": "prmsl", "TMP:2 m above ground": "2t", "UGRD:10 m above ground": "10u",
    "VGRD:10 m above ground": "10v", "DPT:2 m above ground": "2d"}


def gfs_file(step: int, *, run: datetime = RUN) -> tuple[bytes, str]:
    """Synthetic GFS step file and .idx. HGT:surface sits in every step; DPT is the last record, so
    its byte range is open-ended (as wgrib2 inventories give for a file's last record)."""
    when = "anl" if step == 0 else f"{step} hour fcst"
    order = ["PRMSL:mean sea level", "HGT:surface", "TMP:2 m above ground", "UGRD:10 m above ground",
             "VGRD:10 m above ground", "DPT:2 m above ground"]
    data, lines = b"", []
    for i, rec in enumerate(order, 1):
        short = "orog" if rec == "HGT:surface" else GFS_RECORDS[rec]
        blob = message(short, ec_values(short, step, lon0=0.0), lon0=0.0, step=step, centre="kwbc", run=run)
        var, level = rec.split(":")
        lines.append(f"{i}:{len(data)}:d={run:%Y%m%d%H}:{var}:{level}:{when}:")
        data += blob
    return data, "\n".join(lines) + "\n"


def gfs_files(steps: Sequence[int] = (0, 6, 12)) -> dict[str, bytes | str]:
    files: dict[str, bytes | str] = {}
    for s in steps:
        data, idx = gfs_file(s)
        files[gfs.file_url(RUN, s)] = data
        files[gfs.file_url(RUN, s, idx=True)] = idx
    return files


def expected(lat: float, lon: float, step: int) -> dict[str, float]:
    """Hand formulas of the synthetic fields at a cell, archive units."""
    t = lat / 10 + lon / 100 + step / 10
    return {"t2m": t, "td2m": t - 3, "wspd10": float(np.hypot(lat / 10, 3.0)), "mslp": 1013.25 + lon / 10}


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


def test_urls_match_the_probed_paths():
    assert ecmwf.file_url(S3, "ifs025", RUN, 6) == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/20261219/00z/ifs/0p25/oper/20261219000000-6h-oper-fc.grib2")
    assert ecmwf.file_url(PORTAL, "aifs_single", RUN, 240, "index") == (
        "https://data.ecmwf.int/forecasts/20261219/00z/aifs-single/0p25/oper/20261219000000-240h-oper-fc.index")
    assert gfs.file_url(RUN, 6) == ("https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20261219/00/atmos/"
                                    "gfs.t00z.pgrb2.0p25.f006")
    assert gfs.file_url(utc(2026, 12, 19, 12), 240, idx=True).endswith("gfs.20261219/12/atmos/gfs.t12z.pgrb2.0p25.f240.idx")
    with pytest.raises(ValueError):
        ecmwf.file_url(S3, "ifs025", datetime(2026, 12, 19), 6)


def test_steps_on_feed_match_the_listings():
    # IFS 00z: 0-144 every 3 h (49) + 150-360 every 6 h (36) = 85; the S3 listing has 85 steps.
    ifs = ecmwf.steps_on_feed("ifs025", 0)
    assert len(ifs) == 85 and ifs[:3] == (0, 3, 6) and ifs[-1] == 360 and 147 not in ifs and 150 in ifs
    assert ecmwf.steps_on_feed("ifs025", 6)[-1] == 144 and len(ecmwf.steps_on_feed("ifs025", 6)) == 49
    assert len(ecmwf.steps_on_feed("aifs_single", 0)) == 61
    assert len(gfs.steps_on_feed(0)) == 121 + 88 == 209
    listed = {
        "ifs025": ecmwf.steps_present([k for k, _ in ecmwf.parse_s3_listing((FX / "s3_list_ifs025_20261219T00.xml").read_text())[0]], RUN),
        "aifs_single": ecmwf.steps_present([k for k, _ in ecmwf.parse_s3_listing((FX / "s3_list_aifs_single_20261219T00.xml").read_text())[0]], RUN),
    }
    assert listed["ifs025"] == set(ecmwf.steps_on_feed("ifs025", 0))
    assert listed["aifs_single"] == set(ecmwf.steps_on_feed("aifs_single", 0))
    keys, token = ecmwf.parse_s3_listing((FX / "s3_list_gfs025_20261219T00.xml").read_text())
    assert token is None and len(keys) == 418
    assert gfs.steps_present([k for k, _ in keys], RUN) == set(gfs.steps_on_feed(0))
    # every phase-1 lead is on each feed
    for m in ("ifs025", "aifs_single"):
        assert set(config.LEADS) <= set(ecmwf.steps_on_feed(m, 0))
    assert set(config.LEADS) <= set(gfs.steps_on_feed(0))


def test_portal_listing_parse():
    html = (FX / "portal_list_ifs025_20261219T00.html.lines").read_text()
    links = ecmwf.parse_portal_listing(html)
    assert len(links) == 170 and links[0] == "/forecasts/20261219/00z/ifs/0p25/oper/20261219000000-0h-oper-fc.grib2"
    assert ecmwf.steps_present(links, RUN) == set(ecmwf.steps_on_feed("ifs025", 0))
    assert ecmwf.steps_present(links, utc(2026, 12, 19, 12)) == set()   # other run: nothing


def test_s3_listing_pagination():
    page1 = ('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>true</IsTruncated>'
             '<NextContinuationToken>abc</NextContinuationToken><Contents><Key>a</Key><Size>3</Size></Contents>'
             '</ListBucketResult>')
    page2 = ('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><IsTruncated>false</IsTruncated>'
             '<Contents><Key>b</Key><Size>4</Size></Contents></ListBucketResult>')

    class Pager:
        def __init__(self) -> None:
            self.params: list[dict[str, Any]] = []

        def get_text(self, url: str, params: Mapping[str, Any] | None = None, **_: Any) -> str:
            self.params.append(dict(params or {}))
            return page2 if params and params.get("continuation-token") == "abc" else page1

    p = Pager()
    assert ecmwf.list_s3(p, "https://bucket.example", "x/") == [("a", 3), ("b", 4)]  # type: ignore[arg-type]
    assert p.params[0] == {"list-type": "2", "prefix": "x/"} and p.params[1]["continuation-token"] == "abc"
    with pytest.raises(ValueError):
        ecmwf.parse_s3_listing("<Error><Code>SlowDown</Code></Error>")


def test_candidate_runs():
    got = ecmwf.candidate_runs(utc(2026, 12, 18, 5), utc(2026, 12, 19, 12), (0, 12))
    assert got == [utc(2026, 12, 18, 12), utc(2026, 12, 19, 0), utc(2026, 12, 19, 12)]
    assert ecmwf.candidate_runs(utc(2026, 12, 19, 13), utc(2026, 12, 19, 14), (0, 12)) == []


def test_needed_fields_per_model():
    expect = {"t2m": "2t", "td2m": "2d", "u10": "10u", "v10": "10v", "mslp": "msl"}
    for m in ("ifs025", "aifs_single"):
        spec = config.get_model(m)
        assert ecmwf.needed_fields(spec.native, spec.derived, spec.variables) == expect
    spec = config.get_model("gfs025")
    assert gfs.GfsFetcher("gfs025", session=FakeSession({})).fields == {
        "t2m": "TMP:2 m above ground", "td2m": "DPT:2 m above ground", "u10": "UGRD:10 m above ground",
        "v10": "VGRD:10 m above ground", "mslp": "PRMSL:mean sea level"}   # RH is native but not needed
    assert ecmwf.needed_fields(spec.native, spec.derived, ("wspd10",)) == {
        "u10": "UGRD:10 m above ground", "v10": "VGRD:10 m above ground"}
    with pytest.raises(ValueError):
        ecmwf.needed_fields({"t2m": "2t"}, {}, ("td2m",))


def test_real_ecmwf_index_selection():
    """The surface z of step 0 is picked over pressure-level z, and the step-3 records in the IFS 0h
    file are skipped (both seen in the real 0h index)."""
    from mlb.util.grib import select_ecmwf
    recs = parse_ecmwf_index((FX / "ifs025_20261219T00_0h.index").read_text())
    assert len(recs) == 194
    z = select_ecmwf(recs, param="z", levtype="sfc", step=0)
    assert [(r.start, r.length) for r in z] == [(2152714, 896851)]
    assert len(select_ecmwf(recs, param="z", step=0)) > 1        # pressure-level z too: levtype matters
    assert any(r.fields["step"] == "3" for r in recs)
    six = parse_ecmwf_index((FX / "ifs025_20261219T00_6h.index").read_text())
    for name, (start, length) in {"2t": (24181836, 316266), "2d": (24929938, 335037), "10u": (19544278, 733972),
                                  "10v": (21944855, 732008), "msl": (7387934, 511908)}.items():
        assert [(r.start, r.length) for r in select_ecmwf(six, param=name, levtype="sfc", step=6)] == [(start, length)]
    aifs0 = parse_ecmwf_index((FX / "aifs_single_20261219T00_0h.index").read_text())
    assert [(r.start, r.length) for r in select_ecmwf(aifs0, param="z", levtype="sfc", step=0)] == [(9843219, 802648)]


def test_real_gfs_idx_selection():
    f006 = parse_noaa_idx((FX / "gfs025_20261219T00_f006.idx").read_text())
    rec = gfs.select_step(f006, "TMP:2 m above ground", 6)
    assert (rec.start, rec.end) == (412311006, 413182918)   # 871,913 bytes: next record at 413182919
    assert gfs.select_step(f006, "PRMSL:mean sea level", 6).start == 0
    f000 = parse_noaa_idx((FX / "gfs025_20261219T00_f000.idx").read_text())
    hgt = gfs.select_step(f000, "HGT:surface", 0)
    assert (hgt.start, hgt.length) == (401131543, 492443)
    with pytest.raises(ValueError):
        gfs.select_step(f006, "HGT:surface", 0)     # f006 holds no analysis record
    with pytest.raises(ValueError):
        gfs.select_step(f006, "TMP:2 m above ground", 12)


# --------------------------------------------------------------------------------------------------
# Real GRIB records: header, nearest cell and value, against Open-Meteo's numbers (SOURCES.txt)
# --------------------------------------------------------------------------------------------------


def test_real_ifs_2t_record_known_answers(tmp_path: Path):
    sess = FakeSession({
        ecmwf.file_url(S3, "ifs025", RUN, 6, "index"): (FX / "ifs025_20261219T00_6h.index").read_text(),
        ecmwf.file_url(S3, "ifs025", RUN, 6): {24181836: (FX / "ifs025_20261219T00_6h_2t.grib2").read_bytes()},
    })
    f = ecmwf.make_fetcher("ifs025", session=sess, data_dir=tmp_path)
    got = f.fetch_step(RUN, 6, ["2t"])
    msg = got.messages["2t"]
    grid = RegularGrid.from_grib_keys(msg.keys)
    assert (grid.lat0, grid.lon0, grid.dlat, grid.dlon, grid.nlat, grid.nlon) == (90.0, 180.0, -0.25, 0.25, 721, 1440)
    near = grid.nearest(THREE.lat, THREE.lon)
    # Athens: iy = (90 - 38) / 0.25 = 208, ix = (24 - 180) mod 360 / 0.25 = 816 -> 208 * 1440 + 816
    assert near.index[0] == 300336
    assert list(near.cell_lat) == [38.0, 39.75, -34.0] and list(near.cell_lon) == [24.0, -104.75, 151.25]
    t = base.k_to_c(near.take(msg.values))
    assert np.allclose(t, [7.206, 4.956, 20.206], atol=5e-4)
    assert [round(float(x), 1) for x in t] == [7.2, 5.0, 20.2]   # Open-Meteo ecmwf_ifs025: 7.2, 5.0, 20.2
    assert got.source_url("2t").endswith("20261219000000-6h-oper-fc.grib2#bytes=24181836-24498101")
    assert f.provenance_records[0]["sha256"] == msg.sha256 and f.provenance_records[0]["grib"]["units"] == "K"


def test_real_gfs_orography_known_answers(tmp_path: Path):
    sess = FakeSession({
        gfs.file_url(RUN, 0, idx=True): (FX / "gfs025_20261219T00_f000.idx").read_text(),
        gfs.file_url(RUN, 0): {401131543: (FX / "gfs025_20261219T00_f000_hgt_sfc.grib2").read_bytes()},
    })
    f = gfs.make_fetcher("gfs025", session=sess, data_dir=tmp_path)
    key, heights = f.orography(RUN, THREE)
    keys = f.provenance_records[0]["grib"]
    assert keys["shortName"] == "orog" and keys["units"] == "m" and keys["longitudeOfFirstGridPointInDegrees"] == 0.0
    assert key == "regular_ll:90.000000:0.000000:-0.250000:0.250000:721:1440"
    assert np.allclose(heights, [118.3, 1674.9, 8.1], atol=0.05)   # Open-Meteo ncep_gfs025: 118, 1675, (0) m


# --------------------------------------------------------------------------------------------------
# Whole fetch_run on synthetic files
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["ifs025", "aifs_single"])
def test_ecmwf_fetch_run_known_answers(model_id: str, tmp_path: Path):
    sess = FakeSession(ecmwf_files(model_id))
    f = base.make_fetcher(model_id, session=sess, data_dir=tmp_path)
    assert isinstance(f, ecmwf.EcmwfFetcher)
    df = f.fetch_run(RUN, THREE, leads=[6, 12])
    assert len(df) == 3 * 4 * 2 and set(df["variable"]) == {"t2m", "td2m", "wspd10", "mslp"}
    cells = {"M:LGAV": (40.0, 20.0), "M:KDEN": (40.0, -100.0), "M:YSSY": (-30.0, 150.0)}
    for row in df.itertuples():
        la, lo = cells[row.station_id]
        assert (row.cell_lat, row.cell_lon) == (la, lo)
        assert row.value == pytest.approx(expected(la, lo, row.lead_h)[row.variable], abs=2e-3)
        assert row.cell_elev_m == pytest.approx(10 * (la + 90), abs=0.01)   # z / g
        assert row.valid_time == pd.Timestamp(RUN + timedelta(hours=int(row.lead_h)))
    ath = df[(df.station_id == "M:LGAV") & (df.lead_h == 6)].set_index("variable")["value"]
    # by hand: T = 40/10 + 20/100 + 6/10 = 4.8; Td = 1.8; wind = hypot(4, 3) = 5; MSL = 1013.25 + 2 = 1015.25
    assert ath.round(3).to_dict() == {"t2m": 4.8, "td2m": 1.8, "wspd10": 5.0, "mslp": 1015.25}
    syd = df[(df.station_id == "M:YSSY") & (df.lead_h == 12)].set_index("variable")["value"]
    # T = -3 + 1.5 + 1.2 = -0.3; wind = hypot(-3, 3) = 4.2426; MSL = 1013.25 + 15 = 1028.25
    assert syd.round(4).to_dict() == {"t2m": -0.3, "td2m": -3.3, "wspd10": 4.2426, "mslp": 1028.25}
    wind = df[(df.variable == "wspd10")].iloc[0]
    assert wind.source_url.count("#bytes=") == 1 and "," in wind.source_url.split("#bytes=")[1]
    # provenance: z at step 0, then 5 fields at each of 2 steps; all from the first mirror
    assert [(r["field"], r["step"]) for r in f.provenance_records][:2] == [("z", 0), ("2t", 6)]
    assert len(f.provenance_records) == 11 and {r["mirror"] for r in f.provenance_records} == {S3}


def test_ecmwf_falls_back_to_the_portal_and_keeps_it_first(tmp_path: Path):
    files = ecmwf_files("ifs025", mirror=PORTAL)
    sess = FakeSession(files, fail_hosts=[urlsplit(S3).hostname])
    f = ecmwf.make_fetcher("ifs025", session=sess, data_dir=tmp_path)
    df = f.fetch_run(RUN, THREE, leads=[6])
    assert len(df) == 12 and df["source_url"].str.startswith(PORTAL).all()
    assert f.mirrors[0] == PORTAL
    s3_calls = [u for _, u in sess.calls if u.startswith(S3)]
    assert len(s3_calls) == 1   # only the first request tried S3; later ones went to the portal first


def test_ecmwf_missing_run_raises_not_found(tmp_path: Path):
    f = ecmwf.make_fetcher("aifs_single", session=FakeSession({}), data_dir=tmp_path)
    with pytest.raises(NotFound):
        f.fetch_run(RUN, THREE, leads=[6])


def test_ecmwf_without_step0_keeps_values_and_nulls_heights(tmp_path: Path):
    f = ecmwf.make_fetcher("aifs_single", session=FakeSession(ecmwf_files("aifs_single", steps=(6,))), data_dir=tmp_path)
    df = f.fetch_run(RUN, THREE, leads=[6])
    assert len(df) == 12 and df["cell_elev_m"].isna().all()


def test_ecmwf_rejects_wrong_messages_and_steps(tmp_path: Path):
    files = ecmwf_files("ifs025", steps=(0, 6))
    url = ecmwf.file_url(S3, "ifs025", RUN, 6, "index")
    files[url] = (str(files[url]).replace('"param": "2t"', '"param": "SWAP"').replace('"param": "2d"', '"param": "2t"')
                 .replace('"param": "SWAP"', '"param": "2d"'))   # index labels 2t and 2d swapped
    f = ecmwf.make_fetcher("ifs025", session=FakeSession(files), data_dir=tmp_path)
    with pytest.raises(ValueError, match="shortName"):
        f.fetch_run(RUN, THREE, leads=[6])
    with pytest.raises(ValueError, match="no steps"):
        f.fetch_run(RUN, THREE, leads=[147])         # IFS has no 147 h step (3-hourly ends at 144 h)
    with pytest.raises(ValueError):
        ecmwf.make_fetcher("gfs025")
    # a message from another run is refused
    msg = read_messages(message("2t", ec_values("2t", 6), lon0=180.0, step=6, centre="ecmf", run=utc(2026, 12, 18, 12)))[0]
    with pytest.raises(ValueError, match="dataDate"):
        ecmwf.check_message(msg, short_name="2t", run=RUN, step=6, url="x")


def test_gfs_fetch_run_known_answers(tmp_path: Path):
    f = gfs.make_fetcher("gfs025", session=FakeSession(gfs_files()), data_dir=tmp_path)
    df = f.fetch_run(RUN, THREE, leads=[6, 12])
    assert len(df) == 24
    cells = {"M:LGAV": (40.0, 20.0), "M:KDEN": (40.0, -100.0), "M:YSSY": (-30.0, 150.0)}
    for row in df.itertuples():
        la, lo = cells[row.station_id]
        assert (row.cell_lat, row.cell_lon) == (la, lo)
        assert row.value == pytest.approx(expected(la, lo, row.lead_h)[row.variable], abs=2e-3)
        assert row.cell_elev_m == pytest.approx(10 * (la + 90), abs=0.01)
    # DPT is the last record of each file: its range is open-ended and still read
    td = df[(df.variable == "td2m")].iloc[0]
    assert td.source_url.endswith("-")
    assert [r["field"] for r in f.provenance_records][:1] == ["HGT:surface"] and f.provenance_records[0]["step"] == 0


def test_gfs_missing_step_raises_not_found(tmp_path: Path):
    f = gfs.make_fetcher("gfs025", session=FakeSession(gfs_files(steps=(0, 6))), data_dir=tmp_path)
    with pytest.raises(NotFound):
        f.fetch_run(RUN, THREE, leads=[6, 12])


def test_available_runs_from_listings(tmp_path: Path):
    """18 Dec 00z complete, 18 Dec 12z missing the +240 h index, 19 Dec 00z complete; 19 Dec 12z is
    younger than the first-file delay at 'now' and must not even be listed."""
    only: list[str] = []
    for run, drop in ((utc(2026, 12, 18, 0), None), (utc(2026, 12, 18, 12), (240, "index")), (RUN, None)):
        for s in ecmwf.steps_on_feed("aifs_single", run.hour):
            for ext in ("grib2", "index"):
                if (s, ext) != drop:
                    only.append(ecmwf.file_url(S3, "aifs_single", run, s, ext))
    sess = FakeSession({}, listing_only=only)
    f = ecmwf.make_fetcher("aifs_single", session=sess, data_dir=tmp_path)
    got = f.available_runs(utc(2026, 12, 18, 0), now=utc(2026, 12, 19, 14))
    assert got == [utc(2026, 12, 18, 0), RUN]
    assert len(sess.calls) == 3       # one listing per candidate run; 19 Dec 12z not asked

    gonly = [gfs.file_url(RUN, s, idx=i) for s in gfs.steps_on_feed(0) for i in (False, True)]
    g = gfs.make_fetcher("gfs025", session=FakeSession({}, listing_only=gonly), data_dir=tmp_path)
    assert g.available_runs(utc(2026, 12, 18, 12), now=utc(2026, 12, 19, 14)) == [RUN]


def test_fetch_and_store_writes_a_valid_run(data_dir: Path):
    f = ecmwf.make_fetcher("ifs025", session=FakeSession(ecmwf_files("ifs025")), data_dir=data_dir)
    st = stations36()
    path = base.fetch_and_store("ifs025", RUN, max_lead=12, data_dir=data_dir, fetcher=f, stations=st)
    assert path is not None and path.exists()
    back = io.read_fc("ifs025", RUN, data_dir)
    assert len(back) == 36 * 4 * 2
    ath = back[(back.station_id == "M:LGAV") & (back.lead_h == 6) & (back.variable == "t2m")].iloc[0]
    assert float(ath.value) == pytest.approx(4.8) and float(ath.cell_elev_m) == pytest.approx(1300.0)
    prov = json.loads(io.provenance_path("ifs025", RUN, data_dir).read_text())
    assert len(prov["records"]) == 1 + 2 * 5


# --------------------------------------------------------------------------------------------------
# Live (MLB_NETWORK=1): the 2026-12-19 00 UTC run, values checked on 20 Dec 2026 against Open-Meteo
# (IFS, AIFS: T and MSLP equal after rounding) and NOMADS filter_gfs_0p25 (GFS: all equal to 1e-4)
# --------------------------------------------------------------------------------------------------

LIVE_6H = {  # (t2m, td2m, wspd10, mslp) at +6 h for LGAV, KDEN, YSSY, from the live run of 20 Dec 2026
    "ifs025": [(7.206, 6.675, 3.178, 1024.084), (4.956, -3.325, 5.015, 1012.724), (20.206, 16.425, 4.879, 1023.724)],
    "aifs_single": [(8.524, 6.169, 1.089, 1023.960), (5.524, -5.581, 4.803, 1012.240), (20.524, 15.419, 4.224, 1023.920)],
    "gfs025": [(9.735, 6.067, 2.486, 1022.193), (4.655, -4.133, 4.758, 1013.189), (20.835, 12.667, 4.415, 1023.822)],
}


@pytest.mark.network
@pytest.mark.parametrize("model_id", ["ifs025", "aifs_single", "gfs025"])
def test_live_fetch_run_matches_checked_values(model_id: str, tmp_path: Path):
    mod = gfs if model_id == "gfs025" else ecmwf
    f = mod.make_fetcher(model_id, data_dir=tmp_path)
    df = f.fetch_run(RUN, THREE, leads=[6])
    assert len(df) == 12
    for sid, vals in zip(THREE.station_id, LIVE_6H[model_id]):
        got = df[df.station_id == sid].set_index("variable")["value"]
        assert [round(float(got[v]), 3) for v in ("t2m", "td2m", "wspd10", "mslp")] == pytest.approx(list(vals), abs=1.5e-3)


@pytest.mark.network
@pytest.mark.parametrize("model_id", ["ifs025", "aifs_single", "gfs025"])
def test_live_available_runs(model_id: str, tmp_path: Path):
    mod = gfs if model_id == "gfs025" else ecmwf
    f = mod.make_fetcher(model_id, data_dir=tmp_path)
    assert f.available_runs(RUN, now=utc(2026, 12, 19, 23)) == [RUN, utc(2026, 12, 19, 12)]
