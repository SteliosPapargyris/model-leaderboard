"""GRIB helpers and index parsers. Index lines are copied from files probed on 18 Dec 2026."""

from __future__ import annotations

import eccodes
import numpy as np
import pytest

from mlb.fc.base import k_to_c
from mlb.schema import round01
from mlb.util import grib
from tests.conftest import FIXTURES

# data.ecmwf.int .../20261217/00z/aifs-single/0p25/oper/20261217000000-6h-oper-fc.index (two lines)
AIFS_6H = """\
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "ai", "type": "fc", "stream": "oper", "step": "6", "levtype": "sfc", "param": "2t", "model": "aifs-single", "_offset": 58550915, "_length": 259453}
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "ai", "type": "fc", "stream": "oper", "step": "6", "levtype": "sfc", "param": "2d", "model": "aifs-single", "_offset": 58810368, "_length": 267433}
"""
# the same run's 0 h index: z on pressure levels and at the surface (orography)
AIFS_0H_Z = """\
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "ai", "type": "fc", "stream": "oper", "step": "0", "levelist": "50", "levtype": "pl", "param": "z", "model": "aifs-single", "_offset": 3158880, "_length": 919018}
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "ai", "type": "fc", "stream": "oper", "step": "0", "levelist": "700", "levtype": "pl", "param": "z", "model": "aifs-single", "_offset": 4077898, "_length": 881833}
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "ai", "type": "fc", "stream": "oper", "step": "0", "levtype": "sfc", "param": "z", "model": "aifs-single", "_offset": 7852158, "_length": 802648}
"""
# the IFS 0 h index also holds step-3 records
IFS_0H_STEP3 = """\
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "od", "type": "fc", "stream": "oper", "levtype": "sfc", "step": "3", "param": "mx2t3", "_offset": 20015864, "_length": 224}
{"domain": "g", "date": "20261217", "time": "0000", "expver": "0001", "class": "od", "type": "fc", "stream": "oper", "levtype": "sfc", "step": "0", "param": "z", "_offset": 1107018, "_length": 896851}
"""
# noaa-gfs-bdp-pds gfs.20261217/00/atmos/gfs.t00z.pgrb2.0p25.f006.idx, records 581-585 (consecutive)
GFS_F006 = """\
581:412701826:d=2026121700:TMP:2 m above ground:6 hour fcst:
582:413570681:d=2026121700:SPFH:2 m above ground:6 hour fcst:
583:414761065:d=2026121700:DPT:2 m above ground:6 hour fcst:
584:415292545:d=2026121700:RH:2 m above ground:6 hour fcst:
585:416077489:d=2026121700:APTMP:2 m above ground:6 hour fcst:
"""
# gfs.t00z.pgrb2.0p25.f240.idx, records 596-597
GFS_F240_APCP = """\
596:428353784:d=2026121700:APCP:surface:234-240 hour acc fcst:
597:428711029:d=2026121700:APCP:surface:0-10 day acc fcst:
"""
# nomads aigfs.20261217/00/model/atmos/grib2/aigfs.t00z.sfc.f006.grib2.idx, the whole file (335 bytes)
AIGFS_F006 = """\
1:0:d=2026121700:UGRD:10 m above ground:6 hour fcst:
2:940076:d=2026121700:VGRD:10 m above ground:6 hour fcst:
3:1880940:d=2026121700:TMP:2 m above ground:6 hour fcst:
4:2385807:d=2026121700:PRMSL:mean sea level:6 hour fcst:
5:3534355:d=2026121700:APCP:surface:0-6 hour acc fcst:
6:3988289:d=2026121700:APCP:surface:0-6 hour acc fcst:
"""


def test_ecmwf_index_records_and_ranges():
    recs = grib.parse_ecmwf_index(AIFS_6H)
    assert [(r.start, r.end, r.length) for r in recs] == [(58550915, 58810367, 259453), (58810368, 59077800, 267433)]
    assert recs[0].fields["param"] == "2t" and recs[0].fields["step"] == "6" and recs[0].fields["model"] == "aifs-single"
    assert "_offset" not in recs[0].fields
    assert recs[0].end + 1 == recs[1].start  # contiguous, as in the probed files


def test_ecmwf_select_surface_orography_and_steps():
    recs = grib.parse_ecmwf_index(AIFS_0H_Z)
    sfc = grib.select_ecmwf(recs, param="z", levtype="sfc", step=0)
    assert [(r.start, r.length) for r in sfc] == [(7852158, 802648)]
    assert [r.fields["levelist"] for r in grib.select_ecmwf(recs, param="z", levelist=700)] == ["700"]
    assert len(grib.select_ecmwf(recs, param=["z", "2t"])) == 3
    ifs = grib.parse_ecmwf_index(IFS_0H_STEP3)
    assert [r.fields["param"] for r in grib.select_ecmwf(ifs, step="0")] == ["z"]
    assert grib.byte_ranges(grib.select_ecmwf(ifs, param="z")) == [(1107018, 1107018 + 896851 - 1)]


def test_ecmwf_index_bad_lines():
    with pytest.raises(ValueError):
        grib.parse_ecmwf_index('{"param": "2t"}')
    with pytest.raises(ValueError):
        grib.parse_ecmwf_index("<html>503</html>")
    assert grib.parse_ecmwf_index("\n\n") == []


def test_noaa_idx_ranges_end_one_byte_before_the_next_record():
    recs = grib.parse_noaa_idx(GFS_F006)
    assert [(r.fields["var"], r.start, r.end) for r in recs] == [
        ("TMP", 412701826, 413570680), ("SPFH", 413570681, 414761064), ("DPT", 414761065, 415292544),
        ("RH", 415292545, 416077488), ("APTMP", 416077489, None)]
    assert recs[0].fields == {"num": "581", "offset": "412701826", "date": "2026121700", "var": "TMP",
                              "level": "2 m above ground", "forecast": "6 hour fcst", "extra": ""}
    sized = grib.parse_noaa_idx(GFS_F006, file_size=416500000)
    assert sized[-1].end == 416499999


def test_noaa_idx_bad_line():
    with pytest.raises(ValueError):
        grib.parse_noaa_idx("<html>not an index</html>")


@pytest.mark.parametrize("text, expected", [
    ("anl", (0.0, 0.0, "anl")),
    ("6 hour fcst", (6.0, 6.0, "instant")),
    ("240 hour fcst", (240.0, 240.0, "instant")),
    ("0-6 hour acc fcst", (0.0, 6.0, "acc")),
    ("234-240 hour acc fcst", (234.0, 240.0, "acc")),
    ("0-10 day acc fcst", (0.0, 240.0, "acc")),
    ("0-6 hour min fcst", (0.0, 6.0, "min")),
    ("0-6 hour ave fcst", (0.0, 6.0, "ave")),
])
def test_forecast_time(text, expected):
    ft = grib.parse_forecast_time(text)
    assert (ft.start_h, ft.end_h, ft.kind) == expected


@pytest.mark.parametrize("text", ["6 hour acc fcst", "6 hours fcst", "fcst", ""])
def test_forecast_time_rejects_unknown_forms(text):
    with pytest.raises(ValueError):
        grib.parse_forecast_time(text)


def test_select_noaa_by_model_native_names():
    from mlb import config

    recs = grib.parse_noaa_idx(AIGFS_F006)
    want = config.get_model("aigfs").native.values()
    sel = grib.select_noaa(recs, want, kinds=("instant",), end_h=6)
    assert [(r.fields["var"], r.start, r.end) for r in sel] == [
        ("UGRD", 0, 940075), ("VGRD", 940076, 1880939), ("TMP", 1880940, 2385806), ("PRMSL", 2385807, 3534354)]
    # the probed AIGFS file lists 0-6 h APCP twice: a fetcher of precipitation must pick one on purpose
    assert len(grib.select_noaa(recs, ["APCP:surface"], kinds=("acc",), start_h=0, end_h=6)) == 2
    apcp = grib.parse_noaa_idx(GFS_F240_APCP)
    assert [r.fields["num"] for r in grib.select_noaa(apcp, ["APCP:surface"], end_h=240, start_h=234)] == ["596"]
    assert [r.fields["num"] for r in grib.select_noaa(apcp, ["APCP:surface"], end_h=240, start_h=0)] == ["597"]


@pytest.mark.parametrize("value, hours", [(6, 6.0), ("6", 6.0), ("0m", 0.0), ("180m", 3.0), ("3h", 3.0), ("1d", 24.0)])
def test_step_hours(value, hours):
    assert grib.step_hours(value) == hours


def synthetic_message(values: np.ndarray, *, missing_at: int | None = None) -> bytes:
    """A 3 x 4 regular_ll GRIB2 message from the ecCodes sample: rows 10, 5, 0 N; columns 350, 355, 0, 5 E."""
    h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for key, val in (("Ni", 4), ("Nj", 3), ("latitudeOfFirstGridPointInDegrees", 10.0),
                         ("longitudeOfFirstGridPointInDegrees", 350.0), ("latitudeOfLastGridPointInDegrees", 0.0),
                         ("longitudeOfLastGridPointInDegrees", 5.0), ("iDirectionIncrementInDegrees", 5.0),
                         ("jDirectionIncrementInDegrees", 5.0), ("iScansNegatively", 0), ("jScansPositively", 0)):
            eccodes.codes_set(h, key, val)
        vals = np.asarray(values, dtype="float64").copy()
        if missing_at is not None:
            eccodes.codes_set(h, "bitmapPresent", 1)
            vals[missing_at] = eccodes.codes_get(h, "missingValue")
        eccodes.codes_set_values(h, vals)
        return eccodes.codes_get_message(h)
    finally:
        eccodes.codes_release(h)


def test_synthetic_grib_round_trip_and_missing_points():
    values = 270.0 + 1.5 * np.arange(12)
    raw = synthetic_message(values, missing_at=0)
    junk = b"<html>not grib</html>"
    msgs = grib.read_messages(junk + raw + junk + raw)
    assert len(msgs) == 2 and msgs[0].nbytes == len(raw) and msgs[0].sha256 == msgs[1].sha256
    m = msgs[0]
    assert (m.keys["Ni"], m.keys["Nj"], m.keys["gridType"], m.keys["edition"]) == (4, 3, "regular_ll", 2)
    assert np.isnan(m.values[0]) and np.allclose(m.values[1:], values[1:], atol=0.01)
    g = m.regular_grid()
    assert (g.lat0, g.lon0, g.dlat, g.dlon) == (10.0, 350.0, -5.0, 5.0) and not g.is_global_lon
    lats, lons = grib.regular_ll_coords(m.keys)
    assert lats.tolist() == [10.0, 5.0, 0.0] and lons.tolist() == [-10.0, -5.0, 0.0, 5.0]
    # 5 N 0.4 E: row 1, column 2 -> index 6
    r = g.nearest(5.0, 0.4)
    assert r.index[0] == 6 and r.take(m.values)[0] == pytest.approx(values[6], abs=0.01)
    assert grib.read_messages(raw, decode=False)[0].values is None


def test_a_real_value_equal_to_missing_value_stays_without_a_bitmap():
    values = np.full(12, 9999.0)
    m = grib.read_messages(synthetic_message(values))[0]
    assert not np.isnan(m.values).any()


def test_split_messages_errors():
    raw = synthetic_message(270.0 + np.arange(12))
    with pytest.raises(ValueError, match="no GRIB"):
        grib.split_messages(b"<html>503 Service Unavailable</html>")
    with pytest.raises(ValueError, match="truncated"):
        grib.split_messages(raw[:-10])
    with pytest.raises(ValueError, match="7777"):
        grib.split_messages(raw[:-4] + b"0000")


def test_real_aifs_message_at_athens():
    """The probed AIFS 2t message (run 2026-12-17 00 UTC, +6 h; tests/fixtures/*.source.txt).

    Open-Meteo's Single Runs API gave 4.9 degC for ecmwf_aifs025_single at the same run and time, in
    the cell 38.0 N 24.0 E, for Athens airport (RECORD.md, 18 Dec 2026): an independent route.
    """
    data = (FIXTURES / "aifs-single_20261217T00_006h_2t.grib2").read_bytes()
    (m,) = grib.read_messages(data)
    k = m.keys
    assert (k["shortName"], k["units"], k["dataDate"], k["dataTime"], k["stepRange"]) == ("2t", "K", 20261217, 0, "6")
    assert (k["longitudeOfFirstGridPointInDegrees"], k["longitudeOfLastGridPointInDegrees"]) == (180.0, 179.75)
    g = m.regular_grid()
    assert g.is_global_lon and g.size == m.values.size == 1440 * 721
    r = g.nearest(37.9364, 23.9445)
    assert r.index[0] == 300336 and (r.cell_lat[0], r.cell_lon[0]) == (38.0, 24.0)
    kelvin = r.take(m.values)[0]
    assert kelvin == pytest.approx(278.01257, abs=1e-4)
    assert round01(k_to_c(kelvin)) == 4.9
    assert not np.isnan(m.values).any() and 200.0 < m.values.min() < m.values.max() < 330.0
