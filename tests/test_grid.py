"""Nearest-cell lookups. Expected cells and indices are worked out by hand in the comments."""

from __future__ import annotations

import numpy as np
import pytest

from mlb.util.grid import RegularGrid, UnstructuredGrid, great_circle_km, points_key, wrap_lon

#: Header keys of the ECMWF open-data 0.25 deg messages (AIFS 2t and IFS z, probed 18 Dec 2026).
ECMWF_KEYS = {
    "gridType": "regular_ll", "Ni": 1440, "Nj": 721,
    "latitudeOfFirstGridPointInDegrees": 90.0, "longitudeOfFirstGridPointInDegrees": 180.0,
    "latitudeOfLastGridPointInDegrees": -90.0, "longitudeOfLastGridPointInDegrees": 179.75,
    "iDirectionIncrementInDegrees": 0.25, "jDirectionIncrementInDegrees": 0.25,
    "iScansNegatively": 0, "jScansPositively": 0, "jPointsAreConsecutive": 0,
}
ATHENS = (37.9364, 23.9445)  # Athens airport, as in RECORD.md


def ecmwf() -> RegularGrid:
    return RegularGrid.from_grib_keys(ECMWF_KEYS)


def test_wrap_lon():
    assert wrap_lon(180.0) == -180.0
    assert wrap_lon(359.75) == -0.25
    assert wrap_lon(-180.0) == -180.0
    assert np.allclose(wrap_lon([0.0, 540.0, -190.0]), [0.0, -180.0, 170.0])


def test_great_circle_one_degree_on_equator():
    # 6371 km * pi / 180 = 111.19 km
    assert great_circle_km(0.0, 0.0, 0.0, 1.0) == pytest.approx(111.1949, abs=1e-3)


def test_ecmwf_header_with_first_lon_180_and_last_179_75():
    g = ecmwf()
    # the plain difference 179.75 - 180 is negative; the modular span 359.75 / 1439 gives 0.25
    assert (g.lat0, g.lon0, g.dlat, g.dlon, g.nlat, g.nlon) == (90.0, 180.0, -0.25, 0.25, 721, 1440)
    assert g.is_global_lon and g.size == 1440 * 721
    assert g.lons()[0] == -180.0 and g.lons()[720] == 0.0 and g.lons()[-1] == 179.75
    assert g.lats()[0] == 90.0 and g.lats()[-1] == -90.0


def test_ecmwf_athens_known_cell():
    # row (90 - 38) / 0.25 = 208; column (24 - 180) mod 360 / 0.25 = 816; index 208 * 1440 + 816
    r = ecmwf().nearest(*ATHENS)
    assert r.index.tolist() == [300336]
    assert (r.cell_lat[0], r.cell_lon[0]) == (38.0, 24.0)
    # Open-Meteo reported the same AIFS cell, 38.0 N 24.0 E, for this point (RECORD.md)
    assert 8.0 < r.distance_km[0] < 9.0


def test_date_line_and_poles():
    g = ecmwf()
    r = g.nearest([0.0, 0.0, 0.0, 90.0, -90.0, 89.9], [179.9, -179.9, 179.8, 10.0, -10.0, 0.0])
    # 179.9 and -179.9 both snap to the column at 180 = -180 (index 0); 179.8 to 179.75 (column 1439)
    assert r.cell_lon.tolist() == [-180.0, -180.0, 179.75, 10.0, -10.0, 0.0]
    assert r.index[:3].tolist() == [360 * 1440 + 0, 360 * 1440 + 0, 360 * 1440 + 1439]
    assert r.cell_lat[3:].tolist() == [90.0, -90.0, 90.0]
    assert r.inside.all()


def test_tie_goes_to_the_larger_index():
    g = ecmwf()
    # 89.875 lies half-way between rows 0 (90.0) and 1 (89.75): row 1 wins
    r = g.nearest(89.875, 0.0)
    assert r.cell_lat[0] == 89.75 and r.index[0] == 1 * 1440 + 720


def test_ascending_latitudes_and_0_to_360_longitudes():
    keys = dict(ECMWF_KEYS, latitudeOfFirstGridPointInDegrees=-90.0, latitudeOfLastGridPointInDegrees=90.0,
                longitudeOfFirstGridPointInDegrees=0.0, longitudeOfLastGridPointInDegrees=359.75, jScansPositively=1)
    g = RegularGrid.from_grib_keys(keys)
    assert g.dlat == 0.25 and g.dlon == 0.25
    # row (38 + 90) / 0.25 = 512; column 24 / 0.25 = 96
    r = g.nearest(*ATHENS)
    assert r.index[0] == 512 * 1440 + 96 and (r.cell_lat[0], r.cell_lon[0]) == (38.0, 24.0)
    # a station given as 359.9 or -0.1 gets the same cell, at 0.0
    r2 = g.nearest([10.0, 10.0], [359.9, -0.1])
    assert r2.index[0] == r2.index[1] and r2.cell_lon.tolist() == [0.0, 0.0]


def test_same_cell_on_minus180_and_0_origin_grids():
    a = RegularGrid(90.0, 0.0, -0.25, 0.25, 721, 1440)
    b = RegularGrid(90.0, -180.0, -0.25, 0.25, 721, 1440)
    lat = np.array([37.9364, -33.9, 64.1, 0.0])
    lon = np.array([23.9445, 151.2, -21.9, -0.1])
    ra, rb = a.nearest(lat, lon), b.nearest(lat, lon)
    assert np.array_equal(ra.cell_lat, rb.cell_lat) and np.array_equal(ra.cell_lon, rb.cell_lon)
    # the flat index differs by half a row (720 columns), modulo the row length
    assert np.array_equal((ra.index % 1440 - rb.index % 1440) % 1440, np.full(4, 720))


def test_header_scanning_disagreement_raises():
    with pytest.raises(ValueError):
        RegularGrid.from_grib_keys(dict(ECMWF_KEYS, jScansPositively=1))
    with pytest.raises(NotImplementedError):
        RegularGrid.from_grib_keys(dict(ECMWF_KEYS, jPointsAreConsecutive=1))
    with pytest.raises(ValueError):
        RegularGrid.from_grib_keys(dict(ECMWF_KEYS, iDirectionIncrementInDegrees=0.5))


def test_westward_scanning():
    keys = dict(ECMWF_KEYS, longitudeOfFirstGridPointInDegrees=359.75, longitudeOfLastGridPointInDegrees=0.0,
                iScansNegatively=1)
    g = RegularGrid.from_grib_keys(keys)
    assert g.dlon == -0.25
    # 0.1 E: nearest column is 0.0, the last one in westward order (index 1439)
    r = g.nearest(90.0, 0.1)
    assert r.index[0] == 1439 and r.cell_lon[0] == 0.0


def test_regional_grid_edges_and_outside_points():
    # 20-72 N, 32 W-42 E at 0.25 deg, north to south: 209 rows, 297 columns
    g = RegularGrid(72.0, -32.0, -0.25, 0.25, 209, 297)
    assert not g.is_global_lon
    lat = np.array([37.9364, 40.64, 50.0, 50.0, 50.0, 50.0, 72.1, 19.8])
    lon = np.array([23.9445, -73.78, -32.1, -32.2, 42.1, 42.2, 0.0, 0.0])
    r = g.nearest(lat, lon)
    # inside; New York outside; west edge within half a cell (0.125) snaps, beyond does not; same east;
    # 72.1 N is 0.4 cell north of the first row (inside), 19.8 N is 0.8 cell south of the last (outside)
    assert r.inside.tolist() == [True, False, True, False, True, False, True, False]
    assert r.cell_lon[2] == -32.0 and r.cell_lon[4] == 42.0 and r.cell_lat[6] == 72.0
    assert r.index[2] == 88 * 297 + 0 and r.index[4] == 88 * 297 + 296
    assert np.isnan(r.take(np.zeros(g.size))[1])


def test_take_reads_the_cell_it_reports():
    g = ecmwf()
    lat2d, lon2d = np.meshgrid(g.lats(), g.lons(), indexing="ij")
    field = (lat2d * 1000.0 + lon2d).reshape(-1)  # value encodes its own cell centre
    rng = np.random.default_rng(20261218)
    lat = rng.uniform(-90, 90, 500)
    lon = rng.uniform(-180, 180, 500)
    r = g.nearest(lat, lon)
    assert np.allclose(r.take(field), r.cell_lat * 1000.0 + r.cell_lon)
    # brute force over the 4 surrounding centres confirms the nearest in grid-index distance
    assert np.all(np.abs(r.cell_lat - lat) <= 0.125 + 1e-9)
    dlon = np.abs(((r.cell_lon - lon) + 180.0) % 360.0 - 180.0)
    assert np.all(dlon <= 0.125 + 1e-9)


def test_unstructured_date_line_pole_and_brute_force():
    lats = np.array([0.0, 0.0, 89.99, 89.99, -45.0])
    lons = np.array([179.9, -179.9, 0.0, 180.0, 10.0])
    g = UnstructuredGrid(lats, lons, grid_id="test")
    r = g.nearest([0.0, 0.0, 89.995], [-179.95, 179.99, 170.0])
    # -179.95 is 0.05 deg from -179.9; 179.99 is 0.09 deg from 179.9 (0.11 from -179.9);
    # near the pole, 89.995 N 170 E is 0.0052 deg from (89.99, 180) and 0.0150 deg from (89.99, 0)
    assert r.index.tolist() == [1, 0, 3]
    far = g.nearest(-45.0, 100.0, max_km=100.0)
    assert far.index.tolist() == [-1] and np.isnan(far.cell_lat[0])
    rng = np.random.default_rng(7)
    clat, clon = rng.uniform(-90, 90, 300), rng.uniform(-180, 180, 300)
    plat, plon = rng.uniform(-90, 90, 60), rng.uniform(-180, 180, 60)
    tree = UnstructuredGrid(clat, clon).nearest(plat, plon)
    brute = np.array([np.argmin(great_circle_km(a, b, clat, clon)) for a, b in zip(plat, plon)])
    assert np.array_equal(tree.index, brute)
    assert np.allclose(tree.distance_km, [great_circle_km(a, b, clat[i], clon[i]) for a, b, i in zip(plat, plon, brute)])


def test_keys_are_stable():
    assert ecmwf().key == RegularGrid.from_grib_keys(dict(ECMWF_KEYS)).key
    assert points_key([1.0, 2.0], [3.0, 4.0]) == points_key([1.0, 2.0], [363.0, 4.0])
    assert points_key([1.0, 2.0], [3.0, 4.0]) != points_key([2.0, 1.0], [4.0, 3.0])
    g = UnstructuredGrid([0.0, 1.0], [0.0, 1.0], grid_id="x")
    assert g.key.startswith("unstructured:x:2:")
