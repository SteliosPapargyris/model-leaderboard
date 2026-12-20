"""Build the small DWD and ECCC test fixtures from real files of the 20 Dec 2026 00 UTC runs.

Run once by hand (not by pytest)::

    .venv/bin/python tests/fixtures/fc_dwd_eccc/make_fixtures.py <download dir> <listings dir>

<download dir> holds dwd/{icon|aicon}_{VAR}_{FFF}.grib2 and eccc/{gdps|geml}_{Var_Level}_{FFF}.grib2 as
downloaded on 20 Dec 2026 (URLs in SOURCE.txt), plus dwd/exact_clon.f8 and dwd/exact_clat.f8 (the raw
big-endian float64 bytes of clon and clat read by range from the MPI-M grid file icon_grid_0026_R03B07_G.nc)
and dwd/grid0026_header.bin (its first 8,488 bytes, the whole header); <listings dir> the saved listings.

What it writes next to itself:

- dwd/*.grib2: the real ICON/AICON messages cut down to 2,000 cells of grid #26 (same UUID and grid
  number): the nearest cell of each test point by exact and by GRIB centres, plus cells drawn with seed 20261220.
- dwd/grid_mini.nc: a NetCDF-3 64-bit offset file (scipy) with the exact clon and clat of those cells and
  the grid file's uuidOfHGrid and number_of_grid_used; dwd/grid0026_header.bin: the real header. The cut keeps
  every key but numberOfDataPoints; packing becomes grid_simple with 24 bits (error below 1e-5 of the range).
- eccc/*.grib2: the real GDPS messages cropped to 36-40 N, 22-26 E (around Athens) and the GEML messages
  cropped to 43-47 N, 282-288 E (around Ottawa), same packing change.
- listings/*.html: real directory listings, as saved.
- expected.json: the answers, computed here by routes independent of mlb.fc: the nearest ICON cell by a
  brute-force haversine over all 2,949,120 cells (with the exact centres, and with GRIB CLAT/CLON for the
  fallback), the nearest regular cell by ecCodes'
  own codes_grib_find_nearest on the full uncropped files, and AICON dewpoint by a separate coding of the
  Magnus inversion td = b g / (a - g), g = ln(RH/100) + a t / (b + t), a = 17.62, b = 243.12.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import eccodes
import numpy as np

HERE = Path(__file__).parent
POINTS = [("M:LGAV", 37.9364, 23.9445), ("M:CYOW", 45.32, -75.67), ("M:NZAA", -36.85, 174.77)]
LEADS = (6, 12)
ICON_FIELDS = ("T_2M", "TD_2M", "U_10M", "V_10M", "PMSL")
AICON_FIELDS = ("T_2M", "RELHUM_2M", "U_10M", "V_10M", "PMSL")
GDPS_FIELDS = ("AirTemp_AGL-2m", "DewPoint_AGL-2m", "WindU_AGL-10m", "WindV_AGL-10m", "Pressure_MSL")
GEML_FIELDS = ("AirTemp_AGL-2m", "WindU_AGL-10m", "WindV_AGL-10m", "Pressure_MSL")
N_CELLS = 2000
SEED = 20261220
GDPS_BOX = (36.0, 40.0, 22.0, 26.0)      # lat0, lat1, lon0, lon1 (deg E, 0-360)
GEML_BOX = (43.0, 47.0, 282.0, 288.0)


def _values(path: Path) -> tuple[np.ndarray, dict]:
    h = eccodes.codes_new_from_message(path.read_bytes())
    try:
        keys = {k: eccodes.codes_get(h, k) for k in ("units", "Ni", "Nj") if eccodes.codes_is_defined(h, k)}
        return np.asarray(eccodes.codes_get_values(h), dtype="float64"), keys
    finally:
        eccodes.codes_release(h)


def _subset(src: Path, dst: Path, idx: np.ndarray) -> None:
    h = eccodes.codes_new_from_message(src.read_bytes())
    try:
        vals = np.asarray(eccodes.codes_get_values(h), dtype="float64")[idx]
        eccodes.codes_set(h, "packingType", "grid_simple")
        eccodes.codes_set(h, "bitsPerValue", 24)
        eccodes.codes_set(h, "numberOfDataPoints", int(idx.size))
        eccodes.codes_set_values(h, vals)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(eccodes.codes_get_message(h))
    finally:
        eccodes.codes_release(h)


def _crop(src: Path, dst: Path, box: tuple[float, float, float, float]) -> None:
    h = eccodes.codes_new_from_message(src.read_bytes())
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        la1 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        la2 = eccodes.codes_get(h, "latitudeOfLastGridPointInDegrees")
        lo1 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        dlat = (la2 - la1) / (nj - 1)
        dlon = eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        v = np.asarray(eccodes.codes_get_values(h), dtype="float64").reshape(nj, ni)
        rows = [j for j in range(nj) if box[0] - 1e-6 <= la1 + j * dlat <= box[1] + 1e-6]
        cols = [i for i in range(ni) if box[2] - 1e-6 <= lo1 + i * dlon <= box[3] + 1e-6]
        crop = v[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        eccodes.codes_set(h, "packingType", "grid_simple")
        eccodes.codes_set(h, "bitsPerValue", 24)
        eccodes.codes_set(h, "Ni", len(cols))
        eccodes.codes_set(h, "Nj", len(rows))
        eccodes.codes_set(h, "latitudeOfFirstGridPointInDegrees", la1 + rows[0] * dlat)
        eccodes.codes_set(h, "latitudeOfLastGridPointInDegrees", la1 + rows[-1] * dlat)
        eccodes.codes_set(h, "longitudeOfFirstGridPointInDegrees", lo1 + cols[0] * dlon)
        eccodes.codes_set(h, "longitudeOfLastGridPointInDegrees", lo1 + cols[-1] * dlon)
        eccodes.codes_set_values(h, crop.ravel())
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(eccodes.codes_get_message(h))
    finally:
        eccodes.codes_release(h)


def _mini_grid_file(path: Path, clat_rad: np.ndarray, clon_rad: np.ndarray) -> None:
    from scipy.io import netcdf_file
    with netcdf_file(path, "w", version=2) as nc:
        nc.uuidOfHGrid = "a27b8de6-18c4-11e4-820a-b5b098c6a5c0"
        nc.number_of_grid_used = np.int32(26)
        nc.createDimension("cell", clat_rad.size)
        for name, vals in (("clon", clon_rad), ("clat", clat_rad)):
            var = nc.createVariable(name, "d", ("cell",))
            var.units = "radian"
            var[:] = vals


def _haversine_nearest(lats: np.ndarray, lons: np.ndarray, la: float, lo: float) -> int:
    p1, p2 = np.radians(la), np.radians(lats)
    dphi, dl = p2 - p1, np.radians(lons - lo)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return int(np.argmin(a))


def _ec_nearest(path: Path, la: float, lo: float) -> tuple[float, float, float]:
    h = eccodes.codes_new_from_message(path.read_bytes())
    try:
        r = eccodes.codes_grib_find_nearest(h, la, lo)[0]
        return float(r.value), float(r.lat), float(r.lon)
    finally:
        eccodes.codes_release(h)


def _td(t_c: float, rh: float) -> float:
    a, b = 17.62, 243.12
    rh = min(rh, 100.0)
    g = math.log(rh / 100.0) + a * t_c / (b + t_c)
    return b * g / (a - g)


def main(dl: Path, listings: Path) -> None:
    expected: dict = {"points": POINTS, "run": "2026-12-20T00:00Z", "leads": list(LEADS)}
    # ---- DWD: 2,000-cell sub-grid
    clat, _ = _values(dl / "dwd/icon_CLAT_000.grib2")
    clon, _ = _values(dl / "dwd/icon_CLON_000.grib2")
    hsurf, _ = _values(dl / "dwd/icon_HSURF_000.grib2")
    xlat = np.degrees(np.frombuffer((dl / "dwd/exact_clat.f8").read_bytes(), ">f8").astype("float64"))
    xlon = np.degrees(np.frombuffer((dl / "dwd/exact_clon.f8").read_bytes(), ">f8").astype("float64"))
    near = {"exact": [_haversine_nearest(xlat, xlon, la, lo) for _, la, lo in POINTS],
            "grib16": [_haversine_nearest(clat, clon, la, lo) for _, la, lo in POINTS]}
    keep = sorted(set(near["exact"]) | set(near["grib16"]))
    rng = np.random.default_rng(SEED)
    others = rng.choice(np.setdiff1d(np.arange(clat.size), keep), N_CELLS - len(keep), replace=False)
    idx = np.sort(np.concatenate([keep, others]))
    for name in ("CLAT", "CLON", "HSURF"):
        _subset(dl / f"dwd/icon_{name}_000.grib2", HERE / f"dwd/icon_{name}_000.grib2", idx)
    _mini_grid_file(HERE / "dwd/grid_mini.nc", np.radians(xlat[idx]), np.radians(xlon[idx]))
    shutil.copy(dl / "dwd/grid0026_header.bin", HERE / "dwd/grid0026_header.bin")
    for feed, fields in (("icon", ICON_FIELDS), ("aicon", AICON_FIELDS)):
        full = {(f, lead): _values(dl / f"dwd/{feed}_{f}_{lead:03d}.grib2")[0] for f in fields for lead in LEADS}
        for f in fields:
            for lead in LEADS:
                _subset(dl / f"dwd/{feed}_{f}_{lead:03d}.grib2", HERE / f"dwd/{feed}_{f}_{lead:03d}.grib2", idx)
        for coords, (lat_c, lon_c) in (("exact", (xlat, xlon)), ("grib16", (clat, clon))):
            out: dict = {}
            for lead in LEADS:
                v = {f: full[(f, lead)] for f in fields}
                for (sid, _, _), c in zip(POINTS, near[coords]):
                    t = v["T_2M"][c] - 273.15
                    td = v["TD_2M"][c] - 273.15 if "TD_2M" in v else _td(t, v["RELHUM_2M"][c])
                    out.setdefault(sid, {})[str(lead)] = {
                        "t2m": t, "td2m": td, "wspd10": math.hypot(v["U_10M"][c], v["V_10M"][c]),
                        "mslp": v["PMSL"][c] / 100.0, "cell_lat": lat_c[c], "cell_lon": lon_c[c],
                        "cell_elev_m": hsurf[c] if feed == "icon" else None}
            expected[feed if coords == "exact" else f"{feed}_grib16"] = out
    # ---- ECCC: crops
    for model, fields, box in (("gdps", GDPS_FIELDS, GDPS_BOX), ("geml", GEML_FIELDS, GEML_BOX)):
        out = {}
        if model == "gdps":
            _crop(dl / "eccc/gdps_GeopotentialHeight_Sfc_000.grib2", HERE / "eccc/gdps_GeopotentialHeight_Sfc_000.grib2", box)
        for lead in LEADS:
            for f in fields:
                _crop(dl / f"eccc/{model}_{f}_{lead:03d}.grib2", HERE / f"eccc/{model}_{f}_{lead:03d}.grib2", box)
            for sid, la, lo in POINTS:
                lo360 = lo % 360.0
                if not (box[0] <= la <= box[1] and box[2] <= lo360 <= box[3]):
                    continue
                g = {f: _ec_nearest(dl / f"eccc/{model}_{f}_{lead:03d}.grib2", la, lo) for f in fields}
                t = g["AirTemp_AGL-2m"][0] - 273.15
                row = {"t2m": t, "wspd10": math.hypot(g["WindU_AGL-10m"][0], g["WindV_AGL-10m"][0]),
                       "mslp": g["Pressure_MSL"][0] / 100.0, "cell_lat": g["AirTemp_AGL-2m"][1],
                       "cell_lon": (g["AirTemp_AGL-2m"][2] + 180.0) % 360.0 - 180.0, "cell_elev_m": None}
                if "DewPoint_AGL-2m" in g:
                    row["td2m"] = g["DewPoint_AGL-2m"][0] - 273.15
                if model == "gdps":
                    row["cell_elev_m"] = _ec_nearest(dl / "eccc/gdps_GeopotentialHeight_Sfc_000.grib2", la, lo)[0]
                out.setdefault(sid, {})[str(lead)] = row
        expected[model] = out
    # ---- listings
    (HERE / "listings").mkdir(exist_ok=True)
    for p in sorted(listings.glob("*.html")):
        shutil.copy(p, HERE / "listings" / p.name)
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
