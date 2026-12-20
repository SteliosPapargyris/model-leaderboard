"""Nearest native grid cell for station points.

WMO prescribes the nearest native grid point for surface verification [method-4]; dossier 5.3 asks for
index arithmetic on regular lat-lon grids and a KD-tree on the unit sphere for ICON's triangular grid
(#26, 2,949,120 cells [ingest-24]).

Conventions: latitudes in degrees north; longitudes are accepted in any range and returned in
[-180, 180); the flat index addresses the values array in the order ecCodes decodes a GRIB message with
jPointsAreConsecutive = 0 (rows along latitude, points along longitude): index = iy * nlon + ix, where
iy and ix count from the first grid point in scanning order. A tie (a station exactly half-way between
two cell centres) goes to the larger index.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

#: Mean Earth radius used only to report station-to-cell distances (nothing is scored on it).
EARTH_RADIUS_KM = 6371.0


def wrap_lon(lon: Any) -> Any:
    """Longitude in [-180, 180). Works on scalars and arrays."""
    out = (np.asarray(lon, dtype="float64") + 180.0) % 360.0 - 180.0
    return float(out) if out.ndim == 0 else out


def great_circle_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Haversine distance on a sphere of EARTH_RADIUS_KM."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype="float64") - np.asarray(lon1, dtype="float64"))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass(frozen=True)
class NearestResult:
    """Nearest cells of a set of points; index -1 (and NaN coordinates) where a point is off the grid."""

    index: np.ndarray
    cell_lat: np.ndarray
    cell_lon: np.ndarray
    distance_km: np.ndarray

    @property
    def inside(self) -> np.ndarray:
        return self.index >= 0

    def take(self, values: np.ndarray) -> np.ndarray:
        """Values at the points from a flat field (NaN off the grid)."""
        flat = np.asarray(values).reshape(-1)
        out = np.full(self.index.shape, np.nan, dtype="float64")
        ok = self.inside
        out[ok] = flat[self.index[ok]]
        return out


def _points(lat: Any, lon: Any) -> tuple[np.ndarray, np.ndarray]:
    la = np.atleast_1d(np.asarray(lat, dtype="float64"))
    lo = np.atleast_1d(np.asarray(lon, dtype="float64"))
    if la.shape != lo.shape:
        raise ValueError("lat and lon must have the same shape")
    if np.any(np.abs(la) > 90):
        raise ValueError("latitude outside [-90, 90]")
    return la, lo


@dataclass(frozen=True)
class RegularGrid:
    """A regular lat-lon grid in scanning order: point (iy, ix) is at
    (lat0 + iy * dlat, lon0 + ix * dlon). ``dlat`` is negative when rows run north to south;
    ``dlon`` is negative when points run westward (iScansNegatively = 1)."""

    lat0: float
    lon0: float
    dlat: float
    dlon: float
    nlat: int
    nlon: int

    def __post_init__(self) -> None:
        if self.nlat < 1 or self.nlon < 1:
            raise ValueError("empty grid")
        if (self.nlat > 1 and self.dlat == 0) or (self.nlon > 1 and self.dlon == 0):
            raise ValueError("zero grid increment")

    @property
    def size(self) -> int:
        return self.nlat * self.nlon

    @property
    def is_global_lon(self) -> bool:
        """True when the rows go all the way round (nlon * |dlon| = 360, to 0.1% of a step), so longitudes wrap."""
        return self.nlon > 1 and abs(self.nlon * abs(self.dlon) - 360.0) < 1e-3 * abs(self.dlon)

    @property
    def key(self) -> str:
        """Stable text id of the grid, for caches."""
        return "regular_ll:" + ":".join(
            f"{v:.6f}" if isinstance(v, float) else str(v)
            for v in (self.lat0, wrap_lon(self.lon0), self.dlat, self.dlon, self.nlat, self.nlon))

    def lats(self) -> np.ndarray:
        return self.lat0 + np.arange(self.nlat) * self.dlat

    def lons(self) -> np.ndarray:
        return wrap_lon(self.lon0 + np.arange(self.nlon) * self.dlon)

    def nearest(self, lat: Any, lon: Any) -> NearestResult:
        la, lo = _points(lat, lon)
        # rows
        if self.nlat == 1:
            fy = np.zeros_like(la)
            ok_y = np.abs(la - self.lat0) <= 1e-9
        else:
            fy = (la - self.lat0) / self.dlat
            ok_y = (fy >= -0.5) & (fy <= self.nlat - 0.5)
        iy = np.clip(np.floor(fy + 0.5), 0, self.nlat - 1).astype("int64")
        # columns
        step = abs(self.dlon) if self.nlon > 1 else 360.0
        sign = 1.0 if self.dlon >= 0 else -1.0
        off = ((lo - self.lon0) * sign) % 360.0
        fx = off / step
        ix = np.floor(fx + 0.5)
        if self.is_global_lon:
            ix = ix % self.nlon
            ok_x = np.ones_like(ok_y)
        else:
            east_edge = fx <= self.nlon - 0.5
            west_edge = (360.0 - off) / step <= 0.5
            ok_x = east_edge | west_edge
            ix = np.where(east_edge, np.minimum(ix, self.nlon - 1), 0)
        ix = ix.astype("int64")
        ok = ok_y & ok_x
        index = np.where(ok, iy * self.nlon + ix, -1)
        cell_lat = np.where(ok, self.lat0 + iy * self.dlat, np.nan)
        cell_lon = np.where(ok, wrap_lon(self.lon0 + ix * self.dlon), np.nan)
        dist = np.where(ok, great_circle_km(la, lo, cell_lat, cell_lon), np.nan)
        return NearestResult(index.astype("int64"), cell_lat, cell_lon, dist)

    @classmethod
    def from_grib_keys(cls, keys: Mapping[str, Any]) -> "RegularGrid":
        """Build the grid from GRIB header keys of a regular_ll message.

        Uses Ni, Nj, the first and last grid point and the scanning flags. The longitude increment is
        the modular span over (Ni - 1): ECMWF open-data 0.25 deg headers give first longitude 180.0 and
        last 179.75 (probed 18 Dec 2026), whose plain difference is negative. The header increments are
        a cross-check only. Raises ValueError on an inconsistent header, NotImplementedError on scanning
        modes not used by our feeds (jPointsAreConsecutive or alternativeRowScanning set).
        """
        grid_type = keys.get("gridType", "regular_ll")
        if grid_type != "regular_ll":
            raise ValueError(f"not a regular_ll grid: {grid_type!r}")
        if int(keys.get("jPointsAreConsecutive", 0) or 0):
            raise NotImplementedError("jPointsAreConsecutive = 1")
        if int(keys.get("alternativeRowScanning", 0) or 0):
            raise NotImplementedError("alternativeRowScanning = 1")
        ni, nj = int(keys["Ni"]), int(keys["Nj"])
        la1 = float(keys["latitudeOfFirstGridPointInDegrees"])
        lo1 = float(keys["longitudeOfFirstGridPointInDegrees"])
        la2 = float(keys["latitudeOfLastGridPointInDegrees"])
        lo2 = float(keys["longitudeOfLastGridPointInDegrees"])
        i_neg = bool(int(keys.get("iScansNegatively", 0) or 0))
        j_pos = bool(int(keys.get("jScansPositively", 0) or 0))
        inc_i = _increment(keys.get("iDirectionIncrementInDegrees"))
        inc_j = _increment(keys.get("jDirectionIncrementInDegrees"))
        if nj > 1:
            dlat = (la2 - la1) / (nj - 1)
            if (dlat > 0) != j_pos:
                raise ValueError(f"latitudes {la1} -> {la2} disagree with jScansPositively={int(j_pos)}")
        else:
            dlat = (inc_j or 0.0) * (1 if j_pos else -1)
        span = ((lo1 - lo2) if i_neg else (lo2 - lo1)) % 360.0
        if ni > 1 and span > 1e-9:
            dlon = span / (ni - 1)
        elif inc_i:
            dlon = inc_i
        else:
            raise ValueError("cannot find the longitude increment")
        if i_neg:
            dlon = -dlon
        if inc_i and abs(abs(dlon) - inc_i) > 1e-3:
            raise ValueError(f"longitude increment {abs(dlon)} disagrees with header {inc_i}")
        if inc_j and nj > 1 and abs(abs(dlat) - inc_j) > 1e-3:
            raise ValueError(f"latitude increment {abs(dlat)} disagrees with header {inc_j}")
        return cls(lat0=la1, lon0=lo1, dlat=dlat, dlon=dlon, nlat=nj, nlon=ni)


def _increment(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and 0 < v < 360 else None


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    a, b = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])


class UnstructuredGrid:
    """Cell centres given as flat lat and lon arrays (ICON CLAT and CLON in degrees, value order of the
    fields). Nearest cell by a KD-tree on unit vectors, so the date line and the poles need no care."""

    def __init__(self, lats: Any, lons: Any, *, grid_id: str = "") -> None:
        self.lats = np.asarray(lats, dtype="float64").reshape(-1)
        self.lons = wrap_lon(np.asarray(lons, dtype="float64").reshape(-1))
        if self.lats.shape != self.lons.shape or self.lats.size == 0:
            raise ValueError("lats and lons must be non-empty and of equal length")
        if np.any(np.abs(self.lats) > 90):
            raise ValueError("cell latitudes outside [-90, 90]; convert radians to degrees first")
        self.grid_id = grid_id
        self._tree: cKDTree | None = None
        self._key: str | None = None

    @property
    def size(self) -> int:
        return int(self.lats.size)

    @property
    def key(self) -> str:
        """Text id: the given grid id plus a hash of the coordinates."""
        if self._key is None:
            h = hashlib.sha1(self.lats.tobytes() + self.lons.tobytes()).hexdigest()[:16]
            self._key = f"unstructured:{self.grid_id}:{self.size}:{h}"
        return self._key

    def nearest(self, lat: Any, lon: Any, *, max_km: float | None = None) -> NearestResult:
        """Nearest cell centre of each point; points farther than ``max_km`` count as off the grid."""
        la, lo = _points(lat, lon)
        if self._tree is None:
            self._tree = cKDTree(_xyz(self.lats, self.lons))
        chord, idx = self._tree.query(_xyz(la, wrap_lon(lo)))
        dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.asarray(chord) / 2, 0.0, 1.0))
        idx = np.asarray(idx, dtype="int64")
        ok = np.ones(idx.shape, dtype=bool) if max_km is None else dist <= max_km
        return NearestResult(np.where(ok, idx, -1), np.where(ok, self.lats[idx], np.nan),
                             np.where(ok, self.lons[idx], np.nan), np.where(ok, dist, np.nan))


def points_key(lat: Any, lon: Any) -> str:
    """Short hash of a point set (for lookup caches): same coordinates in the same order, same key."""
    la, lo = _points(lat, lon)
    return hashlib.sha1(la.tobytes() + wrap_lon(lo).tobytes()).hexdigest()[:16]
