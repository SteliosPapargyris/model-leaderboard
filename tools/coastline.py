"""Coastlines for the map of the simple view: site/land.txt, land-near.txt and land-greece.txt.

    python tools/coastline.py <folder with ne_10m_land.shp and ne_10m_lakes.shp>

Run by hand, once (25 Dec 2026); the page and the jobs do not need it, so shapely and numpy are not in requirements.txt.
Source: Natural Earth 1:10m land and lakes, public domain (naturalearthdata.com). land.txt is the world for the whole
globe and land-near.txt the world for a picture that comes closer. land-greece.txt has Greece in full detail with the
countries around it, joined to one land, so no seam shows. Each is simplified for its zoom, and small islands go where the
zoom cannot show them.

Format, read by site/graphics.js: first the step in thousandths of a degree and the box (west, south, east, north), with
commas; along its edges the land is cut off, so no coast is drawn there. Then one word per ring. A ring is the differences
of longitude and latitude from point to point, in steps, zigzag coded (0, -1, 1, -2 ... -> 0, 1, 2, 3 ...), in base 45 from
the low digit up; a character is digit + 45 when more digits follow. Characters: ASCII 35 to 126 without the backslash,
as in mlb/export/graphics.py.
"""

from __future__ import annotations

import gzip
import struct
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, box

SITE = Path(__file__).resolve().parents[1] / "site"
CODES = [chr(35 + i) if i < 57 else chr(36 + i) for i in range(91)]
WORLD = (-180, -90, 180, 90)
#: file -> (step, the box of the file, [(box, tolerance in degrees, smallest island and smallest lake in square degrees at the
#: equator)]): of two boxes over each other the later one counts.
SETS = {
    "land.txt": (0.05, WORLD, [(WORLD, 0.2, 0.1, 0.9)]),
    "land-near.txt": (0.025, WORLD, [(WORLD, 0.09, 0.02, 0.1)]),
    "land-greece.txt": (0.005, (6, 26, 44, 52), [((6, 26, 44, 52), 0.05, 0.01, 0.05), ((18.5, 34, 30, 42.5), 0.01, 0.0005, 0.01)]),
}


def polygons(path: Path) -> shapely.Geometry:
    """The polygons of an ESRI shapefile (type 5): outer rings run clockwise, holes the other way."""
    b, at, outer, holes = path.read_bytes(), 100, [], []
    while at < len(b):
        n = struct.unpack(">i", b[at + 4:at + 8])[0] * 2
        rec = b[at + 8:at + 8 + n]
        at += 8 + n
        if struct.unpack("<i", rec[:4])[0] != 5:
            continue
        n_parts, n_points = struct.unpack("<2i", rec[36:44])
        parts = [*struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts]), n_points]
        xy = np.frombuffer(rec[44 + 4 * n_parts:], "<f8").reshape(-1, 2)
        for i, j in zip(parts, parts[1:]):
            r = Polygon(xy[i:j])
            (holes if r.exterior.is_ccw else outer).append(r if r.is_valid else r.buffer(0))
    whole = shapely.union_all(outer)
    return whole.difference(shapely.union_all(holes)) if holes else whole


def size(ring: Polygon) -> float:
    return ring.area * float(np.cos(np.radians(ring.centroid.y)))


def word(ring: np.ndarray, step: float) -> str:
    k = np.rint(ring / step).astype(int)
    k = k[np.r_[True, (np.diff(k, axis=0) != 0).any(1)]]
    if len(k) < 3:
        return ""
    out = []
    for v in np.diff(k, axis=0, prepend=[[0, 0]]).ravel().tolist():
        z = 2 * v if v >= 0 else -2 * v - 1
        while True:
            low, z = z % 45, z // 45
            out.append(CODES[low + (45 if z else 0)])
            if not z:
                break
    return "".join(out)


def main(folder: Path) -> None:
    land, lakes = polygons(folder / "ne_10m_land.shp"), polygons(folder / "ne_10m_lakes.shp")
    for name, (step, frame, parts) in SETS.items():
        whole = shapely.Polygon()
        for where, tolerance, island, lake in parts:
            water = shapely.union_all([g for g in lakes.geoms if size(g) >= lake])
            g = shapely.simplify(land.difference(water).intersection(box(*where)), tolerance, preserve_topology=True)
            keep = [Polygon(p.exterior, [h for h in p.interiors if size(Polygon(h)) >= lake / 2])
                    for p in g.geoms if p.geom_type == "Polygon" and size(p) >= island]
            whole = shapely.union_all([whole.difference(box(*where)), *keep])
        rings = [r for p in shapely.get_parts(whole) if p.geom_type == "Polygon" for r in (p.exterior, *p.interiors)]
        words = [w for w in (word(np.array(r.coords)[:-1], step) for r in rings) if w]
        text = " ".join([",".join(map(str, (round(1000 * step), *frame))), *words])
        (SITE / name).write_text(text, encoding="ascii")
        print(name, len(words), "rings,", sum(len(r.coords) - 1 for r in rings), "points,", len(text), "bytes,",
              len(gzip.compress(text.encode(), 9)), "packed")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
