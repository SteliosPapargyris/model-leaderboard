"""Ground height at each station from a digital elevation model: a second source for station heights.

Why (review N3, 20 Dec 2026): AWC's stations.cache.json gives some US heights in feet (Creede
KC24 8,680 against a DEM height of 2,637 m; Fort Campbell KEOD 593 against 177 m), which skews the
lapse-rate correction by 1 to 3 K at the stations that still pass the 500 m rule. The DEM value lets
mlb.obs.stations recognise those heights and convert them.

API: ``https://api.open-meteo.com/v1/elevation?latitude=<a,b,...>&longitude=<a,b,...>`` returns
``{"elevation": [...]}`` in metres. Probed 20 Dec 2026: HTTP 200; headers ``X-RateLimit-Cost: 2.0`` for
2 points, ``X-RateLimit-Limit: 600.0`` and ``X-RateLimit-Window: 60``, so the cost is one per point and
600 points a minute. Requests carry BATCH points and are spaced so a minute stays under that limit.
Which elevation dataset Open-Meteo uses was not read here (unverified).

Results are cached in DATA/stations/dem.parquet (station_id, lat, lon, dem_m); a station is asked
again only when it is new or has moved by more than MOVE_DEG.
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

from mlb import config, io
from mlb.util.http import HostPolicy, HttpError, PoliteSession

log = logging.getLogger("mlb.obs.dem")

URL = "https://api.open-meteo.com/v1/elevation"
#: Points per request (probed 20 Dec 2026 with 100 points in the numbers review; 200 OK).
BATCH = 100
#: 100 points cost 100 of the 600 a minute (probed 20 Dec 2026): one request every 11 s stays under.
POLICY = HostPolicy(min_interval_s=11.0, max_concurrency=1, block_statuses=(429, 503), block_backoff_s=60.0,
                    source="X-RateLimit headers, probed 20 Dec 2026")
#: A cached value is reused while the station has moved by at most this many degrees.
MOVE_DEG = 0.001


def cache_path(data_dir: Path | None = None) -> Path:
    return config.data_paths(data_dir).stations / "dem.parquet"


def read_cache(data_dir: Path | None = None) -> pd.DataFrame:
    p = cache_path(data_dir)
    cols = ["station_id", "lat", "lon", "dem_m"]
    if not p.exists():
        return pd.DataFrame({c: pd.Series(dtype="object" if c == "station_id" else "float64") for c in cols})
    return pd.read_parquet(p)[cols]


def write_cache(df: pd.DataFrame, data_dir: Path | None = None) -> Path:
    import pyarrow as pa

    table = pa.Table.from_pandas(df[["station_id", "lat", "lon", "dem_m"]].reset_index(drop=True),
                                 preserve_index=False)
    return io.write_table_atomic(table, cache_path(data_dir))


def stale(stations: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``stations`` (station_id, lat, lon) that have no cached value or have moved (pure)."""
    if not len(cache):
        return stations[["station_id", "lat", "lon"]]
    m = stations[["station_id", "lat", "lon"]].merge(cache, on="station_id", how="left", suffixes=("", "_c"))
    moved = (m["lat"] - m["lat_c"]).abs().gt(MOVE_DEG) | (m["lon"] - m["lon_c"]).abs().gt(MOVE_DEG)
    return m.loc[m["dem_m"].isna() | moved, ["station_id", "lat", "lon"]]


def fetch(lat: np.ndarray, lon: np.ndarray, session: PoliteSession) -> list[float | None]:
    """DEM heights for up to BATCH points, metres; None where the API gives no number."""
    q = {"latitude": ",".join(f"{x:.4f}" for x in lat), "longitude": ",".join(f"{x:.4f}" for x in lon)}
    data = session.get_json(URL, params=q)
    out = data.get("elevation") if isinstance(data, dict) else None
    if not isinstance(out, list) or len(out) != len(lat):
        raise HttpError(f"unexpected elevation answer for {len(lat)} points", url=URL)
    return [float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None for v in out]


def dem_heights(stations: pd.DataFrame, *, data_dir: Path | None = None,
                session: PoliteSession | None = None, max_requests: int | None = None) -> dict[str, float]:
    """station_id -> DEM height in metres for every station of ``stations`` that can be had, filling
    the cache first. A failed request is logged and its stations are left out (the build goes on)."""
    cache = read_cache(data_dir)
    todo = stale(stations, cache)
    if len(todo):
        session = session or PoliteSession(policies={"api.open-meteo.com": POLICY})
        got: list[dict[str, object]] = []
        for k, i in enumerate(range(0, len(todo), BATCH)):
            if max_requests is not None and k >= max_requests:
                break
            ch = todo.iloc[i:i + BATCH]
            try:
                vals = fetch(ch["lat"].to_numpy(float), ch["lon"].to_numpy(float), session)
            except HttpError as exc:
                log.warning("DEM request %d failed: %s", k, exc)
                continue
            got += [{"station_id": s, "lat": la, "lon": lo, "dem_m": v}
                    for s, la, lo, v in zip(ch["station_id"], ch["lat"], ch["lon"], vals)]
            if k % 10 == 9:  # keep what is done if the build is stopped
                cache = merge_cache(cache, got)
                write_cache(cache, data_dir)
                got = []
        cache = merge_cache(cache, got)
        write_cache(cache, data_dir)
    c = cache.dropna(subset=["dem_m"])
    return dict(zip(c["station_id"], c["dem_m"].astype(float)))


def merge_cache(cache: pd.DataFrame, rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return cache
    new = pd.DataFrame(rows)
    out = pd.concat([cache, new], ignore_index=True) if len(cache) else new
    return out.drop_duplicates("station_id", keep="last").reset_index(drop=True)
