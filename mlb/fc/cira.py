"""CIRA GraphCast started from GFS (GRAP_v100_GFS) on s3://noaa-oar-mlwp-data [ai-28, ingest-25].

Probed 20 Dec 2026 over HTTPS (ListObjectsV2 and byte ranges on noaa-oar-mlwp-data.s3.amazonaws.com):

- Key: ``GRAP_v100_GFS/{YYYY}/{MMDD}/GRAP_v100_GFS_{YYYYMMDDHH}_f000_f240_06.nc``; one file per run of
  5.86 GB (5,868,845,727 bytes for 2026-12-20 00Z), 00 and 12 UTC only in 2026. LastModified 08:03:41 UTC for
  the 00Z run of 20 Dec, 08:04:19 and 20:05:04 for the 00Z and 12Z runs of 19 Dec: about 8.1 h after run time.
  An S3 object appears only when its upload is complete, so a listed key is a whole run.
- NetCDF4/HDF5 (netcdf 4.9.3, hdf5 1.14.6, CF-1.8). Root attributes include model_name "graphcast",
  initialization_model "GFS", initialization_time "2026-12-20T00:00:00", first/last_forecast_hour "0"/"240",
  forecast_hour_step "6", version "3_2025-02-20".
- Variables used: t2 ("2 metre temperature", K), msl ("Pressure reduced to MSL", Pa), u10 and v10
  ("10 metre U/V wind component", m s-1); also apcp ("6-hr accumulated precipitation", units "m": metres,
  as [ai-28, ai-39] said), not read in phase 1. Each is (time 41, latitude 721, longitude 1440) float32 in
  chunks of one whole field (1, 721, 1440), filters shuffle then deflate level 1.
- Coordinates: latitude 90 to -90 by 0.25, longitude 0 to 359.75 by 0.25 (the GFS layout); ``time`` holds
  valid times as int32 "seconds since 1970-1-1", so lead = time - initialization_time.
- In each step the chunks of apcp, t2, msl, u10 and v10 lie back to back in the file; t2 to v10 are
  7,271,029 bytes at step 1 and 7,223,814 at step 2 of the 20 Dec 00Z run, so one range request per step;
  40 steps are about 290 MB per run.
- Opening the file and reading the chunk index of the four variables costs about 200 KB (64 KiB blocks;
  15.7 MB with 256 KiB blocks and every variable walked).
- No orography in the file [ai-38]; cell_elev_m stays null and the matcher uses config.orography_from.

The ``parquet/GRAP_v100_GFS_combined_all.parq`` folder is a kerchunk-style reference store (``.zmetadata`` plus
``refs.N.parq`` per variable, each row path/offset/size/raw) pointing into the NetCDF files: whole-field chunks
with the same zlib and shuffle filters, init_time from 2021-12-31 12Z to 2025-04-01 00Z, written on 2025-04-01
and not updated since. It holds no point series or derived fields and does not reach recent runs, so it cannot
replace these reads.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import zlib
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mlb.fc.base import Fetcher, fc_rows, to_archive_units, wind_speed
from mlb.util.grid import RegularGrid
from mlb.util.http import PoliteSession

log = logging.getLogger("mlb.fc.cira")

BUCKET = "https://noaa-oar-mlwp-data.s3.amazonaws.com"
SERIES = "GRAP_v100_GFS"
#: Our field id -> NetCDF variable (ModelSpec.native, probed 20 Dec 2026).
FIELDS = ("t2m", "mslp", "u10", "v10")
#: HDF5 filter ids (HDF5 H5Zpublic.h): deflate 1, shuffle 2.
H5Z_DEFLATE, H5Z_SHUFFLE = 1, 2
META_BLOCK = 64 * 1024
_KEY = re.compile(r"<Key>([^<]*)</Key>")
_TOKEN = re.compile(r"<NextContinuationToken>([^<]*)</NextContinuationToken>")
_NAME = re.compile(rf"{SERIES}_(\d{{10}})_f(\d{{3}})_f(\d{{3}})_(\d{{2}})\.nc$")


def run_key(run: datetime) -> str:
    run = run.astimezone(timezone.utc)
    return f"{SERIES}/{run:%Y}/{run:%m%d}/{SERIES}_{run:%Y%m%d%H}_f000_f240_06.nc"


def run_url(run: datetime) -> str:
    return f"{BUCKET}/{run_key(run)}"


def parse_listing_keys(keys: Sequence[str]) -> dict[datetime, int]:
    """Run time -> last forecast hour, from S3 keys of the series (other keys ignored)."""
    out = {}
    for key in keys:
        m = _NAME.search(key)
        if m:
            run = datetime.strptime(m[1], "%Y%m%d%H").replace(tzinfo=timezone.utc)
            out[run] = max(out.get(run, 0), int(m[3]))
    return out


def unshuffle(data: bytes, itemsize: int) -> bytes:
    """Undo the HDF5 shuffle filter: the bytes come as all first bytes, then all second bytes, and so on.
    A tail shorter than one element is left as it is (HDF5 H5Zshuffle.c)."""
    n = len(data) // itemsize
    body = np.frombuffer(data, dtype=np.uint8, count=n * itemsize).reshape(itemsize, n).T.copy().tobytes()
    return body + data[n * itemsize:]


def decode_chunk(raw: bytes, filters: Sequence[int], filter_mask: int, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    """Values of one HDF5 chunk. ``filters`` is the pipeline in write order (e.g. [shuffle, deflate]); bit i of
    ``filter_mask`` set means filter i was skipped for this chunk. Only shuffle and deflate are supported."""
    data = raw
    for i, fid in reversed(list(enumerate(filters))):
        if filter_mask & (1 << i):
            continue
        if fid == H5Z_DEFLATE:
            data = zlib.decompress(data)
        elif fid == H5Z_SHUFFLE:
            data = unshuffle(data, np.dtype(dtype).itemsize)
        else:
            raise NotImplementedError(f"HDF5 filter {fid} not supported")
    arr = np.frombuffer(data, dtype=dtype)
    if arr.size != int(np.prod(shape)):
        raise ValueError(f"chunk decodes to {arr.size} values, expected {shape}")
    return arr.reshape(shape)


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP byte ranges with a block cache (for h5py metadata reads)."""

    def __init__(self, session: PoliteSession, url: str, size: int, block: int = META_BLOCK) -> None:
        super().__init__()
        self.session, self.url, self.size, self.block = session, url, size, block
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _blockdata(self, i: int) -> bytes:
        if i not in self._cache:
            start = i * self.block
            end = min(start + self.block, self.size) - 1
            self._cache[i] = self.session.get_bytes(self.url, byte_range=(start, end))
            self.bytes_read += len(self._cache[i])
        return self._cache[i]

    def readinto(self, buf: Any) -> int:
        view = memoryview(buf).cast("B")
        want = min(len(view), max(0, self.size - self.pos))
        got = 0
        while got < want:
            i, off = divmod(self.pos, self.block)
            blk = self._blockdata(i)
            take = min(want - got, len(blk) - off)
            if take <= 0:
                break
            view[got:got + take] = blk[off:off + take]
            got += take
            self.pos += take
        return got


@dataclass(frozen=True)
class ChunkRef:
    """Where one (variable, step) chunk sits in the file, and how to decode it."""

    var: str
    step: int
    offset: int
    size: int
    filter_mask: int
    filters: tuple[int, ...]
    dtype: str
    shape: tuple[int, ...]
    units: str


class CiraFile:
    """Metadata of one GRAP_v100_GFS file read with h5py over a RangeFile: grid, lead -> step, chunk refs."""

    def __init__(self, session: PoliteSession, run: datetime) -> None:
        import h5py  # local import: only this fetcher needs it

        self.url = run_url(run)
        self.run = run.astimezone(timezone.utc)
        head = session.head(self.url)
        self.size = int(head.headers["Content-Length"])
        self.etag = head.headers.get("ETag", "").strip('"')
        self.file = RangeFile(session, self.url, self.size)
        self.h5 = h5py.File(self.file, "r")
        attrs = {k: _text(v) for k, v in self.h5.attrs.items()}
        self.attrs = attrs
        init = attrs.get("initialization_time")
        if init is not None:
            init_t = datetime.fromisoformat(init).replace(tzinfo=timezone.utc)
            if init_t != self.run:
                raise ValueError(f"{self.url}: initialization_time {init} is not {self.run:%Y-%m-%dT%H}")
        if attrs.get("initialization_model") not in (None, "GFS"):
            raise ValueError(f"{self.url}: initialization_model {attrs.get('initialization_model')!r}")
        tunits = _text(self.h5["time"].attrs.get("units", ""))
        if not tunits.startswith("seconds since 1970-1-1") and not tunits.startswith("seconds since 1970-01-01"):
            raise ValueError(f"{self.url}: time units {tunits!r}")
        times = np.asarray(self.h5["time"][...], dtype="int64")
        t0 = int(self.run.timestamp())
        self.step_of_lead = {int((t - t0) // 3600): i for i, t in enumerate(times) if (t - t0) % 3600 == 0}
        self.grid = grid_from_coords(np.asarray(self.h5["latitude"][...]), np.asarray(self.h5["longitude"][...]))

    def chunk(self, var: str, step: int) -> ChunkRef:
        d = self.h5[var]
        if d.ndim != 3 or d.chunks != (1,) + d.shape[1:]:
            raise ValueError(f"{var}: shape {d.shape} chunks {d.chunks}; expected one field per chunk")
        if (d.shape[1], d.shape[2]) != (self.grid.nlat, self.grid.nlon):
            raise ValueError(f"{var}: field shape {d.shape[1:]} does not match the grid")
        plist = d.id.get_create_plist()
        filters = tuple(int(plist.get_filter(i)[0]) for i in range(plist.get_nfilters()))
        info = d.id.get_chunk_info_by_coord((step, 0, 0))
        return ChunkRef(var, step, int(info.byte_offset), int(info.size), int(info.filter_mask), filters,
                        d.dtype.str, (d.shape[1], d.shape[2]), _text(d.attrs.get("units", "")))

    def close(self) -> None:
        try:
            self.h5.close()
        finally:
            self.file.close()


def grid_from_coords(lat: np.ndarray, lon: np.ndarray) -> RegularGrid:
    """RegularGrid from 1-D latitude and longitude arrays, which must be evenly spaced (to 1e-4 degrees)."""
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    dlat, dlon = (lat[-1] - lat[0]) / (lat.size - 1), (lon[-1] - lon[0]) / (lon.size - 1)
    if (np.abs(lat - (lat[0] + dlat * np.arange(lat.size))).max() > 1e-4
            or np.abs(lon - (lon[0] + dlon * np.arange(lon.size))).max() > 1e-4):
        raise ValueError("coordinates are not evenly spaced")
    return RegularGrid(lat0=float(lat[0]), lon0=float(lon[0]), dlat=float(dlat), dlon=float(dlon),
                       nlat=int(lat.size), nlon=int(lon.size))


def _text(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return value


#: CIRA's precipitation variable: "6-hr accumulated precipitation", units m (probed 20 and 22 Dec 2026).
RAIN_VAR = "apcp"


class CiraFetcher(Fetcher):
    """GRAP_v100_GFS by HDF5 chunk byte ranges."""

    def __init__(self, model_id: str = "cira_graphcast_gfs", **kwargs: Any) -> None:
        if model_id != "cira_graphcast_gfs":
            raise ValueError(f"mlb.fc.cira serves only 'cira_graphcast_gfs', not {model_id!r}")
        super().__init__(model_id, **kwargs)

    def _list(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token = None
        while True:
            params = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            text = self.session.get_text(f"{BUCKET}/", params=params)
            keys += _KEY.findall(text)
            m = _TOKEN.search(text)
            if not m or "<IsTruncated>true</IsTruncated>" not in text:
                return keys
            token = m[1]

    def available_runs(self, since: datetime) -> list[datetime]:
        """One listing per month from ``since`` to now; runs at the scored hours whose file reaches the
        longest lead this model is scored to."""
        since = since.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        month = date(since.year, since.month, 1)
        found: dict[datetime, int] = {}
        while month <= now.date():
            found.update(parse_listing_keys(self._list(f"{SERIES}/{month:%Y}/{month:%m}")))
            month = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
        out = []
        for run, last in found.items():
            if run < since or run.hour not in self.spec.scored_cycles():
                continue
            leads = self.leads_for(run)
            if leads and last >= max(leads):
                out.append(run)
        return sorted(out)

    def fetch_rain(self, run: datetime, stations: pd.DataFrame) -> pd.DataFrame:
        """24 h rain windows of one run (mlb.fc.rain): the sum of the four 6 h 'apcp' totals (m) that end inside
        each window; apcp at lead L covers L-6 h to L (checked against GFS, 22 Dec 2026)."""
        from mlb.fc import rain

        run = run.astimezone(timezone.utc)
        ends = rain.window_leads(self.model_id, run.hour)
        st = stations[["station_id", "lat", "lon"]].reset_index(drop=True)
        cf = CiraFile(self.session, run)
        try:
            lookup = self.lookup(cf.grid, st)
            buckets: dict[int, np.ndarray] = {}
            srcs: dict[int, str] = {}
            for lead in rain.bucket_steps(ends, bucket_h=6):
                step = cf.step_of_lead.get(int(lead))
                if step is None:
                    raise ValueError(f"{cf.url}: no step for lead {lead}")
                ref = cf.chunk(RAIN_VAR, step)
                blob = self.session.fetch_ranges(cf.url, [(ref.offset, ref.offset + ref.size - 1)])[0]
                field = decode_chunk(blob, ref.filters, ref.filter_mask, np.dtype(ref.dtype), ref.shape)
                buckets[int(lead)] = to_archive_units("precip", lookup.values(field.reshape(-1)), ref.units)
                srcs[int(lead)] = f"{cf.url}#bytes={ref.offset}-{ref.offset + ref.size - 1}"
                self.record(url=cf.url, byte_range=[ref.offset, ref.offset + ref.size - 1], variable=ref.var,
                            lead_h=int(lead), step=step, units=ref.units, etag=cf.etag,
                            sha256=hashlib.sha256(blob).hexdigest())
        finally:
            cf.close()
        return rain.rain_rows(self.model_id, run, lookup, rain.windows_from_buckets(buckets, ends, bucket_h=6),
                              {e: srcs[e] for e in ends})

    def fetch_run(self, run: datetime, stations: pd.DataFrame, leads: Sequence[int] | None = None) -> pd.DataFrame:
        run = run.astimezone(timezone.utc)
        leads = tuple(leads) if leads is not None else self.leads_for(run)
        cf = CiraFile(self.session, run)   # NotFound when the run is not in the bucket
        try:
            lookup = self.lookup(cf.grid, stations)
            names = {f: self.spec.native[f] for f in FIELDS}
            retrieved = datetime.now(timezone.utc)
            frames = []
            for lead in leads:
                step = cf.step_of_lead.get(int(lead))
                if step is None:
                    log.warning("cira %s: lead %d not in the file", run, lead)
                    continue
                refs = {f: cf.chunk(names[f], step) for f in FIELDS}
                blobs = self.session.fetch_ranges(cf.url, [(r.offset, r.offset + r.size - 1) for r in refs.values()])
                vals, srcs = {}, {}
                for (f, ref), blob in zip(refs.items(), blobs):
                    field = decode_chunk(blob, ref.filters, ref.filter_mask, np.dtype(ref.dtype), ref.shape)
                    vals[f] = to_archive_units(f, field.reshape(-1), ref.units)
                    srcs[f] = f"{cf.url}#bytes={ref.offset}-{ref.offset + ref.size - 1}"
                    self.record(url=cf.url, byte_range=[ref.offset, ref.offset + ref.size - 1], variable=ref.var,
                                lead_h=int(lead), step=step, units=ref.units, etag=cf.etag,
                                sha256=hashlib.sha256(blob).hexdigest())
                common = dict(lookup=lookup, model=self.model_id, run=run, lead_h=int(lead), retrieved_at=retrieved)
                frames.append(fc_rows(vals["t2m"], variable="t2m", source_url=srcs["t2m"], **common))
                frames.append(fc_rows(wind_speed(vals["u10"], vals["v10"]), variable="wspd10", source_url=srcs["u10"],
                                      **common))
                frames.append(fc_rows(vals["mslp"], variable="mslp", source_url=srcs["mslp"], **common))
            self.record(url=cf.url, role="file", size=cf.size, etag=cf.etag, metadata_bytes=cf.file.bytes_read,
                        attrs={k: str(v) for k, v in cf.attrs.items() if not k.startswith("_")})
        finally:
            cf.close()
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)


def make_fetcher(model_id: str, **kwargs: Any) -> CiraFetcher:
    """The CIRA GraphCast GFS-start fetcher (model_id must be 'cira_graphcast_gfs')."""
    return CiraFetcher(model_id, **kwargs)
