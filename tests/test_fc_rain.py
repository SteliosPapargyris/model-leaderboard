"""24 h forecast rain (mlb.fc.rain and each fetcher's fetch_rain), offline with synthetic files whose window
totals are worked out by hand."""

from __future__ import annotations

import json
from datetime import timedelta

import eccodes
import numpy as np
import pandas as pd
import pytest

from mlb import config, schema
from mlb.fc import base, cira, ecmwf, gfs, rain
from mlb.util.grib import read_messages
from tests.conftest import utc
from tests.test_fc_ecmwf_gfs import THREE, FakeSession, grid10
from tests.test_fc_noaa_cira import FakeSession as RangeSession

RUN = utc(2026, 12, 19, 0)


# --------------------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------------------


def test_rain_windows_end_at_06_utc():
    assert config.rain_leads(0) == (30, 54, 78, 102, 126, 150, 174, 198, 222)
    assert config.rain_leads(12) == (42, 66, 90, 114, 138, 162, 186, 210, 234)
    for h in config.RUN_HOURS:
        assert all((h + lead) % 24 == 6 and lead - 24 >= 6 for lead in config.rain_leads(h))
    assert config.model_rain_leads("icon", 0)[-1] == 174 and config.model_rain_leads("icon", 12)[-1] == 162
    assert config.model_rain_leads("geml", 0) == ()
    assert "geml" not in config.RAIN_MODEL_IDS and len(config.RAIN_MODEL_IDS) == 8


def test_boundary_and_bucket_steps():
    assert rain.boundary_steps((30, 54)) == (6, 30, 54)
    assert rain.bucket_steps((30,), bucket_h=6) == (12, 18, 24, 30)
    assert rain.bucket_steps((30, 54), bucket_h=6) == (12, 18, 24, 30, 36, 42, 48, 54)


def test_windows_from_totals_known_answer():
    totals = {6: np.array([0.0, 1.0, 5.0]), 30: np.array([2.0, 1.0, 4.8]), 54: np.array([10.0, 3.0, 4.0])}
    w = rain.windows_from_totals(totals, (30, 54))
    assert w[30].tolist() == [2.0, 0.0, 0.0]                 # -0.2 mm is packing noise: 0
    assert w[54][:2].tolist() == [8.0, 2.0] and np.isnan(w[54][2])  # -0.8 mm: left out


def test_windows_from_buckets_known_answer():
    b = {lead: np.array([lead / 6.0]) for lead in (12, 18, 24, 30)}
    assert rain.windows_from_buckets(b, (30,), bucket_h=6)[30].tolist() == [2.0 + 3.0 + 4.0 + 5.0]


def test_check_accumulation():
    rain.check_accumulation({"stepType": "accum", "startStep": 0, "endStep": 30}, start=0, end=30, what="x")
    with pytest.raises(ValueError, match="stepType"):
        rain.check_accumulation({"stepType": "instant", "startStep": 30, "endStep": 30}, start=0, end=30, what="x")
    with pytest.raises(ValueError, match="steps"):
        rain.check_accumulation({"stepType": "accum", "startStep": 24, "endStep": 30}, start=0, end=30, what="x")


# --------------------------------------------------------------------------------------------------
# Synthetic accumulated GRIB on the 10 deg grid: total since the start = step * (1 + lat/100) mm,
# so every 24 h window is 24 (1 + lat/100) mm: Athens and Denver cells (lat 40) 33.6, Sydney (-30) 16.8.
# --------------------------------------------------------------------------------------------------

WANT = {"M:LGAV": 33.6, "M:KDEN": 33.6, "M:YSSY": 16.8}


def total_values(step: int, unit_m: bool) -> np.ndarray:
    g = grid10(180.0)
    lat, _ = np.meshgrid(g.lats(), g.lons(), indexing="ij")
    mm = step * (1 + lat / 100.0)
    return (mm / 1000.0 if unit_m else mm).reshape(-1)


def accum_message(step: int, *, start: int = 0, centre: str = "ecmf", run=RUN) -> bytes:
    h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for k, v in dict(Ni=36, Nj=19, latitudeOfFirstGridPointInDegrees=90, latitudeOfLastGridPointInDegrees=-90,
                         longitudeOfFirstGridPointInDegrees=180, longitudeOfLastGridPointInDegrees=170,
                         iDirectionIncrementInDegrees=10, jDirectionIncrementInDegrees=10, iScansNegatively=0,
                         jScansPositively=0).items():
            eccodes.codes_set(h, k, v)
        eccodes.codes_set(h, "centre", centre)
        eccodes.codes_set(h, "dataDate", int(f"{run:%Y%m%d}"))
        eccodes.codes_set(h, "dataTime", run.hour * 100)
        eccodes.codes_set(h, "productDefinitionTemplateNumber", 8)
        if centre == "ecmf":
            eccodes.codes_set(h, "shortName", "tp")
        else:
            for k, v in (("discipline", 0), ("parameterCategory", 1), ("parameterNumber", 8),
                         ("typeOfStatisticalProcessing", 1)):
                eccodes.codes_set(h, k, v)
        eccodes.codes_set(h, "stepType", "accum")
        eccodes.codes_set(h, "startStep", start)
        eccodes.codes_set(h, "endStep", step)
        eccodes.codes_set(h, "bitsPerValue", 24)
        eccodes.codes_set_values(h, total_values(step, centre == "ecmf") - total_values(start, centre == "ecmf"))
        return eccodes.codes_get_message(h)
    finally:
        eccodes.codes_release(h)


def test_synthetic_messages_decode_as_the_feeds_do():
    k = read_messages(accum_message(30))[0].keys
    assert (k["shortName"], k["units"], k["stepRange"]) == ("tp", "m", "0-30")
    k = read_messages(accum_message(30, centre="kwbc"))[0].keys
    assert (k["shortName"], k["units"], k["stepRange"]) == ("tp", "kg m**-2", "0-30")


def _check_rows(df: pd.DataFrame, model: str, run=RUN) -> None:
    schema.validate_frame(df, schema.FC)
    assert set(df["variable"]) == {"precip"} and (df["accum_h"] == 24).all()
    assert sorted(df["lead_h"].unique()) == list(config.model_rain_leads(model, run.hour))
    assert ((df["valid_time"] - df["run_init"]) == pd.to_timedelta(df["lead_h"], unit="h")).all()
    got = df.groupby("station_id")["value"].agg(["min", "max"])
    for sid, mm in WANT.items():
        assert got.loc[sid, "min"] == pytest.approx(mm, abs=0.051) and got.loc[sid, "max"] == pytest.approx(mm, abs=0.051)


def test_ecmwf_fetch_rain_offline(data_dir):
    files = {}
    for step in rain.boundary_steps(config.model_rain_leads("ifs025", 0)):
        blob = accum_message(step)
        meta = {"domain": "g", "date": f"{RUN:%Y%m%d}", "time": "0000", "expver": "0001", "class": "od", "type": "fc",
                "stream": "oper", "step": str(step), "levtype": "sfc", "param": "tp", "_offset": 0, "_length": len(blob)}
        files[ecmwf.file_url(ecmwf.MIRRORS[0], "ifs025", RUN, step, "index")] = json.dumps(meta) + "\n"
        files[ecmwf.file_url(ecmwf.MIRRORS[0], "ifs025", RUN, step, "grib2")] = blob
    f = ecmwf.make_fetcher("ifs025", session=FakeSession(files), data_dir=data_dir)
    _check_rows(f.fetch_rain(RUN, THREE), "ifs025")


def test_gfs_fetch_rain_offline(data_dir):
    """The .idx holds the 6 h record and the total; at +6 h both are 0-6 h. Only the total is used: the 6 h
    record here carries values that would give wrong windows if it were taken."""
    files = {}
    for step in rain.boundary_steps(config.model_rain_leads("gfs025", 0)):
        # the 6 h record first: taken by mistake, every window would be 6 (1 + lat/100) - same = 0 mm
        bucket = accum_message(step, start=max(step - 6, 0), centre="kwbc")
        tot = accum_message(step, centre="kwbc")
        fc = f"{max(step - 6, 0)}-{step} hour acc fcst"
        idx = (f"1:0:d={RUN:%Y%m%d%H}:APCP:surface:{fc}:\n"
               f"2:{len(bucket)}:d={RUN:%Y%m%d%H}:APCP:surface:0-{step} hour acc fcst:\n")
        files[gfs.file_url(RUN, step, idx=True)] = idx
        files[gfs.file_url(RUN, step)] = bucket + tot
    f = gfs.make_fetcher("gfs025", session=FakeSession(files), data_dir=data_dir)
    df = f.fetch_rain(RUN, THREE)
    _check_rows(df, "gfs025")
    assert df["source_url"].str.contains("#bytes=").all()


def test_aigfs_fetch_rain_offline_from_6h_records(data_dir):
    """AIGFS windows come from the four 6 h records. The totals since the start in the same files carry an
    offset that grows with the step, so windows taken from them would be 2.4 mm too wet."""
    from mlb.fc import aigfs

    files = {}
    for step in rain.bucket_steps(config.model_rain_leads("aigfs", 0), bucket_h=6):
        bucket = accum_message(step, start=step - 6, centre="kwbc")
        tot = accum_message(step, centre="kwbc")
        h = eccodes.codes_new_from_message(tot)
        try:
            eccodes.codes_set_values(h, eccodes.codes_get_values(h) + 0.1 * step)     # drifting totals
            tot = eccodes.codes_get_message(h)
        finally:
            eccodes.codes_release(h)
        idx = (f"1:0:d={RUN:%Y%m%d%H}:APCP:surface:{step - 6}-{step} hour acc fcst:\n"
               f"2:{len(bucket)}:d={RUN:%Y%m%d%H}:APCP:surface:0-{step} hour acc fcst:\n")
        files[aigfs.sfc_url(RUN, step) + ".idx"] = idx
        files[aigfs.sfc_url(RUN, step)] = bucket + tot
    f = aigfs.make_fetcher("aigfs", session=FakeSession(files), data_dir=data_dir)
    _check_rows(f.fetch_rain(RUN, THREE), "aigfs")
    assert len({r["lead_h"] for r in f.provenance_records}) == len(rain.bucket_steps(config.rain_leads(0), bucket_h=6))


def test_rain_method_stamp_makes_old_files_count_as_missing(data_dir, monkeypatch):
    run = utc(2026, 12, 21, 0)
    path = rain.rain_path("aigfs", run, data_dir)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    assert not rain.rain_exists("aigfs", run, data_dir)              # no stamp: made the old way
    rain._method_path("aigfs", run, data_dir).write_text(json.dumps({"method": config.RAIN_METHOD["aigfs"]}))
    assert rain.rain_exists("aigfs", run, data_dir)
    p2 = rain.rain_path("ifs025", run, data_dir)
    p2.parent.mkdir(parents=True)
    p2.write_bytes(b"x")
    assert rain.rain_exists("ifs025", run, data_dir)                 # no method named: any file counts


def test_cira_fetch_rain_offline(tmp_path, data_dir):
    """apcp at step k (lead 6k) = 0.1 k mm everywhere, so the window ending at lead L = 6k sums
    0.1 (k-3 + k-2 + k-1 + k) = 0.1 (4k - 6) mm: 1.4 mm for +30 h, 14.6 mm for +222 h."""
    import h5py

    path = tmp_path / "mini.nc"
    lat = np.linspace(90, -90, 5).astype("f4")
    lon = (np.arange(8) * 45.0).astype("f4")
    t0 = int(RUN.timestamp())
    n = 38                                              # leads 0 to 222 h
    with h5py.File(path, "w") as h:
        h.attrs["initialization_time"] = np.bytes_(RUN.strftime("%Y-%m-%dT%H:%M:%S"))
        h.attrs["initialization_model"] = np.bytes_("GFS")
        h.create_dataset("time", data=np.array([t0 + 21600 * k for k in range(n)], "i4"))
        h["time"].attrs["units"] = np.bytes_("seconds since 1970-1-1")
        h.create_dataset("latitude", data=lat)
        h.create_dataset("longitude", data=lon)
        apcp = np.stack([np.full((5, 8), 1e-4 * k, "f4") for k in range(n)])
        h.create_dataset("apcp", data=apcp, chunks=(1, 5, 8), shuffle=True, compression="gzip", compression_opts=1)
        h["apcp"].attrs["units"] = np.bytes_("m")
    sess = RangeSession({cira.run_url(RUN): path.read_bytes()})
    f = cira.make_fetcher("cira_graphcast_gfs", session=sess, data_dir=data_dir)
    st = pd.DataFrame({"station_id": ["M:AAAA"], "lat": [45.0], "lon": [91.0]})
    df = f.fetch_rain(RUN, st)
    schema.validate_frame(df, schema.FC)
    got = df.set_index("lead_h")["value"]
    assert sorted(got.index) == list(config.rain_leads(0))
    for lead in got.index:
        k = lead // 6
        assert got[lead] == pytest.approx(0.1 * (4 * k - 6), abs=0.051)


# --------------------------------------------------------------------------------------------------
# The pass of the forecast clock
# --------------------------------------------------------------------------------------------------


class _FakeRainFetcher:
    def __init__(self, model_id, fail=(), have=None):
        self.model_id, self.fail, self.have = model_id, set(fail), have
        self.provenance_records: list = []
        self.fetched: list = []

    def available_runs(self, since):
        return [r for r in self.have if r >= since]

    def fetch_rain(self, run, stations):
        self.fetched.append(run)
        if run in self.fail:
            raise ValueError("broken file")
        rows = []
        for lead in config.model_rain_leads(self.model_id, run.hour):
            rows.append(pd.DataFrame({
                "model": self.model_id, "model_version": None, "run_init": pd.Timestamp(run),
                "lead_h": np.int16(lead), "valid_time": pd.Timestamp(run + timedelta(hours=lead)),
                "station_id": stations["station_id"].astype(str), "variable": "precip", "value": 1.0,
                "accum_h": 24.0, "cell_lat": 0.0, "cell_lon": 0.0, "cell_elev_m": np.nan,
                "source_url": "https://example.invalid/x", "retrieved_at": pd.Timestamp(run)}))
        df = pd.concat(rows, ignore_index=True)
        for c in ("run_init", "valid_time", "retrieved_at"):
            df[c] = df[c].astype("datetime64[s, UTC]")
        return df


def test_rain_due_newest_first_with_a_cap_and_a_retry_marker(data_dir, monkeypatch):
    from mlb import io
    from tests.test_score_known import stations_frame
    io.write_stations(stations_frame(ids=["S:10001"]), data_dir)
    now = utc(2026, 12, 22, 20)
    have = [utc(2026, 12, d, h) for d in range(10, 23) for h in (0, 12)]
    fake = _FakeRainFetcher("ifs025", fail={utc(2026, 12, 21, 12)}, have=have)
    monkeypatch.setattr(base, "make_fetcher", lambda m, **kw: fake)
    out = rain.fetch_rain_due(["ifs025"], max_runs=2, data_dir=data_dir, now=now)
    # newest first: 22 Dec 12Z and 00Z written; then the cap stops the pass
    assert [p.stem for p in out] == ["2026122212", "2026122200"]
    out = rain.fetch_rain_due(["ifs025"], max_runs=2, data_dir=data_dir, now=now)
    assert [p.stem for p in out] == ["2026122100", "2026122012"]          # 21 Dec 12Z failed: marked, skipped
    assert rain._marker_path("ifs025", utc(2026, 12, 21, 12), data_dir).exists()
    fake.fetched.clear()
    rain.fetch_rain_due(["ifs025"], max_runs=2, data_dir=data_dir, now=now + timedelta(hours=1))
    assert utc(2026, 12, 21, 12) not in fake.fetched                     # inside RAIN_RETRY_H
    fake.fail.clear()
    out = rain.fetch_rain_due(["ifs025"], max_runs=1, data_dir=data_dir,
                              now=now + timedelta(hours=config.RAIN_RETRY_H + 1))
    assert "2026122112" in [p.stem for p in out]                         # tried again after the retry time

