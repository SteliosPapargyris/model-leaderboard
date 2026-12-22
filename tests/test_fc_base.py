"""Unit helpers, station lookups, FC rows and the fetcher contract (with a dummy fetcher)."""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from mlb import config, io, schema
from mlb.fc import base
from mlb.util.grid import RegularGrid
from mlb.util.http import NotFound
from tests.conftest import utc

RUN = utc(2026, 12, 17, 0)
GLOBAL = RegularGrid(90.0, 180.0, -0.25, 0.25, 721, 1440)  # the ECMWF open-data header layout


# -- units -----------------------------------------------------------------------------------------


def test_unit_conversions_known_answers():
    assert base.k_to_c(273.15) == 0.0
    assert base.k_to_c(278.01257324) == pytest.approx(4.86257324)
    assert base.pa_to_hpa(101325.0) == 1013.25
    assert base.wind_speed(3.0, 4.0) == 5.0 and base.wind_speed(-3.0, -4.0) == 5.0
    assert base.geopotential_to_m(9806.65) == pytest.approx(1000.0)
    # IFS surface z at the Athens cell, probed 18 Dec 2026: 642.88 m2 s-2 -> 65.6 m
    # (Open-Meteo reported 65 m for that cell, RECORD.md)
    assert base.geopotential_to_m(642.88183594) == pytest.approx(65.5557, abs=1e-4)


def test_dewpoint_known_answer():
    # g = ln(0.5) + 17.62 * 20 / 263.12 = -0.693147 + 1.339313 = 0.646166
    # td = 243.12 * 0.646166 / (17.62 - 0.646166) = 157.0959 / 16.973834 = 9.2552
    assert base.dewpoint_from_rh(20.0, 50.0) == pytest.approx(9.2552, abs=1e-3)


def test_dewpoint_edges():
    t = np.array([-10.0, 0.0, 25.0, 25.0, 25.0, 25.0])
    rh = np.array([100.0, 100.0, 100.0, 104.0, 0.0, -3.0])
    td = base.dewpoint_from_rh(t, rh)
    assert np.allclose(td[:4], [-10.0, 0.0, 25.0, 25.0])  # saturated: td = t; above 100% clipped
    assert np.isnan(td[4]) and np.isnan(td[5])


def test_dewpoint_inverts_the_magnus_curve():
    # independent route: e_w(td) must equal RH/100 * e_w(t) (WMO-No. 8 Annex 4.B, over water)
    t, rh = np.meshgrid(np.linspace(-40, 45, 18), np.linspace(5, 100, 20))
    td = base.dewpoint_from_rh(t, rh)
    assert np.allclose(base.saturation_vapour_pressure_hpa(td), rh / 100 * base.saturation_vapour_pressure_hpa(t))
    assert base.saturation_vapour_pressure_hpa(0.0) == 6.112


def test_to_archive_units():
    assert base.to_archive_units("t2m", 273.15, "K") == 0.0
    assert base.to_archive_units("mslp", 101325.0, "Pa") == 1013.25
    assert base.to_archive_units("orog", 9806.65, "m**2 s**-2") == pytest.approx(1000.0)
    assert base.to_archive_units("u10", 3.0, "m s**-1") == 3.0
    with pytest.raises(ValueError, match="unexpected unit"):
        base.to_archive_units("t2m", 32.0, "F")
    with pytest.raises(ValueError, match="no unit rule"):
        base.to_archive_units("gust10", 1.0, "m s**-1")
    # precipitation (22 Dec 2026): IFS and CIRA in m, the others in kg m**-2 = mm
    assert base.to_archive_units("precip", 0.0123, "m") == pytest.approx(12.3)
    assert base.to_archive_units("precip", 12.3, "kg m**-2") == 12.3
    with pytest.raises(ValueError, match="unexpected unit"):
        base.to_archive_units("precip", 1.0, "kg m**-2 s**-1")   # a rate is not a total


# -- lookups and rows ------------------------------------------------------------------------------


def test_point_lookup_and_fc_rows(stations):
    base.clear_lookup_cache()
    europe = RegularGrid(72.0, -32.0, -0.25, 0.25, 209, 297)
    lookup = base.grid_lookup(europe, stations)
    assert lookup.inside.tolist() == [True, True, False]  # the New York point is off this grid
    lat2d, lon2d = np.meshgrid(europe.lats(), europe.lons(), indexing="ij")
    field = (lat2d + lon2d / 1000.0).reshape(-1)
    df = base.fc_rows(field, lookup, model="icon", run=RUN, lead_h=6, variable="t2m",
                      source_url="https://example.invalid/x.grib2", cell_elev_m=lookup.values(np.full(europe.size, 120.0)),
                      retrieved_at=utc(2026, 12, 18, 9))
    assert df["station_id"].tolist() == ["M:LGAV", "S:16716"]
    assert df["value"].tolist() == pytest.approx([38.024, 38.02375])  # 38.0 N 24.0 E and 38.0 N 23.75 E
    assert (df["valid_time"] == pd.Timestamp(RUN + timedelta(hours=6))).all()
    assert df["model_version"].isna().all()  # ICON has no version label in config
    table = schema.to_table(df, schema.FC)
    assert table.column("value").to_pylist() == pytest.approx([38.0, 38.0])
    assert table.column("accum_h").null_count == 2 and table.column("cell_elev_m").to_pylist() == [120.0, 120.0]
    with pytest.raises(ValueError, match="values"):
        lookup.values(np.zeros(10))


def test_point_lookup_disk_cache(stations, tmp_path):
    base.clear_lookup_cache()
    calls = []

    def build(lat, lon):
        calls.append(len(lat))
        return GLOBAL.nearest(lat, lon)

    first = base.point_lookup(GLOBAL.key, GLOBAL.size, stations, build, cache_dir=tmp_path)
    base.clear_lookup_cache()
    second = base.point_lookup(GLOBAL.key, GLOBAL.size, stations, lambda a, b: pytest.fail("rebuilt"),
                               cache_dir=tmp_path)
    assert calls == [3] and np.array_equal(first.nearest.index, second.nearest.index)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    # another station set gets its own entry
    base.point_lookup(GLOBAL.key, GLOBAL.size, stations.iloc[:2], build, cache_dir=tmp_path)
    assert calls == [3, 2]


# -- fetcher contract ------------------------------------------------------------------------------


class DummyFetcher(base.Fetcher):
    """Serves one run from a synthetic global field: value = lead_h + variable number."""

    def __init__(self, model_id, *, drop_lead=None, runs=(RUN,), **kw):
        super().__init__(model_id, **kw)
        self.calls = 0
        self.drop_lead = drop_lead
        self.runs = list(runs)

    def available_runs(self, since):
        return [r for r in self.runs if r >= since]

    def fetch_run(self, run, stations, leads=None):
        self.calls += 1
        if run not in self.runs:
            raise NotFound("gone", url="https://example.invalid", status=404)
        lookup = self.lookup(GLOBAL, stations)
        frames = []
        for lead in leads or self.leads_for(run):
            if lead == self.drop_lead:
                continue
            for k, var in enumerate(self.spec.variables):
                frames.append(base.fc_rows(np.full(GLOBAL.size, lead + k / 10), lookup, model=self.model_id,
                                           run=run, lead_h=lead, variable=var,
                                           source_url=f"https://example.invalid/{lead}.grib2#bytes=0-9"))
                self.record(url=f"https://example.invalid/{lead}.grib2", byte_range=[0, 9], sha256="0" * 64)
        return pd.concat(frames, ignore_index=True)


@pytest.fixture
def dummy_module(monkeypatch):
    created = []
    module = types.ModuleType("mlb.fc.ecmwf")

    def make_fetcher(model_id, **kw):
        f = DummyFetcher(model_id, **{**module.options, **kw})
        created.append(f)
        return f

    module.make_fetcher = make_fetcher
    module.options = {}
    module.created = created
    monkeypatch.setitem(sys.modules, "mlb.fc.ecmwf", module)
    base.clear_lookup_cache()
    return module


def test_leads_for():
    f = DummyFetcher("ifs025")
    assert f.leads_for(RUN) == config.LEADS and len(f.leads_for(RUN)) == 40
    assert f.leads_for(RUN, max_lead=48) == (6, 12, 18, 24, 30, 36, 42, 48)
    assert len(DummyFetcher("icon").leads_for(utc(2026, 12, 17, 12))) == 30  # ICON 12 UTC runs reach 180 h
    assert DummyFetcher("gdps").leads_for(utc(2026, 12, 17, 6)) == ()  # GDPS has no 06 UTC run


def test_fetch_and_store_writes_once(dummy_module, stations, data_dir):
    path = base.fetch_and_store("ifs025", RUN, max_lead=12, data_dir=data_dir, stations=stations)
    assert path == data_dir / "fc" / "ifs025" / "2026121700.parquet"
    df = io.read_fc("ifs025", RUN, data_dir)
    assert len(df) == 3 * 2 * 4  # stations x leads x variables
    assert set(df["variable"]) == {"t2m", "td2m", "wspd10", "mslp"}
    assert sorted(df["lead_h"].unique().tolist()) == [6, 12]
    prov = json.loads(path.with_suffix(".prov.json").read_text())
    assert prov["model"] == "ifs025" and prov["run_init"] == "2026-12-17T00:00:00Z" and len(prov["records"]) == 8
    # stored already: nothing is downloaded again
    assert base.fetch_and_store("ifs025", RUN, max_lead=12, data_dir=data_dir, stations=stations) is None
    assert sum(f.calls for f in dummy_module.created) == 1
    assert base.fetch_and_store("ifs025", RUN, max_lead=12, force=True, data_dir=data_dir, stations=stations) == path
    assert sum(f.calls for f in dummy_module.created) == 2


def test_fetch_and_store_newest_run_and_no_stations(dummy_module, stations, data_dir):
    with pytest.raises(RuntimeError, match="no stations"):
        base.fetch_and_store("ifs025", None, data_dir=data_dir)
    # run None: the newest run available in the last 2 days
    hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    older = hour - timedelta(hours=hour.hour % 12 + 12)
    dummy_module.options = {"runs": (older, older + timedelta(hours=12))}
    path = base.fetch_and_store("ifs025", None, max_lead=6, data_dir=data_dir, stations=stations)
    assert path.name == f"{io.run_tag(older + timedelta(hours=12))}.parquet"
    dummy_module.options = {"runs": ()}
    assert base.fetch_and_store("ifs025", None, data_dir=data_dir, stations=stations) is None


def test_incomplete_runs_are_refused_unless_allowed(dummy_module, stations, data_dir):
    dummy_module.options = {"drop_lead": 12}
    with pytest.raises(base.IncompleteRun, match="missing"):
        base.fetch_and_store("ifs025", RUN, max_lead=18, data_dir=data_dir, stations=stations)
    assert not io.fc_exists("ifs025", RUN, data_dir)
    path = base.fetch_and_store("ifs025", RUN, max_lead=18, allow_partial=True, data_dir=data_dir, stations=stations)
    assert sorted(io.read_fc("ifs025", RUN, data_dir)["lead_h"].unique().tolist()) == [6, 18] and path.exists()


def test_contract_checks(tmp_path):
    df = DummyFetcher("ifs025", data_dir=tmp_path).fetch_run(RUN, pd.DataFrame({"station_id": ["M:LGAV"], "lat": [37.9364],
                                                              "lon": [23.9445]}), (6,))
    base.check_rows(df, "ifs025", RUN, (6,))
    with pytest.raises(base.ContractError, match="other models"):
        base.check_rows(df, "aifs_single", RUN, (6,))
    with pytest.raises(base.ContractError, match="leads not asked"):
        base.check_rows(df, "ifs025", RUN, (12,))
    with pytest.raises(base.ContractError, match="another run_init"):
        base.check_rows(df, "ifs025", RUN + timedelta(hours=12), (6,))
    assert base.missing_cells(df, "ifs025", (6, 12)) == [(12, "t2m"), (12, "td2m"), (12, "wspd10"), (12, "mslp")]


def test_make_fetcher_names_the_owner_while_the_module_is_missing(monkeypatch):
    def fake_import(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(base.importlib, "import_module", fake_import)
    with pytest.raises(NotImplementedError, match="mlb.fc.dwd .*fetcher module for DWD"):
        base.make_fetcher("aicon")


def test_make_fetcher_reraises_a_missing_dependency(monkeypatch):
    def fake_import(name):
        raise ModuleNotFoundError("No module named 'pdbufr'", name="pdbufr")

    monkeypatch.setattr(base.importlib, "import_module", fake_import)
    with pytest.raises(ModuleNotFoundError):
        base.make_fetcher("aicon")


def test_backfill_skips_stored_runs_and_off_hours(dummy_module, stations, data_dir):
    io.write_stations(stations, data_dir)
    runs = (utc(2026, 12, 16, 0), utc(2026, 12, 16, 6), utc(2026, 12, 16, 12), RUN)
    dummy_module.options = {"runs": runs}
    written = base.backfill(["ifs025"], utc(2026, 12, 16), utc(2026, 12, 16, 23), data_dir=data_dir)
    assert [p.name for p in written] == ["2026121600.parquet", "2026121612.parquet"]  # no 06 UTC, nothing after end
    assert base.backfill(["ifs025"], utc(2026, 12, 16), utc(2026, 12, 16, 23), data_dir=data_dir) == []
