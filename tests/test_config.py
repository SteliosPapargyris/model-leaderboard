"""The registry and settings hold together (phase 1 scope, decisions D2, D3, D6, D8)."""

from __future__ import annotations

import re

from mlb import config


def test_phase1_models_and_runs():
    assert config.MODEL_IDS == ("ifs025", "aifs_single", "gfs025", "aigfs", "icon", "aicon", "gdps", "geml",
                                "cira_graphcast_gfs")
    assert config.RUN_HOURS == (0, 12)
    assert config.LEADS == tuple(range(6, 241, 6)) and len(config.LEADS) == 40
    assert set(config.HEADLINE_LEADS) <= set(config.LEADS)
    assert config.REFERENCE_MODEL == "ifs025" and config.RANK_METRIC == "rmse"  # D6, D2
    assert dict(config.LAPSE_RATES) == {"t2m": 0.0065, "td2m": 0.0012}  # D3
    assert config.PARAM_IDS == ("t2m", "td2m", "wspd10", "mslp")
    assert config.REGION_IDS == ("global", "europe", "greece")


def test_boards_per_parameter():
    every = set(config.MODEL_IDS)
    assert set(config.models_for_param("t2m")) == every
    assert set(config.models_for_param("wspd10")) == every
    assert set(config.models_for_param("mslp")) == every
    # no dewpoint from AIGFS, GEML or the CIRA GraphCast run; AICON's comes from T and RH
    assert config.models_for_param("td2m") == ("ifs025", "aifs_single", "gfs025", "icon", "aicon", "gdps")


def test_every_model_is_complete():
    for m in config.MODELS.values():
        assert m.fetcher_module in config.FETCHER_MODULES
        assert set(m.native) <= set(config.NATIVE_FIELD_IDS)
        for var, inputs in m.derived.items():
            assert var in config.PARAMS and all(i in m.native for i in inputs), (m.id, var)
        assert (m.orography is None) != (m.orography_from is None), m.id
        if m.orography_from:
            assert config.MODELS[m.orography_from].orography is not None
        assert m.scored_cycles() == (0, 12)
        for cycle in m.scored_cycles():
            leads = m.leads_for(cycle)
            assert leads and leads[0] == 6 and leads[-1] <= m.max_lead_h[cycle]
        assert m.delay_h[0] <= m.delay_h[1]
        # display labels: no brackets, no claim ids (plot and page rule)
        assert not re.search(r"[\[\]()]", m.name) and not re.search(r"[\[\]]", m.version), m.id
        assert m.credit and m.licence and m.claims


def test_settings_reference_known_ids():
    for b in config.VERSION_BREAKS:
        assert b.when.tzinfo is not None and set(b.models) <= set(config.MODEL_IDS)
    for w in config.WINDOWS:
        assert w.days > 1  # never rank one day
    assert config.DEFAULT_WINDOW in {w.id for w in config.WINDOWS}
    for p in config.PARAMS.values():
        assert p.rank_metric == config.RANK_METRIC and p.id in config.VARIABLES
    for r in config.REGIONS.values():
        assert r.column in (None, "is_europe", "is_greece")


def test_data_paths(tmp_path):
    p = config.data_paths(tmp_path).ensure()
    assert p.fc == tmp_path / "fc" and p.daily_sums == tmp_path / "scores" / "daily_sums"
    assert all(d.is_dir() for d in (p.stations, p.obs, p.fc, p.pairs, p.daily_sums, p.site_build, p.grids))
