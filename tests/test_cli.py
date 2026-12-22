"""Command line: time parsing, the dispatch table, and calls with the exact contract signatures."""

from __future__ import annotations

import sys
import types

import pytest

from mlb import cli, config, pipeline
from mlb.fc import base
from tests.conftest import utc


@pytest.mark.parametrize("text, expected", [
    ("2026121700", utc(2026, 12, 17, 0)),
    ("20261217", utc(2026, 12, 17)),
    ("2026-12-17", utc(2026, 12, 17)),
    ("2026-12-17T12", utc(2026, 12, 17, 12)),
    ("2026-12-17T12:00Z", utc(2026, 12, 17, 12)),
    ("2026-12-17T14:00+02:00", utc(2026, 12, 17, 12)),
    ("2026-12-17T12:00", utc(2026, 12, 17, 12)),  # no zone: read as UTC
])
def test_parse_time(text, expected):
    assert cli.parse_time(text) == expected


def test_dispatch_table_is_complete():
    assert set(cli.DISPATCH) == {"stations", "obs-poll", "obs-backfill", "fc-fetch", "fc-backfill", "fc-due",
                                 "fc-rain-due", "rain-score", "match", "score", "export", "bundle", "run-once"}
    targets = {k: f"{t.module}:{t.func}" for k, t in cli.DISPATCH.items()}
    assert targets == {
        "stations": "mlb.obs.stations:build_stations", "obs-poll": "mlb.obs.poll:poll",
        "obs-backfill": "mlb.obs.backfill:backfill", "fc-fetch": "mlb.fc.base:fetch_and_store",
        "fc-backfill": "mlb.fc.base:backfill", "fc-due": "mlb.fc.base:fetch_due",
        "fc-rain-due": "mlb.fc.rain:fetch_rain_due", "rain-score": "mlb.score.rain:rain_score_runs",
        "match": "mlb.score.match:match_runs",
        "score": "mlb.score.aggregate:score_runs", "export": "mlb.export.json_export:build_site",
        "bundle": "mlb.export.bundle:build_bundle", "run-once": "mlb.pipeline:run_once"}
    for t in cli.DISPATCH.values():
        assert "data_dir: Path | None = None" in t.signature and t.owner


def test_missing_target_names_its_owner(monkeypatch, capsys):
    def fake_import(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    assert cli.main(["match", "--run", "2026121700"]) == 3
    err = capsys.readouterr().err
    assert "mlb.score.match.match_runs" in err and "scoring module" in err


def test_missing_dependency_inside_a_target_is_not_hidden(monkeypatch):
    def fake_import(name):
        raise ModuleNotFoundError("No module named 'pdbufr'", name="pdbufr")

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    with pytest.raises(ModuleNotFoundError):
        cli.resolve("obs-poll")


def fake_target(monkeypatch, module_name: str, func_name: str) -> list:
    calls: list = []
    module = types.ModuleType(module_name)
    setattr(module, func_name, lambda *a, **k: calls.append((a, k)) or 7)
    monkeypatch.setitem(sys.modules, module_name, module)
    return calls


def test_match_is_called_with_the_contract_arguments(monkeypatch, tmp_path):
    calls = fake_target(monkeypatch, "mlb.score.match", "match_runs")
    assert cli.main(["--data", str(tmp_path), "match", "--run", "2026121712", "--run", "2026121700", "--force"]) == 0
    assert calls == [(([utc(2026, 12, 17, 0), utc(2026, 12, 17, 12)],), {"force": True, "data_dir": tmp_path})]


def test_score_range_and_other_targets(monkeypatch, tmp_path):
    score = fake_target(monkeypatch, "mlb.score.aggregate", "score_runs")
    cli.main(["score", "--start", "2026-12-16", "--end", "2026-12-17T12"])
    assert score[0][0][0] == [utc(2026, 12, 16, 0), utc(2026, 12, 16, 12), utc(2026, 12, 17, 0), utc(2026, 12, 17, 12)]
    stations = fake_target(monkeypatch, "mlb.obs.stations", "build_stations")
    cli.main(["stations", "--force"])
    assert stations == [((), {"force": True, "data_dir": None})]
    poll = fake_target(monkeypatch, "mlb.obs.poll", "poll")
    cli.main(["obs-poll", "--source", "awc_metar_cache"])
    assert poll == [((), {"sources": ["awc_metar_cache"], "data_dir": None})]
    backfill = fake_target(monkeypatch, "mlb.obs.backfill", "backfill")
    cli.main(["obs-backfill", "--start", "2026-12-16", "--end", "2026-12-17"])
    assert backfill == [((utc(2026, 12, 16), utc(2026, 12, 17)), {"sources": None, "data_dir": None})]
    export = fake_target(monkeypatch, "mlb.export.json_export", "build_site")
    cli.main(["export", "--out", str(tmp_path)])
    assert export == [((), {"out_dir": tmp_path, "now": None, "data_dir": None})]
    bundle = fake_target(monkeypatch, "mlb.export.bundle", "build_bundle")
    cli.main(["bundle", "--out", str(tmp_path)])
    assert bundle == [((), {"out_dir": tmp_path, "data_dir": None})]
    fcb = fake_target(monkeypatch, "mlb.fc.base", "backfill")
    cli.main(["fc-backfill", "--model", "gdps", "--start", "2026121812", "--end", "2026122000",
              "--max-lead", "48", "--max-runs", "2"])
    assert fcb == [((["gdps"], utc(2026, 12, 18, 12), utc(2026, 12, 20, 0)),
                    {"force": False, "data_dir": None, "max_lead": 48, "max_runs": 2})]
    due = fake_target(monkeypatch, "mlb.fc.base", "fetch_due")
    cli.main(["fc-due", "--model", "icon", "--max-lead", "24"])
    assert due == [((["icon"],), {"lookback_h": 48.0, "data_dir": None, "max_lead": 24})]


def test_fc_fetch_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(base, "fetch_and_store", lambda *a, **k: calls.append((a, k)))
    assert cli.main(["fc-fetch", "--model", "aicon", "--run", "2026121700", "--max-lead", "48"]) == 0
    assert calls == [(("aicon", utc(2026, 12, 17, 0)),
                      {"max_lead": 48, "force": False, "allow_partial": False, "data_dir": None})]
    calls.clear()
    cli.main(["fc-fetch", "--model", "all"])
    assert [a[0] for a, _ in calls] == list(config.MODEL_IDS)
    with pytest.raises(SystemExit):
        cli.main(["fc-fetch", "--model", "pangu"])


def test_runs_between_and_due_runs():
    assert pipeline.runs_between(utc(2026, 12, 16, 1), utc(2026, 12, 17, 0)) == [utc(2026, 12, 16, 12), utc(2026, 12, 17, 0)]
    now = utc(2026, 12, 18, 9)
    due = pipeline.due_runs(now)
    # newest: now - (6 h first lead + 2 h delay) = 18 Dec 01 UTC -> the 00 UTC run;
    # oldest: now - 16 days = 2 Dec 09 UTC -> the 12 UTC run of 2 Dec; 1 + 15 * 2 + 1 = 32 runs
    assert due[0] == utc(2026, 12, 2, 12) and due[-1] == utc(2026, 12, 18, 0) and len(due) == 32
    assert config.RESCORE_LOOKBACK_DAYS == max(config.LEADS) // 24 + config.PROVISIONAL_DAYS + 1


def test_run_once_keeps_going_when_steps_are_missing(monkeypatch, tmp_path):
    def fake_import(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    monkeypatch.setattr(base, "fetch_due", lambda *a, **k: [])
    report = pipeline.run_once(data_dir=tmp_path, now=utc(2026, 12, 18, 9))
    assert report["fc-fetch"] == []
    for step in ("obs-poll", "match", "score", "export", "bundle"):
        assert report[step].startswith("not implemented")


def test_targets_command(capsys):
    assert cli.main(["targets"]) == 0
    out = capsys.readouterr().out
    assert "mlb.fc.base:fetch_and_store ok" in out


def test_show_reads_back_the_export(tmp_path, capsys):
    import json

    from mlb import schema
    data = tmp_path / "site_build" / "data"
    (data / "boards").mkdir(parents=True)
    (data / "boards" / "b.json").write_text(json.dumps(schema.BOARD_EXAMPLE))
    (data / "manifest.json").write_text(json.dumps({"boards": [
        {"param": "t2m", "region": "greece", "run_hour": 0, "window": "30d", "file": "boards/b.json"}]}))
    assert cli.main(["--data", str(tmp_path), "show", "--param", "t2m", "--region", "greece", "--lead", "12"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cases"] == 1048 and [m["model"] for m in out["models"]] == ["ifs025", "aigfs"]
    assert out["models"][0]["rmse"] == 1.301
    assert cli.main(["--data", str(tmp_path), "show", "--lead", "6"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["board"] == "t2m_greece_00z_30d" and rows[0]["models_at_6h"] == 2
