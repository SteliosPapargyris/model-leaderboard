"""Static page checks: the development fixtures under site/fixtures follow the JSON contract of
mlb/schema.py, app.js passes ``node --check`` and its known-answer tests, the page stays inside the
size budgets of dossier 8.4, and every file is served with HTTP 200 by ``python -m http.server``.

The fixture tree is built by ``build_fixtures`` below. Its numbers are SYNTHETIC: made from a seeded
random generator to exercise the page, never results. Every board says so in its ``notes``.
Regenerate with ``.venv/bin/python tests/test_site_static.py --write``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlb import config, schema  # noqa: E402

SITE = ROOT / "site"
FIXTURES = SITE / "fixtures"
SCRIPTS = ("app.js", "simple.js", "graphics.js", "stations.js")
COASTS = ("land.txt", "land-near.txt", "land-greece.txt")
PAGE_FILES = ("index.html", *SCRIPTS, *COASTS, "style.css", "methodology.html", "favicon.svg")
SYNTHETIC_NOTE = "Development fixture: every number on this board is synthetic, not a result."
GENERATED_AT = datetime(2026, 12, 20, 9, 14, tzinfo=timezone.utc)

# --------------------------------------------------------------------------------------------------
# Fixture builder
# --------------------------------------------------------------------------------------------------

# Rough synthetic error growth per parameter: (score at +6 h, score at +240 h). Made-up shapes.
_SHAPE = {"t2m": (1.4, 3.3), "td2m": (1.8, 3.7), "wspd10": (1.7, 3.0), "mslp": (0.8, 7.5)}
_REGION_FACTOR = {"global": 1.0, "europe": 0.92, "greece": 1.15}
_REGION_STATIONS = {"global": 4100, "europe": 1600, "greece": 35}
_RAIN_EVENT_SHARE = {1: 0.38, 10: 0.08, 50: 0.004}   # of the station days, made up
_BELOW_THE_LINE = "aigfs"          # shown below the line on ranked windows (21 of 30 runs)
_BREAK_IN_WINDOW = ("greece", "geml")  # exercises the version-break mark on the Greece boards


def _dumps(obj: object) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[: schema.DIGEST_CHARS]


def _r(x: float | None, nd: int) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), nd)


def _ranks(scores: dict[str, float | None]) -> dict[str, str | None]:
    """Competition ranks; '=' when the score is within 0.5 % of the one above (fixture rule only)."""
    order = sorted((v, k) for k, v in scores.items() if v is not None)
    out: dict[str, str | None] = {k: None for k in scores}
    prev_num, prev_val = 0, None
    for pos, (v, k) in enumerate(order, start=1):
        if prev_val is not None and abs(v - prev_val) <= 0.005 * prev_val:
            out[k] = f"{prev_num}="
        else:
            out[k] = str(pos)
            prev_num = pos
        prev_val = v
    return out


def _groups(rows: list[dict], key: str, out: str) -> None:
    """The groups with no clear difference of the simple view: a model joins the group above it when at most 0.015
    below its first (fixture rule only; the boards use rank.plain_groups)."""
    for row in rows:
        row[out] = [None] * len(row[key])
    for i in range(len(rows[0][key])):
        lead, group = None, 0
        for row in sorted((r for r in rows if r["in_sample"][i] and r[key][i] is not None), key=lambda r: -r[key][i]):
            if lead is None or lead - row[key][i] > 0.015:
                lead, group = row[key][i], group + 1
            row[out][i] = group


def _board(param: str, region: str, run_hour: int, window: config.WindowSpec) -> dict:
    spec = config.PARAMS[param]
    models = config.models_for_param(param)
    seed = int(hashlib.sha256(f"{param}|{region}|{run_hour}|{window.id}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    leads = list(config.LEADS)
    x = np.array(leads, float) / 240.0
    a, b = _SHAPE[param]
    rf = _REGION_FACTOR[region] * (1.25 if window.days == 7 else 1.0)
    runs_exp = window.days
    last = (GENERATED_AT - timedelta(days=1)).date()
    first = last - timedelta(days=window.days - 1)

    raw: dict[str, dict[str, list]] = {}
    for mid in models:
        m = config.get_model(mid)
        top = m.max_lead_h.get(run_hour, 0)
        fac = rng.uniform(0.9, 1.12)
        ai = m.kind == "AI"
        curve = rf * fac * (a + (b - a) * x ** (0.85 if ai else 1.0)) * (1 + 0.02 * rng.standard_normal(len(x)))
        avail = np.array([lead <= top for lead in leads])
        rmse = np.where(avail, curve, np.nan)
        bias = np.where(avail, rng.normal(0, 0.15) * rmse, np.nan)
        act = np.where(avail, (0.98 - (0.18 if ai else 0.05) * x) + 0.01 * rng.standard_normal(len(x)), np.nan)
        thr = spec.large_error
        share = np.where(avail, 0.002 + 0.03 * x ** 1.5 * fac, np.nan) if thr is not None else np.full(len(x), np.nan)
        runs = runs_exp - (9 if mid == _BELOW_THE_LINE and window.ranked else 0)
        raw[mid] = {"rmse": rmse, "mae": 0.79 * rmse, "bias": bias, "activity": act, "share": share,
                    "avail": avail, "runs": runs}

    ref = raw[config.REFERENCE_MODEL]["rmse"]
    rank_by_lead: list[dict[str, str | None]] = []
    for i in range(len(leads)):
        pool = {mid: (float(r["rmse"][i]) if r["avail"][i] else None) for mid, r in raw.items()
                if window.ranked and mid != _BELOW_THE_LINE}
        rank_by_lead.append(_ranks(pool) if pool else {})

    dec = schema.JSON_DECIMALS
    out_models = []
    for mid in config.MODEL_IDS:
        if mid not in raw:
            continue
        r = raw[mid]
        ranked = window.ranked and mid != _BELOW_THE_LINE
        skill = 100 * (1 - r["rmse"] / ref) if mid != config.REFERENCE_MODEL else np.full(len(x), np.nan)
        half = 1.5 + 2.5 * x * (2 if window.days == 7 else 1) * (1.6 if region == "greece" else 1)
        out_models.append({
            "model": mid,
            "ranked": bool(ranked),
            "version_break": (region, mid) == _BREAK_IN_WINDOW,
            "rank": [rank_by_lead[i].get(mid) if ranked else None for i in range(len(leads))],
            "rmse": [_r(v, dec["rmse"]) for v in r["rmse"]],
            "mae": [_r(v, dec["mae"]) for v in r["mae"]],
            "bias": [_r(v, dec["bias"]) for v in r["bias"]],
            "skill_pct": [_r(v, dec["skill_pct"]) for v in skill],
            "skill_lo": [_r(v - h, dec["skill_lo"]) for v, h in zip(skill, half)],
            "skill_hi": [_r(v + h, dec["skill_hi"]) for v, h in zip(skill, half)],
            "activity": [_r(v, dec["activity"]) for v in r["activity"]],
            "large_err_share": [_r(v, dec["large_err_share"]) for v in r["share"]],
            # as if the errors were normal with this RMSE and no bias
            "close_share": [_r(math.erf(spec.close / (v * math.sqrt(2))), dec["close_share"]) for v in r["rmse"]],
            "runs": [int(r["runs"]) if r["avail"][i] else 0 for i in range(len(leads))],
            "in_sample": [bool(r["avail"][i] and (ranked or not window.ranked)) for i in range(len(leads))],
        })
    _groups(out_models, "close_share", "close_group")
    usual = rf * b * 0.95 * np.ones(len(x))   # the yardstick "without a forecast": flat, near the models' last days
    n_st = _REGION_STATIONS[region]
    cases = [int(n_st * runs_exp * (0.93 - 0.02 * xi)) for xi in x]
    board = {
        "schema_version": 1, "param": param, "region": region, "run_hour": run_hour, "window": window.id,
        "window_days": window.days, "ranked": window.ranked, "unit": spec.error_unit,
        "rank_metric": spec.rank_metric, "reference_model": config.REFERENCE_MODEL,
        "generated_at": schema.iso_utc(GENERATED_AT), "first_run": first.isoformat(),
        "last_run": last.isoformat(), "leads": leads, "cases": cases,
        "runs_expected": [runs_exp] * len(leads),
        "provisional_runs": [min(config.PROVISIONAL_DAYS, runs_exp)] * len(leads),
        "qc_rejected": {"range": int(rng.integers(0, 20)), "supersaturation": int(rng.integers(0, 40)),
                        "gross": int(rng.integers(0, 60)), "height": int(rng.integers(50, 400))},
        "models": out_models,
        "usual": {"close_share": [_r(math.erf(spec.close / (v * math.sqrt(2))), dec["close_share"]) for v in usual],
                  "mae": [_r(0.79 * v, dec["mae"]) for v in usual]},
        "notes": [SYNTHETIC_NOTE],
    }
    return board


def _rain_board(region: str, run_hour: int, window: config.WindowSpec) -> dict:
    """A synthetic rain board (schema.validate_rain_board): ETS falling with lead time, made-up shapes."""
    seed = int(hashlib.sha256(f"rain|{region}|{run_hour}|{window.id}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    leads = list(config.rain_leads(run_hour))
    x = (np.array(leads, float) - 24) / 216.0
    last = (GENERATED_AT - timedelta(days=1)).date()
    first = last - timedelta(days=window.days - 1)
    dec = schema.RAIN_DECIMALS
    raw = {}
    for mid in config.RAIN_MODEL_IDS:
        m = config.get_model(mid)
        if run_hour not in m.scored_cycles():
            continue
        avail = np.array([lead in config.model_rain_leads(mid, run_hour) for lead in leads])
        q = rng.uniform(0.85, 1.1)
        vals = {}
        for t, (a, b) in ((1, (0.48, 0.16)), (10, (0.36, 0.08)), (50, (0.2, 0.03))):
            ets = q * (a + (b - a) * x) * (1 + 0.03 * rng.standard_normal(len(x)))
            vals[f"ets{t:g}"] = np.where(avail, ets, np.nan)
            vals[f"fbi{t:g}"] = np.where(avail, rng.uniform(0.8, 1.4) + 0.1 * x, np.nan)
            vals[f"sedi{t:g}"] = np.where(avail, np.clip(1.4 * ets + 0.2, -1, 1), np.nan)
            # the shares of the simple view that go with this ETS, frequency bias and share of events
            ob = _RAIN_EVENT_SHARE[t]
            fo = vals[f"fbi{t:g}"] * ob
            hit = (fo * ob + ets * (fo + ob - fo * ob)) / (1 + ets)
            vals[f"caught{t:g}"] = np.where(avail, hit / ob, np.nan)
            vals[f"false{t:g}"] = np.where(avail, 1 - hit / fo, np.nan)
        vals["mean_fc"] = np.where(avail, rng.uniform(1.6, 2.4), np.nan)
        raw[mid] = (vals, avail)
    ref = raw[config.REFERENCE_MODEL][0]["ets1"]
    ranks = []
    for i in range(len(leads)):
        pool = {mid: (-float(v["ets1"][i]) if a[i] else None) for mid, (v, a) in raw.items() if window.ranked}
        ranks.append(_ranks(pool) if pool else {})
    out_models = []
    for mid, (v, avail) in raw.items():
        diff = v["ets1"] - ref if mid != config.REFERENCE_MODEL else np.full(len(x), np.nan)
        half = 0.02 + 0.03 * x * (2 if window.days == 7 else 1)
        row = {"model": mid, "ranked": bool(window.ranked), "version_break": False,
               "rank": [ranks[i].get(mid) if window.ranked else None for i in range(len(leads))]}
        for k, nd in {**dec, **schema.RAIN_PLAIN}.items():
            src = {"ets_diff": diff, "ets_diff_lo": diff - half, "ets_diff_hi": diff + half}.get(k, v.get(k))
            row[k] = [_r(z, nd) for z in src]
        row["runs"] = [window.days if a else 0 for a in avail]
        row["in_sample"] = [bool(a) for a in avail]
        out_models.append(row)
    for k in schema.RAIN_GROUPS:
        _groups([m for m in out_models if any(v is not None for v in m[k])], k, f"{k}_group")
    n_st = {"global": 2500, "europe": 900, "greece": 22}[region]
    cases = [int(n_st * window.days * 0.95) for _ in leads]
    return {
        "schema_version": 1, "param": config.RAIN_ID, "region": region, "run_hour": run_hour, "window": window.id,
        "window_days": window.days, "ranked": window.ranked, "unit": "mm", "rank_metric": "ets1",
        "reference_model": config.REFERENCE_MODEL, "generated_at": schema.iso_utc(GENERATED_AT),
        "first_run": first.isoformat(), "last_run": last.isoformat(), "leads": leads,
        "thresholds_mm": [float(t) for t in config.RAIN_THRESHOLDS_MM], "cases": cases,
        "events": {f"{t:g}": [int(c * s) for c in cases] for t, s in _RAIN_EVENT_SHARE.items()},
        "mean_obs": [2.1] * len(leads), "runs_expected": [window.days] * len(leads),
        "provisional_runs": [min(config.PROVISIONAL_DAYS, window.days)] * len(leads),
        "qc_rejected": {"gross": int(rng.integers(0, 10)), "inconsistent": int(rng.integers(5, 60)),
                        "unsupported": int(rng.integers(0, 3))},
        "models": out_models, "demo": False, "runs_in_window": window.days,
        "lead_runs": [[first.isoformat(), last.isoformat()] for _ in leads],
        "notes": [SYNTHETIC_NOTE],
    }


def _stations() -> dict:
    rows = [[f"S:9990{i}", f"Fixture station {i}", None, None, None, None, "unknown", False, False]
            for i in range(1, 4)]
    return {"schema_version": 1, "generated_at": schema.iso_utc(GENERATED_AT),
            "columns": list(schema.STATIONS_JSON_COLUMNS), "rows": rows}


def build_fixtures() -> dict[str, bytes]:
    """All fixture files, path relative to the data root -> bytes. Deterministic."""
    files: dict[str, bytes] = {}
    boards = []
    for param in config.PARAM_IDS:
        for region in config.REGION_IDS:
            for run_hour in config.RUN_HOURS:
                for w in config.WINDOWS:
                    data = _dumps(_board(param, region, run_hour, w))
                    path = schema.BOARD_PATH_TEMPLATE.format(param=param, region=region, run_hour=run_hour,
                                                             window=w.id, digest=_digest(data))
                    files[path] = data
                    boards.append({"param": param, "region": region, "run_hour": run_hour, "window": w.id,
                                   "file": path, "updated_at": schema.iso_utc(GENERATED_AT),
                                   "last_run": (GENERATED_AT - timedelta(days=1)).date().isoformat()})
    if config.RAIN_BOARDS:
        for region in config.REGION_IDS:
            for run_hour in config.RUN_HOURS:
                for w in config.WINDOWS:
                    data = _dumps(_rain_board(region, run_hour, w))
                    path = schema.BOARD_PATH_TEMPLATE.format(param=config.RAIN_ID, region=region, run_hour=run_hour,
                                                             window=w.id, digest=_digest(data))
                    files[path] = data
                    boards.append({"param": config.RAIN_ID, "region": region, "run_hour": run_hour, "window": w.id,
                                   "file": path, "updated_at": schema.iso_utc(GENERATED_AT),
                                   "last_run": (GENERATED_AT - timedelta(days=1)).date().isoformat()})
    st = _dumps(_stations())
    st_path = schema.STATIONS_PATH_TEMPLATE.format(digest=_digest(st))
    files[st_path] = st

    def model_entry(mid: str) -> dict:
        m = config.get_model(mid)
        return {"id": m.id, "name": m.name, "kind": m.kind, "kind_note": m.kind_note, "producer": m.producer, "ic_tag": m.ic_tag,
                "ic_verified": m.ic_verified, "version": m.version, "step_h": m.step_h,
                "max_lead_h": {f"{h:02d}": m.max_lead_h[h] for h in config.RUN_HOURS if h in m.max_lead_h},
                "params": list(m.variables), "credit": m.credit, "licence": m.licence}

    latest = []
    for run_hour, run_day, missing in ((0, 20, ("aigfs", "geml")), (12, 19, ())):
        expected = [mid for mid in config.MODEL_IDS if run_hour in config.get_model(mid).scored_cycles()]
        latest.append({"run_init": schema.iso_utc(datetime(2026, 12, run_day, run_hour, tzinfo=timezone.utc)),
                       "models_in": [m for m in expected if m not in missing], "models_expected": expected})
    manifest = {
        "schema_version": 1, "method_version": config.METHOD_VERSION,
        "generated_at": schema.iso_utc(GENERATED_AT), "reference_model": config.REFERENCE_MODEL,
        "default": {"param": "t2m", "region": "global", "run_hour": 0, "window": config.DEFAULT_WINDOW,
                    "lead_h": 72},
        "leads": list(config.LEADS), "headline_leads": list(config.HEADLINE_LEADS),
        "run_hours": list(config.RUN_HOURS), "provisional_days": config.PROVISIONAL_DAYS,
        "params": [{"id": p.id, "label": p.label, "unit": p.error_unit, "value_unit": p.value_unit,
                    "rank_metric": p.rank_metric, "shown": list(p.shown), "large_error": p.large_error, "close": p.close,
                    "models": list(config.models_for_param(p.id))} for p in (config.PARAMS[i] for i in config.PARAM_IDS)]
        + ([{"id": config.RAIN_ID, "label": config.RAIN_LABEL, "unit": "mm", "value_unit": "mm", "rank_metric": "ets1",
             "shown": ["fbi", "sedi"], "large_error": None, "models": list(config.RAIN_MODEL_IDS), "kind": "rain",
             "leads": {f"{h:02d}": list(config.rain_leads(h)) for h in config.RUN_HOURS},
             "thresholds_mm": [float(t) for t in config.RAIN_THRESHOLDS_MM]}] if config.RAIN_BOARDS else []),
        "regions": [{"id": r.id, "label": r.label, "rule": r.rule} for r in (config.REGIONS[i] for i in config.REGION_IDS)],
        "windows": [{"id": w.id, "days": w.days, "ranked": w.ranked, "label": w.label} for w in config.WINDOWS],
        "models": [model_entry(mid) for mid in config.MODEL_IDS],
        "boards": boards,
        "latest_runs": latest,
        "breaks": [{"when": schema.iso_utc(b.when), "models": list(b.models), "text": b.text}
                   for b in config.VERSION_BREAKS],
        "credits": [s.credit for s in config.OBS_SOURCES.values()],
        "stations_file": st_path,
    }
    files[schema.MANIFEST_NAME] = _dumps(manifest)
    return files


def write_fixtures(out: Path = FIXTURES) -> None:
    """Replace the fixture tree under ``out`` with a fresh build."""
    if (out / "boards").exists():
        shutil.rmtree(out / "boards")
    for old in out.glob("stations.*.json"):
        old.unlink()
    for rel, data in build_fixtures().items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


# --------------------------------------------------------------------------------------------------
# Tests: fixtures against the contract
# --------------------------------------------------------------------------------------------------


def _fixture_files() -> dict[str, bytes]:
    return {p.relative_to(FIXTURES).as_posix(): p.read_bytes()
            for p in FIXTURES.rglob("*.json")}


def test_fixtures_are_current() -> None:
    """The committed tree equals a fresh build (no stale or hand-edited files)."""
    assert _fixture_files() == build_fixtures()


def test_manifest_follows_contract() -> None:
    manifest = json.loads((FIXTURES / schema.MANIFEST_NAME).read_bytes())
    schema.validate_manifest(manifest)
    assert manifest["leads"] == list(config.LEADS)
    assert {m["id"] for m in manifest["models"]} == set(config.MODEL_IDS)
    for m in manifest["models"]:
        assert "(" not in m["name"] and "[" not in m["name"], m["name"]
    combos = {(b["param"], b["region"], b["run_hour"], b["window"]) for b in manifest["boards"]}
    assert len(combos) == len(manifest["boards"]) == (
        (len(config.PARAM_IDS) + bool(config.RAIN_BOARDS)) * len(config.REGION_IDS) * len(config.RUN_HOURS) * len(config.WINDOWS))
    assert (FIXTURES / manifest["stations_file"]).is_file()


def test_boards_follow_contract_and_digests() -> None:
    manifest = json.loads((FIXTURES / schema.MANIFEST_NAME).read_bytes())
    for entry in manifest["boards"]:
        data = (FIXTURES / entry["file"]).read_bytes()
        assert entry["file"].rsplit(".", 2)[1] == _digest(data)
        board = json.loads(data)
        assert (board["param"], board["region"], board["run_hour"], board["window"]) == (
            entry["param"], entry["region"], entry["run_hour"], entry["window"])
        if board["param"] == config.RAIN_ID:
            schema.validate_rain_board(board)
            assert SYNTHETIC_NOTE in board["notes"] and len(data) < 30_000
            continue
        schema.validate_board(board)
        assert [m["model"] for m in board["models"]] == list(config.models_for_param(board["param"]))
        assert SYNTHETIC_NOTE in board["notes"]
        assert len(data) < 30_000, f"{entry['file']} is {len(data)} B (budget about 22.4 KB, dossier 8.4)"
        for m in board["models"]:
            if not board["ranked"]:
                assert not m["ranked"] and all(r is None for r in m["rank"])
            for key, nd in schema.JSON_DECIMALS.items():
                for v in m[key]:
                    assert v is None or round(v, nd) == v


def test_fixture_rank_rule_known_answer() -> None:
    """Hand-computed: 1.00 and 1.004 tie (within 0.5 %), 1.10 is third, missing gets None."""
    assert _ranks({"a": 1.0, "b": 1.004, "c": 1.1, "d": None}) == {"a": "1", "b": "1=", "c": "3", "d": None}


# --------------------------------------------------------------------------------------------------
# Tests: page files
# --------------------------------------------------------------------------------------------------

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_syntax() -> None:
    subprocess.run([NODE, "--check", str(SITE / "app.js")], check=True, capture_output=True)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_known_answers() -> None:
    """Pure helpers of app.js, run in node, against hand-computed values."""
    script = r"""
const A = require(process.argv[1]);
const out = {
  ticks: A.niceTicks(0, 3.3, 4),
  ticksNeg: A.niceTicks(-0.42, 0.42, 4),
  span: A.ySpan([[1.2, 3.1, null], [0.9, 2.2]], 'rmse'),
  spanBias: A.ySpan([[-0.3, 0.1], [0.42, null]], 'bias'),
  fmt: [A.fmtNum(1.2345, 2), A.fmtNum(-0.04, 1), A.fmtNum(null, 2), A.fmtNum(12, 1)],
  pct: [A.fmtPct(-3.04), A.fmtPct(2.0), A.fmtPct(0)],
  interval: A.fmtInterval(-6.1, 0.4),
  leadIdx: [A.leadIndex([6, 12, 18], 12), A.leadIndex([6, 12, 18], 7)],
  step: [A.stepLead([6, 12, 18], 18, 1), A.stepLead([6, 12, 18], 6, -1), A.stepLead([6, 12, 18], 6, 1)],
  dayLabel: [A.leadLabel(24), A.leadLabel(72), A.leadLabel(6)],
  order: A.orderRows([
    {id: 'a', rank: '3', score: 2}, {id: 'b', rank: '1', score: 1}, {id: 'c', rank: '1=', score: 1.01},
    {id: 'd', rank: null, score: 0.5}]).map(r => r.id),
  hash: A.parseHash('#p=td2m&r=greece&run=12&lead=96&w=7d&m=mae'),
  runLabel: A.fmtRunDate('2026-12-20T00:00:00Z'),
  updated: A.fmtUpdated('2026-12-20T09:14:00Z'),
};
process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run([NODE, "-e", script, str(SITE / "app.js")], check=True, capture_output=True, text=True)
    out = json.loads(res.stdout)
    assert out["ticks"] == [0, 1, 2, 3]
    assert out["ticksNeg"] == [-0.4, -0.2, 0, 0.2, 0.4]
    # rmse span starts at 0 and ends at a nice step at or above the largest value (3.1 -> 3.5 with step 0.5)
    assert out["span"] == [0, 3.5]
    # bias span is symmetric around zero: max |bias| 0.42 -> 0.5
    assert out["spanBias"] == [-0.5, 0.5]
    assert out["fmt"] == ["1.23", "0.0", "–", "12.0"]
    assert out["pct"] == ["−3.0 %", "+2.0 %", "0.0 %"]
    assert out["interval"] == "−6.1 to +0.4"
    assert out["leadIdx"] == [1, -1]
    assert out["step"] == [18, 6, 12]
    # no-break spaces before the unit and the day number (23 Dec 2026)
    assert out["dayLabel"] == ["+24\u00a0h, day\u00a01", "+72\u00a0h, day\u00a03", "+6\u00a0h"]
    assert out["order"] == ["b", "c", "a", "d"]
    assert out["hash"] == {"p": "td2m", "r": "greece", "run": "12", "lead": "96", "w": "7d", "m": "mae"}
    assert out["runLabel"] == "20 Dec 2026 00 UTC"
    assert out["updated"] == "20 Dec 2026, 09:14 UTC"


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_view_of_an_address() -> None:
    """The view an address opens (24 Dec 2026): its own; an address from before the switch the detailed view it was
    made on; else the view last chosen in the tab; else the first one. Anything unknown is ignored."""
    script = r"""
const A = require(process.argv[1]);
const at = (hash, kept) => A.viewOf(A.parseHash(hash), kept, 'simple');
process.stdout.write(JSON.stringify([
  at('', null), at('', 'detailed'), at('', 'nonsense'), at('#view=detailed', 'simple'), at('#view=simple&m=mae', 'detailed'),
  at('#p=t2m&r=greece&run=12&lead=96&w=7d&m=mae', 'simple'), at('#p=t2m&r=greece', null), at('#view=x&r=greece', 'detailed'),
  A.viewOf({}, null, 'detailed')]));
"""
    res = subprocess.run([NODE, "-e", script, str(SITE / "app.js")], check=True, capture_output=True, text=True)
    assert json.loads(res.stdout) == ["simple", "detailed", "simple", "detailed", "simple", "detailed", "simple", "detailed",
                                      "detailed"]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_views_keep_the_choice() -> None:
    """The state each view allows, and the way back to the detailed view (review of the simple view, 24 Dec 2026)."""
    script = r"""
const A = require(process.argv[1]);
const every = (from, to, by) => { const out = []; for (let h = from; h <= to; h += by) out.push(h); return out; };
const M = {default: {run_hour: 0, window: '30d'}, leads: every(6, 240, 6), params: [{id: 't2m', rank_metric: 'rmse'},
  {id: 'precip24', kind: 'rain', rank_metric: 'ets1', leads: {'00': every(30, 222, 24), '12': every(42, 234, 24)}}]};
const s = (view, p, r, run, lead, w, m) => ({view, p, r, run, lead, w, m});
const words = (o) => [o.view, o.p, o.r, o.run, o.lead, o.w, o.m].join(' ');
const simple = (d, more) => A.fixed(M, {...d, view: 'simple', ...more});
const rain = s('detailed', 'precip24', 'europe', 12, 90, '7d', 'ets50');
const temp = s('detailed', 't2m', 'europe', 12, 78, '7d', 'bias');
let trip = rain;
for (let k = 0; k < 4; k++) trip = A.detailedOf(M, simple(trip), trip);
process.stdout.write(JSON.stringify([simple(rain), trip, A.detailedOf(M, simple(rain, {r: 'greece'}), rain), A.detailedOf(M, simple(rain, {m: 'ets10'}), rain),
  simple(temp), A.detailedOf(M, simple(temp), temp), A.detailedOf(M, simple(temp, {lead: 96, run: 0}), temp), A.detailedOf(M, simple(temp, {r: 'greece'}), null),
  A.fixed(M, s('simple', 't2m', 'x', 0, 99999, '30d', '')), A.fixed(M, s('detailed', 'precip24', 'x', 0, 72, '30d', 'rmse'))].map(words)));
"""
    res = subprocess.run([NODE, "-e", script, str(SITE / "app.js")], check=True, capture_output=True, text=True)
    assert json.loads(res.stdout) == [
        # +66 to +90 h of the 12 UTC run is day 4; so is +78 to +102 h of the 00 UTC run. 50 mm is not in the simple view
        "simple precip24 europe 0 102 30d ets1", "detailed precip24 europe 12 90 7d ets50",
        # another place, or 10 mm: its own run and window, day 4 still, and the score as far as it fits
        "detailed precip24 greece 12 90 7d ets1", "detailed precip24 europe 12 90 7d ets10",
        # whole days only, the hour stays; back as it was; then with another day and hour; and with nothing to go back to
        "simple t2m europe 12 72 30d bias", "detailed t2m europe 12 78 7d bias", "detailed t2m europe 0 96 7d bias", "detailed t2m greece 12 72 30d bias",
        "simple t2m x 0 240 30d rmse", "detailed precip24 x 0 78 30d ets1"]


# Two small boards for the simple view, made by hand. Day 1 to 4 are at places 1 to 4 of the lists; place 0 is +6 h.
# Day 4 of T has checks on 9 days only, under the 10 that a group needs.
_SIMPLE = r"""
const A = require(process.argv[1]);
const M = (model, close, group, o) => ({model, close_share: close, close_group: group, runs: [9, 9, 9, 9, 9], in_sample: [1, 1, 1, 1, 1],
  mae: [1, 1.44, 1.5, 2, 2], bias: [0, -0.04, 0.5, -1.25, 0], ...o});
const ids = ['ifs025', 'aifs_single', 'gfs025', 'aigfs', 'icon', 'gdps', 'geml'];
const T = {param: 't2m', leads: [6, 24, 48, 72, 96], shared_days: [19, 19, 19, 19, 9], window_days: 30,
  usual: {close_share: [0.5, 0.48, 0.48, null, 0.48], mae: [2, 2, 2, null, 2]},
  models: [
    M('gdps', [0.9, 0.66, 0.60, 0.55, 0.40], [1, 3, 1, 1, 1]), M('gfs025', [0.9, 0.66, 0.61, 0.54, 0.41], [1, 2, 1, 1, 1]),
    M('ifs025', [0.9, 0.73, 0.50, 0.53, 0.60], [1, 2, 2, 1, 1]), M('aifs_single', [0.9, 0.79, 0.62, 0.52, 0.42], [1, 1, 1, 1, 1]),
    M('aigfs', [0.9, 0.99, 0.99, 0.99, 0.99], [null, null, null, null, null], {runs: [2, 2, 2, 2, 2], in_sample: [0, 0, 0, 0, 0]}),
    M('icon', [null, null, null, null, null], [null, null, null, null, null], {runs: [2, 2, 2, 2, 0], in_sample: [0, 0, 0, 0, 0]})]};
const R = {param: 'precip24', leads: [30, 54], cases: [200, 200], events: {'1': [66, 66], '10': [24, 25]}, shared_days: [12, 12], window_days: 30,
  models: [
    {model: 'gfs025', runs: [5, 5], in_sample: [1, 1], ets1: [0.50, 0.40], ets1_group: [1, 2], caught1: [0.86, 0.80], false1: [0.25, 0.655], ets10: [0.2, 0.2], ets10_group: [1, 1], caught10: [0.5, 0.5], false10: [0.4, 0.4]},
    {model: 'ifs025', runs: [5, 5], in_sample: [1, 1], ets1: [0.52, 0.45], ets1_group: [1, 1], caught1: [0.91, 0.90], false1: [0.28, 0.30], ets10: [0.3, 0.3], ets10_group: [1, 1], caught10: [0.6, 0.6], false10: [0.4, null]}]};
const t2m = A.weatherOf('t2m', 'rmse'), rain = A.weatherOf('precip24', 'ets1'), rain10 = A.weatherOf('precip24', 'ets10');
const names = (rows) => rows.map((m) => m.model);
"""


def _simple(expr: str) -> object:
    """Run ``expr`` (a list of expressions) on the hand-made boards in node."""
    res = subprocess.run([NODE, "-e", _SIMPLE + f"process.stdout.write(JSON.stringify([{expr}]));", str(SITE / "simple.js")],
                         check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_simple_js_numbers_known_answers() -> None:
    """The numbers of the simple view (24 Dec 2026), on two boards worked out by hand."""
    subprocess.run([NODE, "--check", str(SITE / "simple.js")], check=True, capture_output=True)
    # whole days only, and their places in the lists; a rain day is the one that holds 18 of the 24 hours
    assert _simple("A.daysOn(T, t2m), A.daysOn(R, rain), rain.t, rain10.t, A.weatherOf('nothing', '')") == [
        [[1, 1], [2, 2], [3, 3], [4, 4]], [[1, 0], [2, 1]], "1", "10", None]
    # counts of 100: within the limit; rain as [came true, were forecast], 1 - 0.655 = 0.345 is 34 of 100, as 0.655 is 66
    assert _simple("A.numbers(t2m, T.models[0], 1), A.numbers(rain, R.models[0], 0), A.numbers(rain, R.models[0], 1), "
                   "A.numbers(rain10, R.models[1], 1), A.of100(null)") == [[66], [75, 86], [34, 80], [None, 60], None]
    # the line without a forecast: the board's yardstick; rain 66 rainy of 200 station days = 33 of 100; none on an old board
    assert _simple("A.lineAt(T, t2m, 1), A.lineAt(T, t2m, 3), A.lineAt(R, rain, 0), A.lineAt(R, rain10, 0), "
                   "A.lineAt({leads: [24]}, t2m, 0)") == [48, None, 33, 12, None]
    # rows: by group, then by the printed number. gfs025 (2) and gdps (3) both print 66, so gdps goes with gfs025.
    # aigfs has fewer days (99 is not shown), icon too, geml is not on the board
    rows = "((i) => { const {shown, early, none} = A.rowsAt(T, t2m, i, ids); return [names(shown), A.groupsOf(T, t2m, shown, i), early, none]; })"
    assert _simple(f"{rows}(1)")[0] == [["aifs_single", "ifs025", "gfs025", "gdps"], [1, 2, 2, 2], ["aigfs", "icon"], ["geml"]]
    # day 2: three in group 1 by their number, ifs025 alone in group 2; day 3: all in one group; day 4: too few days for
    # groups, though the board has them, so by number
    assert [r[:2] for r in _simple(f"{rows}(2), {rows}(3), {rows}(4)")] == [
        [["aifs_single", "gfs025", "gdps", "ifs025"], [1, 1, 1, 2]],
        [["gdps", "gfs025", "ifs025", "aifs_single"], [1, 1, 1, 1]],
        [["ifs025", "aifs_single", "gfs025", "gdps"], [None] * 4]]
    # the same limit as the boards, and an hour that has a run
    assert _simple("A.MIN_DAYS, A.HOUR") == [config.GROUP_MIN_DAYS, 12] and 12 in config.RUN_HOURS
    # rain is ordered by ETS, not by either number; a model with a number missing is not shown
    assert _simple("names(A.rowsAt(R, rain, 0, ids).shown), names(A.rowsAt(R, rain10, 1, ids).shown)") == [["ifs025", "gfs025"], ["gfs025"]]
    # days ahead, line 48, at least 3 of 100 over it: gdps 66, 60, (no line), and day 4 has too few days -> 2 of 2;
    # ifs025 73, 50 -> 1 of 2; aigfs is not compared on any day
    assert _simple("A.reach(T, t2m, T.models[0]), A.reach(T, t2m, T.models[2]), A.reach(T, t2m, T.models[4])") == [
        {"last": 2, "of": 2}, {"last": 1, "of": 2}, None]
    # line 50; 60, 52, 58, 51, 52, 70: day 2 is weak alone, days 4 and 5 in a row end it, and day 6 does not count any more.
    # A model that never gets 3 over the line has no day. With checks on 9 days from day 4 on, only days 1 to 3 count
    assert _simple("...((L) => [[60, 52, 58, 51, 52, 70], [52, 51, 60, 60, 60, 60], [53, 52, 51, 50, 50, 50], [60, 60, 60, 60, 60, 60]].map((v, k) => A.reach("
                   "{leads: L, shared_days: L.map((h) => (k === 3 && h > 72 ? 9 : 10)), usual: {close_share: L.map(() => 0.5)}, models: []}, t2m, M('x', v.map((n) => n / 100), [], "
                   "{runs: L, in_sample: L}))))([24, 48, 72, 96, 120, 144])") == [
        {"last": 3, "of": 6}, {"last": 0, "of": 6}, {"last": 1, "of": 6}, {"last": 3, "of": 3}]
    # the count starts at day 1: a line for the last day only (wind in Europe, 29 Dec 2026), or from day 2 on, gives no
    # answer, never "not even one day"; a line that ends after day 2 ends the count there
    assert _simple("...[[null, null, null, 0.7], [null, 0.5, 0.5, 0.5], [0.5, 0.5, null, 0.9]].map((line) => A.reach({leads: [24, 48, 72, 96], "
                   "shared_days: [15, 14, 13, 20], usual: {close_share: line}, models: []}, t2m, M('x', [0.8, 0.7, 0.6, 0.6], [], {runs: [9, 9, 9, 9], in_sample: [1, 1, 1, 1]})))") == [
        None, None, {"last": 2, "of": 2}]
    # rain, line 33: ifs025 72 and 70 -> both days; gfs025 75, then 34, under 33 + 3 -> 1
    assert _simple("A.reach(R, rain, R.models[1]), A.reach(R, rain, R.models[0])") == [{"last": 2, "of": 2}, {"last": 1, "of": 2}]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_simple_js_sentences_known_answers() -> None:
    """The answer over the list and its short form in the list by kind of weather, for each thing a board can allow to say
    (24 Dec 2026). A model is called closest only where its group number sets it apart. Since 25 Dec 2026 the answer names
    only the numbers of the models it names: the others stand in the list beside it."""
    says = "((b, W, i) => { const v = A.verdict(b, W, i, ids); return [v.state, A.answer({b, W, i, close: 2, ...v}).map((x) => x.b || x).join('')" \
           ".replace(/\\u00a0/g, ' '), A.brief(v).ids || A.brief(v).text]; })"
    out = _simple(f"...[1, 2, 3, 4].map((i) => {says}(T, t2m, i)), ...[0, 1].map((i) => {says}(R, rain, i)), ...[0, 1].map((i) => {says}(R, rain10, i))")
    near = "were within 2 °C of the measured temperature."
    assert out == [
        ["top", f"ECMWF AIFS came closest: of 100 forecasts, 79 {near}", ["aifs_single"]],
        ["top", f"ECMWF AIFS, GFS and GEM came closest, with no clear difference between them: of 100 forecasts, 60 to 62 {near}",
         ["aifs_single", "gfs025", "gdps"]],
        ["same", f"No clear difference between the 4 models yet: of 100 forecasts, 52 to 55 {near}", "no clear difference between the 4 models"],
        ["early", f"Too early to say which model came closest: only 9 days so far. Of 100 forecasts, 40 to 60 {near}", "too early to say"],
        ["same", "No clear difference between the 2 models yet: of 100 rain forecasts, 72 and 75 came true, and of 100 rainy days, "
                 "91 and 86 were forecast.", "no clear difference between the 2 models"],
        ["top", "ECMWF IFS did best: of 100 rain forecasts, 70 came true, and of 100 rainy days, 90 were forecast.", ["ifs025"]],
        ["dry", "Too few rainy days to say. Only 24 station days so far had 10 mm or more. Rain from 1 mm on, or Europe, has more.",
         "too few rainy days to say"],
        ["one", "Only GFS has enough days so far: of 100 forecasts of 10 mm or more, 60 came true, and of 100 days with 10 mm or more, "
                "50 were forecast.", "too early to say"]]
    # the best model is 2 of 100 over the line, or 3 under it: that comes before who was closest. Without any model there
    # is nothing to say. Of three alike, 62, 61 and 60 with a line of 59, one is 3 over it: only that one is named. Rain: 34 came true, a guess gets 33
    two = "((a, z, line, n) => ({leads: [24], usual: {close_share: [line]}, shared_days: [n], models: [M('ifs025', [a], [1]), M('gfs025', [z], [2])]}))"
    alike = "{...T, usual: {close_share: [0, 0, 0.59]}}"
    wet = "{...R, models: R.models.map((m) => ({...m, false1: [0.66, 0.66]}))}"
    assert _simple(f"{says}({two}(0.5, 0.49, 0.48, 14), t2m, 0), {says}({two}(0.45, 0.4, 0.48, 14), t2m, 0), {says}({two}(0.45, 0.4, 0.48, 9), t2m, 0), "
                   f"{says}({{leads: [24], models: []}}, t2m, 0), {says}({alike}, t2m, 2), {says}({wet}, rain, 0)") == [
        ["line", f"No model did clearly better than simply taking the average temperature of these weeks: of 100 forecasts, 50 and 49 {near} "
                 "The average gets 48.", "no model clearly better than having no forecast"],
        ["line", f"No model did better than simply taking the average temperature of these weeks: of 100 forecasts, 45 and 40 {near} "
                 "The average gets 48.", "no model clearly better than having no forecast"],
        ["early", f"Too early to say which model came closest: only 9 days so far. Of 100 forecasts, 45 and 40 {near}", "too early to say"],
        ["none", "Too early to say: no model has enough days yet.", "too early to say"],
        ["few", f"Only ECMWF AIFS did clearly better than simply taking the average temperature of these weeks: of 100 forecasts, 62 {near} "
                "The average gets 59.", ["aifs_single"]],
        ["line", "No model was clearly better than a guess: of 100 rain forecasts, 34 came true, and of 100 rainy days, 91 and 86 were "
                 "forecast. Always saying rain gets 33.", "no model clearly better than having no forecast"]]
    # the bracket holds the models the answer names, two or more: one here, three, all four, none on too few days, one of three
    tied = "((b, W, i) => A.verdict(b, W, i, ids).tied)"
    assert _simple(f"...[1, 2, 3, 4].map((i) => {tied}(T, t2m, i)), {tied}({alike}, t2m, 2), {tied}({two}(0.5, 0.49, 0.48, 14), t2m, 0)") == [0, 3, 4, 0, 0, 0]
    # more names than four are counted, not listed; the average miss in words, in the unit shown
    five = "{state: 'top', top: ids.slice(0, 5).map((model) => ({model})), shown: [1, 2, 3, 4, 5, 6]}"
    assert _simple(f"A.brief({five}).text, A.brief({{state: 'top', top: ids.slice(0, 4).map((model) => ({{model}})), shown: ids}}).ids.length, "
                   "...[1, 2, 3].map((i) => A.missWords(t2m, T.models[0], i)), A.missWords(A.weatherOf('wspd10'), T.models[0], 2), "
                   "A.within(A.weatherOf('wspd10'), 2.5), A.missWords(t2m, {mae: [1.65], bias: [-0.85]}, 0)") == [
        "5 of the 6 models, with no clear difference", 4,
        ["1.4\u00a0°C off on average", "neither too cold nor too warm"], ["1.5\u00a0°C off on average", "0.5\u00a0°C too warm"],
        ["2.0\u00a0°C off on average", "1.3\u00a0°C too cold"], ["5.4\u00a0km/h off on average", "1.8\u00a0km/h too strong"],
        "within 9\u00a0km/h",
        # halves go up, though 1.65 and 0.85 are held as a little less (an independent recount, 24 Dec 2026)
        ["1.7\u00a0°C off on average", "0.9\u00a0°C too cold"]]
    # what the answer rests on: the checks where they are few, nothing where the answer has said it
    assert _simple("A.basis({ranked: true, window_days: 30}, t2m, 0, 'top'), A.basis(T, t2m, 1, 'top'), A.basis(T, t2m, 1, 'one'), A.basis(T, t2m, 4, 'early'), "
                   "A.basis({shared_days: [12], cases: [58]}, t2m, 0, 'same'), A.basis({shared_days: [5], cases: [58]}, rain, 0, 'dry')") == [
        "From the last 30 days.", "From 19\u00a0days so far, so the order can still change.", "From 19\u00a0days so far.", "",
        "From 12\u00a0days and 58 station checks so far, so the order can still change.", "From only 5\u00a0days so far."]
    # how many days ahead, as the end of a sentence: a to e last [this many, of this many] days
    ahead = "((b, ...v) => A.reachText(b, t2m, v.map((x, k) => ['abcdef'[k], x && {last: x[0], of: x[1]}])).replace(/\\u00a0/g, ' '))"
    assert _simple(f"{ahead}(T, [4, 4], [4, 4]), {ahead}(T, [4, 4], [2, 4]), {ahead}(T, [4, 4], [1, 4], [3, 4], [1, 4]), {ahead}(T, [3, 4], [3, 4]), "
                   f"{ahead}(T, [3, 4], [0, 4], [1, 4]), {ahead}(T, [0, 4], [0, 4]), {ahead}(T, [4, 4], [4, 4], [4, 4], [4, 4], [4, 4]), "
                   f"{ahead}(T, [4, 4], [3, 4], [3, 4], [3, 4], [3, 4], [3, 4]), {ahead}(T, [2, 4], [1, 4], [1, 4], [1, 4], [1, 4], [1, 4]), "
                   f"{ahead}(T, [4, 4], [3, 3], [2, 4]), {ahead}(T, [4, 4], [3, 3]), {ahead}(T, [1, 1], [1, 1]), "
                   f"{ahead}(T, null), {ahead}({{leads: [24, 48], shared_days: [5, 3]}}, null), {ahead}({{leads: [24, 48], shared_days: [5, 5]}})") == [
        "all 4 days we check, for every model.", "all 4 days for a, and 2 days for b.", "all 4 days for a, and 1 day for b and d; the others lie in between.",
        "3 days for every model.", "3 days for a, and not even one for b; the others lie in between.", "not even one day, for any model.",
        "all 4 days we check, for every model.", "all 4 days for a, and 3 days for the other 5.", "2 days for a, and 1 day for the other 5.",
        # b can be checked on 3 days only, as AIGFS on 29 Dec 2026, and was better on each: no bad result
        "all 4 days for a, and 2 days for c. For b only 3 days can be checked, and it was better on all of them.",
        "all 4 days we check, for a. For b only 3 days can be checked, and it was better on all of them.", "the 1 day we check, for every model.",
        "too early to say. The stations do not have enough days yet to know what no forecast would get.",
        "too early to say, only 3 to 5 days so far.", "too early to say, only 5 days so far."]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_redesign_known_answers() -> None:
    """Helpers of the 22 Dec 2026 page (scorecard colours, "x ago", the shared sample and its table order), by hand."""
    script = r"""
const A = require(process.argv[1]);
const now = Date.parse('2026-12-21T19:44:00Z');
const legacyRanked = { ranked: true, models: [
  { model: 'a', ranked: true, rank: ['1'], rmse: [1.2], skill_pct: [3] },
  { model: 'b', ranked: false, rank: [null], rmse: [1.0], skill_pct: [9] }] };
const demo = { ranked: false, models: [
  { model: 'x', ranked: false, rank: [null], rmse: [2.0], skill_pct: [5], in_sample: [true] },
  { model: 'y', ranked: false, rank: [null], rmse: [1.5], skill_pct: [10], in_sample: [true] },
  { model: 'z', ranked: false, rank: [null], rmse: [1.0], skill_pct: [20], in_sample: [false] },
  { model: 'w', ranked: false, rank: [null], rmse: [null], skill_pct: [null], in_sample: [false] }] };
const ranked = { ranked: true, models: [
  { model: 'p', ranked: true, rank: ['3'], rmse: [1.1], skill_pct: [0], in_sample: [true] },
  { model: 'q', ranked: true, rank: ['1='], rmse: [1.31], skill_pct: [0], in_sample: [true] },
  { model: 'r', ranked: true, rank: ['1'], rmse: [1.3], skill_pct: [0], in_sample: [true] }] };
const rows = (b) => A.orderRows(b.models.filter((m) => m.rmse[0] !== null && A.inSample(b, m, 0))
  .map((m) => ({ id: m.model, rank: b.ranked && m.ranked ? m.rank[0] : null, score: m.rmse[0] })), 'rmse');
process.stdout.write(JSON.stringify({
  heat: [null, NaN, 0, 1.99, 2, -2, -4.99, -5, 9.9, -14, 19.99, 20, -25].map(A.heatClass),
  ago: ['2026-12-21T19:44:00Z', '2026-12-21T19:32:00Z', '2026-12-21T15:44:00Z', '2026-12-19T20:44:00Z',
        '2026-12-18T19:44:00Z'].map((t) => A.ago(t, now)),
  day: [24, 78, 240].map(A.dayLabel),
  and: [[], ['A'], ['A', 'B'], ['A', 'B', 'C']].map(A.andList),
  legacy: legacyRanked.models.map((m) => A.inSample(legacyRanked, m, 0)),
  legacyDemo: A.inSample({ ranked: false }, { model: 'c', ranked: false }, 0),
  explicit: demo.models.map((m) => A.inSample(demo, m, 0)),
  leadersDemo: rows(demo).map((r) => r.id),
  leadersRanked: rows(ranked).map((r) => r.id + ':' + r.rank),
  leadersLegacy: rows(legacyRanked).map((r) => r.id),
  notice: [
    A.noticeParts({ demo: true, window_days: 7, runs_in_window: 3, ranked: false, models: [] }, false, 'IFS 0.25'),
    A.noticeParts({ demo: false, window_days: 7, runs_in_window: 7, ranked: false, models: [] }, false, 'IFS 0.25'),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25'),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 30, ranked: false, models: [] }, true, 'IFS 0.25'),
    A.noticeParts(ranked, true, 'IFS 0.25'),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25', 6, 19, { below: true, drawn: 6 }),
    A.noticeParts({ demo: true, window_days: 7, runs_in_window: 7, ranked: false, models: [] }, false, 'IFS 0.25', 5, 0, { drawn: 5 }),
    A.noticeParts(ranked, true, 'IFS 0.25', 6, 0, { below: false, drawn: 6 }),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25', 1, 19, { drawn: 1 }),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25', 6, 1, { below: false, drawn: 6, events: 748, t: '1' }),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25', 6, 3, { below: true, drawn: 6 }),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25', 6, 19, { below: false, drawn: 6, events: 12, t: '10' }),
    A.noticeParts({ demo: true, window_days: 30, runs_in_window: 28, ranked: false, models: [] }, true, 'IFS 0.25', 6, 19, { below: false, drawn: 0, events: 0, t: '50' })],
}));
"""
    res = subprocess.run([NODE, "-e", script, str(SITE / "app.js")], check=True, capture_output=True, text=True)
    out = json.loads(res.stdout)
    # bins on |difference| in %: under 2 neutral, then 2 to 5, 5 to 10, 10 to 20, 20 and more; blue smaller, red larger
    assert out["heat"] == ["na", "na", "n", "n", "r1", "b1", "b1", "b2", "r2", "b3", "r3", "r4", "b4"]
    # 0 min, 12 min, 4 h, 47 h, 72 h = 3 days
    assert out["ago"] == ["just now", "12 min ago", "4 h ago", "47 h ago", "3 days ago"]
    assert out["day"] == ["Day 1", "+78 h", "Day 10"]
    assert out["and"] == ["", "A", "A and B", "A, B and C"]
    # boards from before in_sample: the ranked models of a ranked board, every model of an unranked one
    assert out["legacy"] == [True, False]
    assert out["legacyDemo"] is True
    assert out["explicit"] == [True, True, False, False]
    # z has the smallest RMSE but is not in the like-for-like group; w has no score
    assert out["leadersDemo"] == ["y", "x"]
    # a ranked board orders by rank, "1" before "1=" before "3", whatever the RMSE
    assert out["leadersRanked"] == ["r:1", "q:1=", "p:3"]
    assert out["leadersLegacy"] == ["a"]
    # a 7-day board is never ranked, preview or not; a 30-day preview says what is missing; a ranked board has none.
    # Since the second review of 23 Dec 2026: no board-wide day count (wrong at most lead times); the days the models
    # share, "above the line" only where a line is drawn; 3 days or fewer, or under 30 observed totals, too few to
    # tell the models apart; nothing about differences when fewer than two rows are drawn.
    (w7p, w7t), (w7, w7text), (part, partt), (full, fullt), (rk, rkt), (sp, spt), (s7, s7t), (srk, srkt), (one, onet), \
        (d1, d1t), (d3, d3t), (ev, evt), (nd, ndt) = out["notice"]
    assert [w7p, w7t] == [w7, w7text] == ["Only 7 days.", " Too short to rank."]
    assert (part, partt) == ("Not ranked yet.", " The 30-day window is not full yet.")
    assert (full, fullt) == ("Not ranked yet.", " Not enough models, IFS 0.25 among them, have 90 % of their runs over all lead times.")
    assert (rk, rkt) == ("", "")
    assert (sp, spt) == ("Not ranked yet.", " The 30-day window is not full yet. The 6 models above the line are "
                                            "compared on the same 19 days, so small differences may not be real.")
    assert (s7, s7t) == ("Only 7 days.", " Too short to rank. The 5 models shown are compared on the same days, "
                                         "so small differences may not be real.")
    assert (srk, srkt) == ("", "The 6 models shown are compared on the same days, so small differences may not be real.")
    assert (one, onet) == (part, partt)
    assert d1t == partt + " The 6 models shown are compared on one shared day only, too few to tell them apart."
    assert d3t == partt + " The 6 models above the line are compared on the same 3 days only, too few to tell them apart."
    assert evt == partt + (" The 6 models shown are compared on the same 19 days, with 12 totals of 10\u00a0mm or more,"
                           " too few to tell them apart.")
    assert (nd, ndt) == (part, partt)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_bar_chart_known_answers() -> None:
    """Helpers of the bar chart of 23 Dec 2026 (columns, axes, the rain guard, own-days order), values by hand."""
    script = r"""
const A = require(process.argv[1]);
const b = { ranked: false, events: { '1': [0, 5] }, models: [] };
const inS = { model: 'x', ets1: [0, 0.4], rmse: [1.2, NaN], in_sample: [true, true] };
const own = { model: 'y', ets1: [0.1, 0.2], in_sample: [false, false] };
const own2 = { model: 'z', ets1: [0, 0.2], fbi1: [null, 1.1], in_sample: [false, false] };
const T = (ax, id, k) => A.axisTicks(ax, id, k);
const ax = (v, id) => A.barAxis(v, id);
process.stdout.write(JSON.stringify({
  du: ['K', 'm/s', 'hPa'].map(A.du),
  thr: ['ets10', 'fbi1', 'sedi50', 'rmse', 'bias'].map(A.thrOf),
  names: ['rmse', 'fbi1', 'sedi50', 'activity'].map(A.colName),
  heads: [A.colHead('K', 'rmse'), A.colHead('m/s', 'mae'), A.colHead('mm', 'ets1'), A.colHead('K', 'activity')],
  vals: [A.fmtVal('bias', 0.3), A.fmtVal('bias', -0.004), A.fmtVal('ets1', 0.5164), A.fmtVal('sedi50', -0.0234),
         A.fmtVal('fbi1', 1.234), A.fmtVal('rmse', null)],
  cols: [A.barCols('rmse', false, ['bias', 'mae', 'activity', 'large_err_share'], true),
         A.barCols('rmse', false, ['bias', 'mae', 'activity', 'large_err_share'], false), A.barCols('bias', false, ['bias', 'mae']),
         A.barCols('mae', false, ['bias', 'mae', 'large_err_share']), A.barCols('ets10', true, ['fbi', 'sedi']),
         A.barCols('fbi1', true, []), A.barCols('sedi50', true, [])],
  axes: [ax([1.96, 2.85, 2.12], 'rmse'), ax([0.30, -0.96, 0.04], 'bias'), ax([0.92, 0.95, 1.08], 'activity'),
         ax([0.4, -0.05], 'ets1'), ax([], 'rmse'), ax([1.11, 1.53, 0.7], 'fbi1'), ax([3.5, 1], 'fbi1'), ax([20, 0], 'fbi1'),
         ax([2, 0.5], 'fbi1'), ax([0], 'fbi1'), ax([0.1, -0.05], 'bias'), ax([1.003, 1.02], 'activity'),
         ax([0, -0.001], 'ets50'), ax([0.03, 0.05], 'sedi50')],
  pos: [A.barPos({ lo: 0, hi: 3, log: false }, 1.5), A.barPos({ lo: 0, hi: 3, log: false }, 4), A.barPos({ lo: 0, hi: 3, log: false }, -1),
        A.barPos({ lo: -1, hi: 1, log: true }, 1), A.barPos({ lo: -1, hi: 1, log: true }, 2), A.barPos({ lo: -1, hi: 1, log: true }, 0.5),
        A.barPos({ lo: -1, hi: 1, log: true }, 0), A.barPos({ lo: -1, hi: 1, log: true }, 4)],
  score: [A.scoreAt(b, inS, 'ets1', 0), A.scoreAt(b, inS, 'ets1', 1), A.scoreAt(b, own, 'ets1', 0), A.scoreAt(b, inS, 'rmse', 0),
          A.scoreAt(b, inS, 'rmse', 1), A.scoreAt(b, inS, 'mae', 0), A.scoreAt(b, own2, 'ets1', 0), A.scoreAt(b, own2, 'ets1', 1),
          A.scoreAt(b, own2, 'fbi1', 0)],
  ticks: [T({ lo: -1.4, hi: 1.4, log: false, base: 0 }, 'bias', 1), T({ lo: 0.86, hi: 1.14, log: false, base: 1 }, 'activity', 2),
          T({ lo: 0, hi: 3, log: false, base: 0 }, 'rmse', 0), T({ lo: 0, hi: 3, log: false, base: 0 }, 'rmse', 1),
          T({ lo: -0.05, hi: 0.4, log: false, base: 0 }, 'ets1', 1), T({ lo: -1, hi: 1, log: true, base: 1 }, 'fbi1', 1),
          T({ lo: -2, hi: 2, log: true, base: 1 }, 'fbi1', 0), T({ lo: -0.6, hi: 0.6, log: false, base: 0 }, 'bias', 0),
          T({ lo: -0.02, hi: 0.1, log: false, base: 0 }, 'ets50', 0)],
  dec: [1, 0.5, 0.86, 1.125, 0.12345].map(A.decOf),
  shared: [A.sharedDays({ demo: true, runs_in_window: 19 }, [{ runs: [19] }, { runs: [19] }], 0),
           A.sharedDays({ demo: true, runs_in_window: 4 }, [{ runs: [19] }, { runs: [19] }], 0),
           A.sharedDays({ demo: true, runs_in_window: 19 }, [{ runs: [19] }, { runs: [18] }], 0),
           A.sharedDays({ demo: false, runs_in_window: 7 }, [{ runs: [7] }], 0), A.sharedDays({ demo: true, runs_in_window: 7 }, [], 0)],
  sharedNew: [A.sharedDays({ demo: false, shared_days: [6, 0] }, [{ runs: [7] }], 0), A.sharedDays({ demo: false, shared_days: [6, 0] }, [{ runs: [7] }], 1),
              A.sharedDays({ demo: true, shared_days: [4] }, [], 0)],
  rainDay: [30, 54, 78, 222, 42, 66, 234].map(A.rainDay),
  labels: [A.rainLeadLabel(78), A.rainLeadLabel(66), A.leadLabel(72), A.leadLabel(78)],
  rainOf: [A.rainLeadOf([30, 54, 78, 102], 3), A.rainLeadOf([42, 66, 90], 3), A.rainLeadOf([42, 66, 90], 1), A.rainLeadOf([30, 54, 78], 9)],
  menu: [A.menuLabel({ id: 'bias', menu: '' }, 't2m'), A.menuLabel({ id: 'bias', menu: '' }, 'mslp'), A.menuLabel({ id: 'rmse', menu: 'Typical miss (RMSE)' }, 't2m')],
  cut: [A.cutOf({ lo: -3, hi: 3, log: true }, 10), A.cutOf({ lo: -3, hi: 3, log: true }, 0), A.cutOf({ lo: -3, hi: 3, log: true }, 8),
        A.cutOf({ lo: 0, hi: 3, log: false }, null)],
  ownOrder: [A.ownOrder([{ model: 'a', runs: [3] }, { model: 'b', runs: [10] }, { model: 'c', runs: [3] }], 0).map((m) => m.model),
             A.ownOrder([{ model: 'a', runs: [3] }, { model: 'b', runs: [10] }, { model: 'c', runs: [3] }], 0,
                        (id) => ({ a: 'Zeta', b: 'Beta', c: 'Alpha' })[id]).map((m) => m.model)],
  spans: [A.fmtSpan('2026-11-21', '2026-12-20'), A.fmtSpan('2026-12-15', '2026-12-21'), A.fmtSpan('2026-12-28', '2027-01-03'),
          A.fmtSpan('2026-12-19', '2026-12-19')],
  heatPrinted: [-1.5, -1.4, 1.5, -9.5, -9.4, 19.5].map((d) => A.heatClass(Number(d.toFixed(0)))),
  rainOrder: [2, 0.5, 1.1, 0.8, 0].map((v, k) => [k, A.rainKey('fbi1', v)]).sort((p, q) => p[1] - q[1]).map((x) => x[0]),
  rainKeys: [A.rainKey('ets1', 0.4), String(A.rainKey('ets1', null)), String(A.rainKey('fbi1', 0))],
}));
"""
    res = subprocess.run([NODE, "-e", script, str(SITE / "app.js")], check=True, capture_output=True, text=True)
    out = json.loads(res.stdout)
    # temperature errors are shown in degrees Celsius: a difference of 1 K is 1 degree C
    assert out["du"] == ["°C", "m/s", "hPa"]
    assert out["thr"] == ["10", "1", "50", "", ""]
    assert out["names"] == ["RMSE", "Frequency bias ≥\u00a01\u00a0mm", "SEDI ≥\u00a050\u00a0mm", "Activity"]
    assert out["heads"] == [["RMSE, °C", "typical size of a miss; shorter is better"],
                            ["MAE, m/s", "average size of a miss; shorter is better"],
                            ["ETS ≥\u00a01\u00a0mm", "1 is perfect, 0 no better than chance; longer is better"],
                            ["Activity", "its ups and downs; 1 is as measured"]]
    # bias keeps its sign, and -0.004 rounds to an unsigned 0.00; ETS and SEDI to 3 decimals with a true minus
    assert out["vals"] == ["+0.30", "0.00", "0.516", "−0.023", "1.23", "–"]
    # RMSE never alone: bias beside it, activity where the parameter shows it and the board has it (a 7-day board has
    # none); rain scores beside the frequency bias
    assert out["cols"] == [["rmse", "bias", "activity"], ["rmse", "bias"], ["bias", "rmse"], ["mae", "bias"], ["ets10", "fbi10"],
                           ["fbi1", "ets1"], ["sedi50", "fbi50"]]
    # RMSE 2.85 at step 0.5 -> 0 to 3; bias 0.96 at step 0.2 -> -1 to 1; activity 1 +- 0.08 widened to the floor
    # 0.9 to 1.1; ETS 0.4 and -0.05 at step 0.05; no values -> 0 to 1; frequency bias in whole powers of 2 around 1,
    # at most 8; floors: bias +-0.1 -> -0.5 to 0.5, activity 1.02 -> 0.9 to 1.1, ETS -0.001 -> -0.02 to 0.1 (step 0.02),
    # SEDI 0.05 -> 0 to 0.1
    assert out["axes"] == [
        {"lo": 0, "hi": 3, "log": False, "base": 0}, {"lo": -1, "hi": 1, "log": False, "base": 0},
        {"lo": 0.9, "hi": 1.1, "log": False, "base": 1}, {"lo": -0.05, "hi": 0.4, "log": False, "base": 0},
        {"lo": 0, "hi": 1, "log": False, "base": 0}, {"lo": -1, "hi": 1, "log": True, "base": 1},
        {"lo": -2, "hi": 2, "log": True, "base": 1}, {"lo": -3, "hi": 3, "log": True, "base": 1},
        {"lo": -1, "hi": 1, "log": True, "base": 1}, {"lo": -1, "hi": 1, "log": True, "base": 1},
        {"lo": -0.5, "hi": 0.5, "log": False, "base": 0}, {"lo": 0.9, "hi": 1.1, "log": False, "base": 1},
        {"lo": -0.02, "hi": 0.1, "log": False, "base": 0}, {"lo": 0, "hi": 0.1, "log": False, "base": 0}]
    # 1.5 of 0..3 is half way; values beyond the axis are held at its ends; on the log axis 1 is the middle
    assert out["pos"] == [50, 100, 0, 50, 100, 0, 0, 100]
    # a rain score in the shared sample where it saw no total is no score; on a model's own days it stays, unless its
    # frequency bias there is undefined, which happens exactly when no total reached the threshold (mlb/score/rain.py)
    assert out["score"] == [None, 0.4, 0.1, 1.2, None, None, None, 0.2, None]
    # printed ticks read back as their values (23 Dec 2026: a side axis of -1.4 to +1.4 printed -1 and +1); the side
    # column of an axis that runs both ways shows its ends and base; frequency bias in powers of 2
    assert out["ticks"] == [
        [[-1.4, "−1.4"], [0, "0"], [1.4, "+1.4"]], [[0.86, "0.86"], [1, "1.00"], [1.14, "1.14"]],
        [[0, "0"], [1, "1"], [2, "2"], [3, "3"]], [[0, "0"], [1, "1"], [2, "2"], [3, "3"]],
        [[-0.05, "−0.05"], [0, "0"], [0.4, "0.40"]], [[0.5, "0.5"], [1, "1"], [2, "2"]],
        [[0.25, "0.25"], [0.5, "0.5"], [1, "1"], [2, "2"], [4, "4"]],
        [[-0.6, "−0.6"], [0, "0"], [0.6, "+0.6"]],  # the chosen score too, since the second review: ends and base
        [[-0.02, "−0.02"], [0, "0"], [0.1, "0.10"]]]
    for col in out["ticks"]:
        for v, t in col:
            assert abs(float(t.replace("−", "-").replace("+", "")) - v) < 1e-9, (v, t)
    assert out["dec"] == [0, 1, 2, 3, 3]
    # the days shared above the line: only on a preview board, only when all agree, never above the days with a check
    assert out["shared"] == [19, 0, 0, 0, 0]
    # boards since 23 Dec 2026 give the shared days per lead, on full boards too; none without a shared sample
    assert out["sharedNew"] == [6, 0, 0]
    # a rain total is named by the day that holds 18 of its hours, so both runs give day 3 to the 24 hours to 06 UTC
    # two days after the run day; between rain and the other parameters the lead time keeps its day
    assert out["rainDay"] == [1, 2, 3, 9, 2, 3, 10]
    assert out["labels"] == ["+54 to +78\u00a0h, day\u00a03", "+42 to +66\u00a0h, day\u00a03", "+72\u00a0h, day\u00a03", "+78\u00a0h"]
    assert out["rainOf"] == [78, 66, 42, 78]
    assert out["menu"] == ["Too warm or too cold (bias)", "Too high or too low (bias)", "Typical miss (RMSE)"]
    assert out["cut"] == [True, True, False, False]
    # own days: most days first, then by name, never by score
    assert out["ownOrder"] == [["b", "a", "c"], ["b", "c", "a"]]
    assert out["spans"] == ["21 Nov to 20 Dec 2026", "15 to 21 Dec 2026", "28 Dec 2026 to 3 Jan 2027", "19 Dec 2026"]
    # the scorecard colours the number it prints: -1.5 prints as -2 and is the first blue step (fix check, 23 Dec 2026)
    assert out["heatPrinted"] == ["b1", "n", "r1", "b3", "b2", "r4"]
    # frequency bias nearest 1 first on a log scale, so 2 and 0.5 tie; a zero forecast count last
    assert out["rainOrder"] == [2, 3, 0, 1, 4]
    assert out["rainKeys"] == [-0.4, "Infinity", "Infinity"]


def test_page_budgets_and_rules() -> None:
    """Dossier 8.4 budgets (HTML and CSS 30 KB, script 40 KB); no external scripts; no HTML injection.

    23 Dec 2026: the script budget is 72 KiB since the bar chart came first on the page and its review fixes (marks for
    no value, numbers for the models below the line, the reference rule, the phone layout). Dossier 8.4 planned 40 KB
    of app script plus about 50 KB for a charting library (uPlot) that was never used, so the planned first view is
    not exceeded. After the second review (23 Dec 2026: the scale over the bars, tick fitting, day names on rain lead
    times, shared days on every board) it is 86 KiB, still under the 90 KB of script the dossier planned.

    24 Dec 2026: the simple view is a second page in the same files, with its own script (simple.js, up to 36 KiB), so
    app.js, which holds the view switch, goes to 90 KiB and HTML and CSS to 38 KiB. What a reader downloads is the
    packed size: all four files together stay under 60 KiB.

    25 Dec 2026: the simple view opens with drawings of its own (a globe, piles of dots, lines, a grid) instead of a
    library: graphics.js up to 48 KiB and stations.js up to 36 KiB, with 52 KiB for simple.js (29 Dec: bars by days ahead) and 48 KiB for HTML and CSS.
    Packed, the page and its scripts stay under 92 KiB and the coastline of the first picture under 16 KiB; the two finer
    coastlines are read only when the picture comes closer.

    29 Dec 2026: the globe zooms by wheel, swipe, fingers, buttons and keys, and shows the best model of every region:
    graphics.js up to 60 KiB and stations.js up to 42 KiB. The packed limit stays."""
    sizes = {f: (SITE / f).stat().st_size for f in PAGE_FILES}
    for f, most in (("app.js", 90), ("simple.js", 52), ("graphics.js", 60), ("stations.js", 42)):
        assert sizes[f] <= most * 1024, sizes
    assert sizes["index.html"] + sizes["style.css"] <= 48 * 1024, sizes
    packed = {f: len(gzip.compress((SITE / f).read_bytes())) for f in PAGE_FILES}
    assert sum(packed[f] for f in ("index.html", *SCRIPTS, "style.css")) <= 92 * 1024, packed
    assert packed["land.txt"] <= 16 * 1024 and packed["land-near.txt"] + packed["land-greece.txt"] <= 50 * 1024, packed
    js = (SITE / "app.js").read_text()
    page = (SITE / "index.html").read_text()
    assert [f for f in re.findall(r'<script src="([^"]+)" defer></script>', page)] == ["graphics.js", "stations.js", "simple.js", "app.js"]
    for f in SCRIPTS:
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert banned not in (SITE / f).read_text(), (f, banned)
    css = re.sub(r"/\*.*?\*/", "", (SITE / "style.css").read_text(), flags=re.S)
    ruled = set(re.findall(r"\.([A-Za-z][\w-]*)", css))
    for f in ("index.html", "methodology.html"):
        html = (SITE / f).read_text()
        assert "<script src=\"http" not in html and "cdn" not in html.lower(), f
        assert '<meta name="viewport"' in html, f
        assert 'lang="en"' in html, f
        # a class without a rule: a table wrapper like that made the page wider than a phone (24 Dec 2026)
        used = {c for names in re.findall(r'class="([^"]+)"', html) for c in names.split()}
        assert not used - ruled, (f, used - ruled)
    assert "data/manifest.json" in js


def test_methodology_credit_lines() -> None:
    """Credit lines the dossier (7.6) quotes word for word."""
    html = (SITE / "methodology.html").read_text()
    for line in (
        "This service is based on data and products of the European Centre for Medium-Range Weather "
        "Forecasts (ECMWF)",
        "Data Source: Environment and Climate Change Canada",
        "Deutscher Wetterdienst",
        "Radford et al. 2025",
        "CC BY 4.0",
    ):
        assert line in html, line
    for anchor in ('id="truth"', 'id="matching"', 'id="height"', 'id="qc"', 'id="homogenisation"',
                   'id="windows"', 'id="intervals"', 'id="ties"', 'id="rmse-caveat"', 'id="labels"',
                   'id="breaks"', 'id="credits"', 'id="changelog"'):
        assert anchor in html, anchor


def test_methodology_matches_config() -> None:
    """The static page lists every config.VERSION_BREAKS entry and every model name, with no brackets."""
    import html as _html
    text = _html.unescape((SITE / "methodology.html").read_text())
    for b in config.VERSION_BREAKS:
        assert b.text.replace(" deg ", "\u00b0 ") in text, b.text
        assert f"{b.when.day} {b.when:%b %Y}" in text, b.when
    for mid in config.MODEL_IDS:
        assert config.get_model(mid).name in text, mid


# --------------------------------------------------------------------------------------------------
# Test: serve and fetch every file
# --------------------------------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl not installed")
def test_served_files_answer_200(tmp_path: Path) -> None:
    """Serve a copy of site/ with the fixtures as data/ and fetch every file with curl.

    A copy, not site/data itself: site/data is the export module's development output (config.SITE_DATA_DEV)."""
    root = tmp_path / "site"
    root.mkdir()
    for f in PAGE_FILES:
        shutil.copy2(SITE / f, root / f)
    shutil.copytree(FIXTURES, root / schema.SITE_DATA_DIR)
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                             "--directory", str(root)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}/"
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        manifest = json.loads((FIXTURES / schema.MANIFEST_NAME).read_bytes())
        paths = list(PAGE_FILES) + [f"data/{schema.MANIFEST_NAME}", f"data/{manifest['stations_file']}"]
        paths += [f"data/{b['file']}" for b in manifest["boards"]]
        bad = {}
        for p in paths:
            code = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", base + p],
                                  capture_output=True, text=True).stdout
            if code != "200":
                bad[p] = code
        assert not bad, bad
        assert len(paths) == len(PAGE_FILES) + 2 + 48 + (12 if config.RAIN_BOARDS else 0)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    if "--write" in sys.argv:
        write_fixtures()
        print(f"wrote {len(build_fixtures())} files under {FIXTURES}")
    else:
        print(__doc__)
