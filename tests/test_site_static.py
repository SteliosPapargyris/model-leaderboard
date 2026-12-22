"""Static page checks: the development fixtures under site/fixtures follow the JSON contract of
mlb/schema.py, app.js passes ``node --check`` and its known-answer tests, the page stays inside the
size budgets of dossier 8.4, and every file is served with HTTP 200 by ``python -m http.server``.

The fixture tree is built by ``build_fixtures`` below. Its numbers are SYNTHETIC: made from a seeded
random generator to exercise the page, never results. Every board says so in its ``notes``.
Regenerate with ``.venv/bin/python tests/test_site_static.py --write``.
"""

from __future__ import annotations

import hashlib
import json
import math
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
PAGE_FILES = ("index.html", "app.js", "style.css", "methodology.html", "favicon.svg")
SYNTHETIC_NOTE = "Development fixture: every number on this board is synthetic, not a result."
GENERATED_AT = datetime(2026, 12, 20, 9, 14, tzinfo=timezone.utc)

# --------------------------------------------------------------------------------------------------
# Fixture builder
# --------------------------------------------------------------------------------------------------

# Rough synthetic error growth per parameter: (score at +6 h, score at +240 h). Made-up shapes.
_SHAPE = {"t2m": (1.4, 3.3), "td2m": (1.8, 3.7), "wspd10": (1.7, 3.0), "mslp": (0.8, 7.5)}
_REGION_FACTOR = {"global": 1.0, "europe": 0.92, "greece": 1.15}
_REGION_STATIONS = {"global": 4100, "europe": 1600, "greece": 35}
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
            "runs": [int(r["runs"]) if r["avail"][i] else 0 for i in range(len(leads))],
            "in_sample": [bool(r["avail"][i] and (ranked or not window.ranked)) for i in range(len(leads))],
        })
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
        for k, nd in dec.items():
            src = {"ets_diff": diff, "ets_diff_lo": diff - half, "ets_diff_hi": diff + half}.get(k, v.get(k))
            row[k] = [_r(z, nd) for z in src]
        row["runs"] = [window.days if a else 0 for a in avail]
        row["in_sample"] = [bool(a) for a in avail]
        out_models.append(row)
    n_st = {"global": 2500, "europe": 900, "greece": 22}[region]
    cases = [int(n_st * window.days * 0.95) for _ in leads]
    return {
        "schema_version": 1, "param": config.RAIN_ID, "region": region, "run_hour": run_hour, "window": window.id,
        "window_days": window.days, "ranked": window.ranked, "unit": "mm", "rank_metric": "ets1",
        "reference_model": config.REFERENCE_MODEL, "generated_at": schema.iso_utc(GENERATED_AT),
        "first_run": first.isoformat(), "last_run": last.isoformat(), "leads": leads,
        "thresholds_mm": [float(t) for t in config.RAIN_THRESHOLDS_MM], "cases": cases,
        "events": {"1": [int(c * 0.38) for c in cases], "10": [int(c * 0.08) for c in cases],
                   "50": [int(c * 0.004) for c in cases]},
        "mean_obs": [2.1] * len(leads), "runs_expected": [window.days] * len(leads),
        "provisional_runs": [min(config.PROVISIONAL_DAYS, window.days)] * len(leads),
        "qc_rejected": {"gross": int(rng.integers(0, 10)), "inconsistent": int(rng.integers(5, 60)),
                        "unsupported": int(rng.integers(0, 3)), "contradicted": int(rng.integers(0, 3))},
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
        return {"id": m.id, "name": m.name, "kind": m.kind, "producer": m.producer, "ic_tag": m.ic_tag,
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
                    "rank_metric": p.rank_metric, "shown": list(p.shown), "large_error": p.large_error,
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
    assert out["dayLabel"] == ["+24 h, day 1", "+72 h, day 3", "+6 h"]
    assert out["order"] == ["b", "c", "a", "d"]
    assert out["hash"] == {"p": "td2m", "r": "greece", "run": "12", "lead": "96", "w": "7d", "m": "mae"}
    assert out["runLabel"] == "20 Dec 2026 00 UTC"
    assert out["updated"] == "20 Dec 2026, 09:14 UTC"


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
    A.noticeParts(ranked, true, 'IFS 0.25')],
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
    # a 7-day board is never ranked, preview or not; a 30-day preview says what is missing; a ranked board has none
    share = "The models above the line share one sample"
    (w7p, w7t), (w7, w7text), (part, partt), (full, fullt), (rk, rkt) = out["notice"]
    assert w7p == w7 == "Last 7 days only." and share in w7t and share not in w7text
    assert "Not ranked yet" not in w7t + w7text
    assert part == "Not ranked yet." and "holds 28 of 30 days so far." in partt
    assert full == "Not ranked yet." and "at least three models, IFS 0.25 among them, with 90 % of their runs" in fullt
    assert (rk, rkt) == ("", "")


def test_page_budgets_and_rules() -> None:
    """Dossier 8.4 budgets (HTML and CSS 30 KB, script 40 KB); no external scripts; no HTML injection."""
    sizes = {f: (SITE / f).stat().st_size for f in PAGE_FILES}
    assert sizes["app.js"] <= 40 * 1024, sizes
    assert sizes["index.html"] + sizes["style.css"] <= 30 * 1024, sizes
    js = (SITE / "app.js").read_text()
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in js, banned
    for f in ("index.html", "methodology.html"):
        html = (SITE / f).read_text()
        assert "<script src=\"http" not in html and "cdn" not in html.lower(), f
        assert '<meta name="viewport"' in html, f
        assert 'lang="en"' in html, f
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
