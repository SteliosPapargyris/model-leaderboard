"""Read back the exported site data for a quick look (CLI ``show``): the numbers exactly as the page
gets them, from DATA/site_build/data/manifest.json and its board files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlb import config


def _data_folder(out_dir: Path | None, data_dir: Path | None) -> Path:
    return Path(out_dir or config.data_paths(data_dir).site_build) / "data"


def overview(*, lead_h: int = 24, out_dir: Path | None = None, data_dir: Path | None = None) -> list[dict[str, Any]]:
    """One row per board: demo flag, runs in window, models with an RMSE at ``lead_h``, cases per lead
    (only leads with cases)."""
    folder = _data_folder(out_dir, data_dir)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for entry in manifest["boards"]:
        b = json.loads((folder / entry["file"]).read_text(encoding="utf-8"))
        i = b["leads"].index(lead_h)
        rows.append({
            "board": f"{b['param']}_{b['region']}_{b['run_hour']:02d}z_{b['window']}",
            "demo": b.get("demo"), "runs_in_window": b.get("runs_in_window"),
            f"models_at_{lead_h}h": sum(1 for m in b["models"] if m["rmse"][i] is not None),
            "cases": {str(lead): n for lead, n in zip(b["leads"], b["cases"]) if n},
        })
    return rows


def board(param: str, region: str, run_hour: int, window: str, lead_h: int, *, out_dir: Path | None = None,
          data_dir: Path | None = None) -> dict[str, Any]:
    """Per-model numbers of one board at one lead, best RMSE first (models without a value last)."""
    folder = _data_folder(out_dir, data_dir)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entry = next(e for e in manifest["boards"]
                 if (e["param"], e["region"], e["run_hour"], e["window"]) == (param, region, run_hour, window))
    b = json.loads((folder / entry["file"]).read_text(encoding="utf-8"))
    i = b["leads"].index(lead_h)
    models = []
    for m in b["models"]:
        models.append({k: m[k][i] for k in ("rank", "rmse", "mae", "bias", "skill_pct", "skill_lo", "skill_hi",
                                            "activity", "large_err_share", "runs")} | {"model": m["model"]})
    models.sort(key=lambda r: (r["rmse"] is None, r["rmse"] or 0.0))
    return {"file": entry["file"], "demo": b.get("demo"), "runs_in_window": b.get("runs_in_window"),
            "ranked": b["ranked"], "lead_h": lead_h, "cases": b["cases"][i], "first_run": b["first_run"],
            "last_run": b["last_run"], "qc_rejected": b["qc_rejected"], "notes": b.get("notes", []),
            "models": models}
