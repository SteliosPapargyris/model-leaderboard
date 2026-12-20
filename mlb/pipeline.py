"""One pass of both clocks (dossier 5.1, 5.6), composed only of the dispatch contracts in mlb.cli.

Each step's failure is logged and the next step still runs, so one broken feed or one missing module
cannot stop the rest. Owned by the scaffold; wired to the real modules at integration (20 Dec 2026).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from mlb import config

log = logging.getLogger("mlb.pipeline")


def runs_between(start: datetime, end: datetime, hours: tuple[int, ...] = config.RUN_HOURS) -> list[datetime]:
    """Run times with an hour in ``hours`` and start <= run <= end, oldest first (aware UTC)."""
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("use timezone-aware UTC datetimes")
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    t = start.replace(minute=0, second=0, microsecond=0)
    if t < start:
        t += timedelta(hours=1)
    out = []
    while t <= end:
        if t.hour in hours:
            out.append(t)
        t += timedelta(hours=1)
    return out


def due_runs(now: datetime | None = None) -> list[datetime]:
    """Runs whose pairs or sums may change now: from now - RESCORE_LOOKBACK_DAYS up to the newest run
    whose first lead is past its scoring delay (run + 6 h + SCORE_DELAY_H <= now)."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    newest = now - timedelta(hours=min(config.LEADS) + config.SCORE_DELAY_H)
    return runs_between(now - timedelta(days=config.RESCORE_LOOKBACK_DAYS), newest)


def run_once(*, data_dir: Path | None = None, now: datetime | None = None, max_lead: int | None = None,
             models: Sequence[str] | None = None, fetch: bool = True,
             lookback_h: float = 48.0) -> dict[str, Any]:
    """obs-poll, fetch new model runs, match and score the due runs, export, bundle.

    Returns a step report: each step's result (or 'failed: ...'), plus 'seconds' per step.
    ``now`` (replays and tests) goes to match and export; the feeds are always polled at wall time.
    ``max_lead`` cuts the leads of new fetches (short tests); ``models`` limits the fetch step;
    ``fetch`` False skips it (score what is stored).
    """
    from mlb import cli  # late import: cli imports this module's helpers
    from mlb.fc.base import fetch_due

    runs = due_runs(now)
    steps: list[tuple[str, Callable[[], Any]]] = [
        ("obs-poll", lambda: cli.resolve("obs-poll")(data_dir=data_dir)),
    ]
    if fetch:
        steps.append(("fc-fetch", lambda: [str(p) for p in fetch_due(
            list(models) if models else None, lookback_h=lookback_h, data_dir=data_dir, max_lead=max_lead)]))
    steps += [
        ("match", lambda: cli.resolve("match")(runs, data_dir=data_dir, **({"now": now} if now else {}))),
        ("score", lambda: cli.resolve("score")(runs, data_dir=data_dir)),
        ("export", lambda: str(cli.resolve("export")(data_dir=data_dir, now=now))),
        ("bundle", lambda: str(cli.resolve("bundle")(data_dir=data_dir))),
    ]
    report: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    for name, step in steps:
        t0 = time.monotonic()
        try:
            report[name] = step()
        except NotImplementedError as exc:
            log.warning("%s: %s", name, exc)
            report[name] = f"not implemented: {exc}"
        except Exception as exc:  # noqa: BLE001 - keep the other steps running
            log.exception("%s failed", name)
            report[name] = f"failed: {exc}"
        seconds[name] = round(time.monotonic() - t0, 1)
    report["seconds"] = seconds
    return report
