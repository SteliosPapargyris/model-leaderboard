"""Command line: ``python -m mlb <command> [options]`` (or the ``mlb`` script).

Every command dispatches lazily to one function. DISPATCH is the contract between the scaffold and the
modules: module, function name, exact signature and owner. Until a module exists, its command
raises NotImplementedError naming the owner. Every target accepts ``data_dir: Path | None = None``
(None means config.DATA) and takes timezone-aware UTC datetimes only.

Times on the command line: '2026121700' (run tag), '2026-12-17', '2026-12-17T12', '2026-12-17T12:00Z'
or any ISO 8601 form; a time without a zone is read as UTC.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from mlb import config


@dataclass(frozen=True)
class Target:
    """Where a command goes: ``module.func`` with ``signature``, written by ``owner``."""

    module: str
    func: str
    signature: str
    owner: str
    doc: str


#: Command -> target. The signatures are binding; the CLI calls them exactly like this.
DISPATCH: Mapping[str, Target] = MappingProxyType({
    "stations": Target(
        "mlb.obs.stations", "build_stations",
        "(*, force: bool = False, data_dir: Path | None = None) -> Path",
        "stations module (mlb/obs/stations.py)",
        "Build or refresh DATA/stations/stations.parquet (schema.STATIONS, io.write_stations); return its path."),
    "obs-poll": Target(
        "mlb.obs.poll", "poll",
        "(*, sources: Sequence[str] | None = None, data_dir: Path | None = None) -> int",
        "observations module (mlb/obs/poll.py)",
        "One poll of the live feeds (config.OBS_SOURCES ids; None = every source with poll_min); write "
        "with io.write_obs; return the number of OBS rows written."),
    "obs-backfill": Target(
        "mlb.obs.backfill", "backfill",
        "(start: datetime, end: datetime, *, sources: Sequence[str] | None = None, "
        "data_dir: Path | None = None) -> int",
        "observations module (mlb/obs/backfill.py)",
        "Fill OBS for start <= obs_time < end from archives (IEM, and DWD while it still holds the files); "
        "return rows written."),
    "fc-fetch": Target(
        "mlb.fc.base", "fetch_and_store",
        "(model_id: str, run: datetime | None = None, *, max_lead: int | None = None, force: bool = False, "
        "allow_partial: bool = False, data_dir: Path | None = None, fetcher: Fetcher | None = None, "
        "stations: pd.DataFrame | None = None) -> Path | None",
        "scaffold; per model it calls make_fetcher(model_id, **kwargs) in config.MODELS[id].fetcher_module "
        "(fetcher modules)",
        "Fetch one run of one model and write DATA/fc/<model>/<YYYYMMDDHH>.parquet; None if already stored."),
    "fc-backfill": Target(
        "mlb.fc.base", "backfill",
        "(model_ids: Sequence[str], start: datetime, end: datetime, *, force: bool = False, "
        "allow_partial: bool = True, data_dir: Path | None = None, max_lead: int | None = None, "
        "max_runs: int | None = None) -> list[Path]",
        "scaffold (uses the fetcher modules)",
        "Fetch every available run in [start, end] with a run hour in config.RUN_HOURS."),
    "fc-due": Target(
        "mlb.fc.base", "fetch_due",
        "(model_ids: Sequence[str] | None = None, *, lookback_h: float = 48.0, data_dir: Path | None = None, "
        "max_lead: int | None = None) -> list[Path]",
        "scaffold",
        "One pass of the model clock: fetch every available run of the last lookback_h hours not stored yet."),
    "fc-rain-due": Target(
        "mlb.fc.rain", "fetch_rain_due",
        "(model_ids: Sequence[str] | None = None, *, days: float = config.RAIN_BACKFILL_DAYS, "
        "max_runs: int = config.RAIN_MAX_RUNS_PER_PASS, data_dir: Path | None = None, "
        "now: datetime | None = None) -> list[Path]",
        "22 Dec 2026",
        "One pass of the rain clock: fetch the 24 h rain windows of up to max_runs runs per model, newest first."),
    "rain-score": Target(
        "mlb.score.rain", "rain_score_runs",
        "(runs: Sequence[datetime] | None = None, *, force: bool = False, data_dir: Path | None = None, "
        "now: datetime | None = None) -> int",
        "22 Dec 2026",
        "Match the 24 h rain of each run with SYNOP truth and write its daily contingency counts; default: "
        "every run of the last RAIN_SCORE_DAYS days; return pairs rows written."),
    "match": Target(
        "mlb.score.match", "match_runs",
        "(runs: Sequence[datetime], *, force: bool = False, data_dir: Path | None = None) -> int",
        "scoring module (mlb/score/match.py)",
        "Build PAIRS for each run time (all models, all leads whose valid time + SCORE_DELAY_H has passed), "
        "with height correction and QC flags; write with io.write_pairs; return rows written."),
    "score": Target(
        "mlb.score.aggregate", "score_runs",
        "(runs: Sequence[datetime], *, force: bool = False, data_dir: Path | None = None) -> int",
        "scoring module (mlb/score/aggregate.py)",
        "Homogenise PAIRS of each run and write DAILY_SUMS with io.write_daily_sums; return rows written."),
    "export": Target(
        "mlb.export.json_export", "build_site",
        "(*, out_dir: Path | None = None, now: datetime | None = None, data_dir: Path | None = None) -> Path",
        "export module (mlb/export/json_export.py)",
        "Write manifest.json, boards/*.json and stations.*.json (schema JSON contract) under out_dir/data "
        "(None = DATA/site_build); return the folder holding manifest.json."),
    "bundle": Target(
        "mlb.export.bundle", "build_bundle",
        "(*, out_dir: Path | None = None, site_dir: Path | None = None, data_dir: Path | None = None) -> Path",
        "bundle (mlb/export/bundle.py)",
        "Copy the page files of site/ (not fixtures or data) next to the exported data/ in out_dir "
        "(None = DATA/site_build); return out_dir."),
    "run-once": Target(
        "mlb.pipeline", "run_once",
        "(*, data_dir: Path | None = None, now: datetime | None = None, max_lead: int | None = None, "
        "models: Sequence[str] | None = None, fetch: bool = True, lookback_h: float = 48.0) -> dict[str, Any]",
        "scaffold (mlb/pipeline.py)",
        "obs-poll, fetch due runs, match and score the due runs, export, bundle; a failing step does not "
        "stop the rest."),
})


def _is_missing_module(exc: ModuleNotFoundError, module: str) -> bool:
    """True when the target module itself (or a parent package) is missing, not one of its imports."""
    name = exc.name or ""
    return name == module or module.startswith(name + ".")


def resolve(command: str) -> Callable[..., Any]:
    """The function behind ``command``; NotImplementedError naming the owner while it is not written."""
    target = DISPATCH[command]
    try:
        module = importlib.import_module(target.module)
    except ModuleNotFoundError as exc:
        if _is_missing_module(exc, target.module):
            raise NotImplementedError(
                f"`{command}` needs {target.module}.{target.func}{target.signature}, not written yet; "
                f"owner: {target.owner}") from exc
        raise
    func = getattr(module, target.func, None)
    if not callable(func):
        raise NotImplementedError(
            f"`{command}`: {target.module} has no {target.func}{target.signature}; owner: {target.owner}")
    return func


# --------------------------------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------------------------------


def parse_time(text: str) -> datetime:
    """A command-line time as an aware UTC datetime (forms in the module doc)."""
    t = text.strip()
    if re.fullmatch(r"\d{10}", t):
        return datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    if re.fullmatch(r"\d{8}", t):
        return datetime.strptime(t, "%Y%m%d").replace(tzinfo=timezone.utc)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}", t):
        t += ":00"
    try:
        when = datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a time: {text!r}") from exc
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _model_arg(text: str) -> str:
    if text != "all" and text not in config.MODELS:
        raise argparse.ArgumentTypeError(f"unknown model {text!r}; known: all, {', '.join(config.MODEL_IDS)}")
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mlb", description="Weather model leaderboard pipeline.")
    p.add_argument("--data", type=Path, default=None, help="data root (default: $MLB_DATA or ROOT/data)")
    p.add_argument("-v", "--verbose", action="count", default=0)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("stations", help=DISPATCH["stations"].doc)
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("obs-poll", help=DISPATCH["obs-poll"].doc)
    s.add_argument("--source", action="append", choices=tuple(config.OBS_SOURCES), dest="sources")

    s = sub.add_parser("obs-backfill", help=DISPATCH["obs-backfill"].doc)
    s.add_argument("--start", type=parse_time, required=True)
    s.add_argument("--end", type=parse_time, required=True)
    s.add_argument("--source", action="append", choices=tuple(config.OBS_SOURCES), dest="sources")

    s = sub.add_parser("fc-fetch", help=DISPATCH["fc-fetch"].doc)
    s.add_argument("--model", type=_model_arg, required=True, help="model id or 'all'")
    s.add_argument("--run", type=parse_time, default=None, help="run time (default: newest available)")
    s.add_argument("--max-lead", type=int, default=None, help="last lead in hours (e.g. 48 for a test)")
    s.add_argument("--force", action="store_true")
    s.add_argument("--allow-partial", action="store_true")

    s = sub.add_parser("fc-backfill", help=DISPATCH["fc-backfill"].doc)
    s.add_argument("--model", type=_model_arg, action="append", required=True, dest="models")
    s.add_argument("--start", type=parse_time, required=True)
    s.add_argument("--end", type=parse_time, required=True)
    s.add_argument("--force", action="store_true")
    s.add_argument("--max-lead", type=int, default=None, help="last lead in hours (e.g. 48 for a test)")
    s.add_argument("--max-runs", type=int, default=None, help="newest N runs per model only")

    s = sub.add_parser("fc-due", help=DISPATCH["fc-due"].doc)
    s.add_argument("--model", type=_model_arg, action="append", dest="models", help="repeatable; default all")
    s.add_argument("--lookback-h", type=float, default=48.0)
    s.add_argument("--max-lead", type=int, default=None)

    s = sub.add_parser("fc-rain-due", help=DISPATCH["fc-rain-due"].doc)
    s.add_argument("--model", type=_model_arg, action="append", dest="models", help="repeatable; default all")
    s.add_argument("--days", type=float, default=None, help="how far back (default config.RAIN_BACKFILL_DAYS)")
    s.add_argument("--max-runs", type=int, default=None, help="runs per model in this pass")

    for name in ("match", "score", "rain-score"):
        s = sub.add_parser(name, help=DISPATCH[name].doc)
        s.add_argument("--run", type=parse_time, action="append", dest="runs", help="repeatable")
        s.add_argument("--start", type=parse_time, default=None)
        s.add_argument("--end", type=parse_time, default=None)
        s.add_argument("--force", action="store_true")

    s = sub.add_parser("export", help=DISPATCH["export"].doc)
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--now", type=parse_time, default=None)

    s = sub.add_parser("bundle", help=DISPATCH["bundle"].doc)
    s.add_argument("--out", type=Path, default=None)

    s = sub.add_parser("run-once", help=DISPATCH["run-once"].doc)
    s.add_argument("--now", type=parse_time, default=None)
    s.add_argument("--max-lead", type=int, default=None, help="last lead in hours for new fetches")
    s.add_argument("--model", type=_model_arg, action="append", dest="models", help="repeatable; default all")
    s.add_argument("--no-fetch", action="store_true", help="skip the forecast fetch step")
    s.add_argument("--lookback-h", type=float, default=48.0)

    s = sub.add_parser("show", help="print exported numbers: all boards, or one board at one lead")
    s.add_argument("--out", type=Path, default=None, help="site build folder (default DATA/site_build)")
    s.add_argument("--param", choices=config.PARAM_IDS, default=None)
    s.add_argument("--region", choices=config.REGION_IDS, default="global")
    s.add_argument("--run-hour", type=int, choices=config.RUN_HOURS, default=0)
    s.add_argument("--window", choices=[w.id for w in config.WINDOWS], default=config.DEFAULT_WINDOW)
    s.add_argument("--lead", type=int, default=24)

    sub.add_parser("targets", help="list the dispatch table and which targets exist yet")
    return p


def _runs_from_args(args: argparse.Namespace) -> list[datetime]:
    from mlb.pipeline import due_runs, runs_between

    if args.runs:
        return sorted(set(args.runs))
    if args.start is not None or args.end is not None:
        end = args.end or datetime.now(timezone.utc)
        start = args.start or end - timedelta(days=config.RESCORE_LOOKBACK_DAYS)
        return runs_between(start, end)
    return due_runs()


def _models(names: Sequence[str]) -> list[str]:
    return list(config.MODEL_IDS) if "all" in names else list(dict.fromkeys(names))


def dispatch(args: argparse.Namespace) -> Any:
    """Run the parsed command; returns the target's result."""
    d = args.data
    if args.command == "targets":
        out = {}
        for name, t in DISPATCH.items():
            try:
                resolve(name)
                state = "ok"
            except NotImplementedError:
                state = f"missing ({t.owner})"
            out[name] = f"{t.module}:{t.func} {state}"
        return out
    if args.command == "show":
        from mlb.export import summary
        if args.param is None:
            return summary.overview(lead_h=args.lead, out_dir=args.out, data_dir=d)
        return summary.board(args.param, args.region, args.run_hour, args.window, args.lead,
                             out_dir=args.out, data_dir=d)
    if args.command == "stations":
        return resolve("stations")(force=args.force, data_dir=d)
    if args.command == "obs-poll":
        return resolve("obs-poll")(sources=args.sources, data_dir=d)
    if args.command == "obs-backfill":
        return resolve("obs-backfill")(args.start, args.end, sources=args.sources, data_dir=d)
    if args.command == "fc-fetch":
        fetch = resolve("fc-fetch")
        results = {}
        for model in _models([args.model]):
            results[model] = fetch(model, args.run, max_lead=args.max_lead, force=args.force,
                                   allow_partial=args.allow_partial, data_dir=d)
        return results
    if args.command == "fc-backfill":
        return resolve("fc-backfill")(_models(args.models), args.start, args.end, force=args.force, data_dir=d,
                                      max_lead=args.max_lead, max_runs=args.max_runs)
    if args.command == "fc-due":
        models = _models(args.models) if args.models else None
        return resolve("fc-due")(models, lookback_h=args.lookback_h, data_dir=d, max_lead=args.max_lead)
    if args.command == "fc-rain-due":
        kw = {k: v for k, v in (("days", args.days), ("max_runs", args.max_runs)) if v is not None}
        return resolve("fc-rain-due")(_models(args.models) if args.models else None, data_dir=d, **kw)
    if args.command in ("match", "score"):
        return resolve(args.command)(_runs_from_args(args), force=args.force, data_dir=d)
    if args.command == "rain-score":
        runs = _runs_from_args(args) if (args.runs or args.start or args.end) else None
        return resolve("rain-score")(runs, force=args.force, data_dir=d)
    if args.command == "export":
        return resolve("export")(out_dir=args.out, now=args.now, data_dir=d)
    if args.command == "bundle":
        return resolve("bundle")(out_dir=args.out, data_dir=d)
    if args.command == "run-once":
        return resolve("run-once")(data_dir=d, now=args.now, max_lead=args.max_lead,
                                   models=_models(args.models) if args.models else None,
                                   fetch=not args.no_fetch, lookback_h=args.lookback_h)
    raise SystemExit(f"unknown command {args.command!r}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING - 10 * min(args.verbose, 2),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        result = dispatch(args)
    except NotImplementedError as exc:
        print(f"not implemented: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(result, default=str, indent=1))
    _report_downloads()
    return 0


def _report_downloads() -> None:
    """Bytes downloaded by this process, per host, to stderr (mlb.util.http.SHARED_STATES)."""
    from mlb.util.http import SHARED_STATES

    by_host = {h: b for h, b in SHARED_STATES.bytes_by_host().items() if b}
    if by_host:
        total = sum(by_host.values())
        parts = ", ".join(f"{h} {b / 1e6:.1f}" for h, b in sorted(by_host.items(), key=lambda kv: -kv[1]))
        print(f"downloaded {total / 1e6:.1f} MB ({parts})", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
