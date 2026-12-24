"""Rain boards: 24 h precipitation, one per region, run hour and window, from RAIN_SUMS (mlb.score.rain).

The rules are those of the other boards (mlb.export.json_export.build_board, mlb.score.rank), with counts
in place of error sums:

- below the line: a model with under config.MODEL_RUN_AVAILABILITY of its expected (lead, run date) cells;
- common sample at a lead: the run dates every ranked model has; cases are equalised inside each run
  (mlb.score.rain.build_rain_pairs), so every ranked model is scored on the same station windows;
- rank by ETS at config.RAIN_RANK_THRESHOLD_MM, higher first; a model shares the rank above it when the
  moving-block bootstrap interval of their paired ETS difference includes zero (config.TIE_RULE);
- "vs IFS": ETS minus the reference's ETS on the dates both have, positive is better, with its interval;
- demo (no ranks) until the window is full and enough models pass, as on the other boards.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import config, schema
from mlb.score import aggregate, rank
from mlb.score import rain as srain

THRESHOLDS = tuple(float(t) for t in config.RAIN_THRESHOLDS_MM)
RAIN_DECIMALS = schema.RAIN_DECIMALS
RANK_METRIC = f"ets{config.RAIN_RANK_THRESHOLD_MM:g}"
GROUP_KEYS = tuple(f"{k}_group" for k in schema.RAIN_GROUPS)


def rain_board_models(run_hour: int) -> list[str]:
    return [m for m in config.RAIN_MODEL_IDS if run_hour in config.MODELS[m].scored_cycles()]


def rain_window_dates(run_hour: int, days: int, now: datetime) -> dict[int, list[date]]:
    return {lead: aggregate.lead_window(run_hour, lead, days, now) for lead in config.rain_leads(run_hour)}


def rain_date_span(now: datetime, days: int) -> tuple[date, date]:
    first = min(aggregate.lead_window(h, max(config.rain_leads(h)), days, now)[0] for h in config.RUN_HOURS)
    last = max(aggregate.lead_window(h, min(config.rain_leads(h)), days, now)[-1] for h in config.RUN_HOURS)
    return first, last


def _eligible(rows: pd.DataFrame, dates_by_lead: Mapping[int, Sequence[date]], models: Sequence[str],
              run_hour: int) -> set[str]:
    have = set(zip(rows["model"], rows["lead_h"].astype(int), rows["date"])) if len(rows) else set()
    out = set()
    for m in models:
        leads = [lead for lead in config.model_rain_leads(m, run_hour) if lead in dates_by_lead]
        expected = sum(len(dates_by_lead[lead]) for lead in leads)
        got = sum(1 for lead in leads for d in dates_by_lead[lead] if (m, lead, d) in have)
        if expected and got / expected >= config.MODEL_RUN_AVAILABILITY:
            out.add(m)
    return out


def _runs_in_window(rows: pd.DataFrame, dates_by_lead: Mapping[int, Sequence[date]]) -> int:
    if not len(rows):
        return 0
    ok = rows.loc[rows["n"].astype("int64") > 0, ["lead_h", "date"]]
    per: dict[int, set[date]] = {}
    for lead, d in zip(ok["lead_h"].astype(int), ok["date"]):
        if d in set(dates_by_lead.get(lead, ())):
            per.setdefault(lead, set()).add(d)
    return max((len(v) for v in per.values()), default=0)


class _Counts:
    """One model's daily counts at one lead: per threshold, arrays over its dates."""

    def __init__(self, rows: pd.DataFrame) -> None:
        self.dates: list[date] = sorted(set(rows["date"]))
        self.pos = {d: i for i, d in enumerate(self.dates)}
        self.by_thr: dict[float, dict[str, np.ndarray]] = {}
        for thr, g in rows.groupby("threshold_mm"):
            g = g.set_index("date")
            self.by_thr[float(thr)] = {c: np.array([float(g[c].get(d, 0.0)) if d in g.index else 0.0
                                                    for d in self.dates])
                                       for c in (*srain.SUM_COLS, "sum_f", "sum_o")}

    def daily(self, thr: float, dates: Sequence[date]) -> dict[str, np.ndarray]:
        cols = self.by_thr.get(thr)
        return {c: np.array([cols[c][self.pos[d]] if (cols is not None and d in self.pos) else 0.0 for d in dates])
                for c in (*srain.SUM_COLS, "sum_f", "sum_o")}

    def sums(self, thr: float, dates: Sequence[date]) -> dict[str, float]:
        return {c: float(v.sum()) for c, v in self.daily(thr, dates).items()}


def _ets(s: Mapping[str, float]) -> float | None:
    return srain._f(srain.ets(s["hits"], s["false_alarms"], s["misses"], s["n"]))


def _scores(s_by_thr: Mapping[float, Mapping[str, float]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for thr, s in s_by_thr.items():
        out[f"ets{thr:g}"] = _ets(s)
        out[f"fbi{thr:g}"] = srain._f(srain.frequency_bias(s["hits"], s["false_alarms"], s["misses"]))
        out[f"sedi{thr:g}"] = srain._f(srain.sedi(s["hits"], s["false_alarms"], s["misses"], s["n"]))
        out.update(_plain(thr, s))
    return out


def _plain(thr: float, s: Mapping[str, float]) -> dict[str, float | None]:
    """The counts in plain shares (schema.RAIN_PLAIN): events caught and false alarms. None where there is nothing to
    count."""
    h, f, m = s["hits"], s["false_alarms"], s["misses"]
    out = {f"caught{thr:g}": h / (h + m) if h + m > 0 else None, f"false{thr:g}": f / (h + f) if h + f > 0 else None}
    return {k: v for k, v in out.items() if k in schema.RAIN_PLAIN}


def ets_groups(daily: Mapping[str, Mapping[str, np.ndarray]], models: Sequence[str], key: Sequence[object]) -> dict[str, int]:
    """rank.plain_groups for rain: the models in groups that cannot be told apart by ETS, numbered from 1, best first.
    ``daily``: each model's daily counts at one threshold on the common sample. A model joins the group above it when
    the interval of their paired ETS difference includes zero, or when the days hold too few events for one."""
    score = {m: _ets({c: float(d[c].sum()) for c in srain.SUM_COLS}) for m, d in daily.items()}
    order = sorted((m for m in daily if score[m] is not None), key=lambda m: (-score[m], list(models).index(m)))
    if not order or np.count_nonzero(daily[order[0]]["n"] > 0) <= config.BOOTSTRAP.block_days:
        return {}
    out, leader = {order[0]: 1}, order[0]
    for m in order[1:]:
        lo, hi = srain.resampled_ets_diff(daily[m], daily[leader], key=(*key, "plain", m, leader))
        alike = lo is None or hi is None or lo <= 0 <= hi
        out[m] = out[leader] + (0 if alike else 1)
        if not alike:
            leader = m
    return out


def score_rain_lead(rows: pd.DataFrame, dates: Sequence[date], *, models: Sequence[str], eligible: set[str],
                    ranked_window: bool, key: Sequence[object] = ()) -> dict[str, Any]:
    """One lead of one rain board: per-model scores, ranks, and the lead's cases and events."""
    window = set(dates)
    r = rows.loc[rows["date"].isin(window)] if len(rows) else rows
    frames = {m: _Counts(g) for m, g in r.groupby("model")} if len(r) else {}
    present = [m for m in models if m in frames]
    ranked = [m for m in present if m in eligible]
    common = sorted(set.intersection(*(set(frames[m].dates) for m in ranked))) if ranked else []
    rthr = float(config.RAIN_RANK_THRESHOLD_MM)
    ref = config.REFERENCE_MODEL
    out: dict[str, dict[str, Any]] = {}
    for m in models:
        res: dict[str, Any] = {"runs": 0, "days": 0, "n": 0, "dates": [], "in_sample": False, "rank": None,
                               **{k: None for k in (*RAIN_DECIMALS, *schema.RAIN_PLAIN, *GROUP_KEYS)}}
        out[m] = res
        if m not in frames:
            continue
        own = list(frames[m].dates)
        use = common if m in ranked else own
        sums = {t: frames[m].sums(t, use) for t in THRESHOLDS}
        res.update(_scores(sums))
        n = sums[rthr]["n"]
        res.update(runs=len(own), n=int(n), dates=list(use), in_sample=bool(m in ranked and common))
        # own run dates with a station total, as rank.ModelLead.days (fix check, 23 Dec 2026)
        res["days"] = int(np.count_nonzero(frames[m].daily(rthr, own)["n"] > 0)) if own else 0
        res["mean_fc"] = srain._f(sums[rthr]["sum_f"] / n) if n else None
        if m == ref or ref not in frames:
            continue
        paired = sorted(set(use) & set(frames[ref].dates))
        if not paired:
            continue
        a, b = frames[m].sums(rthr, paired), frames[ref].sums(rthr, paired)
        ea, eb = _ets(a), _ets(b)
        res["ets_diff"] = None if ea is None or eb is None else ea - eb
        da = frames[m].daily(rthr, paired)
        if np.count_nonzero(da["n"] > 0) > config.BOOTSTRAP.block_days and res["ets_diff"] is not None:
            lo, hi = srain.resampled_ets_diff(da, frames[ref].daily(rthr, paired), key=(*key, "skill", m))
            res["ets_diff_lo"], res["ets_diff_hi"] = lo, hi
    lead_cases, events, mean_obs, shared_days = 0, {t: 0 for t in THRESHOLDS}, None, 0
    if ranked and common:
        first = frames[ranked[0]]
        shared_days = int(np.count_nonzero(first.daily(rthr, common)["n"] > 0))
        for t in THRESHOLDS:
            s = first.sums(t, common)
            events[t] = int(s["hits"] + s["misses"])
            if t == rthr:
                lead_cases = int(s["n"])
                mean_obs = srain._f(s["sum_o"] / s["n"]) if s["n"] else None
    if ranked and common:
        for k in schema.RAIN_GROUPS:
            daily = {m: frames[m].daily(float(k.removeprefix("ets")), common) for m in ranked}
            for m, group in ets_groups(daily, models, (*key, k)).items():
                out[m][f"{k}_group"] = group
    if ranked_window and ranked and common:
        score = {m: out[m][RANK_METRIC] for m in ranked}
        scored = [m for m in ranked if score[m] is not None]
        order = sorted(scored, key=lambda m: (-score[m], models.index(m)))
        ties = [False]
        leader = order[0] if order else None
        for above, m in zip(order, order[1:]):
            other = above if rank.TIE_COMPARE == "above" else leader
            lo, hi = srain.resampled_ets_diff(frames[m].daily(rthr, common), frames[other].daily(rthr, common),
                                              key=(*key, "tie", m, other))
            tie = lo is not None and hi is not None and lo <= 0 <= hi
            ties.append(tie)
            if not tie:
                leader = m
        for m, label in zip(order, rank.competition_ranks(order, ties)):
            out[m]["rank"] = label
    return {"models": out, "cases": lead_cases, "events": events, "mean_obs": mean_obs, "common": common,
            "shared_days": shared_days}


def build_rain_board(sums: pd.DataFrame, *, region: str, run_hour: int, window: config.WindowSpec, now: datetime,
                     generated_at: str) -> dict[str, Any]:
    """One rain board object (schema.validate_rain_board). ``sums``: RAIN_SUMS rows, any extent."""
    from mlb.export.json_export import rnd

    models = rain_board_models(run_hour)
    s = sums.loc[(sums["region"] == region) & (sums["run_hour"].astype(int) == run_hour)] if len(sums) else sums
    leads = list(config.rain_leads(run_hour))
    dates_by_lead = rain_window_dates(run_hour, window.days, now)
    rthr = float(config.RAIN_RANK_THRESHOLD_MM)
    at_r = s.loc[s["threshold_mm"].astype(float) == rthr] if len(s) else s
    runs_in = _runs_in_window(at_r, dates_by_lead)
    eligible = _eligible(at_r, dates_by_lead, models, run_hour)
    enough = (len(eligible) >= min(config.MIN_RANKED_MODELS, len(models)) and
              (config.REFERENCE_MODEL in eligible or config.REFERENCE_MODEL not in models))
    demo = bool(config.DEMO_UNTIL_FULL_WINDOW and (runs_in < window.days or not enough))
    if demo:
        eligible = set(models)
    ranked_window = window.ranked and not demo
    by_lead = {int(k): g for k, g in s.groupby("lead_h")} if len(s) else {}
    per_model: dict[str, dict[str, list]] = {
        m: {k: [] for k in ("rank", *RAIN_DECIMALS, *schema.RAIN_PLAIN, *GROUP_KEYS, "runs", "days", "in_sample")} for m in models}
    cases, provisional, used, short, shared = [], [], [], set(), []
    events: dict[str, list[int]] = {f"{t:g}": [] for t in THRESHOLDS}
    mean_obs: list[float | None] = []
    rej = {k: 0 for k in srain.RAIN_QC}
    for lead in leads:
        dates = dates_by_lead[lead]
        rows = by_lead.get(lead, s.iloc[0:0] if len(s) else s)
        lead_eligible = eligible
        if demo:
            at = rows.loc[rows["threshold_mm"].astype(float) == rthr] if len(rows) else rows
            lead_eligible = rank.demo_sample_at_lead(at, dates, models)
            short |= set(models) - lead_eligible
        res = score_rain_lead(rows, dates, models=models, eligible=lead_eligible, ranked_window=ranked_window,
                              key=(config.RAIN_ID, region, run_hour, window.id, lead))
        cases.append(res["cases"])
        shared.append(res["shared_days"])
        for t in THRESHOLDS:
            events[f"{t:g}"].append(res["events"][t])
        mean_obs.append(rnd(res["mean_obs"], 2))
        provisional.append(sum(1 for d in dates if aggregate.is_provisional(d, run_hour, lead, now)))
        if len(rows):
            w = rows.loc[rows["date"].isin(set(dates)) & (rows["threshold_mm"].astype(float) == rthr)]
            if len(w):
                per_case = w.groupby("date")[list(srain.REJ_COLS)].max()
                for k, c in zip(srain.RAIN_QC, srain.REJ_COLS):
                    rej[k] += int(per_case[c].sum())
        for m in models:
            ml = res["models"][m]
            used.extend(ml["dates"] if ml["n"] else [])
            pm = per_model[m]
            pm["rank"].append(ml["rank"])
            for k, nd in {**RAIN_DECIMALS, **schema.RAIN_PLAIN}.items():
                v = ml[k]
                if demo and k in ("ets_diff_lo", "ets_diff_hi"):
                    v = None
                pm[k].append(rnd(v, nd))
            for k in GROUP_KEYS:
                pm[k].append(ml[k])
            pm["runs"].append(int(len(ml["dates"]) if demo and ml["n"] else ml["runs"]))
            pm["days"].append(int(ml["days"]))
            pm["in_sample"].append(bool(ml["in_sample"] and ml["n"]))
    first_run = min(used).isoformat() if used else None
    last_run = max(used).isoformat() if used else None
    out_models = []
    for m in models:
        breaks = [b for b in config.VERSION_BREAKS if m in b.models and first_run and last_run
                  and first_run <= b.when.date().isoformat() <= last_run]
        out_models.append({"model": m, "ranked": bool(ranked_window and m in eligible),
                           "version_break": bool(breaks), **per_model[m]})
    board: dict[str, Any] = {
        "schema_version": schema.SCHEMA_VERSION, "param": config.RAIN_ID, "region": region, "run_hour": run_hour,
        "window": window.id, "window_days": window.days, "ranked": ranked_window, "unit": "mm",
        "rank_metric": RANK_METRIC, "reference_model": config.REFERENCE_MODEL, "generated_at": generated_at,
        "first_run": first_run, "last_run": last_run, "leads": leads,
        "thresholds_mm": [float(t) for t in THRESHOLDS], "cases": cases, "events": events, "mean_obs": mean_obs,
        "runs_expected": [window.days] * len(leads), "provisional_runs": provisional, "qc_rejected": rej,
        "models": out_models, "demo": demo, "runs_in_window": runs_in, "shared_days": shared,
        "lead_runs": [[dates_by_lead[lead][0].isoformat(), dates_by_lead[lead][-1].isoformat()] for lead in leads],
    }
    if demo:
        why = (f"this window holds {runs_in} of {window.days} runs" if runs_in < window.days else
               f"fewer than {config.MIN_RANKED_MODELS} models, the reference "
               f"{config.MODELS[config.REFERENCE_MODEL].name} among them, have "
               f"{config.MODEL_RUN_AVAILABILITY:.0%} of their runs over all lead times")
        note = (f"Demo, not ranked: {why}. At each lead time the models with a full record are scored on the "
                "station days they all share, so their numbers compare like with like, but they cannot rank "
                "models yet.")
        names = [config.MODELS[m].name for m in models if m in short]
        if names:
            note += (f" {', '.join(names)}: shorter record, so shown on their own runs (see Runs) and not "
                     "comparable with the others.")
        board["notes"] = [note]
    return board
