"""Ranks, skill and ties for one board (dossier 6.5, 6.7, 6.8).

- Below the line: a model with under config.MODEL_RUN_AVAILABILITY of the expected (lead, run date)
  cells of the window, over the leads it publishes, is listed unranked and left out of the common
  sample (6.5, proposal).
- Common sample at a lead: the run dates where every ranked model present at that lead has a row.
  Because DAILY_SUMS are homogenised inside each run, the cases on those dates are the same for every
  ranked model.
- Rank by the window score (config.RANK_METRIC) at each lead. A model shares the rank above it ("1=")
  when the bootstrap interval of their paired difference includes zero (config.TIE_RULE, 6.8);
  standard competition numbering otherwise ("1", "1=", "3").
- Skill against config.REFERENCE_MODEL: SS = 100 x (1 - score / score_ref) on the dates both have,
  with a moving-block bootstrap interval (6.7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from mlb import config
from mlb.score import bootstrap, metrics

SUMS = ("n", "sum_e", "sum_e2", "sum_abs_e", "n_large_err", "n_close")

#: Which model a model is tested against for a tie. "above" (default) is the rule as written in the
#: dossier 6.8 and config.TIE_RULE: the model ranked directly above; ties can then chain down a long
#: run of close models. "leader" tests against the first model of the current tie group, so a model
#: shares a rank only with models it cannot be told apart from the group's best (proposal, open
#: decision for Stelios; see the scoring report).
TIE_COMPARE = "above"


@dataclass
class ModelLead:
    """One model at one lead of one board."""

    runs: int = 0
    # own run dates with at least one station check: runs counts Greek run dates with none (n = 0 rows), so a
    # model below the line showed "3 of 7 days" for a score from one day (fix check, 23 Dec 2026)
    days: int = 0
    rank: str | None = None
    rmse: float | None = None
    mae: float | None = None
    bias: float | None = None
    large_err_share: float | None = None
    close_share: float | None = None
    # by close_share: the group of models it cannot be told apart from, 1 first (plain_groups); None where not tested
    close_group: int | None = None
    skill_pct: float | None = None
    skill_lo: float | None = None
    skill_hi: float | None = None
    n: int = 0
    dates: list[date] = field(default_factory=list)
    in_sample: bool = False  # scored on the lead's common sample (the board's like-for-like group)


@dataclass
class LeadResult:
    cases: int
    common_dates: list[date]
    models: dict[str, ModelLead]
    # days of common_dates with at least one station check: Greek boards keep run dates with none (n = 0
    # rows), so len(common_dates) can be 20 where 4 days hold checks (23 Dec 2026, for the page's day counts)
    shared_days: int = 0


def model_cells(rows: pd.DataFrame, dates_by_lead: Mapping[int, Sequence[date]], models: Iterable[str],
                run_hour: int) -> dict[str, tuple[int, int]]:
    """(present, expected) (lead, date) cells of each model in the window, over the leads it publishes.

    ``rows``: DAILY_SUMS rows of one board (any region; presence is the same in every region).
    Expected cells: every window date at every lead the model publishes for ``run_hour``.
    """
    have = set(zip(rows["model"], rows["lead_h"].astype(int), rows["date"])) if len(rows) else set()
    out = {}
    for m in models:
        leads = [lead for lead in config.MODELS[m].leads_for(run_hour) if lead in dates_by_lead]
        expected = sum(len(dates_by_lead[lead]) for lead in leads)
        got = sum(1 for lead in leads for d in dates_by_lead[lead] if (m, lead, d) in have)
        out[m] = (got, expected)
    return out


def eligible_models(rows: pd.DataFrame, dates_by_lead: Mapping[int, Sequence[date]], models: Iterable[str],
                    run_hour: int, *, threshold: float = config.MODEL_RUN_AVAILABILITY) -> set[str]:
    """Models with at least ``threshold`` of their expected (lead, date) cells present in the window."""
    cells = model_cells(rows, dates_by_lead, models, run_hour)
    return {m for m, (got, expected) in cells.items() if expected and got / expected >= threshold}


def demo_sample_at_lead(rows: pd.DataFrame, dates: Sequence[date], models: Sequence[str], *,
                        threshold: float = config.DEMO_SAMPLE_MIN_SHARE) -> set[str]:
    """The models of a demo board's common sample at one lead: those with at least ``threshold`` of the run
    dates of the best-covered model at that lead. A model with a much shorter record (an archive that keeps
    days, not weeks) is shown on its own dates instead of cutting every model down to its few runs
    (21 Dec 2026: on the server ICON and AICON, with 1 to 2 days of runs, left every model at 1 to 2 runs at
    +6 h and +24 h). Threshold config.DEMO_SAMPLE_MIN_SHARE (0.5): at 0.9 the reference IFS, 3 days short
    of 29, was put apart too (21 Dec 2026). Per lead, so a model that publishes fewer leads, or a long lead that is still empty for
    everyone, changes nothing elsewhere. With no rows, every model (the old rule).

    ``rows``: DAILY_SUMS rows of one (param, region, run_hour, lead_h); ``dates`` the lead's window."""
    window = set(dates)
    r = rows.loc[rows["date"].isin(window)] if len(rows) else rows
    count = r.groupby("model")["date"].nunique().to_dict() if len(r) else {}
    best = max(count.values(), default=0)
    if best == 0:
        return set(models)
    return {m for m in models if count.get(m, 0) >= threshold * best} | (set(models) - set(count))


def competition_ranks(order: Sequence[str], tie_with_above: Sequence[bool]) -> list[str]:
    """Rank labels for models sorted best first. ``tie_with_above[i]``: model i shares the rank of
    model i-1 (ignored for i = 0). Example: ties (F, T, F) -> "1", "1=", "3"."""
    labels: list[str] = []
    current = 0
    for i, _ in enumerate(order):
        if i > 0 and tie_with_above[i]:
            labels.append(f"{current}=")
        else:
            current = i + 1
            labels.append(str(current))
    return labels


class _Daily:
    """One model's daily sums at one lead as numpy arrays keyed by run date (fast lookups)."""

    def __init__(self, dates: Sequence[date], cols: Mapping[str, np.ndarray]) -> None:
        order = sorted(range(len(dates)), key=lambda i: dates[i])
        self.dates: list[date] = [dates[i] for i in order]
        self.pos = {d: i for i, d in enumerate(self.dates)}
        self.cols = {c: np.asarray(v, dtype="float64")[order] for c, v in cols.items()}
        nl = self.cols["n_large_err"]
        self.has_large = bool(np.isfinite(nl).any())
        self.cols["n_large_err"] = np.nan_to_num(nl, nan=0.0)

    def take(self, dates: Sequence[date]) -> np.ndarray:
        return np.fromiter((self.pos[d] for d in dates if d in self.pos), dtype=np.int64)

    def sums(self, dates: Sequence[date]) -> dict[str, float]:
        i = self.take(dates)
        out = {c: float(v[i].sum()) for c, v in self.cols.items()}
        if not self.has_large:
            out["n_large_err"] = None  # type: ignore[assignment]
        return out

    def daily(self, dates: Sequence[date], column: str) -> np.ndarray:
        """Values on ``dates`` in that order; 0 where the model has no row."""
        v = self.cols[column]
        return np.array([v[self.pos[d]] if d in self.pos else 0.0 for d in dates], dtype="float64")


def _dailies(rows: pd.DataFrame) -> dict[str, _Daily]:
    """Split DAILY_SUMS rows of one lead into per-model _Daily objects (one row per date)."""
    if not len(rows):
        return {}
    model = rows["model"].to_numpy(dtype=object)
    dates = rows["date"].to_numpy(dtype=object)
    # n_close is missing (NaN) in rows written before 24 Dec 2026; a sum over them is NaN, so no share is given
    cols = {c: rows[c].to_numpy(dtype="float64", na_value=np.nan) if c in rows else np.full(len(rows), np.nan) for c in SUMS}
    out = {}
    for m in dict.fromkeys(model):
        i = np.flatnonzero(model == m)
        out[m] = _Daily([dates[k] for k in i], {c: v[i] for c, v in cols.items()})
    return out


def plain_groups(counts: Mapping[str, np.ndarray], n: np.ndarray, models: Sequence[str],
                 key: Sequence[object]) -> dict[str, int]:
    """For the close share of the simple view (24 Dec 2026): the models in groups that cannot be told apart, numbered
    from 1, the group of the highest share. ``counts``: each model's daily number of close forecasts, ``n`` the daily
    number of forecasts, the same for every model. Sorted by the share, best first, a model joins the group above it
    when the 95 % moving-block interval of its paired difference from that group's first model includes zero: the test
    of the ranking (config.TIE_RULE), against the group's first model so that groups do not chain. Empty with
    config.BOOTSTRAP.block_days days of cases or fewer, where every resample repeats the sample. Numbers, not a flag
    per model: a board prints whole percents, and on 24 Dec 2026 in 1,038 of 2,054 rows of the live boards a model with
    the flag shared its printed share with one without, so the page could not tell whose group it was in."""
    nd = np.asarray(n, dtype="float64")
    total = float(nd.sum())
    if not counts or total <= 0 or np.count_nonzero(nd > 0) <= config.BOOTSTRAP.block_days:
        return {}
    order = sorted(counts, key=lambda m: (-float(np.sum(counts[m])) / total, list(models).index(m)))
    out = {order[0]: 1}
    leader = order[0]
    for m in order[1:]:
        iv = bootstrap.paired_intervals((counts[m], counts[leader]), nd, "mae", key=(*key, "plain", m, leader))
        alike = bootstrap.includes_zero(*iv["diff"])
        out[m] = out[leader] + (0 if alike else 1)
        if not alike:
            leader = m
    return out


def score_lead(rows: pd.DataFrame, dates: Sequence[date], *, models: Sequence[str], eligible: set[str],
               reference: str = config.REFERENCE_MODEL, ranked_window: bool = True,
               metric: str = config.RANK_METRIC, has_large: bool = True,
               key: Sequence[object] = (), tie_compare: str | None = None) -> LeadResult:
    """Scores of one lead of one board.

    ``rows``: DAILY_SUMS rows of one (param, region, run_hour, lead_h); ``dates`` the lead's window.
    ``models``: the board's models in registry order. Unranked models are scored on their own dates;
    ranked ones on the common sample.
    """
    window = set(dates)
    r = rows.loc[rows["date"].isin(window)] if len(rows) else rows
    frames = _dailies(r)
    present = [m for m in models if m in frames]
    ranked = [m for m in present if m in eligible]
    common: list[date] = sorted(set.intersection(*(set(frames[m].dates) for m in ranked))) if ranked else []
    cases = int(frames[ranked[0]].sums(common)["n"]) if ranked and common else 0
    num_col = metrics.numerator_column(metric)
    out: dict[str, ModelLead] = {m: ModelLead() for m in models}
    for m in present:
        own = list(frames[m].dates)
        use = common if m in ranked else own
        s = frames[m].sums(use)
        res = out[m]
        res.runs, res.n, res.dates = len(own), int(s["n"]), list(use)
        res.days = int(np.count_nonzero(frames[m].daily(own, "n") > 0)) if own else 0
        res.in_sample = bool(m in ranked and common)
        summary = metrics.summarise(s, has_large=has_large)
        res.rmse, res.mae, res.bias, res.large_err_share, res.close_share = (
            summary["rmse"], summary["mae"], summary["bias"], summary["large_err_share"], summary["close_share"])
        if m == reference or reference not in frames:
            continue
        paired = sorted(set(use) & set(frames[reference].dates))
        if not paired:
            continue
        sm, sr = frames[m].sums(paired), frames[reference].sums(paired)
        res.skill_pct = metrics.skill_pct(metrics.score(metric, sm), metrics.score(metric, sr))
        # With block_days days of station checks or fewer, every resample repeats the sample and the
        # "interval" is the point value. The page showed "+0.2 (+0.2 to +0.2)" for AIGFS with 2 of 7 days,
        # and Greek boards keep days with no checks (n = 0 rows count a present model's run), so
        # count days with checks, not run dates (22 Dec 2026). No interval then.
        n_daily = frames[m].daily(paired, "n")
        if np.count_nonzero(n_daily > 0) > config.BOOTSTRAP.block_days:
            iv = bootstrap.paired_intervals(
                (frames[m].daily(paired, num_col), frames[reference].daily(paired, num_col)),
                n_daily, metric, key=(*key, "skill", m))
            res.skill_lo, res.skill_hi = iv["skill"]
    if ranked_window and ranked and common:
        window_score = {m: metrics.score(metric, frames[m].sums(common)) for m in ranked}
        scored = [m for m in ranked if window_score[m] is not None]
        order = sorted(scored, key=lambda m: (window_score[m], models.index(m)))
        compare = tie_compare or TIE_COMPARE
        if compare not in ("above", "leader"):
            raise ValueError(f"unknown tie_compare {compare!r}")
        ties = [False]
        n_daily = frames[order[0]].daily(common, "n") if order else None
        leader = order[0] if order else None
        for above, m in zip(order, order[1:]):
            other = above if compare == "above" else leader
            iv = bootstrap.paired_intervals(
                (frames[m].daily(common, num_col), frames[other].daily(common, num_col)),
                n_daily, metric, key=(*key, "tie", m, other))
            tie = bootstrap.includes_zero(*iv["diff"])
            ties.append(tie)
            if not tie:
                leader = m
        for m, label in zip(order, competition_ranks(order, ties)):
            out[m].rank = label
    if ranked and common and all(out[m].close_share is not None for m in ranked):
        near = plain_groups({m: frames[m].daily(common, "n_close") for m in ranked}, frames[ranked[0]].daily(common, "n"),
                            models, (*key, "close"))
        for m, group in near.items():
            out[m].close_group = group
    shared_days = int(np.count_nonzero(frames[ranked[0]].daily(common, "n") > 0)) if ranked and common else 0
    return LeadResult(cases=cases, common_dates=common, models=out, shared_days=shared_days)
