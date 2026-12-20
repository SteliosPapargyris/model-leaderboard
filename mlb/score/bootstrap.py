"""Moving-block bootstrap of daily sums, for skill intervals and the tie rule (dossier 6.7, 6.8).

Days are resampled in blocks of config.BOOTSTRAP.block_days consecutive run dates (3 days, the WMO
upper-air block [method-10]); every model on a board is resampled with the same blocks, so the
differences stay paired. The window score is recomputed from the resampled sums (mean of squares,
then the root), and intervals are percentiles at config.BOOTSTRAP.level (95%).

Seeds: every (board, lead, sample size) gets its own generator from config.BOOTSTRAP.seed and a CRC32
of its key, so results do not depend on the order in which boards are built.
"""

from __future__ import annotations

import zlib
from typing import Sequence

import numpy as np

from mlb import config

SPEC = config.BOOTSTRAP


def rng_for(*key: object, seed: int = SPEC.seed) -> np.random.Generator:
    """A generator seeded from ``seed`` and a stable hash of ``key`` (same key, same numbers)."""
    text = "|".join(str(k) for k in key)
    return np.random.default_rng([seed, zlib.crc32(text.encode("utf-8"))])


def block_indices(n: int, *, block: int = SPEC.block_days, n_resamples: int = SPEC.n_resamples,
                  rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap indices, shape (n_resamples, n).

    Block starts are drawn uniformly from 0..n-block (non-circular moving blocks); ceil(n / block)
    blocks are joined and cut to n. With n < block the whole series is one block (no resampling
    variety: the interval collapses to the point value).
    """
    if n <= 0:
        return np.zeros((n_resamples, 0), dtype=np.int64)
    b = min(block, n)
    k = -(-n // b)
    starts = rng.integers(0, n - b + 1, size=(n_resamples, k))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(n_resamples, k * b)
    return idx[:, :n]


def resampled_scores(num: np.ndarray, n: np.ndarray, idx: np.ndarray, metric: str) -> np.ndarray:
    """Window scores for every resample.

    ``num`` and ``n``: shape (models, days) daily sums of the metric numerator (sum_e2 for RMSE,
    sum_abs_e for MAE) and the case count. ``idx``: (resamples, days). Returns (models, resamples);
    a resample with no cases gives NaN.
    """
    num = np.atleast_2d(np.asarray(num, dtype="float64"))
    n = np.atleast_2d(np.asarray(n, dtype="float64"))
    s_num = num[:, idx].sum(axis=-1)
    s_n = n[:, idx].sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(s_n > 0, s_num / s_n, np.nan)
    if metric == "rmse":
        return np.sqrt(ratio)
    if metric == "mae":
        return ratio
    raise ValueError(f"unknown metric {metric!r}")


def percentile_interval(samples: np.ndarray, level: float = SPEC.level) -> tuple[float | None, float | None]:
    """Equal-tailed percentile interval of the finite samples; (None, None) if there are none."""
    s = np.asarray(samples, dtype="float64")
    s = s[np.isfinite(s)]
    if not s.size:
        return None, None
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(s, [a, 1.0 - a])
    return float(lo), float(hi)


def includes_zero(lo: float | None, hi: float | None) -> bool:
    """The tie test of config.TIE_RULE: the interval of the paired difference includes zero."""
    return lo is not None and hi is not None and lo <= 0.0 <= hi


def paired_intervals(num: Sequence[np.ndarray], n: np.ndarray, metric: str, *, key: Sequence[object],
                     level: float = SPEC.level) -> dict[str, tuple[float | None, float | None]]:
    """Intervals for two models on the same days: 'diff' = score_a - score_b and
    'skill' = 100 (1 - score_a / score_b), with b the comparison model (the reference or the model
    ranked above). ``num`` = (num_a, num_b), ``n`` the shared daily case counts."""
    a, b = (np.asarray(x, dtype="float64") for x in num)
    days = a.size
    idx = block_indices(days, rng=rng_for(*key, days))
    sc = resampled_scores(np.vstack([a, b]), np.vstack([n, n]), idx, metric)
    with np.errstate(invalid="ignore", divide="ignore"):
        skill = 100.0 * (1.0 - sc[0] / sc[1])
    return {"diff": percentile_interval(sc[0] - sc[1], level), "skill": percentile_interval(skill, level)}
