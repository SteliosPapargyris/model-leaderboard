"""Matching, QC and scores (scoring module).

Modules: match (PAIRS, match_runs), qc (case-level checks), aggregate (homogenised DAILY_SUMS,
score_runs, windows), metrics (scores from sums, activity), bootstrap (moving blocks), rank (ranks,
ties, skill). The CLI ``score`` command calls mlb.score.aggregate.score_runs.
"""
