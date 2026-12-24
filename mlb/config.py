"""Shared constants: paths, the model registry, parameters, leads, regions, QC and scoring settings.

Sources. Every external fact names where it comes from:

- ``[ai-5]`` and similar: a claim id of the design dossier, docs/RESEARCH_AND_DESIGN.md (section 12
  lists the URL behind each id);
- "probed 18 Dec 2026": a live check made while this file was written (index files, directory
  listings and two GRIB messages; see the scaffold report);
- "proposal": a design choice with no outside source;
- D2, D3, D6, D8: decisions taken by Stelios on 17-18 Dec 2026 (dossier 10.2).

This module is a contract. Other modules import these names; a change is made here first.
All times are timezone-aware UTC.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping

# --------------------------------------------------------------------------------------------------
# Identity and paths
# --------------------------------------------------------------------------------------------------

#: User-Agent for every outgoing request; no personal data (task brief, 18 Dec 2026).
USER_AGENT = "model-leaderboard/0.1"

#: Bumped when a scoring rule changes, so the page can mark scores from before and after.
METHOD_VERSION = "1"

ROOT = Path(__file__).resolve().parent.parent
#: Data root. The server sets MLB_DATA to its own volume; tests pass ``data_dir`` explicitly.
DATA = Path(os.environ.get("MLB_DATA", str(ROOT / "data")))
#: Static page sources (HTML, JS, CSS) live here; the site owns the files inside.
SITE = ROOT / "site"
#: Local preview copy of the built data (git-ignored).
SITE_DATA_DEV = SITE / "data"


@dataclass(frozen=True)
class DataPaths:
    """The folders under one data root. Use :func:`data_paths` to get one.

    Layout (one file per unit of work, written atomically by :mod:`mlb.io`):

    - ``stations/stations.parquet``                 STATIONS table
    - ``obs/<YYYYMMDD>.parquet``                     OBS rows whose obs_time falls on that UTC day
    - ``fc/<model>/<YYYYMMDDHH>.parquet``            FC rows of one model run
    - ``fc/<model>/<YYYYMMDDHH>.prov.json``          provenance of that run (URLs, ranges, sha256, GRIB keys)
    - ``pairs/<YYYYMMDDHH>.parquet``                 PAIRS rows of one run time, all models
    - ``scores/daily_sums/<YYYYMMDD>.parquet``       DAILY_SUMS rows of the runs started that UTC day
    - ``scores/station_qc/<YYYYMMDDHH>.parquet``     rolling-blacklist statistics of one run (mlb.score.match)
    - ``site_build/``                                the static bundle: page files plus data/ (manifest.json,
                                                     boards/..., stations.*.json)
    - ``grids/``                                     cached station lookups per model grid
    - ``raw/<source>/``                              raw downloads kept for a while (e.g. 30 days of SYNOP BUFR)
    - ``tmp/``                                       scratch; files are deleted after extraction
    """

    root: Path

    @property
    def stations(self) -> Path:
        return self.root / "stations"

    @property
    def obs(self) -> Path:
        return self.root / "obs"

    @property
    def fc(self) -> Path:
        return self.root / "fc"

    @property
    def fc_rain(self) -> Path:
        """``fc_rain/<model>/<YYYYMMDDHH>.parquet``: 24 h forecast rain at the stations (mlb.fc.rain)."""
        return self.root / "fc_rain"

    @property
    def pairs(self) -> Path:
        return self.root / "pairs"

    @property
    def pairs_rain(self) -> Path:
        """``pairs_rain/<YYYYMMDDHH>.parquet``: 24 h rain forecasts matched with SYNOP totals (mlb.score.rain)."""
        return self.root / "pairs_rain"

    @property
    def rain_sums(self) -> Path:
        """``scores/rain_sums/<YYYYMMDD>.parquet``: daily contingency counts of the rain board."""
        return self.root / "scores" / "rain_sums"

    @property
    def scores(self) -> Path:
        return self.root / "scores"

    @property
    def daily_sums(self) -> Path:
        return self.root / "scores" / "daily_sums"

    @property
    def site_build(self) -> Path:
        return self.root / "site_build"

    @property
    def grids(self) -> Path:
        return self.root / "grids"

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def tmp(self) -> Path:
        return self.root / "tmp"

    def ensure(self) -> "DataPaths":
        """Create every folder; returns self."""
        for p in (self.stations, self.obs, self.fc, self.pairs, self.daily_sums, self.site_build,
                  self.grids, self.raw, self.tmp):
            p.mkdir(parents=True, exist_ok=True)
        return self


def data_paths(data_dir: Path | str | None = None) -> DataPaths:
    """Folders under ``data_dir``, or under :data:`DATA` when it is None."""
    return DataPaths(Path(data_dir) if data_dir is not None else DATA)


# --------------------------------------------------------------------------------------------------
# Runs, leads, windows (dossier 6.3, 6.6)
# --------------------------------------------------------------------------------------------------

#: Run hours scored in phase 1; 00 and 12 UTC runs sit on separate boards [method-3].
RUN_HOURS: tuple[int, ...] = (0, 12)
#: Leads +6 to +240 h every 6 h: 40 leads [method-3]. Step 0 is never scored.
LEADS: tuple[int, ...] = tuple(range(6, 241, 6))
# Leads matched per step in score.match.match_run, so a full 40-lead run never sits in memory at once
# (proposal, 20 Dec 2026: the jobs run under MemoryMax=4G; see RECORD.md for the measured peaks).
MATCH_LEAD_CHUNK: int = 4
# match rebuilds a run in full when a model with its own orography lacks cell heights in its FC file, another run
# of it can supply them, and more than this share of its T and Td pairs carry no_height (21 Dec 2026: before the
# fix in score.match.borrow_orography such a run lost all its T and Td cases; S3 503s left 13 IFS and AIFS runs
# of the back-fill so). After the rebuild the share is small, so the rule stops by itself.
HEIGHT_GAP_REBUILD_SHARE: float = 0.5
# At most this many unseen DWD SYNOP files (the oldest) per poll in obs.synop_dwd.poll_dwd, so a backlog drains
# over several polls and each one saves what it did (21 Dec 2026: the server's polls ran past their 15 min limit
# over a whole day of files and were stopped before saving anything). A live poll sees a few new files. Measured
# on 278 stored files over a full archive: one poll over all 278 peaked at 1.32 GB; steps of 20 or 100 files
# inside one poll peaked higher (1.99 and 1.75 GB), because each step merges into the whole day file again.
DWD_POLL_MAX_FILES: int = 100
# DuckDB in the export (export.json_export.pairs_numbers): its own memory cap and threads, spilling to TMPDIR past
# the cap. Without them DuckDB sizes itself from the whole machine, and on the server the kernel throttled it at
# the score job's MemoryHigh=4G instead (21 Dec 2026: 4.25 GB in use, 259,185 memory.high events). Local check on
# 2.87 M pairs: the same 50 JSON files with no cap and at 2GB, 300MB and 150MB; 60MB fails (out of memory). The
# server holds about 20 times more pairs, so the floor there may be 1.2 to 3 GB: 3GB, under the job's 4G.
DUCKDB_MEMORY_LIMIT: str = "3GB"
DUCKDB_THREADS: int = 2
# DuckDB's spill on the 20 GB volume may not pass this (21 Dec 2026: one query spilled 12 GiB, the space it was
# allowed, and failed); past it the export fails and the volume stays free for the other jobs.
DUCKDB_MAX_TEMP: str = "4GiB"
#: The export's pairs query runs in this many lead ranges per run hour and parameter. 22 Dec 2026: with the
#: 30-day window full, one range per (run hour, parameter) spilled just over DUCKDB_MAX_TEMP on the server and
#: about half the score runs from 21 Dec 16:30 CET failed. Every grouping holds lead_h, so the ranges are disjoint.
EXPORT_LEAD_CHUNKS: int = 4
#: Headline columns: day 1, 3, 5, 7 and 10 (dossier 6.3, 7.2).
HEADLINE_LEADS: tuple[int, ...] = (24, 72, 120, 168, 240)
#: A lead L of a run started at t is scored at t + L + SCORE_DELAY_H (dossier 5.6, obs recommendation).
SCORE_DELAY_H = 2
#: Scores stay provisional for this many days after the valid time, then are final (dossier 5.6).
PROVISIONAL_DAYS = 5
#: Runs whose pairs or sums may still change: 10 days of leads + PROVISIONAL_DAYS + 1 day margin
#: (derived: 240 h / 24 + 5 + 1 = 16). `match` and `score` default to the runs of these days.
RESCORE_LOOKBACK_DAYS = 16
#: Alert when a run is still missing this long after its usual time (dossier 5.6).
ALERT_LATE_H = 2.0


@dataclass(frozen=True)
class WindowSpec:
    """A scoring window over run dates (the UTC date of run_init)."""

    id: str
    days: int
    ranked: bool
    label: str


#: 30 days ranked by default; 7 days only as unranked "recent form" (dossier 6.6). Never rank one day.
WINDOWS: tuple[WindowSpec, ...] = (
    WindowSpec("30d", 30, True, "30 days"),
    WindowSpec("7d", 7, False, "7 days, recent form"),
)
DEFAULT_WINDOW = "30d"
#: While a window holds fewer run dates (with any scored case) than its days, its boards are a demo:
#: never ranked, every present model shown on the cases all of them share at each lead, and the page
#: says "Demo, not ranked" (20 Dec 2026; a short test window cannot be ranked honestly).
DEMO_UNTIL_FULL_WINDOW: bool = True

# --------------------------------------------------------------------------------------------------
# Parameters (dossier 6.1, 6.2; decisions D2 and D3)
# --------------------------------------------------------------------------------------------------

#: D2: rank on RMSE; MAE and bias are always shown. Switch to "mae" here.
RANK_METRIC: Literal["rmse", "mae"] = "rmse"
#: D3: apply WMO lapse rates at scoring time; raw forecasts are always stored (PAIRS.fc_raw).
HEIGHT_CORRECTION = True
#: WMO lapse rates, K per metre, added as rate * (z_model - z_station) [method-2].
LAPSE_RATES: Mapping[str, float] = MappingProxyType({"t2m": 0.0065, "td2m": 0.0012})


@dataclass(frozen=True)
class ParamSpec:
    """One board parameter.

    ``value_unit`` is the archive unit of observations and forecasts; ``error_unit`` the unit of
    scores. ``gross_limit`` is the gross-departure limit from the multi-model median (QC step 4),
    in ``gross_limit_unit``; None means range checks only. ``large_error`` is the threshold of the
    large-error share |f - o| > threshold, in ``error_unit``; None means the share is not shown.
    ``close`` is the tolerance of the close share |f - o| <= close, in ``error_unit`` (the simple view
    of the page, 24 Dec 2026).
    """

    id: str
    label: str
    value_unit: str
    error_unit: str
    rank_metric: str
    shown: tuple[str, ...]
    gross_limit: float | None
    gross_limit_unit: str | None
    lapse_rate_k_per_m: float | None
    large_error: float | None
    close: float
    phase: int
    claims: tuple[str, ...]


#: ``shown`` lists activity for all four since 23 Dec 2026: RMSE is never shown without bias and activity (methodology,
#: the RMSE caveat), and the page showed it for temperature only. A display change, not a method change.
PARAMS: Mapping[str, ParamSpec] = MappingProxyType({
    "t2m": ParamSpec(
        id="t2m", label="2 m temperature", value_unit="degC", error_unit="K",
        rank_metric=RANK_METRIC, shown=("bias", "mae", "activity", "large_err_share"),
        gross_limit=25.0, gross_limit_unit="K",
        lapse_rate_k_per_m=LAPSE_RATES["t2m"] if HEIGHT_CORRECTION else None,
        large_error=5.0, close=2.0, phase=1, claims=("method-2", "method-5", "method-7", "method-29")),
    "td2m": ParamSpec(
        id="td2m", label="2 m dewpoint", value_unit="degC", error_unit="K",
        rank_metric=RANK_METRIC, shown=("bias", "mae", "activity"),
        # WMO gives the dewpoint gross check as 20 g/kg of specific humidity [method-5].
        gross_limit=20.0, gross_limit_unit="g/kg",
        lapse_rate_k_per_m=LAPSE_RATES["td2m"] if HEIGHT_CORRECTION else None,
        large_error=None, close=2.0, phase=1, claims=("method-2", "method-5", "method-7")),
    "wspd10": ParamSpec(
        id="wspd10", label="10 m wind speed", value_unit="m/s", error_unit="m/s",
        rank_metric=RANK_METRIC, shown=("bias", "mae", "activity", "large_err_share"),
        gross_limit=15.0, gross_limit_unit="m/s", lapse_rate_k_per_m=None,
        # 5 knots is 2.57 m/s; errors are on a 0.1 m/s grid, so at most 2.5 m/s is at most 5 knots
        large_error=4.0, close=2.5, phase=1, claims=("method-5", "method-7", "method-29")),
    "mslp": ParamSpec(
        id="mslp", label="Mean sea level pressure", value_unit="hPa", error_unit="hPa",
        rank_metric=RANK_METRIC, shown=("bias", "mae", "activity", "large_err_share"),
        # "range checks only; a high-station cut-off has no source" (dossier 6.2).
        gross_limit=None, gross_limit_unit=None, lapse_rate_k_per_m=None,
        large_error=5.0, close=2.0, phase=1, claims=("method-7", "method-29")),
})
PARAM_IDS: tuple[str, ...] = tuple(PARAMS)


@dataclass(frozen=True)
class VariableSpec:
    """A variable that may appear in OBS or FC rows. ``period`` variables need period_h / accum_h."""

    id: str
    unit: str
    period: bool
    phase: int
    doc: str


#: Variable vocabulary of OBS.variable and FC.variable. Phase 1 scores the four PARAMS; the others
#: may be archived now so later phases have history (dossier 4.5, 6.1).
VARIABLES: Mapping[str, VariableSpec] = MappingProxyType({
    "t2m": VariableSpec("t2m", "degC", False, 1, "2 m air temperature"),
    "td2m": VariableSpec("td2m", "degC", False, 1, "2 m dewpoint temperature"),
    "wspd10": VariableSpec("wspd10", "m/s", False, 1, "10 m wind speed (forecasts: from u and v at the cell)"),
    "mslp": VariableSpec("mslp", "hPa", False, 1, "pressure reduced to mean sea level"),
    "rh2m": VariableSpec("rh2m", "%", False, 2, "2 m relative humidity"),
    "wdir10": VariableSpec("wdir10", "deg", False, 2, "10 m wind direction, degrees from north"),
    "psta": VariableSpec("psta", "hPa", False, 2, "station-level pressure (QC range 300-1100 hPa)"),
    "precip": VariableSpec("precip", "mm", True, 2, "precipitation total over period_h / accum_h hours ending at the time"),
    "gust10": VariableSpec("gust10", "m/s", True, 3, "10 m gust, maximum over period_h / accum_h hours ending at the time"),
    "cloud_okta": VariableSpec("cloud_okta", "okta", False, 2, "total cloud cover in oktas"),
})

# --------------------------------------------------------------------------------------------------
# Regions (decided 17 Dec 2026; rules in dossier 7.2 and 4.4). The stations module does the tagging.
# --------------------------------------------------------------------------------------------------

#: Europe tab box (lat_min, lat_max, lon_min, lon_max), bounds inclusive: the box of the 20 Dec 2026 brief,
#: the one mlb.obs.stations tags with (EUROPE_LAT, EUROPE_LON). Replaces the ARPEGE box [nwp-24] proposal.
EUROPE_BOX: tuple[float, float, float, float] = (34.0, 72.0, -25.0, 45.0)
#: ICAO prefix of Greek airports [obs-32].
GREECE_ICAO_PREFIX = "LG"
#: Greek SYNOP stations with a 12 UTC report on 17 Dec 2026 [obs-21]; a test sample, not the full list.
GREECE_SYNOP_SEEN = ("16622", "16641", "16682", "16716", "16743", "16749", "16754")


@dataclass(frozen=True)
class RegionSpec:
    """A region tab. ``column`` is the boolean STATIONS / PAIRS column; None means every station."""

    id: str
    label: str
    column: str | None
    rule: str


# The rule texts are the region menu's hover titles. 23 Dec 2026 (review): plain words, no code paths; the Greek
# text now says what mlb.obs.stations.is_greek does (WMO 16600 to 16799 or ICAO LG), not a station-metadata country.
REGIONS: Mapping[str, RegionSpec] = MappingProxyType({
    "global": RegionSpec("global", "Global", None, "Every station that passes the station screening."),
    "europe": RegionSpec(
        "europe", "Europe", "is_europe",
        "Stations inside 34 to 72° N and 25° W to 45° E, edges included, with a European identifier: "
        "the first letters of an ICAO airport code, a WMO block or number range, or a WIGOS issuer "
        "(Turkey and Cyprus in; Georgia, Armenia, Azerbaijan, Ceuta and Melilla out)."),
    "greece": RegionSpec(
        "greece", "Greece", "is_greece",
        "Stations in Greece: SYNOP stations with a WMO number from 16600 to 16799, the Greek range "
        "[obs-21], and airports whose ICAO code starts with LG [obs-32]."),
})
REGION_IDS: tuple[str, ...] = tuple(REGIONS)

# --------------------------------------------------------------------------------------------------
# QC, sample and statistics (dossier 6.2 to 6.8)
# --------------------------------------------------------------------------------------------------

#: Drop a station from the T and Td boards when any model cell differs from it by this much or more
#: (proposal after ECMWF's limit [method-5]).
MAX_HEIGHT_DIFF_M = 500.0
#: Dewpoint plausibility floor, in per cent of relative humidity computed from the observed T and Td
#: (WMO Magnus over water). A Td case whose observed RH is below it gets the QC bit ``range``.
#: PROPOSAL from the 20 Dec 2026 archive (review N2): of 111,713 scored Td cases, the 23 with
#: RH under 2 % all came from 4 broken sensors (Kolding 06108 Td -53.9 at T 5.9; Battambang 48962;
#: Ponce TJPS; 38178 Td -70.3), and the next lowest were 3 % (Tibetan plateau 55773) and 8 to 12 %
#: (Catalina KAVX in an offshore dry spell that KLAX, KNTD and KCRQ also saw). A fixed 15 K dewpoint
#: departure limit was rejected because it would also cut KAVX and San Nicolas KNSI. None to switch off.
TD_MIN_RH_PCT: float | None = 2.0
#: Ask a DEM (mlb.obs.dem, Open-Meteo elevation API) for every station's ground height when the
#: catalogue is built, to find heights given in feet (review N3, 20 Dec 2026). Results are
#: cached per station. False skips it (no feet check).
STATION_DEM_CHECK: bool = True
#: Use the report nearest the valid time within plus or minus this many minutes [landscape-9]; SYNOP before METAR.
REPORT_WINDOW_MIN = 30
#: A station needs this share of its reports in the window [method-6].
STATION_AVAILABILITY = 0.90
#: A model with under this share of expected runs in the window is listed below the line (proposal, 6.5).
MODEL_RUN_AVAILABILITY = 0.90
#: On a demo board (not ranked yet), a model joins the like-for-like group at a lead when it has at least this
#: share of the run dates of the best-covered model there; else it is shown on its own runs. 0.5, Stelios,
#: 21 Dec 2026 (option A): at 0.9 the reference IFS, 26 of 29 days at +72 h, was put apart like ICON with 1 to 2.
DEMO_SAMPLE_MIN_SHARE = 0.5
#: A full window is ranked only when at least this many models pass MODEL_RUN_AVAILABILITY, the reference model
#: among them; until then it stays a preview. 22 Dec 2026: with "some model passes" the dewpoint board, Global,
#: 00 UTC, ranked GFS alone as rank 1 (IFS 28, AIFS 21 of 30 runs at +24 h, both below the 90 % test).
MIN_RANKED_MODELS = 3
#: Station pressure range check, hPa [method-28].
STATION_PRESSURE_RANGE_HPA: tuple[float, float] = (300.0, 1100.0)
#: D6: reference model for skill scores and paired-difference intervals.
REFERENCE_MODEL = "ifs025"

#: The yardstick of the simple view (24 Dec 2026): what one gets without a forecast, by always giving each station's
#: average of the window's other days at the same hour (json_export.pairs_numbers). It needs as many days at a station as
#: the activity does (metrics.ACTIVITY_MIN_CASES), and a board gives it only where those stations hold at least this share
#: of the shared sample's checks (a proposal). "No change since the start of the run" was tried first and dropped the same day: once two days are
#: less alike than a correlation of 0.5 it misses by more than the average does, so at long range every model looked
#: better than it is, and it needs reports from before our archive began.
USUAL_MIN_SHARE = 0.6

#: Days with station checks a lead time needs before the simple view puts models in groups and calls one closest (a
#: proposal, 24 Dec 2026). On fewer days the interval of 3-day blocks is far too narrow: of six equal models, simulated
#: with 60 checks a day, rank.plain_groups put one alone in front in 30 % of 600 cases with 5 days, 6 % with 10 and 1 %
#: with 19 (35, 10 and 5 % where the days had a correlation of 0.3). site/simple.js holds the same number (MIN_DAYS).
GROUP_MIN_DAYS = 10


@dataclass(frozen=True)
class BootstrapSpec:
    """Moving-block bootstrap of daily paired differences against REFERENCE_MODEL (dossier 6.7)."""

    block_days: int = 3          # WMO upper-air block length [method-10]
    level: float = 0.95          # 95% intervals (dossier 6.7)
    n_resamples: int = 1000      # proposal, no source
    seed: int = 20261218         # proposal: a fixed seed keeps intervals reproducible


BOOTSTRAP = BootstrapSpec()
#: Tie rule (proposal, 6.8): a model shares the rank above it ("1=") when the 95% interval of their
#: paired difference includes zero. Skill: SS = 100 * (1 - score / score_ref) (6.8).
TIE_RULE = "interval_includes_zero"

#: How often each job runs, minutes (dossier 5.6; scorer and publisher are proposals).
CADENCE_MIN: Mapping[str, int] = MappingProxyType(
    {"fc_fetch": 10, "obs_poll": 5, "score": 30, "publish_max_every": 180})

# --------------------------------------------------------------------------------------------------
# Models (dossier 3.1 to 3.5, 5.2, 5.5, 6.2, 7.6; D8: IFS at 0.25 only)
# --------------------------------------------------------------------------------------------------

Kind = Literal["AI", "NWP"]

#: Field ids used in ModelSpec.native: our name -> the native name on the feed.
NATIVE_FIELD_IDS = ("t2m", "td2m", "rh2m", "u10", "v10", "mslp", "orog")


@dataclass(frozen=True)
class ModelSpec:
    """One model in the registry.

    ``native`` maps our field ids (NATIVE_FIELD_IDS) to the feed's own names: a GRIB shortName for
    ECMWF, "VAR:level" as in a NOAA .idx line, a DWD v1 folder name, an ECCC "{Var}_{Level}" file-name
    part, or a NetCDF variable name for CIRA. ``derived`` lists variables computed from native fields:
    wind speed from u and v for every model, and AICON dewpoint from T and RH (dossier 3.5 rule).
    ``orography`` is the native field giving the cell height (None when the feed has none);
    ``orography_from`` names the model whose orography the matcher uses instead, only where the cell
    coordinates are equal (dossier 6.2 proposal). ``delay_h`` is (first files, run complete) after run
    time for 00 UTC runs, derived from the dossier 5.5 timeline. ``fetcher_module`` must define
    ``make_fetcher(model_id: str, **kwargs) -> mlb.fc.base.Fetcher``. ``name`` and ``version`` are plain
    display labels without brackets or claim ids (the sources sit in ``claims``); ``version`` is also the
    default of FC.model_version, "" when unknown.
    """

    id: str
    name: str
    kind: Kind
    producer: str
    ic_tag: str
    ic_verified: bool
    ic_note: str
    cycles: tuple[int, ...]
    step_h: int
    step_note: str
    max_lead_h: Mapping[int, int]
    native: Mapping[str, str]
    derived: Mapping[str, tuple[str, ...]]
    orography: str | None
    orography_from: str | None
    grid: str
    version: str
    delay_h: tuple[float, float]
    fetcher_module: str
    route: str
    licence: str
    credit: str
    claims: tuple[str, ...]
    notes: str = ""
    #: A few words beside the kind, for a model that is not of one kind alone; "" for the rest.
    kind_note: str = ""

    @property
    def variables(self) -> tuple[str, ...]:
        """Board parameters this model joins: native or derived, in PARAMS order."""
        have = set(self.native) | set(self.derived)
        return tuple(p for p in PARAMS if p in have)

    def scored_cycles(self) -> tuple[int, ...]:
        """Run hours that are both on the feed and in RUN_HOURS."""
        return tuple(h for h in RUN_HOURS if h in self.cycles)

    def leads_for(self, cycle: int) -> tuple[int, ...]:
        """LEADS up to this cycle's max lead; empty when the cycle is not on the feed."""
        top = self.max_lead_h.get(cycle)
        return tuple(lead for lead in LEADS if top is not None and lead <= top)


def _hours(*runs: int, lead: int) -> Mapping[int, int]:
    return MappingProxyType({h: lead for h in runs})


_WIND = {"wspd10": ("u10", "v10")}

_ECMWF_LICENCE = "CC BY 4.0 plus ECMWF terms; no clause against publishing scores [ai-7, nwp-1, nwp-7]"
_ECMWF_CREDIT = ("This service is based on data and products of the European Centre for Medium-Range "
                 "Weather Forecasts (ECMWF). We changed the data: station values and scores are derived "
                 "from them.")
_NOAA_LICENCE = "NOAA/NWS open data, public domain; attribution requested; no implied endorsement [ai-15, nwp-11]"
_NOAA_CREDIT = ("{name}: NOAA/NWS data, public domain. NOAA does not endorse this site; the station values "
                "and scores are modified data, not original or official NOAA products.")
_DWD_LICENCE = "CC BY 4.0 [ai-21, nwp-18]"
_DWD_CREDIT = ("Source: Deutscher Wetterdienst (DWD), {name}, CC BY 4.0; station values and scores derived "
               "from the data.")
_ECCC_LICENCE = "ECCC End-use Licence: commercial use allowed, attribution, no implied endorsement [ai-30, nwp-22]"
_ECCC_CREDIT = "Data Source: Environment and Climate Change Canada. ECCC does not endorse this site."

MODELS: Mapping[str, ModelSpec] = MappingProxyType({
    "ifs025": ModelSpec(
        id="ifs025", name="IFS 0.25", kind="NWP", producer="ECMWF",
        ic_tag="own", ic_verified=True, ic_note="NWP model with its own analysis.",
        cycles=(0, 6, 12, 18), step_h=6, step_note="3 h to 144 h, then 6 h [nwp-3, nwp-8]",
        max_lead_h=MappingProxyType({0: 360, 6: 144, 12: 360, 18: 144}),
        native=MappingProxyType({"t2m": "2t", "td2m": "2d", "u10": "10u", "v10": "10v", "mslp": "msl",
                                 "orog": "z"}),
        derived=MappingProxyType(_WIND),
        orography="z", orography_from=None,
        grid=("regular_ll 0.25 deg, 1440 x 721; header lat 90 to -90, first lon 180.0, last lon 179.75 "
              "(probed 18 Dec 2026)"),
        version="IFS 50r1", delay_h=(6.5, 7.6), fetcher_module="mlb.fc.ecmwf",
        route=("data.ecmwf.int/forecasts/{YYYYMMDD}/{HH}z/ifs/0p25/oper/{YYYYMMDDHH}0000-{step}h-oper-fc.grib2 "
               "with a JSON .index beside each file; AWS mirror bucket ecmwf-forecasts [nwp-4, nwp-6]; "
               "path and index probed 18 Dec 2026"),
        licence=_ECMWF_LICENCE, credit=_ECMWF_CREDIT,
        claims=("ai-2", "nwp-1", "nwp-3", "nwp-4", "nwp-5", "nwp-6", "nwp-7", "nwp-8"),
        notes=("Surface z (geopotential, m**2 s**-2) is in the step-0 file (index and GRIB probed "
               "18 Dec 2026), so cell height = z / g. D8: 0.25 deg only.")),
    "aifs_single": ModelSpec(
        id="aifs_single", name="AIFS Single", kind="AI", producer="ECMWF",
        ic_tag="IFS", ic_verified=True,
        ic_note=("Model card: IFS fields are interpolated to N320 'for fine-tuning and initialisation of the "
                 "model during inference' (huggingface.co/ecmwf/aifs-single-2.0, read 18 Dec 2026)."),
        cycles=(0, 6, 12, 18), step_h=6, step_note="6 h [ai-3]",
        max_lead_h=_hours(0, 6, 12, 18, lead=360),
        native=MappingProxyType({"t2m": "2t", "td2m": "2d", "u10": "10u", "v10": "10v", "mslp": "msl",
                                 "orog": "z"}),
        derived=MappingProxyType(_WIND),
        orography="z", orography_from=None,
        grid=("regular_ll 0.25 deg, 1440 x 721 [ai-4]; header lat 90 to -90, first lon 180.0, last lon "
              "179.75 (probed 18 Dec 2026)"),
        version="AIFS Single v2", delay_h=(5.33, 5.5), fetcher_module="mlb.fc.ecmwf",
        route=("data.ecmwf.int/forecasts/{YYYYMMDD}/{HH}z/aifs-single/0p25/oper/{YYYYMMDDHH}0000-{step}h-oper-fc.grib2 "
               "with a JSON .index; AWS mirror bucket ecmwf-forecasts [ai-1, ingest-20]; path and index "
               "probed 18 Dec 2026"),
        licence=_ECMWF_LICENCE, credit=_ECMWF_CREDIT,
        claims=("ai-1", "ai-2", "ai-3", "ai-4", "ai-5", "ai-7", "ai-38"),
        notes="Orography z only in the step-0 file [ai-38]; confirmed in the 0 h index, 18 Dec 2026."),
    "gfs025": ModelSpec(
        id="gfs025", name="GFS 0.25", kind="NWP", producer="NOAA NCEP",
        ic_tag="own", ic_verified=True, ic_note="NWP model with its own analysis.",
        cycles=(0, 6, 12, 18), step_h=3, step_note="1 h to 120 h, then 3 h [nwp-9]",
        max_lead_h=_hours(0, 6, 12, 18, lead=384),
        native=MappingProxyType({"t2m": "TMP:2 m above ground", "td2m": "DPT:2 m above ground",
                                 "rh2m": "RH:2 m above ground", "u10": "UGRD:10 m above ground",
                                 "v10": "VGRD:10 m above ground", "mslp": "PRMSL:mean sea level",
                                 "orog": "HGT:surface"}),
        derived=MappingProxyType(_WIND),
        orography="HGT:surface", orography_from=None,
        grid=("regular_ll 0.25 deg, 1440 x 721; header lat 90 to -90, lon 0 to 359.75, standard scanning, "
              "complex packing with spatial differencing (TMP 2 m of f006, run 2026-12-18 00 UTC, probed "
              "18 Dec 2026); still take the grid from each header (dossier 5.3)"),
        version="", delay_h=(3.55, 5.22), fetcher_module="mlb.fc.gfs",
        route=("noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{YYYYMMDD}/{HH}/atmos/gfs.t{HH}z.pgrb2.0p25.f{FFF} "
               "with a .idx beside each file [nwp-9, nwp-11]; idx probed 18 Dec 2026"),
        licence=_NOAA_LICENCE, credit=_NOAA_CREDIT.format(name="GFS"),
        claims=("nwp-9", "nwp-10", "nwp-11"),
        notes="HGT:surface is in every step's idx (f000 'anl', f006, f240; probed 18 Dec 2026)."),
    "aigfs": ModelSpec(
        id="aigfs", name="AIGFS", kind="AI", producer="NOAA NCEP",
        ic_tag="GFS", ic_verified=False,
        ic_note=("Unverified: the implementation notice SCN 25-89 (read 18 Dec 2026) says the model is based on "
                 "GraphCast but does not name its initial conditions."),
        cycles=(0, 6, 12, 18), step_h=6, step_note="6 h [ai-11]",
        max_lead_h=_hours(0, 6, 12, 18, lead=384),
        native=MappingProxyType({"t2m": "TMP:2 m above ground", "u10": "UGRD:10 m above ground",
                                 "v10": "VGRD:10 m above ground", "mslp": "PRMSL:mean sea level"}),
        derived=MappingProxyType(_WIND),
        orography=None, orography_from="gfs025",
        grid=("regular_ll 0.25 deg, 1440 x 721, lat 90 to -90, lon 0 to 359.75, same header as GFS 0.25 "
              "(probed 20 Dec 2026); the fetcher fills cell_elev_m from GFS 0.25 HGT:surface of the same run"),
        version="AIGFS v1.1", delay_h=(3.7, 4.32), fetcher_module="mlb.fc.aigfs",
        route=("nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod/aigfs.{YYYYMMDD}/{HH}/model/atmos/grib2/"
               "aigfs.t{HH}z.sfc.f{FFF}.grib2 with a .idx [ai-9, ai-11]; f006 idx probed 18 Dec 2026; "
               "backup Open-Meteo data_run [ingest-16]"),
        licence=_NOAA_LICENCE, credit=_NOAA_CREDIT.format(name="AIGFS"),
        claims=("ai-9", "ai-10", "ai-11", "ai-13", "ai-15", "ai-38"),
        notes=("NOMADS only: one request at a time, at least 5 s apart, back off 60 s on 403/429/503. The sfc "
               "idx holds 6 records: UGRD and VGRD 10 m, TMP 2 m, PRMSL, APCP twice; no dewpoint or "
               "orography (probed 18 Dec 2026). NOMADS listing title shows /aigfs/v1.1/; sfc files 03:37 to "
               "04:14 UTC for 00Z (probed 20 Dec 2026).")),
    "icon": ModelSpec(
        id="icon", name="ICON", kind="NWP", producer="DWD",
        ic_tag="own", ic_verified=True, ic_note="NWP model with its own analysis.",
        cycles=(0, 6, 12, 18), step_h=3, step_note="1 h to 78 h, then 3 h [nwp-16]",
        max_lead_h=MappingProxyType({0: 180, 6: 120, 12: 180, 18: 120}),
        native=MappingProxyType({"t2m": "T_2M", "td2m": "TD_2M", "rh2m": "RELHUM_2M", "u10": "U_10M",
                                 "v10": "V_10M", "mslp": "PMSL", "orog": "HSURF"}),
        derived=MappingProxyType(_WIND),
        orography="HSURF", orography_from=None,
        grid=("ICON icosahedral grid #26, 2,949,120 cells; exact cell centres from icon-downloads.mpimet.mpg.de "
              "grids/public/edzw/icon_grid_0026_R03B07_G.nc (clon, clat float64), GRIB CLAT/CLON (16-bit) only "
              "as fallback (probed 20 Dec 2026); nearest cell by a unit-sphere KD-tree [ingest-24, ingest-28]"),
        version="", delay_h=(2.63, 3.33), fetcher_module="mlb.fc.dwd",
        route=("opendata.dwd.de/weather/nwp/v1/m/icon/p/{VAR}/r/{YYYY-MM-DD}T{HH}:00/s/PT{FFF}H00M.grib2 "
               "[nwp-14]; listing probed 18 Dec 2026 (HSURF only at PT000H00M); DWD keeps about 4 runs"),
        licence=_DWD_LICENCE, credit=_DWD_CREDIT.format(name="ICON"),
        claims=("nwp-14", "nwp-15", "nwp-16", "nwp-17", "nwp-18", "ingest-24"),
        notes="Watch the grid number and UUID; re-map on change (dossier 5.3)."),
    "aicon": ModelSpec(
        id="aicon", name="AICON", kind="AI", producer="DWD",
        ic_tag="ICON", ic_verified=False,
        ic_note=("Unverified: sources read on 18 Dec 2026 say AICON is initialised every 3 h like ICON-Global "
                 "but do not name the analysis product."),
        cycles=(0, 6, 12, 18), step_h=3, step_note="3 h [ai-21]",
        max_lead_h=MappingProxyType({0: 180, 6: 120, 12: 180, 18: 120}),
        native=MappingProxyType({"t2m": "T_2M", "rh2m": "RELHUM_2M", "u10": "U_10M", "v10": "V_10M",
                                 "mslp": "PMSL"}),
        derived=MappingProxyType({**_WIND, "td2m": ("t2m", "rh2m")}),
        orography=None, orography_from="icon",
        grid=("same ICON grid #26 as ICON [ingest-24]; the aicon folder has no CLAT, CLON or HSURF (listing "
              "probed 18 Dec 2026); the fetcher checks the grid UUID of every message and uses ICON's exact "
              "centres from the MPI-M grid file (probed 20 Dec 2026)"),
        version="", delay_h=(2.97, 3.03), fetcher_module="mlb.fc.dwd",
        route=("opendata.dwd.de/weather/nwp/v1/m/aicon/p/{VAR}/r/{YYYY-MM-DD}T{HH}:00/s/PT{FFF}H00M.grib2 "
               "[ai-21]; 00 UTC run of 18 Dec listed PT000H00M to PT180H00M every 3 h (probed 18 Dec 2026)"),
        licence=_DWD_LICENCE, credit=_DWD_CREDIT.format(name="AICON"),
        claims=("ai-21", "ingest-24"),
        notes="Dewpoint from T_2M and RELHUM_2M with the WMO-No. 8 Magnus form (mlb.fc.base.dewpoint_from_rh)."),
    "gdps": ModelSpec(
        id="gdps", name="GEM GDPS", kind="NWP", producer="ECCC",
        ic_tag="own", ic_verified=True, ic_note="NWP model with its own analysis.",
        cycles=(0, 12), step_h=3, step_note="1 h to 84 h, then 3 h [nwp-20, nwp-21]",
        max_lead_h=_hours(0, 12, lead=240),
        native=MappingProxyType({"t2m": "AirTemp_AGL-2m", "td2m": "DewPoint_AGL-2m",
                                 "rh2m": "RelativeHumidity_AGL-2m", "u10": "WindU_AGL-10m",
                                 "v10": "WindV_AGL-10m", "mslp": "Pressure_MSL",
                                 "orog": "GeopotentialHeight_Sfc"}),
        derived=MappingProxyType(_WIND),
        orography="GeopotentialHeight_Sfc", orography_from=None,
        grid="regular_ll 0.15 deg, 2400 x 1201 [nwp-20]",
        version="", delay_h=(3.88, 4.98), fetcher_module="mlb.fc.eccc",
        route=("dd.weather.gc.ca/today/model_gdps/15km/{HH}/{FFF}/{YYYYMMDD}T{HH}Z_MSC_GDPS_{Var}_{Level}_"
               "LatLon0.15_PT{FFF}H.grib2 (listing probed 18 Dec 2026); dated tree dd.weather.gc.ca/{YYYYMMDD}/"
               "WXO-DD/model_gdps/15km keeps 30 days (20261121 to 20261220 listed, probed 20 Dec 2026); "
               "folders follow the publication date"),
        licence=_ECCC_LICENCE, credit=_ECCC_CREDIT,
        claims=("nwp-20", "nwp-21", "nwp-22"),
        notes=("GeopotentialHeight_Sfc at step 000 only; ecCodes decodes it as orog, units m (probed 20 Dec "
               "2026); GRIB parameter (metres or geopotential metres) not checked. Since version 10.0.0 (26 May 2026, "
               "12 UTC run) its large-scale temperature and wind are nudged toward GEML: "
               "https://eccc-msc.github.io/open-data/en/msc-data/nwp_gdps/changelog_gdps/ and .../readme_gdps/, "
               "both read 24 Dec 2026. Until then the page had called it physics-based without this."),
        kind_note="guided by AI"),
    "geml": ModelSpec(
        id="geml", name="GEML", kind="AI", producer="ECCC",
        ic_tag="GDPS", ic_verified=False,
        ic_note=("Unverified: the GEML readme (read 18 Dec 2026) gives training data (ERA5, operational analyses) "
                 "but not the initial conditions of its forecasts."),
        cycles=(0, 12), step_h=6, step_note="6 h [ai-30]",
        max_lead_h=_hours(0, 12, lead=240),
        native=MappingProxyType({"t2m": "AirTemp_AGL-2m", "u10": "WindU_AGL-10m", "v10": "WindV_AGL-10m",
                                 "mslp": "Pressure_MSL"}),
        derived=MappingProxyType(_WIND),
        orography=None, orography_from="aifs_single",
        grid="regular_ll 0.25 deg, 1440 x 721, lon 0 to 359.75 (GEML readme, read 18 Dec 2026) [ai-30]",
        version="", delay_h=(3.55, 3.57), fetcher_module="mlb.fc.eccc",
        route=("dd.weather.gc.ca/today/model_gdps-geml/25km/{HH}/{FFF}/{YYYYMMDD}T{HH}Z_MSC_GDPS-GEML_{Var}_"
               "{Level}_LatLon0.25_PT{FFF}H.grib2 [ai-30]; steps 000 to 240 every 6 h listed (probed 18 Dec 2026)"),
        licence=_ECCC_LICENCE, credit=_ECCC_CREDIT,
        claims=("ai-30", "ai-31", "nwp-48"),
        notes=("The readme calls GEML experimental [ai-31]. Dated Datamart tree keeps 30 days (probed 20 Dec "
               "2026); MSL field is shortName msl, not prmsl.")),
    "cira_graphcast_gfs": ModelSpec(
        id="cira_graphcast_gfs", name="CIRA GraphCast GFS start", kind="AI", producer="CIRA and NOAA-GSL",
        ic_tag="GFS", ic_verified=True,
        ic_note="Started from GFS: the GRAP_v100_GFS series (an IFS-start series GRAP_v100_IFS also exists) [ai-28, ingest-25].",
        cycles=(0, 12), step_h=6, step_note="6 h [ai-28]",
        max_lead_h=_hours(0, 12, lead=240),
        native=MappingProxyType({"t2m": "t2", "u10": "u10", "v10": "v10", "mslp": "msl"}),
        derived=MappingProxyType(_WIND),
        orography=None, orography_from="aifs_single",
        grid="lat 90 to -90, lon 0 to 359.75 by 0.25 deg, 721 x 1440, same as GFS (probed 20 Dec 2026) [ingest-25]",
        version="GRAP_v100", delay_h=(8.05, 8.08), fetcher_module="mlb.fc.cira",
        route=("noaa-oar-mlwp-data.s3.amazonaws.com/GRAP_v100_GFS/{YYYY}/{MMDD}/GRAP_v100_GFS_{YYYYMMDDHH}_f000_f240_06.nc, "
               "one NetCDF4 file of about 5.86 GB per run; read by chunks [ai-28, ingest-25]; listing probed "
               "18 Dec 2026 (last modified 08:04 and 20:04 UTC for the 00 and 12 UTC runs of 17 Dec)"),
        licence="AWS registry: 'no restrictions'; the README asks to cite Radford et al. 2025 [ingest-25]",
        credit=("GraphCast runs by CIRA and NOAA-GSL from the NOAA Open Data Dissemination archive "
                "(noaa-oar-mlwp-data). Radford, J. T., I. Ebert-Uphoff, J. Q. Stewart, K. D. Musgrave, "
                "R. DeMaria, N. Tourville, and K. Hilburn, 2025: Accelerating Community-Wide Evaluation of AI "
                "Models for Global Weather Prediction by Facilitating Access to Model Output. Bull. Amer. "
                "Meteor. Soc., 106, E68-E76, https://doi.org/10.1175/BAMS-D-24-0057.1."),
        claims=("ai-28", "ai-38", "ai-39", "ingest-25"),
        notes=("v10 confirmed in the file; units t2 K, msl Pa, u10 and v10 m s-1, apcp m (probed 20 Dec "
               "2026). Reference as given by the fetcher module from the CIRA README (20 Dec 2026).")),
})
MODEL_IDS: tuple[str, ...] = tuple(MODELS)
#: One module per producer route; each defines make_fetcher(model_id, **kwargs).
FETCHER_MODULES: tuple[str, ...] = ("mlb.fc.ecmwf", "mlb.fc.gfs", "mlb.fc.aigfs", "mlb.fc.dwd", "mlb.fc.eccc",
                                     "mlb.fc.cira")


def get_model(model_id: str) -> ModelSpec:
    """The ModelSpec for ``model_id``; KeyError naming the known ids otherwise."""
    try:
        return MODELS[model_id]
    except KeyError:
        raise KeyError(f"unknown model id {model_id!r}; known: {', '.join(MODEL_IDS)}") from None


# --------------------------------------------------------------------------------------------------
# 24-hour precipitation (phase 2, started 22 Dec 2026; dossier 6.1, 6.2, 6.10)
# --------------------------------------------------------------------------------------------------

#: Board id, label and unit of the rain board. Scored apart from PARAMS (categorical scores, its own leads).
RAIN_ID = "precip24"
RAIN_LABEL = "24 h precipitation"
RAIN_ACCUM_H = 24
#: Windows end at 06 UTC: on 19 and 20 Dec 2026 our SYNOP archive held a direct 24 h total at 06 UTC from
#: 1,524 stations, against 593 at 00 UTC, 622 at 12 UTC and 439 at 18 UTC (RECORD.md, 22 Dec 2026).
RAIN_WINDOW_END_HOUR = 6
#: Event thresholds, mm in 24 h: ETS at each, frequency bias at the first two, SEDI at the last (dossier 6.1).
RAIN_THRESHOLDS_MM: tuple[float, ...] = (1.0, 10.0, 50.0)
#: The board is ranked on ETS at this threshold (proposal: the most cases, so the most stable).
RAIN_RANK_THRESHOLD_MM = 1.0
#: Gross check on the observed 24 h total: 0 <= total < 1 m (dossier 6.2 [method-23]).
RAIN_MAX_MM = 1000.0
#: Forecast rain is fetched back this far, so the first windows with SYNOP truth (from 20 Dec 2026 06 UTC)
#: get every lead: +222 h reaches back to the 11 Dec 00 UTC run.
RAIN_BACKFILL_DAYS = 13
#: Runs per model fetched in one pass of the forecast clock (the back-fill goes in steps, newest first).
RAIN_MAX_RUNS_PER_PASS = 4
#: A run that could not be fetched is tried again after this many hours.
RAIN_RETRY_H = 12
#: Models whose rain is made a different way than at first: a stored rain file without this method stamp is
#: fetched again (mlb.fc.rain.rain_exists). AIGFS: from its 6 h records, not its totals since the start
#: (23 Dec 2026, see mlb.fc.aigfs.AigfsFetcher.fetch_rain).
RAIN_METHOD: Mapping[str, str] = MappingProxyType({"aigfs": "6 h records, 23 Dec 2026"})
#: Rain truth checks (mlb.score.rain): two complete totals of one station and window (24 h, 2 x 12 h, 4 x 6 h)
#: may differ by at most max(RAIN_CONSISTENCY_MM, RAIN_CONSISTENCY_SHARE of the larger). SYNOP gives 6 and 12 h
#: totals of 1 mm or more in whole mm, so four parts can differ from the 24 h total by up to 2 mm. On the
#: window ending 20 Dec 2026 06 UTC, 24 h against 2 x 12 h at 1,185 stations: 99.7 % within 1 mm (local archive).
RAIN_CONSISTENCY_MM = 2.0
RAIN_CONSISTENCY_SHARE = 0.25
#: A total of RAIN_SUPPORT_MM or more is kept only when a station within RAIN_SUPPORT_KM, or a model forecast
#: for the case, reaches RAIN_SUPPORT_SHARE of it (proposal, 22 Dec 2026).
#: A total of exactly one of these values is taken as a code value, not a measurement, and fails the gross
#: check. Billund sent 999.9 mm for the 24 h to 22 Dec 2026 06 UTC and Aarhus for the 24 h to 21 Dec, against
#: 0 to 3.3 mm in every model; on 20 Dec Billund's 24 h total, 1.5 mm, equalled the sum of its eight 3 h
#: totals (RECORD.md, 23 Dec 2026).
RAIN_CODE_VALUES_MM: tuple[float, ...] = (999.9,)
#: A 24 h window is used only when at least this share of the stations of the busiest window compared (the
#: windows of the runs at work and the 7 newest) have a truth for it: windows from before our SYNOP archive
#: began hold only late reports. The local archive held 7 stations for the 24 h to 19 Dec 2026 06 UTC and
#: 2,274 for the next day; on the server such windows made a 12 UTC board count 5 runs at +42 h where the
#: pairs held 3 (RECORD.md, 23 Dec 2026). The same 50 % as the availability feed slots.
RAIN_WINDOW_MIN_SHARE = 0.5
#: Stored with each rain pairs file: a change makes rain-score redo every run of its window.
RAIN_QC_VERSION = "rain checks, 23 Dec 2026: code values; shorter totals are a floor; held windows; one support decision"
RAIN_SUPPORT_MM = 100.0
RAIN_SUPPORT_KM = 150.0
RAIN_SUPPORT_SHARE = 0.1
#: Export the rain boards and show the rain parameter on the page.
RAIN_BOARDS = True
#: Runs the rain score looks at on each pass: the 30-day window plus the longest rain lead (234 h) and a day.
RAIN_SCORE_DAYS = 41
#: Models with a precipitation field (probed 22 Dec 2026); GEML has none.
RAIN_MODEL_IDS: tuple[str, ...] = tuple(m for m in MODEL_IDS if m != "geml")


def rain_leads(run_hour: int, max_lead: int | None = None) -> tuple[int, ...]:
    """Leads at which a RAIN_ACCUM_H window ending at RAIN_WINDOW_END_HOUR UTC ends, for runs at ``run_hour``:
    the window must start at or after the first lead and end at or before ``max_lead`` (default the last
    lead). 00 UTC runs: 30, 54, ..., 222; 12 UTC runs: 42, 66, ..., 234."""
    top = max(LEADS) if max_lead is None else int(max_lead)
    lead = (RAIN_WINDOW_END_HOUR - int(run_hour)) % 24
    out = []
    while lead <= top:
        if lead - RAIN_ACCUM_H >= min(LEADS):
            out.append(lead)
        lead += 24
    return tuple(out)


def model_rain_leads(model_id: str, run_hour: int) -> tuple[int, ...]:
    """rain_leads cut at the model's last lead for that cycle; empty for a model without rain."""
    spec = get_model(model_id)
    leads = spec.leads_for(run_hour)
    if model_id not in RAIN_MODEL_IDS or not leads:
        return ()
    return rain_leads(run_hour, max(leads))


def models_for_param(param_id: str) -> tuple[str, ...]:
    """Model ids that join the board of ``param_id`` (dossier 3.5)."""
    if param_id not in PARAMS:
        raise KeyError(f"unknown parameter {param_id!r}; known: {', '.join(PARAM_IDS)}")
    return tuple(m.id for m in MODELS.values() if param_id in m.variables)


# --------------------------------------------------------------------------------------------------
# Observation sources (dossier 4.1, 4.6, 7.6)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ObsSourceSpec:
    """An observation feed. Lower ``priority`` wins when two reports compete (SYNOP before METAR, 6.4)."""

    id: str
    report: Literal["SYNOP", "METAR"]
    priority: int
    route: str
    poll_min: int | None
    licence: str
    credit: str
    claims: tuple[str, ...]
    notes: str = ""


OBS_SOURCES: Mapping[str, ObsSourceSpec] = MappingProxyType({
    "dwd_synop_bufr": ObsSourceSpec(
        id="dwd_synop_bufr", report="SYNOP", priority=1,
        route="https://opendata.dwd.de/weather/weather_reports/synoptic/international/ [obs-21]",
        poll_min=5, licence="CC BY 4.0; third-party marking unchecked [obs-22]",
        credit="Observations: Deutscher Wetterdienst open data, international SYNOP in BUFR, CC BY 4.0.",
        claims=("obs-21", "obs-22", "obs-23"),
        notes="About 24 h kept online, a new file about every 5 min [obs-21]. Keep minute-00 rows of 10-min SYNOP [obs-7]."),
    "awc_metar_cache": ObsSourceSpec(
        id="awc_metar_cache", report="METAR", priority=2,
        route="https://aviationweather.gov/data/cache/metars.cache.csv.gz [obs-1, obs-2]",
        poll_min=5, licence="NWS public domain; non-US reports come from other WMO members [obs-3]",
        credit=("METAR: NOAA Aviation Weather Center, public domain. NOAA does not endorse this site; values "
                "shown are modified data, not official."),
        claims=("obs-1", "obs-2", "obs-3"),
        notes="Latest report per station only; use the cache file, never per-station calls. T and Td in whole degrees outside North America [method-42]."),
    "iem_asos": ObsSourceSpec(
        id="iem_asos", report="METAR", priority=3,
        route="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py [obs-4]",
        poll_min=None, licence="public domain; credit appreciated [obs-4]",
        credit="METAR archive: Iowa Environmental Mesonet, Iowa State University.",
        claims=("obs-4", "obs-5"),
        notes="Back-fill only; at most 1 request a second; one all-station request covers at most 24 h [obs-4]."),
})

# --------------------------------------------------------------------------------------------------
# Known breaks to mark on charts (dossier 6.11)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VersionBreak:
    """A model or feed change; ``models`` empty means informational only."""

    when: datetime
    models: tuple[str, ...]
    text: str
    claim: str


VERSION_BREAKS: tuple[VersionBreak, ...] = (
    VersionBreak(datetime(2025, 2, 25, tzinfo=timezone.utc), ("aifs_single",), "AIFS Single operational", "method-35"),
    VersionBreak(datetime(2025, 7, 1, tzinfo=timezone.utc), (), "AIFS ENS operational", "method-35"),
    VersionBreak(datetime(2025, 12, 17, 12, tzinfo=timezone.utc), ("aigfs",), "AIGFS, AIGEFS, HGEFS v1.0", "ai-9"),
    VersionBreak(datetime(2026, 3, 2, tzinfo=timezone.utc), ("aicon",), "AICON operational", "ai-21"),
    VersionBreak(datetime(2026, 5, 12, 6, tzinfo=timezone.utc), ("ifs025", "aifs_single"), "IFS 50r1 and AIFS v2, from 06 UTC", "ai-2"),
    # the ECCC change log read on 24 Dec 2026 (ModelSpec "gdps", notes); it has no claim id in the dossier
    VersionBreak(datetime(2026, 5, 26, 12, tzinfo=timezone.utc), ("gdps",), "GEM GDPS 10.0, guided by the AI model GEML, from 12 UTC", ""),
    VersionBreak(datetime(2026, 7, 27, 12, tzinfo=timezone.utc), ("aigfs",), "AIGFS v1.1, from 12 UTC", "ai-10"),
    VersionBreak(datetime(2026, 10, 6, tzinfo=timezone.utc), (), "ICON-EU on grid #62", "nwp-15"),
    VersionBreak(datetime(2026, 10, 20, tzinfo=timezone.utc), (), "ECMWF 0.1 deg open data", "nwp-2"),
    VersionBreak(datetime(2026, 11, 30, tzinfo=timezone.utc), (), "DWD old paths off", "nwp-14"),
)
