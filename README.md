# Model leaderboard

Ranks AI and conventional weather models against station observations: one board per parameter, region,
run hour and forecast lead time, refreshed after each model run. Method: [site/methodology.html](site/methodology.html); build status: [docs/STATUS.md](docs/STATUS.md).

## Phase 1

| | |
|---|---|
| Models | AIFS Single, AIGFS, AICON, GEML, CIRA GraphCast GFS start, IFS 0.25, GFS 0.25, ICON, GEM GDPS |
| Parameters | 2 m temperature, 2 m dewpoint, 10 m wind speed, mean sea level pressure |
| Runs and leads | 00 and 12 UTC; +6 to +240 h every 6 h |
| Truth | DWD SYNOP BUFR, then AWC METAR; IEM METAR for back-fill |
| Scores | ranked on RMSE, with MAE and bias; IFS 0.25 is the reference |

## Layout

```
mlb/config.py      models, parameters, leads, regions, QC and scoring settings (contract)
mlb/schema.py      Parquet schemas, flag bits, board and manifest JSON (contract)
mlb/io.py          atomic Parquet writes and idempotent merges per table
mlb/cli.py         python -m mlb <command>; DISPATCH lists every target and owner
mlb/pipeline.py    run_once: poll, fetch, match, score, export, bundle
mlb/util/          http.py (polite HTTP), grid.py (nearest cell), grib.py (ecCodes, index files)
mlb/fc/base.py     the fetcher contract, unit helpers, run store, the model clock (fetch_due)
mlb/fc/*.py        one fetcher per route: ecmwf, gfs, aigfs, dwd, eccc, cira (+ openmeteo_datarun, not wired)
mlb/obs/           stations (catalogue), dem (station heights from a DEM), synop_dwd, metar_awc,
                   metar_iem, poll, backfill, qc (per report), select (report choice)
mlb/score/         match (pairs + case QC), qc, aggregate (daily sums, windows), rank, metrics, bootstrap
mlb/export/        json_export (boards, manifest), bundle (site_build), summary (`show`)
site/  server/     static page; server set-up (systemd units, Caddy, mlb-job)
tests/             pytest; fixtures/ holds real GRIB, BUFR and listing excerpts
docs/STATUS.md     what runs, what was measured, what is open
docs/qc/           QC plots drawn in the numbers review (20 Dec 2026)
```

Data live under `$MLB_DATA` (default `data/`, git-ignored); the layout is in `config.DataPaths`.
Besides the tables: `stations/dem.parquet` (DEM height per station, cache), `scores/scored/<run>.json`
(which version of a run's pairs was last scored), `fc/aigfs/listing_state.json` (when each waiting
AIGFS run was last listed on NOMADS).

## Run

```
.venv/bin/pytest                                   # offline tests
MLB_NETWORK=1 .venv/bin/pytest                     # also tests marked network
.venv/bin/python -m mlb -v run-once --max-lead 48  # poll, fetch, match, score, export, bundle
.venv/bin/python -m mlb match --force              # re-match every stored run (after a QC change)
.venv/bin/python -m mlb show --param t2m --region global --run-hour 0 --lead 24
.venv/bin/python -m http.server 8000 --directory data/site_build
```

Every command and what it was measured to do: [docs/STATUS.md](docs/STATUS.md).
