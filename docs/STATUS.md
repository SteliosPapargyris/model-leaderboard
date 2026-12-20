# Phase 1 status (20 Dec 2026)

**In short:** the whole chain runs end to end on real data. Observations, all 9 models, matching, scoring, the JSON export and the site bundle all ran. The window holds 2 runs per run hour, so every board is marked "Demo, not ranked".

- **Integration:** 20 Dec 2026, 09:30 to 10:20 UTC.
- **Two independent reviews** (numbers and code): 20 Dec 2026, about 10:20 to 11:00 UTC. No code was changed during the checks.
- **Review fixes and re-run:** 20 Dec 2026, about 11:00 to 11:30 UTC. See section 0.

Everything below was measured on this Mac on 20 Dec 2026, unless a line says otherwise.

## 0. Review fixes (20 Dec 2026)

| Id | What was wrong | Fix | Where |
|---|---|---|---|
| Code F1 | The 00 UTC and 12 UTC runs of one date share one daily-sums file. Re-scoring the 00 UTC run made the 12 UTC run look done, so its new leads were never scored. Repro: the 12 UTC run kept lead +6 only. | Each run has its own stamp, `scores/scored/<run>.json` (the mtime and size of its pairs file). | `mlb/score/aggregate.py`, `mlb/io.py` |
| Code F2 | Demo ended when the short leads were full. Eligibility counts all 40 leads, so for about 3 days every board was "ranked" with no model ranked, and the page put IFS "below the line". `runs_in_window` could read 33 of 30. | Demo now lasts until the window is full AND some model passes the 90 % test. `runs_in_window` is the most runs any one lead holds. The page no longer says "under 90 % of runs" when nobody is ranked. | `mlb/export/json_export.py`, `site/app.js` |
| Code F3 | Israel sends 13 stations twice: with a WMO number and with only a WIGOS id. Equal values, counted twice. | A WIGOS-only station within 2 km and 50 m of a WMO station is left out of the catalogue. Checked: the 13 pairs agree in 96 to 100 % of their reports. Jerusalem Givat Ram (2.6 km away, agrees in 1 of 58) stays. | `mlb/obs/stations.py` |
| Code F4 | Availability QC counted only a SYNOP station's own reports, not those of its linked METAR. | `qc.unavailable(..., links=link_map(stations))`. | `mlb/score/qc.py`, `mlb/score/match.py` |
| Code F5 | Every 10-minute pass listed the NOMADS root plus every AIGFS run of the last 48 h (about 720 listings a day). | A stored run is never listed. A waiting run is listed at most once per 30 min (`fc/aigfs/listing_state.json`). The root is listed only when some run needs it. | `mlb/fc/aigfs.py` |
| Code F6 | A failed board fetch stayed cached. After two exports an open page got 404 for good. | A failed fetch is forgotten. On a 404 the page re-reads `manifest.json` and retries once. | `site/app.js` (syntax-checked with Node; **not run in a browser**) |
| Code F7 | Every 7-day board said "too few runs to rank". | The caption now says "recent form, not ranked". | `site/app.js` |
| Numbers F1 | Corrected SYNOP messages with only T = Td = 273.15 K (Mamakan 30252, Vanzhil'kynak 23656) replaced real reports. Mamakan was the largest t2m error on the boards. | A subset whose only values are T = Td = 0.00 °C is dropped at decode. In the 84,325 subsets of 19 to 20 Dec, only these 3 match. The 45 other 0.0 / 0.0 subsets carry wind or pressure and are kept. The 4 archive rows were repaired from the raw files (`synop_dwd.repair_placeholders`). | `mlb/obs/synop_dwd.py` |
| Numbers F2 | Impossible dewpoints were scored (Kolding Td -53.9 °C at T 5.9 °C). | Td is rejected (bit `range`) when the observed RH is under 2 % (`config.TD_MIN_RH_PCT`, a proposal). The suggested 15 K departure limit was **not** used, because it also cuts real weather: Catalina KAVX was 8 to 12 % RH in an offshore dry spell that KLAX, KNTD and KCRQ also saw. | `mlb/config.py`, `mlb/score/qc.py`, `mlb/score/match.py` |
| Numbers F3 | Some station heights were wrong: AWC gives feet for 16 US sites, and Pasto had the BUFR missing value 9999. | Heights outside -450 to 8,900 m count as missing. A height is converted from feet when, read as feet, it matches a DEM height (of at least 30 m) within max(25 m, 10 %). It picks exactly the review's 16 stations. A looser first version also caught Vestmannaeyjar and Hodeidah wrongly; that was fixed before use. | `mlb/obs/stations.py`, new `mlb/obs/dem.py` |
| Numbers F4 | 223 SYNOP stations had no height, although their linked METAR had one. | Fall back to the linked METAR's AWC height (39 stations, e.g. Belgrade 93 m, Astana 354 m, Ulaanbaatar 1,300 m, Pasto 1,798 m). | `mlb/obs/stations.py` |
| Numbers F5 | On demo boards the "runs" value was each model's own count, not the shared sample's. | Demo boards show the shared sample's run count. | `mlb/export/json_export.py` |

**Not changed:**

- **Numbers F6 (supersaturation drops very cold T).**
  - This is the dossier rule [method-28]: both T and Td are dropped.
  - Only 6 t2m cases below -30 °C carry the bit, and their Td exceeds T by 16.7 to 17.4 K. So the suggested "small margin" exemption would not keep them anyway.
- **Canadian manned and automatic METARs at one airport (part of code F3).** They are separate sensors (they agree in 9 of 64 cases), so both stay.

**New DEM source:** `api.open-meteo.com/v1/elevation`.

- **Cache:** results are kept in `stations/dem.parquet`.
- **Rate limit:** probed headers say 600 points a minute.
- **Daily cap (inferred):** on 20 Dec the API answered 429 with Retry-After 45,757 s after about 10,000 points in the day (the review's 5,000 plus mine). The code honoured it.
- **What is missing:** 1,629 of 11,617 stations have no DEM value yet, so they get no feet check. The next station build fills them.
- **Which elevation dataset Open-Meteo uses was not read (unverified).**

**Repair done once on this archive:** `synop_dwd.repair_placeholders()` replaced 4 OBS rows. Then `mlb stations`, `mlb match --force`, `mlb score`, `mlb export`, `mlb bundle` and `run-once --no-fetch` ran.

## 1. What runs

| Step | Command | Works? |
|---|---|---|
| Station list | `.venv/bin/python -m mlb stations` | yes (11,617 stations after the fixes; DEM heights from the cache) |
| Observations, live | `.venv/bin/python -m mlb obs-poll` | yes (DWD SYNOP BUFR + AWC METAR cache) |
| Observations, back-fill | `.venv/bin/python -m mlb obs-backfill --start 2026-12-18 --end 2026-12-20T09` | yes (IEM; run during the observations build, not re-run here) |
| Forecasts, a time span | `.venv/bin/python -m mlb -v fc-backfill --model all --start 2026121812 --end 2026122000 --max-lead 48 [--max-runs N]` | yes, all 9 models |
| Forecasts, the model clock | `.venv/bin/python -m mlb -v fc-due [--model M] [--max-lead 48]` | yes (the server's `mlb-job fc` now calls this) |
| Match | `.venv/bin/python -m mlb match [--run 2026121900] [--force]` | yes |
| Score | `.venv/bin/python -m mlb score` | yes |
| Export JSON | `.venv/bin/python -m mlb export` | yes, 48 boards + manifest + stations |
| Site bundle | `.venv/bin/python -m mlb bundle` | yes, `data/site_build/` = page files + `data/` |
| Everything once | `.venv/bin/python -m mlb -v run-once --max-lead 48` | yes: poll, fetch, match, score, export, bundle |
| Read the numbers back | `.venv/bin/python -m mlb show` (all boards) or `show --param t2m --region global --run-hour 0 --lead 24` | yes |

- `run-once` options: `--no-fetch` (score only what is stored), `--model M` (repeatable), `--lookback-h 48`, `--now` (for replays).
- **Download size:** the program prints the bytes it downloaded, per host, to stderr after every command.
- **Serve it locally:** `.venv/bin/python -m http.server 8000 --directory data/site_build`
- **Tests:** `.venv/bin/pytest` gives 457 passed, 13 skipped (network tests) in 69 s. That includes `server/tests` and the 13 new tests in `tests/test_review_fixes.py`.

## 2. The end-to-end run

**Runs fetched:** 18 Dec 12 UTC, 19 Dec 00 UTC, 19 Dec 12 UTC and 20 Dec 00 UTC; leads +6 to +48 h; all 11,629 catalogue stations.

| Model | Runs stored | Note |
|---|---|---|
| IFS 0.25, AIFS Single, GFS 0.25, AIGFS, GEM GDPS | 4 | |
| GEML, CIRA GraphCast GFS start | 4 | `fc-backfill` was capped (GEML 3 runs, CIRA 2); `run-once` then fetched the missing runs (see section 5) |
| ICON, AICON | 2 (19 Dec 12, 20 Dec 00) | **DWD gap:** DWD keeps about 24 h, so 18 Dec 12 and 19 Dec 00 were already gone |

**Scored so far** (valid time + 2 h before the run; re-matched after the review fixes at about 11:21 UTC, same leads as at 10:17 UTC):

| Run | Leads scored | Pair rows (at 10:17) | Pair rows (after fixes) | Models | Rows with QC ok (after fixes) |
|---|---|---|---|---|---|
| 18 Dec 12 | +6 to +42 | 1,055,287 | 1,054,383 | 7 | 1,027,017 |
| 19 Dec 00 | +6 to +30 | 848,086 | 847,182 | 7 | 823,471 |
| 19 Dec 12 | +6 to +18 | 730,872 | 730,002 | 9 | 707,760 |
| 20 Dec 00 | +6 | 240,264 | 239,976 | 9 | 232,632 |

- **Fewer rows:** the 13 Israeli WIGOS-only twins left the catalogue.

**Observations in the archive:**

- IEM METAR from 18 Dec 00 UTC.
- DWD SYNOP from 19 Dec, about 08:37 UTC (plus a few late re-sends from 16 to 18 Dec).
- The AWC cache from 20 Dec, 07:34 UTC.
- Before 19 Dec about 08:37 UTC, the truth is METAR only.

## 3. Numbers produced

**Boards:** 48 (4 parameters × 3 regions × 2 run hours × 2 windows).

- **Demo marking:** every board has `demo: true` and `runs_in_window: 2`, and the page shows the dashed "Demo, not ranked" box.
- **Ranks:** no ranks are given.
- **Intervals:** no skill intervals are given, because a bootstrap over 1 or 2 run dates collapses to a point.

**Cases per board at +24 h, 30-day window** (00 / 12 UTC runs; after the review fixes). Models = how many have a score at +24 h.

| Parameter | Global | Europe | Greece | Models (00 / 12) |
|---|---|---|---|---|
| 2 m temperature | 7,763 / 8,078 | 2,072 / 2,151 | 26 / 36 | 7 / 7 |
| 2 m dewpoint | 7,670 / 8,032 | 2,054 / 2,134 | 26 / 36 | 4 / 4 |
| 10 m wind speed | 8,122 / 8,451 | 2,123 / 2,196 | 25 / 34 | 7 / 7 |
| MSL pressure | 5,302 / 5,472 | 1,582 / 1,595 | 14 / 17 | 7 / 7 |

- **Why 7 models at +24 h:** ICON and AICON have no 18 Dec 12 or 19 Dec 00 run (the DWD gap).
- **Why 4 on dewpoint:** AIGFS, GEML and CIRA publish no dewpoint.
- **All 9 models together:** only the 00 UTC board at +6 h holds all 9 (the 20 Dec 00 run).
- **Full table:** `mlb show` prints every board, with its cases at every lead.

**2 m temperature, Global, +24 h** (`mlb show --param t2m --region global --run-hour 0 --lead 24`, and `--run-hour 12`)

Each board is one run here: the common sample of the models present.

| Model | 00 UTC board (run 19 Dec 00, 7,763 cases): RMSE / bias / MAE, K | 12 UTC board (run 18 Dec 12, 8,078 cases): RMSE / bias / MAE, K |
|---|---|---|
| AIFS Single | 1.961 / +0.375 / 1.380 | 1.954 / +0.326 / 1.356 |
| GEML | 2.059 / +0.140 / 1.486 | 2.030 / +0.141 / 1.441 |
| IFS 0.25 | 2.232 / −0.308 / 1.601 | 2.265 / +0.059 / 1.599 |
| CIRA GraphCast GFS start | 2.280 / −0.066 / 1.657 | 2.497 / +0.271 / 1.766 |
| AIGFS | 2.634 / −0.094 / 1.838 | 2.736 / +0.294 / 1.945 |
| GEM GDPS | 2.644 / −0.578 / 1.894 | 2.739 / −0.686 / 1.903 |
| GFS 0.25 | 2.749 / −0.100 / 1.912 | 2.820 / +0.330 / 2.025 |
| ICON, AICON | no run | no run |

**2 m dewpoint, Global, +24 h, RMSE in K** (`mlb show --param td2m --region global --run-hour 12 --lead 24`). This is where the fixes moved the numbers most.

| Model | 12 UTC board before the fixes (7,998 cases) | after (8,032 cases) | 00 UTC board before (7,631) | after (7,670) |
|---|---|---|---|---|
| AIFS Single | 2.193 | 1.952 | 2.121 | 1.984 |
| IFS 0.25 | 2.455 | 2.253 | 2.419 | 2.303 |
| GEM GDPS | 3.025 | 2.866 | 2.800 | 2.710 |
| GFS 0.25 | 3.260 | 3.114 | 3.088 | 3.009 |

**+6 h, 00 UTC board, all 9 models** (run 20 Dec 00, 7,650 cases), RMSE in K:

| Model | RMSE, K |
|---|---|
| AICON | 1.862 |
| ICON | 1.919 |
| AIFS Single | 1.927 |
| GEML | 2.033 |
| IFS 0.25 | 2.127 |
| GEM GDPS | 2.295 |
| CIRA GraphCast GFS start | 2.636 |
| AIGFS | 2.789 |
| GFS 0.25 | 2.846 |

**These are not results.** One run and one valid time each, one season and one weather situation. The order can change completely with more runs; that is why the page says "not ranked".

**QC rejections, Global 00 UTC boards, all leads** (cases, after the fixes):

| Reason | t2m | td2m |
|---|---|---|
| height (station 500 m or more from a model cell) | 1,763 (was 1,832) | 1,724 |
| no height (no station or model height) | 804 (was 998) | 799 |
| supersaturation | 58 | 58 |
| range (td2m: includes observed RH under 2 %) | 0 | 34 (was 7) |
| gross | 0 (was 24) | 12 (was 18) |
| spike | 0 | 3 |
| blacklist, availability | 0 | 0 |

- **Why t2m gross fell to 0:** the 24 old gross cases were Pasto (height 9999), the feet heights of KN24, KC24 and KXNI, and the Vanzhil'kynak placeholder. All are fixed upstream. Traced case by case in the old and new pairs.
- **What the new dewpoint rule rejects:** Cambodian 489xx stations (Td about -37 °C at T 28 °C), Ponce TJPS, Kolding 06108 and 38178 (Td -70.3 °C), plus Antarctic values that were already out of range. The T of those reports is still scored.
- **Availability and blacklist are 0 here:** the availability check is skipped with less than 7 days of archive, and the blacklist needs at least 20 cases per station in 30 days (scoring module's proposal numbers).

## 4. Checks done (and not done)

**Checked:**

- **Recompute of board numbers.** Board RMSE, bias, MAE and cases were recomputed from the PAIRS files with plain DuckDB SQL (my own homogeneous filter, no `mlb.score` code). All values were equal:
  - t2m Global, 19 Dec 00 +24 h: 6 models.
  - t2m Global, 18 Dec 12 +24 h: 7 models.
  - t2m Global, 20 Dec 00 +6 h: 9 models.
  - MSLP Greece, 19 Dec 00 +24 h: 7 models.
- **Pairs rebuilt from the raw files.** 8 random pairs (seed 20261220) and the 8 largest |error| of t2m at +24 h were rebuilt from the raw FC and OBS files and the station table: report choice, cell height, the 0.0065 K/m correction and rounding. All 16 agree.
  - The largest errors are cold valleys in Siberia, Altai, Armenia and the Taklamakan, where the observations are 15 to 17 K colder than every model (for example KOSH-AGACH: −41.6 °C observed). These are plausible winter inversions, not decoding errors. They were not checked against another source.
- **Stored forecasts against Open-Meteo Single Runs** (`elevation=nan`, `cell_selection=nearest`). 10 station-runs were checked: Ottawa CYOW and Heathrow 03772 × IFS, AIFS, GDPS, ICON and AICON.
  - Every cell is the same.
  - MSLP is equal in all 10.
  - T is within 0.1 K.
  - Td is within 0.1 K (the fetcher modules found that Open-Meteo derives Td from RH).
  - Wind is within 0.08 m/s (we store 0.1).
- **The page.**
  - The site was served on a free local port (54588) and every file in `data/site_build` was fetched with curl: 103 of 103 gave 200; a missing file gave 404.
  - Every file the manifest names exists.
  - Headless Chrome screenshots of the default view (2 m T Global +24 h) and of MSLP Greece showed the demo box, the table and the panels.

- **After the review fixes** (20 Dec, about 11:20 UTC):
  - Plain DuckDB SQL, with its own homogeneous filter and no `mlb.score` code, gave exactly the board RMSE and cases for td2m Global 12 UTC +24 h, t2m Global 00 UTC +24 h and t2m Global 00 UTC +6 h.
  - The bundle was served on 127.0.0.1:54611, and 53 of 53 files returned 200.
  - The cases behind each fix were read:
    - Mamakan now stores -28.4 / -30.8 °C.
    - The 16 converted heights match the DEM within 0.4 to 21.6 m (KXNI the widest).
    - The new Td rejections are listed in section 3.
  - A second `mlb score` with nothing changed wrote 0 rows.

**Not checked:**

- `site/app.js` after the fixes was not run in a browser: the retry after a 404 and the new captions are checked only with Node and by reading the code.
- 1,629 stations have no DEM height yet, so they got no feet check.
- Umtata FAUT is still scored: its Td drops from 23 to 0 to 1 °C for 13 h at T 21 °C. No current rule catches it. It is not a persistence miss: the values are not constant and span under 21 h.
- Cambodian 48991 (Td 2 °C at T 30 °C, RH 16 %, models 21 °C) is still scored. Whether it is a fault or real could not be told.

- Leads beyond +48 h, or a whole 40-lead run.
- The demo board with a real 30-run window (the switch back to ranked boards is tested only on synthetic data).
- Activity (it needs at least `ACTIVITY_MIN_CASES` cases per station, so it is empty with 1 run).
- The page on a real phone.
- No plots of rejected cases were drawn (the scoring module reports that dossier 6.4 item 8 asks for them before launch).

## 5. Downloads and timings

**Forecasts, `fc-backfill` (one process per feed, in parallel):** wall time 1,105 s.

| Process | MB | Seconds |
|---|---|---|
| ICON + AICON, 2 runs each (incl. the 47.3 MB MPI-M grid file) | 623.8 | 236 |
| GFS 4 runs (140.4) + AIGFS 4 runs from NOMADS (113.5) | 253.9 | 1,105 |
| GDPS 4 runs | 199.5 | 517 |
| GEML 3 runs | 174.6 | 527 |
| IFS + AIFS, 4 runs each (S3 90.0, data.ecmwf.int 74.5 after S3 503 SlowDown) | 164.5 | 902 |
| CIRA 2 runs | 114.4 | 623 |

**`run-once --max-lead 48`:** 182.9 MB, 935 s.

- **Why it downloaded more:** it fetched the 3 runs the caps had left out: GEML 18 Dec 12 (67.0 MB), and CIRA 18 Dec 12 and 19 Dec 00 (114.1 MB).
- **Why:** the model clock fetches every available run of the last 48 h that is not stored.
- **Step times:** fetch 906 s, match 23.9 s, score 1.2 s, export 1.0 s, bundle under 0.1 s, obs-poll 2.1 s.

**Total downloaded this session:** about 1,714 MB of forecasts, plus about 2 MB of observation polls and 12 KB of Open-Meteo checks.

- **Over budget:** this is about 15% over the 1.5 GB target, because of the `run-once` gap fill above.

**Review-fix session (20 Dec, about 11:00 to 11:30 UTC):** about 2.2 MB in all.

| What | Size |
|---|---|
| DEM API, 50 requests of 100 points | 32.8 KB |
| AWC station cache for `mlb stations` | 0.36 MB |
| `run-once --no-fetch` poll | 1.5 MB (DWD 1.3, AWC 0.3) |

- **Not downloaded again:** no forecasts; the 4 runs already stored were reused.

**On disk:**

| Folder | Size |
|---|---|
| fc | 66 MB |
| grids (incl. ICON exact centres) | 53 MB |
| pairs | 21 MB |
| obs | 10 MB |
| raw BUFR | 18 MB |
| site_build | 3.5 MB |

**Memory:** matching is the heavy step.

| Matching run | Pair rows | Peak RSS |
|---|---|---|
| All 4 runs | 2.87 M | 4.87 GB |
| One run | 0.75 M | 2.36 GB |

- **Where it goes:** about 1.4 GB of the one-run figure is the observation cache, which runs QC over 3 whole days of OBS.

## 6. Missing or open

1. **Memory on the server.**
   - The systemd units cap jobs at `MemoryMax=4G`.
   - A full run (40 leads, 9 models) gives about 5 times the FC rows measured here, so `match` will likely exceed 4 GB.
   - Not measured. It needs matching in lead chunks, plus a pairs layout that does not re-read the whole run file on every merge.
2. **DWD keeps only about 24 h.**
   - ICON and AICON runs older than a day are lost if the server misses them.
   - The Open-Meteo `data_run` back-fill route (`mlb/fc/openmeteo_datarun.py`) exists but is not wired into `backfill`.
3. **A capped run stays capped.** A run stored with `--max-lead 48` is never fetched again for the longer leads. Use `--force` to re-fetch it.
4. **Alerts for late or missing runs** (dossier 5.6) are not implemented. `fetch_due` logs per-model errors and carries on, so `mlb-fc` never fails.
5. **Not moved into config yet:**
   - one shared QC range table (obs QC and score QC each keep their own; the stricter wins);
   - `rank.TIE_COMPARE`;
   - the blacklist and availability settings.
   - **Decision for Stelios:** tie rule `above` or `leader`.
6. **GFS MSLP: PRMSL (as now) or MSLET.** This is a decision for Stelios: the two differ by up to 1.7 hPa at Denver.
7. **Not done (optional refactors):**
   - moving the S3 helpers to `mlb/util/s3.py`;
   - moving the DWD helpers to `base.py`;
   - fewer ECMWF S3 attempts on SlowDown.
8. **Unchanged from the module reports:**
   - the initial conditions of AIGFS, AICON and GEML are unconfirmed;
   - the DWD credit wording is not yet from DWD's legal notice;
   - the QC thresholds are proposals;
   - the Europe edge cases are open (Turkey and Cyprus in; Georgia, Armenia and Azerbaijan out).
9. **Manifest size:** the manifest is 16 KB, against the 5 KB proposal in dossier 8.4 (as quoted by the export module; not re-read).
10. **DEM daily cap.** The Open-Meteo elevation API stopped after about 10,000 points in a day (inferred from a 429 with Retry-After 45,757 s).
    - A first server catalogue build of about 11,600 stations needs two days to fill the cache.
    - Until then, the stations without a DEM value get no feet check.
    - The terms of use of this API for a public site belong to decision D1 (non-commercial).
11. **Dewpoint QC left open:** Umtata FAUT and Cambodian 48991 (see section 4).
    - Rule thresholds `TD_MIN_RH_PCT = 2 %` and the AIGFS listing interval of 30 min are proposals.
12. **Demo to ranked:** in a simulation with every model complete from 1 Nov, the first ranked day (2 Dec) ranks only the 2 models with shorter leads. The others are "below the line" for one day, which is true under the 90 % rule.

## 7. What the integration changed (20 Dec 2026)

- **config:**
  - GFS goes to `mlb.fc.gfs` and AIGFS to `mlb.fc.aigfs`.
  - AIGFS `orography_from = gfs025`.
  - Probed notes for GDPS, GEML, ICON, AICON and CIRA, including the full Radford et al. reference as the fetcher module copied it from the CIRA README.
  - `EUROPE_BOX = (34, 72, -25, 45)`, which `mlb/obs/stations.py` now imports.
  - New switch `DEMO_UNTIL_FULL_WINDOW`.
- **schema:**
  - `round01` rounds x·10 to 3 decimals first (272.8 − 273.15 gives −0.4).
  - Boards may carry `demo` and `runs_in_window`.
  - `source_url` documents multiple byte ranges.
- **cli:**
  - `score` and `export` point at the real modules (the alias stubs are removed).
  - New commands: `fc-due`, `bundle` and `show`.
  - New options: `--max-lead` and `--max-runs` on `fc-backfill`; `--max-lead`, `--model`, `--no-fetch` and `--lookback-h` on `run-once`.
  - The bytes downloaded are printed after each command.
- **pipeline:** `run-once` adds the bundle step and step timings.
- **export:**
  - Demo boards.
  - A default lead with data.
  - Station names that are NaN no longer crash the export (real bug: 107 stations have no name).
  - Published files are 0644 (mkstemp gave 0600, which a web server running as another user cannot read).
- **site:** the demo box, and a clearer "no scored runs at this lead" line.
- **server:** `mlb-job fc` runs `mlb fc-due`.
- **Repository files:**
  - `.gitignore` now keeps nested test GRIB fixtures.
  - `pyproject` `testpaths` includes `server/tests`.
- **Tests:**
  - New: `tests/test_bundle.py`; a demo-board brute-force test; tests for `pick_default_lead`, the file mode, `show` and NaN station names.
  - Two tests were updated to the new contracts: the CLI dispatch table, and the 6.3 premise of the float32 rounding test. The old below-the-line test now runs with the demo switch off; it was not weakened.

## Memory at full scale (20 Dec 2026)

The server jobs run under `MemoryMax=4G`. Matching a full run (9 models, 40 leads, about 7.2 M pairs) in one piece would come close to that limit.

| What | Before | After |
|---|---|---|
| Merging one full run into its pairs file, synthetic, 7.2 M rows in chunks of 4 leads | about 4 GB (16 GB at 28.8 M rows) | 1.59 GB |
| `match` on the 4 real runs stored here (leads up to +48 h) | 3.05 GB | 2.55 GB |

- **Merge:** partition replace now runs in Arrow (`io._merge_arrow`). String columns stay as dictionaries, the key sort goes through dictionary ranks, and the file is written in batches of 500,000 rows.
  - Known-answer check: on the real run 18 Dec 12Z, written in 2-lead chunks plus one partition replace, the output is identical to the pandas path (1,001,836 rows).
  - New test: `tests/test_io.py::test_pairs_arrow_merge_equals_pandas_merge`.
- **Match:** leads go in chunks of `config.MATCH_LEAD_CHUNK = 4` (a proposal). The station QC statistics are summed per chunk.
  - Check: all 4 real runs re-matched in one piece and in 4-lead chunks give identical pairs files and the same station QC (4 of 4).
- **Not measured:** a real full 40-lead match. It is first measured on the server's back-fill.
