"""CLI target ``obs-poll`` (mlb.cli.DISPATCH): one poll of the live observation feeds.

Feeds with a poll interval in config.OBS_SOURCES: DWD SYNOP BUFR (new files only, mlb.obs.synop_dwd)
and the AWC METAR cache (new reports only, mlb.obs.metar_awc). METAR rows are kept only for the
catalogue's METAR stations (own 'M:' rows plus METAR sites linked to a SYNOP station); with no
catalogue yet, every METAR is kept.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

from mlb import config, io

log = logging.getLogger("mlb.obs.poll")

#: The last poll's details per source (for logs and the run report).
LAST: dict[str, Any] = {}


def metar_station_ids(data_dir: Path | None = None) -> list[str] | None:
    """'M:ICAO' ids the catalogue wants (own rows and linked sites), or None with no catalogue."""
    cat = io.read_stations(data_dir)
    if not len(cat):
        return None
    return sorted({f"M:{i}" for i in cat["icao"].dropna()})


def poll(*, sources: Sequence[str] | None = None, data_dir: Path | None = None) -> int:
    """Poll each source once; return the number of OBS rows written (new or changed)."""
    from mlb.obs import metar_awc, synop_dwd

    chosen = list(sources) if sources is not None else [s.id for s in config.OBS_SOURCES.values() if s.poll_min]
    total = 0
    for src in chosen:
        if src == synop_dwd.SOURCE_ID:
            res = synop_dwd.poll_dwd(data_dir=data_dir)
            LAST[src] = res
            total += res.rows_new
        elif src == metar_awc.SOURCE_ID:
            res = metar_awc.poll_awc(data_dir=data_dir, station_ids=metar_station_ids(data_dir))
            LAST[src] = res
            total += res.rows_new
        else:
            raise ValueError(f"{src!r} is not a live feed (poll_min is None); use obs-backfill")
        log.info("%s: %s", src, LAST[src])
    return total
