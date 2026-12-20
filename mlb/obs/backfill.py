"""CLI target ``obs-backfill`` (mlb.cli.DISPATCH): fill OBS for start <= obs_time < end from archives.

- ``iem_asos``: the IEM METAR archive, one all-station request per UTC day (mlb.obs.metar_iem),
  never overwriting rows of the live AWC feed.
- ``dwd_synop_bufr``: whatever the DWD folder still holds (about 24 h [obs-21]); every file not yet
  seen is read, so rows outside [start, end) may be written too.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from mlb.obs.poll import metar_station_ids

log = logging.getLogger("mlb.obs.backfill")

DEFAULT_SOURCES = ("dwd_synop_bufr", "iem_asos")
LAST: dict[str, Any] = {}


def backfill(start: datetime, end: datetime, *, sources: Sequence[str] | None = None,
             data_dir: Path | None = None) -> int:
    """Back-fill each source; return the number of OBS rows written (new or changed)."""
    from mlb.obs import metar_iem, synop_dwd

    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("use timezone-aware UTC datetimes")
    total = 0
    for src in (list(sources) if sources is not None else list(DEFAULT_SOURCES)):
        if src == synop_dwd.SOURCE_ID:
            res: Any = synop_dwd.poll_dwd(data_dir=data_dir)
            total += res.rows_new
        elif src == metar_iem.SOURCE_ID:
            res = metar_iem.backfill_iem(start, end, station_ids=metar_station_ids(data_dir), data_dir=data_dir)
            total += res.rows_new
        else:
            raise ValueError(f"no archive back-fill for {src!r}")
        LAST[src] = res
        log.info("%s: %s", src, res)
    return total
