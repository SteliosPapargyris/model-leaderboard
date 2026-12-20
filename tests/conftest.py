"""Shared test setup. Tests marked ``network`` reach the internet and run only with MLB_NETWORK=1."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("MLB_NETWORK") == "1":
        return
    skip = pytest.mark.skip(reason="needs the internet; run with MLB_NETWORK=1")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A fresh data root for one test."""
    return tmp_path / "data"


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


@pytest.fixture
def stations() -> pd.DataFrame:
    """Three stations in STATIONS form. Only the first position is real: Athens airport, 37.9364 N
    23.9445 E, as used in the Open-Meteo check of RECORD.md. The other rows and every height are
    made-up test values."""
    return pd.DataFrame({
        "station_id": ["M:LGAV", "S:16716", "M:KJFK"],
        "wmo_id": [None, "16716", None],
        "icao": ["LGAV", None, "KJFK"],
        "name": ["Athens airport", "test point near Athens", "test point near New York"],
        "lat": [37.9364, 37.9, 40.64],
        "lon": [23.9445, 23.75, -73.78],
        "elev_m": [94.0, 10.0, 4.0],
        "country": ["GR", "GR", "US"],
        "is_europe": [True, True, False],
        "is_greece": [True, True, False],
        "station_type": ["unknown", "manned", "unknown"],
        "source": ["awc_metar_cache", "dwd_synop_bufr", "awc_metar_cache"],
    })
