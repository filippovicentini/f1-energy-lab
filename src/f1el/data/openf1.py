"""OpenF1 download (https://openf1.org): raw endpoints saved as Parquet per session."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pandas as pd

from f1el import config
from f1el.data.http import HttpClient
from f1el.data.storage import SessionRef, raw_dir, write_parquet

log = logging.getLogger(__name__)

# Session-level endpoints (one request each).
SESSION_ENDPOINTS = ["drivers", "laps", "stints", "pit", "race_control", "weather", "position"]
RACE_ONLY_ENDPOINTS = ["intervals"]
# Per-driver endpoints (one request per driver; these are the big ones).
DRIVER_ENDPOINTS = ["car_data", "location"]


def make_client() -> HttpClient:
    cfg = config.load("data")["openf1"]
    return HttpClient(
        cfg["base_url"],
        max_per_second=cfg["max_per_second"],
        max_per_minute=cfg["max_per_minute"],
        timeout_s=cfg["timeout_s"],
        max_retries=cfg["max_retries"],
    )


def fetch(client: HttpClient, endpoint: str, **params: Any) -> list[dict[str, Any]]:
    """GET an endpoint. OpenF1 answers 404 ``No results found.`` for empty results."""
    try:
        data = client.get_json(endpoint, params=params)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return []
        raise
    if not isinstance(data, list):
        raise ValueError(f"unexpected OpenF1 response for {endpoint}: {str(data)[:200]}")
    return data


def to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Rows -> DataFrame with UTC dates. Columns mixing types (e.g. ``gap_to_leader``
    is a float or ``"+1 LAP"``) are stored as strings so Parquet can hold them."""
    df = pd.DataFrame(rows)
    for col in [c for c in df.columns if pd.api.types.is_object_dtype(df[c])]:
        kinds = {type(v) for v in df[col] if v is not None and v == v}
        if len(kinds) > 1:
            df[col] = df[col].map(lambda v: None if v is None or v != v else str(v))
    for col in ("date", "date_start", "date_end"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601")
    return df


def list_sessions(client: HttpClient, year: int, session_name: str) -> pd.DataFrame:
    return to_frame(fetch(client, "sessions", year=year, session_name=session_name))


def download_session(client: HttpClient, ref: SessionRef, force: bool = False) -> int:
    """Download all endpoints for one session. Existing files are skipped unless
    ``force``. Returns the number of files written."""
    out = raw_dir(ref)
    endpoints = SESSION_ENDPOINTS + (RACE_ONLY_ENDPOINTS if ref.session_name == "Race" else [])
    written = 0
    for ep in endpoints:
        path = out / f"{ep}.parquet"
        if path.exists() and not force:
            continue
        df = to_frame(fetch(client, ep, session_key=ref.session_key))
        write_parquet(df, path)
        written += 1
        log.info("%s: %s (%d rows)", ref.label(), ep, len(df))

    drivers = pd.read_parquet(out / "drivers.parquet")
    for drv in sorted(drivers["driver_number"].unique()):
        for ep in DRIVER_ENDPOINTS:
            path = out / ep / f"driver={int(drv)}.parquet"
            if path.exists() and not force:
                continue
            df = to_frame(fetch(client, ep, session_key=ref.session_key, driver_number=int(drv)))
            write_parquet(df, path)
            written += 1
            log.info("%s: %s driver %d (%d rows)", ref.label(), ep, drv, len(df))
    (out / "_COMPLETE").touch()
    return written


def is_downloaded(ref: SessionRef) -> bool:
    return (raw_dir(ref) / "_COMPLETE").exists()
