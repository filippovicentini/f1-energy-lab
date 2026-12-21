"""Load processed sessions for analysis."""

from __future__ import annotations

import json
from functools import cache

import pandas as pd

from f1el import config
from f1el.data.storage import SessionRef, processed_dir, raw_dir


@cache
def catalog() -> tuple[SessionRef, ...]:
    """Sessions of the last build (``data/interim/catalog.json``)."""
    path = config.data_dir() / "interim" / "catalog.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m f1el.data build` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    return tuple(SessionRef(**s) for s in data["sessions"])


def find(season: int, circuit: str, code: str) -> SessionRef | None:
    for r in catalog():
        if (r.season, r.circuit, r.code) == (season, circuit, code):
            return r
    return None


def shared_circuits() -> list[str]:
    """Circuits with at least one processed session in both 2025 and 2026."""
    seasons: dict[str, set[int]] = {}
    for r in catalog():
        if (processed_dir("laps", r) / "laps.parquet").exists():
            seasons.setdefault(r.circuit, set()).add(r.season)
    return sorted(c for c, s in seasons.items() if {2025, 2026} <= s)


def teams(ref: SessionRef) -> pd.Series:
    """driver_number -> team name (OpenF1 ``drivers``)."""
    path = raw_dir(ref) / "drivers.parquet"
    if not path.exists():
        return pd.Series(dtype=str)
    d = pd.read_parquet(path, columns=["driver_number", "team_name", "name_acronym"])
    d = d.drop_duplicates("driver_number").set_index("driver_number")
    return d["team_name"].fillna("unknown")


def acronyms(ref: SessionRef) -> pd.Series:
    path = raw_dir(ref) / "drivers.parquet"
    if not path.exists():
        return pd.Series(dtype=str)
    d = pd.read_parquet(path, columns=["driver_number", "name_acronym"])
    return d.drop_duplicates("driver_number").set_index("driver_number")["name_acronym"]


def load(ref: SessionRef) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(laps, resampled) of one session; laps carry ``team`` and ``driver``."""
    laps = pd.read_parquet(processed_dir("laps", ref) / "laps.parquet")
    res_path = processed_dir("resampled", ref) / "resampled.parquet"
    resampled = pd.read_parquet(res_path) if res_path.exists() else pd.DataFrame()
    laps["team"] = laps["driver_number"].map(teams(ref)).fillna("unknown")
    laps["driver"] = laps["driver_number"].map(acronyms(ref)).fillna("")
    return laps, resampled
