"""On-disk layout and atomic Parquet I/O.

Layout (Hive-style partitions so the whole tree can be read with pyarrow):

    data/raw/openf1/season=2026/event=01_albert_park/session=Q/<endpoint>.parquet
    data/raw/openf1/season=2026/event=01_albert_park/session=Q/car_data/driver=1.parquet
    data/processed/laps/season=.../event=.../session=.../laps.parquet
    data/processed/resampled/season=.../event=.../session=.../resampled.parquet
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from f1el import config

SESSION_CODES = {"Qualifying": "Q", "Race": "R"}


@dataclass(frozen=True)
class SessionRef:
    """One session to build: identifies it on disk and in OpenF1/Jolpica."""

    season: int
    round: int
    circuit: str  # slug from configs/circuits.yaml
    event_name: str  # Jolpica race name, e.g. "Bahrain Grand Prix in Malaysia"
    session_name: str  # OpenF1 session_name: "Qualifying" or "Race"
    session_key: int  # OpenF1
    meeting_key: int  # OpenF1
    date_start: str  # ISO 8601, UTC

    @property
    def code(self) -> str:
        return SESSION_CODES[self.session_name]

    @property
    def event_slug(self) -> str:
        return f"{self.round:02d}_{self.circuit}"

    @property
    def partition(self) -> Path:
        return Path(f"season={self.season}", f"event={self.event_slug}", f"session={self.code}")

    def label(self) -> str:
        return f"{self.season} R{self.round:02d} {self.circuit} {self.code}"


def raw_dir(ref: SessionRef) -> Path:
    return config.data_dir() / "raw" / "openf1" / ref.partition


def processed_dir(kind: str, ref: SessionRef) -> Path:
    return config.data_dir() / "processed" / kind / ref.partition


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write atomically: a crash never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
