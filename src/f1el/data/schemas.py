"""pandera schemas: plausible ranges for the resampled telemetry."""

from __future__ import annotations

import pandera.pandas as pa

# Ranges are deliberately loose: they catch corrupt data, not unusual driving.
RESAMPLED = pa.DataFrameSchema(
    {
        "driver_number": pa.Column(int, pa.Check.in_range(1, 99)),
        "lap_number": pa.Column(int, pa.Check.ge(1)),
        "distance": pa.Column(float, pa.Check.ge(0)),
        "lap_fraction": pa.Column(float, pa.Check.in_range(0, 1)),
        "time": pa.Column(float, pa.Check.ge(0)),
        "speed": pa.Column(float, pa.Check.in_range(0, 380)),
        "rpm": pa.Column(float, pa.Check.in_range(0, 15500)),
        "throttle": pa.Column(float, pa.Check.in_range(0, 100)),
        "n_gear": pa.Column(int, pa.Check.in_range(0, 8)),
        "brake": pa.Column(int, pa.Check.isin([0, 100])),
        "x": pa.Column(float, nullable=True),
        "y": pa.Column(float, nullable=True),
        "z": pa.Column(float, nullable=True),
        "gap_to_sample_m": pa.Column(float, pa.Check.ge(0)),
        "gap_to_sample_s": pa.Column(float, pa.Check.ge(0)),
    },
    checks=[
        pa.Check(
            lambda df: df.groupby(["driver_number", "lap_number"])["distance"].diff().fillna(1) > 0,
            name="distance_strictly_increasing_within_lap",
        )
    ],
    strict=False,
    coerce=True,
)
