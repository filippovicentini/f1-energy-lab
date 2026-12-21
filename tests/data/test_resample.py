from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1el.data.resample import build_lap_trace, resample_lap

T0 = pd.Timestamp("2026-03-08 05:00:00", tz="UTC")
CONT = ["speed", "rpm", "throttle", "x", "y", "z"]
DISC = ["n_gear", "brake", "drs"]


def _car(times_s: np.ndarray, speed_kmh: np.ndarray, **extra: np.ndarray) -> pd.DataFrame:
    n = len(times_s)
    df = pd.DataFrame(
        {
            "date": T0 + pd.to_timedelta(times_s, unit="s"),
            "speed": speed_kmh,
            "rpm": np.full(n, 11000.0),
            "throttle": np.full(n, 100.0),
            "n_gear": np.full(n, 7),
            "brake": np.zeros(n, dtype=int),
            "drs": np.full(n, np.nan),
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df


def _circle_location(times_s: np.ndarray, speed_ms: float, radius: float) -> pd.DataFrame:
    ang = speed_ms * times_s / radius
    return pd.DataFrame(
        {
            "date": T0 + pd.to_timedelta(times_s, unit="s"),
            "x": radius * np.cos(ang),
            "y": radius * np.sin(ang),
            "z": np.zeros(len(times_s)),
        }
    )


def test_constant_speed_lap_has_exact_length() -> None:
    # 216 km/h = 60 m/s for 80 s -> 4800 m, sampled at irregular ~4 Hz.
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.18, 0.32, 400)) - 1.0
    car = _car(t, np.full(len(t), 216.0))
    tr = build_lap_trace(car, None, T0, 80.0, CONT, DISC)
    assert tr is not None
    assert tr.length_m == pytest.approx(4800.0, rel=1e-9)
    assert np.isnan(tr.xy_length_m)


def test_distance_is_rescaled_to_xy_path_length() -> None:
    # Speed sensor reads 1% low; the position trace is the truth.
    t = np.arange(-0.5, 61.0, 0.25)
    true_ms = 50.0
    car = _car(t, np.full(len(t), true_ms * 3.6 * 0.99))
    loc = _circle_location(np.arange(-0.5, 61.0, 0.27), true_ms, radius=600.0)
    tr = build_lap_trace(car, loc, T0, 60.0, CONT, DISC)
    assert tr is not None
    assert tr.integrated_length_m == pytest.approx(3000 * 0.99, rel=1e-6)
    # Chord length of a sampled circle is slightly shorter than the arc.
    assert tr.length_m == pytest.approx(3000.0, rel=1e-3)
    assert tr.speed_scale == pytest.approx(1 / 0.99, rel=1e-3)


def test_resample_grid_and_reliability_columns() -> None:
    t = np.arange(-0.25, 30.5, 0.25)
    car = _car(t, np.full(len(t), 180.0))  # 50 m/s -> 1500 m in 30 s
    tr = build_lap_trace(car, None, T0, 30.0, CONT, DISC)
    assert tr is not None
    out = resample_lap(tr, step_m=10.0, continuous=CONT, discrete=DISC)
    assert out["distance"].iloc[0] == 0.0
    assert np.allclose(np.diff(out["distance"]), 10.0)
    assert out["distance"].iloc[-1] == pytest.approx(1500.0)
    assert out["lap_fraction"].iloc[-1] == pytest.approx(1.0)
    # Samples every 12.5 m: nearest real sample is at most 6.25 m away
    # (at the lap boundaries the nearest real sample is one step inside).
    assert out["gap_to_sample_m"].max() <= 12.5 + 1e-6
    assert out["gap_to_sample_m"].iloc[1:-1].max() <= 6.25 + 1e-6
    assert np.allclose(out["gap_to_sample_s"], out["gap_to_sample_m"] / 50.0)
    assert np.allclose(out["time"], out["distance"] / 50.0)


def test_discrete_channels_use_nearest_sample_not_interpolation() -> None:
    t = np.arange(-0.25, 10.5, 0.25)
    gear = np.where(t < 5.0, 3, 4)
    car = _car(t, np.full(len(t), 180.0), n_gear=gear)
    tr = build_lap_trace(car, None, T0, 10.0, CONT, DISC)
    assert tr is not None
    out = resample_lap(tr, 10.0, CONT, DISC)
    assert set(out["n_gear"].unique()) == {3, 4}


def test_missing_values_are_skipped_per_channel() -> None:
    t = np.arange(-0.25, 10.5, 0.25)
    throttle = np.full(len(t), 100.0)
    throttle[10:14] = np.nan  # sentinel removed upstream
    brake = np.zeros(len(t))
    brake[10:14] = np.nan
    car = _car(t, np.full(len(t), 180.0), throttle=throttle, brake=brake)
    tr = build_lap_trace(car, None, T0, 10.0, CONT, DISC)
    assert tr is not None
    out = resample_lap(tr, 10.0, CONT, DISC)
    assert out["throttle"].notna().all() and (out["throttle"] == 100).all()
    assert out["brake"].notna().all() and (out["brake"] == 0).all()


def test_stationary_samples_do_not_break_resampling() -> None:
    t = np.arange(-0.25, 20.5, 0.25)
    speed = np.where((t > 5) & (t < 8), 0.0, 100.0)
    car = _car(t, speed)
    tr = build_lap_trace(car, None, T0, 20.0, CONT, DISC)
    assert tr is not None
    out = resample_lap(tr, 5.0, CONT, DISC)
    assert (np.diff(out["distance"]) > 0).all()
    assert out["time"].is_monotonic_increasing


def test_too_few_samples_returns_none() -> None:
    car = _car(np.array([-1.0, 50.0]), np.array([100.0, 100.0]))
    assert build_lap_trace(car, None, T0, 30.0, CONT, DISC) is None


def test_zero_speed_lap_has_nan_speed_scale() -> None:
    t = np.arange(0.0, 90.0, 0.25)
    tr = build_lap_trace(_car(t, np.zeros_like(t)), None, T0, 90.0, CONT, DISC)
    assert tr is None or (tr.integrated_length_m == 0 and np.isnan(tr.speed_scale))
