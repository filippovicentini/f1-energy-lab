"""Cut telemetry into laps and resample each lap onto a fixed distance grid.

Method
------
1. **Lap window.** A lap spans ``[date_start, date_start + lap_duration]`` (OpenF1
   ``/laps``). Car (``/car_data``) and position (``/location``) samples arrive at
   ~4 Hz on independent clocks.
2. **Distance.** OpenF1 has no distance channel. The time integral of speed
   (trapezoidal rule, starting at 0 at the lap start; the speed at the exact lap
   start/end instants is interpolated in time from the neighbouring samples) gives a
   smooth, monotonic distance. Its *scale* is not reliable: speed sensors differ by
   up to ~1% between cars (checked on Melbourne 2026). So, when position data is
   available, the integrated distance is rescaled so the lap length equals the
   length of the x/y path; ``speed_scale`` (x/y length / integrated length) is kept
   as a calibration diagnostic.
3. **Position.** x/y/z (OpenF1 decimetres, converted to metres upstream) are
   interpolated in *time* onto the car-sample timestamps, then follow the same
   distance mapping.
4. **Grid.** Points at ``0, step, 2*step, ...`` up to the lap distance.
   - Continuous channels (speed, rpm, throttle, x, y, z) are linearly interpolated
     in distance.
   - Discrete channels (gear, brake, drs) take the value of the nearest real
     sample: interpolating a gear or an on/off brake would invent states.
   - Missing values (NaN, e.g. OpenF1's 104 sentinel removed upstream) are skipped
     per channel: each channel uses only its own valid samples.
5. **Reliability.** ``gap_to_sample_m`` / ``gap_to_sample_s`` give the distance and
   time from each grid point to the nearest real car sample. At ~4 Hz and 300 km/h a
   sample is ~20 m away at worst; large values flag telemetry dropouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

KMH_TO_MS = 1 / 3.6


@dataclass(frozen=True)
class LapTrace:
    """Raw samples of one lap with time (s from lap start) and distance (m)."""

    t: np.ndarray  # seconds since lap start, includes the two boundary points
    distance: np.ndarray  # metres, same length as t, starts at 0
    channels: pd.DataFrame  # one row per t
    is_real: np.ndarray  # False for the two synthetic boundary points
    duration_s: float
    integrated_length_m: float  # speed integral, before rescaling
    xy_length_m: float  # NaN without position data

    @property
    def length_m(self) -> float:
        return float(self.distance[-1])

    @property
    def speed_scale(self) -> float:
        """x/y path length over speed integral; NaN if either is unusable."""
        if not self.integrated_length_m > 0:
            return float("nan")
        return self.xy_length_m / self.integrated_length_m


def _to_seconds(dates: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    return np.asarray((dates - origin).dt.total_seconds(), dtype=float)


def _interp_at(t_query: np.ndarray, t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linear interpolation using only the finite values (all-NaN -> NaN)."""
    v = values.astype(float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(len(t_query), np.nan)
    return np.interp(t_query, t[ok], v[ok])


def _nearest_index(t_query: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the nearest element of sorted ``t`` for each ``t_query``."""
    if len(t) == 1:
        return np.zeros(len(t_query), dtype=int)
    idx = np.clip(np.searchsorted(t, t_query), 1, len(t) - 1)
    left, right = t[idx - 1], t[idx]
    return np.where(np.abs(t_query - left) <= np.abs(right - t_query), idx - 1, idx)


def _nearest_value(t_query: np.ndarray, t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Value of the nearest sample with a valid (non-missing) value."""
    ok = pd.notna(values)
    if not ok.any():
        return np.full(len(t_query), np.nan)
    return values[ok][_nearest_index(t_query, t[ok])]


def build_lap_trace(
    car: pd.DataFrame,
    location: pd.DataFrame | None,
    lap_start: pd.Timestamp,
    lap_duration_s: float,
    continuous: list[str],
    discrete: list[str],
    rescale_to_xy: bool = True,
) -> LapTrace | None:
    """Assemble the samples of one lap. Returns ``None`` if there are too few samples.

    ``car`` and ``location`` hold one driver's samples for the whole session, sorted
    by ``date``; only rows near the lap window are used.
    """
    t_car_all = _to_seconds(car["date"], lap_start)
    inside = (t_car_all > 0) & (t_car_all < lap_duration_s)
    if inside.sum() < 2:
        return None
    # One neighbour on each side to interpolate the boundary values.
    i0 = max(int(np.argmax(inside)) - 1, 0)
    i1 = min(int(len(inside) - 1 - np.argmax(inside[::-1])) + 1, len(car) - 1)
    t_near = t_car_all[i0 : i1 + 1]
    near = car.iloc[i0 : i1 + 1].reset_index(drop=True)
    # If no sample exists beyond a boundary, np.interp holds the first/last value;
    # the gap columns of resample_lap() expose this.

    t_in = t_car_all[inside]
    t = np.concatenate([[0.0], t_in, [lap_duration_s]])
    is_real = np.concatenate([[False], np.ones(len(t_in), bool), [False]])

    cols: dict[str, np.ndarray] = {}
    car_cont = [c for c in continuous if c in car.columns]
    for c in car_cont:
        cols[c] = _interp_at(t, t_near, near[c].to_numpy())
    for c in discrete:
        if c in car.columns:
            cols[c] = _nearest_value(t, t_near, near[c].to_numpy())

    if location is not None and len(location) >= 2:
        t_loc = _to_seconds(location["date"], lap_start)
        for c in ("x", "y", "z"):
            if c in continuous and c in location.columns:
                cols[c] = _interp_at(t, t_loc, location[c].to_numpy())

    speed_ms = cols["speed"] * KMH_TO_MS
    distance = np.concatenate([[0.0], np.cumsum(np.diff(t) * 0.5 * (speed_ms[1:] + speed_ms[:-1]))])
    integrated = float(distance[-1])
    xy_len = np.nan
    if "x" in cols and "y" in cols and np.isfinite(cols["x"]).all():
        xy_len = float(np.hypot(np.diff(cols["x"]), np.diff(cols["y"])).sum())
        if rescale_to_xy and integrated > 0 and xy_len > 0:
            distance = distance * (xy_len / integrated)
    return LapTrace(
        t=t,
        distance=distance,
        channels=pd.DataFrame(cols),
        is_real=is_real,
        duration_s=lap_duration_s,
        integrated_length_m=integrated,
        xy_length_m=xy_len,
    )


def resample_lap(
    trace: LapTrace, step_m: float, continuous: list[str], discrete: list[str]
) -> pd.DataFrame:
    """Resample a lap onto a distance grid (see module docstring)."""
    d, t = trace.distance, trace.t
    # Distance must be strictly increasing for interpolation; a stationary car
    # (speed 0) gives repeated distances, so keep the first sample of each run.
    keep = np.concatenate([[True], np.diff(d) > 1e-9])
    d, t = d[keep], t[keep]
    ch = trace.channels.loc[keep].reset_index(drop=True)
    is_real = trace.is_real[keep]

    grid = np.arange(0.0, d[-1] + 1e-9, step_m)
    out: dict[str, np.ndarray] = {
        "distance": grid,
        "lap_fraction": grid / d[-1],
        "time": np.interp(grid, d, t),
    }
    for c in continuous:
        if c in ch.columns:
            out[c] = _interp_at(grid, d, ch[c].to_numpy(dtype=float))
    for c in discrete:
        if c in ch.columns:
            out[c] = _nearest_value(grid, d, ch[c].to_numpy())

    d_real, t_real = d[is_real], t[is_real]
    if len(d_real):
        nr = _nearest_index(grid, d_real)
        out["gap_to_sample_m"] = np.abs(grid - d_real[nr])
        out["gap_to_sample_s"] = np.abs(out["time"] - t_real[nr])
    else:
        out["gap_to_sample_m"] = np.full(len(grid), np.inf)
        out["gap_to_sample_s"] = np.full(len(grid), np.inf)
    return pd.DataFrame(out)
