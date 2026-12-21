"""Reference line and segmentation of a circuit from qualifying push laps.

The reference line is the per-point median of push laps on a lap-fraction grid
(x/y, speed, throttle, share of laps braking). From it:

- **corners**: speed minima at least ``corner_min_drop_kmh`` deep, numbered from the
  start line. These are the corners that need slowing down; flat-out kinks are not
  counted, so the count is lower than the official turn count.
- **braking zones**: stretches where at least ``braking_min_share`` of laps brake.
- **straights**: full-throttle stretches (reference throttle >= 98%) of at least
  ``straight_min_length_m``. Flat-out kinks are part of a straight.

Two seasons of the same circuit are aligned by matching corners (``align``): the
distance between two matched corners is rescaled linearly. This absorbs a different
x/y scale between seasons (Shanghai) as well as small racing-line changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from f1el import config

PROFILE_COLS = ["x", "y", "z", "speed", "throttle"]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges [start, end) where ``mask`` is True."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def _odd(n: float) -> int:
    k = max(round(n), 3)
    return k if k % 2 else k + 1


@dataclass
class TrackMap:
    circuit: str
    season: int
    length_m: float
    profile: pd.DataFrame  # distance, fraction, x, y, z, speed, throttle, brake_share,
    # curvature (1/m), grade (dz/ds)
    corners: pd.DataFrame  # number, distance, fraction, speed, x, y
    segments: pd.DataFrame  # kind, number, start_m, end_m, length_m
    n_laps: int


def reference_profile(
    resampled: pd.DataFrame, lap_keys: pd.DataFrame, step_m: float, length_m: float
) -> tuple[pd.DataFrame, int]:
    """Median of the given laps on a lap-fraction grid."""
    keys = set(map(tuple, lap_keys[["driver_number", "lap_number"]].to_numpy()))
    n = round(length_m / step_m)
    frac = np.arange(n) / n
    stacks: dict[str, list[np.ndarray]] = {c: [] for c in [*PROFILE_COLS, "brake"]}
    for key, g in resampled.groupby(["driver_number", "lap_number"], sort=False):
        if key not in keys:
            continue
        f = g["lap_fraction"].to_numpy()
        for c in stacks:
            stacks[c].append(np.interp(frac, f, g[c].to_numpy(dtype=float)))
    if not stacks["x"]:
        raise ValueError("no laps to build a reference profile from")
    prof = pd.DataFrame({"fraction": frac, "distance": frac * length_m})
    for c in PROFILE_COLS:
        prof[c] = np.nanmedian(np.vstack(stacks[c]), axis=0)
    prof["brake_share"] = np.nanmean(np.vstack(stacks["brake"]) > 50, axis=0)
    return prof, len(stacks["x"])


def curvature(x: np.ndarray, y: np.ndarray, step_m: float, window: int) -> np.ndarray:
    """Signed curvature (1/m) of a closed line sampled every ``step_m``."""
    kw: dict[str, Any] = {"window_length": window, "polyorder": 3, "mode": "wrap"}
    dx = savgol_filter(x, deriv=1, delta=step_m, **kw)
    dy = savgol_filter(y, deriv=1, delta=step_m, **kw)
    ddx = savgol_filter(x, deriv=2, delta=step_m, **kw)
    ddy = savgol_filter(y, deriv=2, delta=step_m, **kw)
    return np.asarray((dx * ddy - dy * ddx) / np.maximum(dx * dx + dy * dy, 1e-9) ** 1.5)


def find_corners(
    speed: np.ndarray, step_m: float, min_drop_kmh: float, min_spacing_m: float
) -> np.ndarray:
    """Indices of speed minima on a closed lap (wrap-aware)."""
    n = len(speed)
    tiled = np.concatenate([speed, speed, speed])
    peaks, _ = find_peaks(
        -tiled, prominence=min_drop_kmh, distance=max(1, int(min_spacing_m / step_m))
    )
    mid = peaks[(peaks >= n) & (peaks < 2 * n)] - n
    return np.sort(mid)


def build_track_map(
    resampled: pd.DataFrame, laps: pd.DataFrame, circuit: str, season: int
) -> TrackMap:
    """Track map from the push laps of one (qualifying) session."""
    cfg = config.load("heuristics")["track"]
    step = float(cfg["grid_step_m"])
    use = laps[laps["is_push"]] if "is_push" in laps else laps
    if len(use) < 5:
        use = laps[laps["exclusion"] == ""]
    length = float(use["length_m"].median())
    prof, n_laps = reference_profile(resampled, use, step, length)
    win = _odd(cfg["smooth_m"] / step)
    for c in ("x", "y", "z", "speed"):
        prof[c] = savgol_filter(prof[c].to_numpy(), win, 2, mode="wrap")
    prof["curvature"] = curvature(prof["x"].to_numpy(), prof["y"].to_numpy(), step, win)
    # z is smooth enough on the median of many laps; a wider window for the slope
    zwin = _odd(cfg["grade_smooth_m"] / step)
    prof["grade"] = savgol_filter(prof["z"].to_numpy(), zwin, 2, deriv=1, delta=step, mode="wrap")

    idx = find_corners(
        prof["speed"].to_numpy(), step, cfg["corner_min_drop_kmh"], cfg["corner_min_spacing_m"]
    )
    corners = prof.iloc[idx][["distance", "fraction", "speed", "x", "y"]].reset_index(drop=True)
    corners.insert(0, "number", np.arange(1, len(corners) + 1))

    segs = []
    for kind, mask, min_len in (
        ("braking", prof["brake_share"].to_numpy() >= cfg["braking_min_share"], 0.0),
        (
            "straight",
            prof["throttle"].to_numpy() >= cfg["straight_min_throttle"],
            cfg["straight_min_length_m"],
        ),
    ):
        k = 0
        for a, b in runs(mask):
            if (b - a) * step < min_len:
                continue
            k += 1
            segs.append(
                {
                    "kind": kind,
                    "number": k,
                    "start_m": a * step,
                    "end_m": b * step,
                    "length_m": (b - a) * step,
                }
            )
    segments = pd.DataFrame(segs, columns=["kind", "number", "start_m", "end_m", "length_m"])
    return TrackMap(circuit, season, length, prof, corners, segments, n_laps)


def align(src: TrackMap, ref: TrackMap) -> tuple[np.ndarray, np.ndarray]:
    """Anchor pairs (src_m, ref_m) matching corners of two maps of one circuit.

    Corners are matched by lap fraction (within ``align_max_shift``), keeping the
    pairs in order. The start and finish lines are always anchors.
    """
    tol = config.load("heuristics")["track"]["align_max_shift"]
    pairs = [(0.0, 0.0)]
    used = -1
    rf = ref.corners["fraction"].to_numpy()
    for f in src.corners["fraction"]:
        if len(rf) == 0:
            break
        j = int(np.argmin(np.abs(rf - f)))
        if abs(rf[j] - f) <= tol and j > used:
            pairs.append((f * src.length_m, rf[j] * ref.length_m))
            used = j
    pairs.append((src.length_m, ref.length_m))
    a = np.array(pairs)
    return a[:, 0], a[:, 1]


def to_reference(distance: np.ndarray, anchors: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Map distances of one season onto the reference season's distance."""
    return np.interp(distance, anchors[0], anchors[1])


def segment_at(segments: pd.DataFrame, distance: np.ndarray, kind: str) -> np.ndarray:
    """Segment number of ``kind`` at each distance (0 = none)."""
    out = np.zeros(len(distance), dtype=int)
    for s in segments[segments["kind"] == kind].itertuples():
        out[(distance >= s.start_m) & (distance < s.end_m)] = s.number
    return out
