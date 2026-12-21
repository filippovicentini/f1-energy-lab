from __future__ import annotations

import numpy as np
import pandas as pd

from f1el.track.segment import align, build_track_map, find_corners, runs, to_reference

STEP = 10.0


def stadium_laps(n_laps: int = 6, scale: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two 800 m straights joined by two 150 m-radius hairpins, 10 m grid.

    Speed: 300 km/h on the straights, braking to 120 km/h for each hairpin.
    ``scale`` stretches x/y (as a different OpenF1 position scale would).
    """
    r, straight = 150.0, 800.0
    arc = np.pi * r
    length = 2 * straight + 2 * arc
    d = np.arange(0.0, length, STEP)
    x = np.empty_like(d)
    y = np.empty_like(d)
    for i, s in enumerate(d):
        if s < straight:
            x[i], y[i] = s, 0.0
        elif s < straight + arc:
            a = (s - straight) / r
            x[i], y[i] = straight + r * np.sin(a), r - r * np.cos(a)
        elif s < 2 * straight + arc:
            x[i], y[i] = straight - (s - straight - arc), 2 * r
        else:
            a = (s - 2 * straight - arc) / r
            x[i], y[i] = -r * np.sin(a), r + r * np.cos(a)
    # slowest at the middle of each hairpin, braking over the 200 m before it
    apex = np.array([straight + arc / 2, 2 * straight + 1.5 * arc])
    dist_to_apex = np.min(np.abs(d[:, None] - apex[None, :]), axis=1)
    speed = np.clip(120 + 180 * (dist_to_apex - arc / 4) / 250, 120, 300)
    brake_zone = np.zeros_like(d, dtype=bool)
    for a in apex:
        brake_zone |= (d > a - arc / 2 - 200) & (d < a - arc / 2 + 60)
    throttle = np.where(brake_zone, 0.0, np.where(speed >= 299, 100.0, 60.0))
    v = speed / 3.6
    t = np.r_[0, np.cumsum(STEP / ((v[1:] + v[:-1]) / 2))]
    rows, laps = [], []
    for lap in range(1, n_laps + 1):
        rows.append(
            pd.DataFrame(
                {
                    "driver_number": 1,
                    "lap_number": lap,
                    "distance": d,
                    "lap_fraction": d / length,
                    "time": t,
                    "speed": speed,
                    "throttle": throttle,
                    "brake": np.where(brake_zone, 100, 0),
                    "x": x * scale,
                    "y": y * scale,
                    "z": np.zeros_like(d),
                    "drs": np.nan,
                }
            )
        )
        laps.append(
            {
                "driver_number": 1,
                "lap_number": lap,
                "length_m": length * scale,
                "is_push": True,
                "exclusion": "",
            }
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(laps)


def test_runs_are_half_open() -> None:
    assert runs(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 3), (4, 5)]
    assert runs(np.zeros(3, dtype=bool)) == []


def test_corner_at_the_start_line_is_found_once() -> None:
    s = np.full(100, 300.0)
    s[:3] = [100, 150, 200]  # minimum right at index 0, wrapping from the end
    s[-3:] = [200, 150, 120]
    idx = find_corners(s, 10.0, 15.0, 120.0)
    assert list(idx) == [0]


def test_stadium_map_has_two_corners_straights_and_braking_zones() -> None:
    res, laps = stadium_laps()
    tm = build_track_map(res, laps, "stadium", 2025)
    assert len(tm.corners) == 2
    kinds = tm.segments["kind"].value_counts().to_dict()
    assert kinds == {"braking": 2, "straight": 2}
    # hairpin radius 150 m -> curvature 1/150 at the apex, ~0 on the straights
    apex = tm.corners["distance"].to_numpy()
    k = np.interp(apex, tm.profile["distance"], np.abs(tm.profile["curvature"]))
    assert np.allclose(k, 1 / 150, rtol=0.15)
    assert np.abs(tm.profile["curvature"].to_numpy()[10:60]).max() < 1e-3
    assert np.allclose(tm.profile["grade"], 0, atol=1e-6)


def test_align_absorbs_a_different_xy_scale() -> None:
    a_res, a_laps = stadium_laps()
    b_res, b_laps = stadium_laps(scale=1.012)  # Shanghai: 1.2% longer in x/y
    ref = build_track_map(a_res, a_laps, "stadium", 2025)
    other = build_track_map(b_res, b_laps, "stadium", 2026)
    anchors = align(other, ref)
    assert len(anchors[0]) == 4  # start, two corners, finish
    mapped = to_reference(other.corners["distance"].to_numpy(), anchors)
    assert np.allclose(mapped, ref.corners["distance"].to_numpy())
    assert to_reference(np.array([other.length_m]), anchors)[0] == ref.length_m
