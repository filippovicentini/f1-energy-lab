from __future__ import annotations

import numpy as np
import pandas as pd

from f1el.analysis import heuristics as h
from f1el.analysis.compare import delta_table, summarise
from f1el.track.segment import TrackMap

STEP = 10.0
LENGTH = 3000.0


def track(grade: float = 0.0) -> TrackMap:
    """A 3 km 'track': straight 0-1500 m, braking zone from 1500 m, corner at 1650 m."""
    d = np.arange(0.0, LENGTH, STEP)
    profile = pd.DataFrame({"distance": d, "fraction": d / LENGTH, "grade": grade})
    corners = pd.DataFrame({"number": [1], "distance": [1650.0], "fraction": [0.55]})
    segments = pd.DataFrame(
        {
            "kind": ["straight", "braking"],
            "number": [1, 1],
            "start_m": [0.0, 1500.0],
            "end_m": [1500.0, 1600.0],
            "length_m": [1500.0, 100.0],
        }
    )
    return TrackMap("test", 2026, LENGTH, profile, corners, segments, 1)


def lap(
    speed: np.ndarray, throttle: np.ndarray, brake: np.ndarray, lap_number: int = 1
) -> pd.DataFrame:
    d = np.arange(0.0, LENGTH, STEP)
    v = np.maximum(speed, 1.0) / 3.6
    t = np.r_[0, np.cumsum(STEP / ((v[1:] + v[:-1]) / 2))]
    return pd.DataFrame(
        {
            "driver_number": 1,
            "lap_number": lap_number,
            "distance": d,
            "lap_fraction": d / LENGTH,
            "time": t,
            "speed": speed,
            "throttle": throttle,
            "brake": brake,
            "drs": np.nan,
        }
    )


def base() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.arange(0.0, LENGTH, STEP)
    speed = np.where(d < 1500, 250 + 50 * d / 1500, 150.0)  # accelerating on the straight
    throttle = np.where(d < 1500, 100.0, 50.0)
    brake = np.where((d >= 1500) & (d < 1600), 100, 0)
    return speed, throttle, brake


def test_lift_and_coast_before_braking_is_found_short_dips_are_not() -> None:
    d = np.arange(0.0, LENGTH, STEP)
    speed, throttle, brake = base()
    throttle = throttle.copy()
    throttle[(d >= 1400) & (d < 1500)] = 0.0  # ~1.2 s coast into the braking zone
    throttle[(d >= 500) & (d < 510)] = 0.0  # one-sample dip (gear shift), mid-straight
    df = h.prepare(lap(speed, throttle, brake), track())
    ev = h.lift_and_coast(df, track())
    assert len(ev) == 1
    assert ev["start_m"].iloc[0] == 1400 and ev["end_m"].iloc[0] == 1490
    assert ev["duration_s"].iloc[0] > 1.0


def test_lift_far_from_any_braking_point_is_not_lift_and_coast() -> None:
    d = np.arange(0.0, LENGTH, STEP)
    speed, throttle, brake = base()
    throttle = throttle.copy()
    throttle[(d >= 600) & (d < 800)] = 0.0  # 700 m before the braking zone
    df = h.prepare(lap(speed, throttle, brake), track())
    assert h.lift_and_coast(df, track()).empty


def test_speed_falling_at_full_throttle_is_derate_rising_is_not() -> None:
    d = np.arange(0.0, LENGTH, STEP)
    speed, throttle, brake = base()
    clip = speed.copy()
    on = (d >= 1000) & (d < 1500)
    clip[on] = 283.3 - 20 * (d[on] - 1000) / 500  # loses 20 km/h in 500 m
    ev = h.clipping(h.prepare(lap(clip, throttle, brake), track()))
    der = ev[ev["kind"] == "derate"]
    assert len(der) == 1
    assert 1000 <= der["start_m"].iloc[0] <= 1080 and der["end_m"].iloc[0] >= 1400
    assert set(ev["kind"]) == {"derate", "plateau"}  # a derate is also a plateau
    assert h.clipping(h.prepare(lap(speed, throttle, brake), track())).empty


def test_slope_correction_removes_uphill_slowdown() -> None:
    # 6% uphill: losing ~0.3 m/s^2 is gravity, not a power cut.
    d = np.arange(0.0, LENGTH, STEP)
    speed, throttle, brake = base()
    v0 = 280 / 3.6
    v = np.sqrt(np.maximum(v0**2 - 2 * 0.3 * (d - 1000), 1)) * 3.6
    uphill = speed.copy()
    on = (d >= 1000) & (d < 1500)
    uphill[on] = v[on]
    flat = h.clipping(h.prepare(lap(uphill, throttle, brake), track(0.0)))
    hill = h.clipping(h.prepare(lap(uphill, throttle, brake), track(0.06)))
    assert (flat["kind"] == "derate").any()
    assert hill.empty or not (hill["kind"] == "derate").any()


def test_events_do_not_cross_laps_and_flags_match() -> None:
    lap_id = np.array([0, 0, 0, 1, 1, 1])
    s, e = h.event_runs(np.array([0, 1, 1, 1, 1, 0], dtype=bool), lap_id)
    assert list(s) == [1, 3] and list(e) == [3, 5]
    ev = pd.DataFrame({"kind": ["derate", "derate"], "i0": s, "i1": e})
    flags = h.sample_flags(6, ev, ["derate", "plateau"])
    assert flags["derate"].tolist() == [False, True, True, True, True, False]
    assert not flags["plateau"].any()


def test_lap_summary_and_season_delta() -> None:
    d = np.arange(0.0, LENGTH, STEP)
    speed, throttle, brake = base()
    throttle = throttle.copy()
    throttle[(d >= 1400) & (d < 1500)] = 0.0
    frames = [lap(speed, throttle, brake, n) for n in (1, 2)]
    _, _, summ = h.analyse_session(pd.concat(frames, ignore_index=True), track())
    assert len(summ) == 2
    assert np.allclose(summ["lift_and_coast_m"], 90.0)
    assert np.allclose(summ["brake_m"], 100.0)
    # partial throttle 1600-3000 m (50%) plus braking
    assert np.allclose(summ["recharge_m"], 100.0 + 1400.0)

    rows = []
    for season, lc in ((2025, 0.0), (2026, 90.0)):
        rows.append(
            summ.assign(
                season=season,
                circuit="test",
                session="Q",
                use=True,
                lift_and_coast_m=lc,
                lap_duration=80.0,
            )
        )
    s = summarise(pd.concat(rows), ["circuit", "session", "season"])
    dt = delta_table(s, ["circuit", "session", "season"])
    assert dt["lift_and_coast_m_delta"].iloc[0] == 90.0
    assert dt["laps_2025"].iloc[0] == 2


def test_erode_and_close_gaps_stay_within_laps() -> None:
    lap_id = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    m = np.array([1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
    # one sample each side must also be True; lap ends count as True
    assert h.erode(m, lap_id, 1).tolist() == [1, 1, 1, 0, 0, 1, 1, 1]
    g = np.array([1, 0, 0, 1, 0, 1, 0, 1], dtype=bool)
    # 2-sample gap in lap 0 is filled; the gap at the lap boundary is not
    assert h.close_gaps(g, lap_id, 2).tolist() == [1, 1, 1, 1, 0, 1, 1, 1]


def test_end_of_straight_braking_does_not_leak_into_clipping() -> None:
    # accelerating at full throttle right up to the braking point: no clipping
    speed, throttle, brake = base()
    ev = h.clipping(h.prepare(lap(speed, throttle, brake), track()))
    assert ev.empty
