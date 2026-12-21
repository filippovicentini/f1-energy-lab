"""Energy heuristics on resampled laps: lift-and-coast, clipping, recharge.

These are proxies from speed, throttle and brake only (no battery state, no MGU-K
power in OpenF1); thresholds live in ``configs/heuristics.yaml``.

- **Lift-and-coast**: throttle <= 5% and no brake for at least 0.4 s above 120 km/h,
  ending close to a braking point or a corner of the track map.
- **Clipping**, on full-throttle straights above 200 km/h:
  - *derate*: the speed falls (acceleration <= -0.2 m/s^2) while the throttle is
    >= 98%. On the flat, drag alone cannot do this: something cut the power.
  - *plateau*: acceleration below 0.5 m/s^2 at full throttle (derate included).
    Ambiguous on its own: near top speed drag does the same.
- **Recharge proxy**: metres braking or at partial throttle (5-95%).

All functions take one session's resampled laps (10 m grid) sorted by driver, lap
and distance, and return one row per event or per lap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from f1el import config
from f1el.track.segment import TrackMap, segment_at

KEYS = ["driver_number", "lap_number"]
G = 9.81


def _cfg() -> dict[str, Any]:
    return config.load("heuristics")


def prepare(resampled: pd.DataFrame, track: TrackMap) -> pd.DataFrame:
    """Add lap id, acceleration (m/s^2), map distance and straight number."""
    df = resampled.sort_values([*KEYS, "distance"]).reset_index(drop=True)
    lap_id = df.groupby(KEYS, sort=False).ngroup().to_numpy()
    df["lap_id"] = lap_id
    step = float(np.median(np.diff(df["distance"].to_numpy()[:50])))
    win = round(_cfg()["clipping"]["smooth_m"] / step)
    win = max(win + (1 - win % 2), 5)
    v = df["speed"].to_numpy(dtype=float) / 3.6
    t = df["time"].to_numpy(dtype=float)
    acc = np.full(len(df), np.nan)
    bounds = np.flatnonzero(np.diff(lap_id)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(df)], strict=True):
        if b - a < win + 2:
            continue
        vs = savgol_filter(v[a:b], win, 2)
        acc[a:b] = np.gradient(vs, t[a:b])
    # position on the season's track map (laps differ in length by a few metres)
    df["map_m"] = df["lap_fraction"].to_numpy() * track.length_m
    grade = np.interp(
        df["map_m"].to_numpy(),
        track.profile["distance"].to_numpy(),
        track.profile["grade"].to_numpy(),
        period=track.length_m,
    )
    df["accel"] = acc
    # acceleration the car would have on the flat: gravity added back
    df["accel_flat"] = acc + G * grade
    df["straight"] = segment_at(track.segments, df["map_m"].to_numpy(), "straight")
    return df


def event_runs(mask: np.ndarray, lap_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) indices of True runs that do not cross laps."""
    m = np.asarray(mask, dtype=bool)
    new_lap = np.r_[True, lap_id[1:] != lap_id[:-1]]
    start = m & (new_lap | ~np.r_[False, m[:-1]])
    end_next = np.r_[new_lap[1:], True] | ~np.r_[m[1:], False]
    stop = m & end_next
    return np.flatnonzero(start), np.flatnonzero(stop) + 1


def _events(df: pd.DataFrame, mask: np.ndarray, kind: str) -> pd.DataFrame:
    s, e = event_runs(mask, df["lap_id"].to_numpy())
    if len(s) == 0:
        return pd.DataFrame()
    d = df["distance"].to_numpy()
    t = df["time"].to_numpy()
    v = df["speed"].to_numpy()
    last = e - 1
    out = pd.DataFrame(
        {
            "driver_number": df["driver_number"].to_numpy()[s],
            "lap_number": df["lap_number"].to_numpy()[s],
            "kind": kind,
            "start_m": d[s],
            "end_m": d[last],
            "map_start_m": df["map_m"].to_numpy()[s],
            "map_end_m": df["map_m"].to_numpy()[last],
            "length_m": d[last] - d[s],
            "duration_s": t[last] - t[s],
            "v_start": v[s],
            "v_end": v[last],
            "v_min": np.minimum.reduceat(v, s) if len(s) else [],
            "straight": df["straight"].to_numpy()[s],
            "i0": s,  # row range in the prepared frame (dropped before saving)
            "i1": e,
        }
    )
    drs = df["drs"].to_numpy(dtype=float)
    open_vals = _cfg()["drs_open_values"]
    is_open = np.isin(drs, open_vals)
    out["drs_open"] = [bool(is_open[a:b].mean() > 0.5) for a, b in zip(s, e, strict=True)]
    return out


def lift_and_coast(df: pd.DataFrame, track: TrackMap) -> pd.DataFrame:
    c = _cfg()["lift_and_coast"]
    mask = (
        (df["throttle"].to_numpy() <= c["max_throttle"])
        & (df["brake"].to_numpy() < 50)
        & (df["speed"].to_numpy() >= c["min_speed_kmh"])
    )
    ev = _events(df, mask, "lift_and_coast")
    if ev.empty:
        return ev
    ev = ev[ev["duration_s"] >= c["min_duration_s"]]
    # must end close to (or contain) a braking point or a corner of the map
    poi = np.sort(
        np.r_[
            track.segments.loc[track.segments["kind"] == "braking", "start_m"].to_numpy(),
            track.corners["distance"].to_numpy(),
        ]
    )
    if len(poi):
        poi_ext = np.r_[poi, poi + track.length_m]
        i = np.searchsorted(poi_ext, ev["map_start_m"].to_numpy())
        nxt = poi_ext[np.minimum(i, len(poi_ext) - 1)]
        ev = ev.assign(gap_to_brake_m=nxt - ev["map_end_m"].to_numpy())
        ev = ev[ev["gap_to_brake_m"] <= c["max_gap_to_brake_m"]]
    return ev.reset_index(drop=True)


def _step_m(df: pd.DataFrame) -> float:
    return float(np.median(np.diff(df["distance"].to_numpy()[:50])))


def erode(mask: np.ndarray, lap_id: np.ndarray, k: int) -> np.ndarray:
    """True only where ``mask`` holds for ``k`` samples on both sides, within a lap."""
    out = np.asarray(mask, dtype=bool).copy()
    for shift in range(1, k + 1):
        fwd = np.r_[mask[shift:], np.zeros(shift, dtype=bool)]
        fwd_same = np.r_[lap_id[shift:] == lap_id[:-shift], np.zeros(shift, dtype=bool)]
        bwd = np.r_[np.zeros(shift, dtype=bool), mask[:-shift]]
        bwd_same = np.r_[np.zeros(shift, dtype=bool), lap_id[shift:] == lap_id[:-shift]]
        # a lap boundary counts as "still true" (laps start and end on a straight)
        out &= (fwd | ~fwd_same) & (bwd | ~bwd_same)
    return out


def close_gaps(mask: np.ndarray, lap_id: np.ndarray, k: int) -> np.ndarray:
    """Fill runs of up to ``k`` False samples between two True ones in the same lap."""
    out = np.asarray(mask, dtype=bool).copy()
    s, e = event_runs(~out, lap_id)
    for a, b in zip(s, e, strict=True):
        inside = a > 0 and b < len(out) and lap_id[a - 1] == lap_id[b]
        if b - a <= k and inside and out[a - 1] and out[b]:
            out[a:b] = True
    return out


def clipping(df: pd.DataFrame) -> pd.DataFrame:
    c = _cfg()["clipping"]
    step = _step_m(df)
    lap_id = df["lap_id"].to_numpy()
    # Full throttle over the whole smoothing window: otherwise the smoothed
    # acceleration already "sees" the braking that follows the straight.
    full = erode(
        df["throttle"].to_numpy() >= c["min_throttle"], lap_id, round(c["smooth_m"] / 2 / step)
    )
    base = full & (df["speed"].to_numpy() >= c["min_speed_kmh"]) & (df["straight"].to_numpy() > 0)
    acc = df["accel_flat"].to_numpy()
    gap = round(c["merge_gap_m"] / step)
    parts = []
    for kind, thr in (("derate", c["derate_max_accel"]), ("plateau", c["plateau_max_accel"])):
        mask = close_gaps(base & (acc <= thr), lap_id, gap) & base
        ev = _events(df, mask, kind)
        if not ev.empty:
            parts.append(ev[ev["length_m"] >= c["min_length_m"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def lap_summary(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per lap: metres of each event kind, counts, speed lost, recharge."""
    lo, hi = _cfg()["recharge"]["partial_throttle"]
    step = df.groupby("lap_id")["distance"].transform(lambda s: s.diff().median())
    thr = df["throttle"].to_numpy()
    braking = df["brake"].to_numpy() >= 50
    partial = (thr > lo) & (thr < hi) & ~braking
    agg = (
        df.assign(
            _brake_m=np.where(braking, step, 0.0),
            _partial_m=np.where(partial, step, 0.0),
            _full_m=np.where((thr >= 98) & ~braking, step, 0.0),
        )
        .groupby(KEYS, sort=False)
        .agg(
            lap_length_m=("distance", "max"),
            vmax=("speed", "max"),
            brake_m=("_brake_m", "sum"),
            partial_m=("_partial_m", "sum"),
            full_throttle_m=("_full_m", "sum"),
        )
    )
    agg["recharge_m"] = agg["brake_m"] + agg["partial_m"]
    if not events.empty:
        ev = events.assign(dv=events["v_start"] - events["v_end"])
        g = ev.groupby([*KEYS, "kind"])
        piv = pd.concat(
            {
                "m": g["length_m"].sum().unstack("kind"),
                "n": g.size().unstack("kind"),
                "dv": g["dv"].sum().unstack("kind"),
            },
            axis=1,
        )
        piv.columns = [f"{c[1]}_{c[0]}" for c in piv.columns.to_flat_index()]  # kind_stat
        agg = agg.join(piv)
    for k in ("lift_and_coast", "derate", "plateau"):
        for s in ("m", "n", "dv"):
            col = f"{k}_{s}"
            agg[col] = agg[col].fillna(0.0) if col in agg else 0.0
    return agg.reset_index()


def sample_flags(n: int, events: pd.DataFrame, kinds: list[str]) -> dict[str, np.ndarray]:
    """Per-sample boolean flags of the given event kinds."""
    out = {}
    for k in kinds:
        diff = np.zeros(n + 1, dtype=np.int32)
        ev = events[events["kind"] == k] if not events.empty else events
        if len(ev):
            np.add.at(diff, ev["i0"].to_numpy(), 1)
            np.add.at(diff, ev["i1"].to_numpy(), -1)
        out[k] = np.cumsum(diff[:-1]) > 0
    return out


def analyse_session(
    resampled: pd.DataFrame, track: TrackMap
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(prepared samples, events, per-lap summary) for one session."""
    df = prepare(resampled, track)
    ev = pd.concat([lift_and_coast(df, track), clipping(df)], ignore_index=True)
    return df, ev, lap_summary(df, ev)
