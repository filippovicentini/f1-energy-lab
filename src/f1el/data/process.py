"""Turn one session's raw OpenF1 files into a lap table and resampled telemetry.

Outputs (see ``storage``):
- ``processed/laps/.../laps.parquet``: every lap, with ``exclusion`` ('' = valid),
  labels and per-lap telemetry statistics.
- ``processed/resampled/.../resampled.parquet``: valid laps on the distance grid.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors

from f1el import config
from f1el.data import quality as q
from f1el.data.resample import build_lap_trace, resample_lap
from f1el.data.schemas import RESAMPLED
from f1el.data.storage import SessionRef, processed_dir, raw_dir, write_parquet

log = logging.getLogger(__name__)

FLOAT_COLS_32 = ["distance", "lap_fraction", "time", "speed", "rpm", "throttle", "x", "y", "z"]


@dataclass
class SessionResult:
    laps: pd.DataFrame
    resampled: pd.DataFrame
    sentinel_samples: int  # car samples inside valid laps with a 104 sentinel


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _max_gap(t: np.ndarray, duration: float) -> float:
    """Largest time without a sample in [0, duration], boundaries included."""
    pts = np.concatenate([[0.0], t[(t > 0) & (t < duration)], [duration]])
    return float(np.diff(pts).max())


def _location_xy_units(loc: pd.DataFrame) -> pd.DataFrame:
    # OpenF1 x/y/z are in decimetres (checked: xy path length matches the
    # speed-integrated distance within ~0.2% once divided by 10).
    loc = loc.copy()
    for c in ("x", "y", "z"):
        if c in loc:
            loc[c] = loc[c].astype(float) / 10.0
    return loc


def process_session(ref: SessionRef) -> SessionResult:
    dcfg = config.load("data")
    rs, qc, lc = dcfg["resample"], dcfg["quality"], dcfg["labels"]
    raw = raw_dir(ref)

    laps = _read(raw / "laps.parquet").reset_index(drop=True)
    rc = _read(raw / "race_control.parquet")
    stints = _read(raw / "stints.parquet")
    weather = _read(raw / "weather.parquet")
    intervals = _read(raw / "intervals.parquet")
    if laps.empty:
        raise ValueError(f"{ref.label()}: no laps in OpenF1")

    end_of_laps = laps["date_start"] + pd.to_timedelta(laps["lap_duration"], unit="s")
    session_end = end_of_laps.max()
    if pd.isna(session_end):
        session_end = laps["date_start"].max()
    windows = q.neutralisation_windows(
        rc, session_end, q.leader_lap_starts(laps), is_race=ref.session_name == "Race"
    )
    yellows = q.yellow_windows(rc, session_end)

    laps["exclusion"] = q.lap_exclusions(laps, ref.session_name, windows)
    laps = pd.concat([laps, q.tyre_labels(laps, stints)], axis=1)
    deleted = q.deleted_laps(rc)
    laps["deleted"] = [
        (int(d), int(n)) in deleted
        for d, n in zip(laps["driver_number"], laps["lap_number"], strict=True)
    ]
    laps["yellow_flag"] = q._overlaps(laps["date_start"], end_of_laps, yellows, "yellow")
    for col, src in [("track_temp", "track_temperature"), ("air_temp", "air_temperature")]:
        laps[col] = _session_mean_in_window(laps, end_of_laps, weather, src)
    laps["rainfall"] = _session_mean_in_window(laps, end_of_laps, weather, "rainfall") > 0
    if ref.session_name == "Race" and not intervals.empty:
        iv = intervals.copy()
        iv["interval_s"] = pd.to_numeric(iv["interval"], errors="coerce")
        # The leader has interval 0 (nobody ahead): not traffic, so missing.
        # Lapped intervals ("+1 LAP") also become missing.
        leader = pd.to_numeric(iv["gap_to_leader"], errors="coerce") == 0
        iv.loc[leader | (iv["interval_s"] <= 0), "interval_s"] = np.nan
        laps["gap_ahead_s"] = q.mean_in_window(
            laps["date_start"], end_of_laps, laps["driver_number"], iv, "interval_s"
        )
    else:
        laps["gap_ahead_s"] = np.nan

    # --- telemetry, lap by lap -----------------------------------------------
    cont, disc = rs["continuous"], rs["discrete"]
    stat_cols = [
        "length_m",
        "integrated_length_m",
        "xy_length_m",
        "speed_scale",
        "car_max_gap_s",
        "loc_max_gap_s",
        "sentinel_samples",
    ]
    stats = {k: np.full(len(laps), np.nan) for k in stat_cols}
    traces = {}
    for drv in sorted(int(d) for d in laps["driver_number"].unique()):
        idx = laps.index[laps["driver_number"] == drv]
        car = _read(raw / "car_data" / f"driver={int(drv)}.parquet")
        loc = _read(raw / "location" / f"driver={int(drv)}.parquet")
        if not car.empty:
            car = car.sort_values("date").reset_index(drop=True)
            sentinel = np.zeros(len(car), dtype=bool)
            for c in qc["sentinel_channels"]:
                hit = car[c] == qc["sentinel_value"]
                sentinel |= hit.to_numpy()
                car[c] = car[c].astype(float).mask(hit)
            t_car = (car["date"] - car["date"].iloc[0]).dt.total_seconds().to_numpy()
        if not loc.empty:
            loc = _location_xy_units(loc.sort_values("date").reset_index(drop=True))
        for i in idx:
            lap = laps.loc[i]
            if lap["exclusion"] or car.empty:
                if not lap["exclusion"]:
                    laps.loc[i, "exclusion"] = q.NO_TELEMETRY
                continue
            dur = float(lap["lap_duration"])
            tr = build_lap_trace(
                car, loc if not loc.empty else None, lap["date_start"], dur, cont, disc
            )
            if tr is None or not tr.integrated_length_m > 0:
                # no samples, or a speed trace that is zero for the whole lap
                laps.loc[i, "exclusion"] = q.NO_TELEMETRY
                continue
            stats["length_m"][i] = tr.length_m
            stats["integrated_length_m"][i] = tr.integrated_length_m
            stats["xy_length_m"][i] = tr.xy_length_m
            stats["speed_scale"][i] = tr.speed_scale
            t0 = (lap["date_start"] - car["date"].iloc[0]).total_seconds()
            in_lap = (t_car > t0) & (t_car < t0 + dur)
            stats["sentinel_samples"][i] = int(sentinel[in_lap].sum())
            stats["car_max_gap_s"][i] = _max_gap(tr.t[tr.is_real], dur)
            t_loc = (
                (loc["date"] - lap["date_start"]).dt.total_seconds().to_numpy()
                if not loc.empty
                else np.array([])
            )
            stats["loc_max_gap_s"][i] = _max_gap(t_loc, dur)
            if stats["car_max_gap_s"][i] > qc["max_sample_gap_s"]:
                laps.loc[i, "exclusion"] = q.TELEMETRY_GAP
            elif stats["loc_max_gap_s"][i] > qc["max_sample_gap_s"]:
                laps.loc[i, "exclusion"] = q.NO_LOCATION
            elif not abs(tr.speed_scale - 1) <= qc["max_speed_xy_mismatch"]:  # NaN fails too
                laps.loc[i, "exclusion"] = q.SPEED_XY_MISMATCH
            else:
                traces[i] = tr
    for k, v in stats.items():
        laps[k] = v

    valid = laps["exclusion"] == ""
    median_len = laps.loc[valid, "length_m"].median()
    outlier = valid & ((laps["length_m"] / median_len - 1).abs() > qc["max_length_deviation"])
    laps.loc[outlier, "exclusion"] = q.LENGTH_OUTLIER

    # --- resample ------------------------------------------------------------
    parts = []
    for i, tr in traces.items():
        if laps.loc[i, "exclusion"]:
            continue
        df = resample_lap(tr, rs["step_m"], cont, disc)
        df.insert(0, "lap_number", int(laps.loc[i, "lap_number"]))
        df.insert(0, "driver_number", int(laps.loc[i, "driver_number"]))
        parts.append(df)
    resampled = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not resampled.empty:
        resampled, bad = _validate(resampled)
        for drv, lap_no in bad:
            m = (laps["driver_number"] == drv) & (laps["lap_number"] == lap_no)
            laps.loc[m, "exclusion"] = q.SCHEMA
        for c in FLOAT_COLS_32:
            if c in resampled:
                resampled[c] = resampled[c].astype("float32")

    # --- labels that need the final validity ---------------------------------
    valid = laps["exclusion"] == ""
    laps["push_ratio"] = q.push_ratio(laps, ref.session_name, valid)
    max_ratio = lc[
        "quali_push_max_ratio" if ref.session_name == "Qualifying" else "race_push_max_ratio"
    ]
    laps["is_push"] = valid & (laps["push_ratio"] <= max_ratio) & ~laps["deleted"]
    laps["in_traffic"] = laps["gap_ahead_s"] < lc["traffic_gap_s"]

    meta: list[tuple[str, int | str]] = [
        ("session", ref.code),
        ("circuit", ref.circuit),
        ("round", ref.round),
        ("season", ref.season),
    ]
    for key, value in meta:
        laps.insert(0, key, value)
    keep = [c for c in laps.columns if not c.startswith("segments_")]
    n_sent = int(np.nansum(laps.loc[laps["exclusion"] == "", "sentinel_samples"]))
    return SessionResult(laps=laps[keep], resampled=resampled, sentinel_samples=n_sent)


def _session_mean_in_window(
    laps: pd.DataFrame, ends: pd.Series, samples: pd.DataFrame, value: str
) -> pd.Series:
    """Session-wide samples (weather): mean within each lap window, else nearest."""
    if samples.empty or value not in samples:
        return pd.Series(np.nan, index=laps.index)
    s = samples.sort_values("date")
    t = q.epoch_s(s["date"])
    v = pd.to_numeric(s[value], errors="coerce").to_numpy(dtype=float)
    a_s, b_s = q.epoch_s(laps["date_start"]), q.epoch_s(ends)
    out = np.full(len(laps), np.nan)
    for j in range(len(laps)):
        a, b = a_s[j], b_s[j]
        if np.isnan(a):
            continue
        if np.isnan(b):
            b = a
        lo = np.searchsorted(t, a, "left")
        hi = np.searchsorted(t, b, "right")
        if hi > lo:
            out[j] = np.nanmean(v[lo:hi])
        else:  # weather is ~1/min, so a lap may contain no sample: take the nearest
            k = int(np.clip(np.searchsorted(t, (a + b) / 2), 0, len(t) - 1))
            out[j] = v[k]
    return pd.Series(out, index=laps.index)


def _validate(df: pd.DataFrame) -> tuple[pd.DataFrame, set[tuple[int, int]]]:
    """Validate; drop the laps containing failing rows and return their keys."""
    try:
        return RESAMPLED.validate(df, lazy=True), set()
    except pandera.errors.SchemaErrors as err:
        fc = err.failure_cases
        rows = fc["index"].dropna().astype(int).unique()
        bad_keys = set(
            zip(
                df.loc[rows, "driver_number"].astype(int),
                df.loc[rows, "lap_number"].astype(int),
                strict=True,
            )
        )
        for check, n in fc.groupby("check").size().items():
            log.warning("schema: %s failed on %d rows", check, n)
        mask = pd.Series(
            [
                (d, n) in bad_keys
                for d, n in zip(df["driver_number"], df["lap_number"], strict=True)
            ],
            index=df.index,
        )
        return RESAMPLED.validate(df[~mask].reset_index(drop=True)), bad_keys


def save_session(ref: SessionRef, result: SessionResult) -> None:
    write_parquet(result.laps, processed_dir("laps", ref) / "laps.parquet")
    write_parquet(result.resampled, processed_dir("resampled", ref) / "resampled.parquet")


def is_processed(ref: SessionRef) -> bool:
    return (processed_dir("resampled", ref) / "resampled.parquet").exists()
