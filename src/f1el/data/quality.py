"""Lap-level quality filters (exclusions, each with a reason) and labels.

Exclusions remove laps that are not representative of a car at racing speed.
Labels describe the conditions of the remaining laps so analyses can compare
like with like (push laps, tyres, traffic...). Thresholds live in configs/data.yaml.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --- exclusion reasons (stable identifiers, used in reports) -----------------
NO_LAP_TIME = "no_lap_time"
PIT_OUT = "pit_out"
PIT_IN = "pit_in"
RACE_LAP_1 = "race_lap_1"
SAFETY_CAR = "safety_car"
VSC = "virtual_safety_car"
RED_FLAG = "red_flag"
NO_TELEMETRY = "no_telemetry"
TELEMETRY_GAP = "telemetry_gap"
NO_LOCATION = "low_location_coverage"
LENGTH_OUTLIER = "length_outlier"
SPEED_XY_MISMATCH = "speed_xy_mismatch"
SCHEMA = "schema_violation"

_DELETED_RE = re.compile(r"CAR (\d+) \(\w+\) (?:LAP|TIME [\d:.]+) DELETED.*?\bLAP (\d+)\b")


@dataclass(frozen=True)
class Window:
    kind: str
    start: pd.Timestamp
    end: pd.Timestamp


def leader_lap_starts(laps: pd.DataFrame) -> pd.Series:
    """Start time of each lap number for the leader (earliest start over drivers)."""
    return laps.dropna(subset=["date_start"]).groupby("lap_number")["date_start"].min()


def neutralisation_windows(
    rc: pd.DataFrame,
    session_end: pd.Timestamp,
    lap_starts: pd.Series | None = None,
    is_race: bool = False,
) -> list[Window]:
    """Safety car, VSC and red-flag periods from race-control messages.

    - SC: "SAFETY CAR DEPLOYED" until the end of the restart lap. OpenF1 sends no
      GREEN after a safety car, only "SAFETY CAR IN THIS LAP" tagged with the
      leader's lap N: the SC enters at the end of lap N, lap N+1 is the restart, so
      the window closes when the leader starts lap N+2 (``lap_starts``). Without lap
      information it falls back to the next track GREEN, or the session end.
    - VSC: "VSC DEPLOYED" until "VSC ENDING".
      If a red flag comes first, the SC window ends there (the red window takes over).
    - Red flag: flag RED, or a "RED FLAG" message (in some races OpenF1 sends it only
      as text, with no flag). It lasts until the next track GREEN or "SESSION
      STARTED", whichever comes first. In a race it extends to the end of the restart
      lap: the second leader lap start after the resumption.
    """
    if rc.empty:
        return []
    rc = rc.sort_values("date").reset_index(drop=True)
    msgs = rc["message"].fillna("").astype(str).str.upper()
    flag = rc["flag"].fillna("").astype(str).str.upper() if "flag" in rc else msgs * 0
    scope = rc["scope"].fillna("").astype(str) if "scope" in rc else msgs * 0
    dates = rc["date"]
    greens = dates[(flag == "GREEN") & (scope == "Track")].tolist()

    def next_after(t: pd.Timestamp, candidates: list[pd.Timestamp]) -> pd.Timestamp:
        later = [c for c in candidates if c > t]
        return min(later) if later else session_end

    def sc_end(t_in: pd.Timestamp, lap: object) -> pd.Timestamp:
        if lap_starts is not None and pd.notna(lap):
            target = int(lap) + 2  # type: ignore[call-overload]
            if target in lap_starts.index:
                return pd.Timestamp(lap_starts[target])
            return session_end
        return next_after(t_in, greens)

    # anchored: "CHEQUERED FLAG" contains "RED FLAG", and stewards' notes can
    # mention a "RED FLAG INFRINGEMENT"
    is_red = (flag == "RED") | msgs.str.match(r"RED FLAG\b")
    red_starts = dates[is_red].tolist()
    resumes = sorted(greens + dates[msgs.str.contains("SESSION STARTED", regex=False)].tolist())

    def red_end(t: pd.Timestamp) -> pd.Timestamp:
        resume = next_after(t, resumes)
        if is_race and lap_starts is not None and resume < session_end:
            later = sorted(pd.Timestamp(x) for x in lap_starts if pd.Timestamp(x) > resume)
            return later[1] if len(later) > 1 else session_end
        return resume

    windows: list[Window] = []
    is_vsc_msg = msgs.str.contains("VSC") | msgs.str.contains("VIRTUAL")
    sc_in_rows = rc[msgs.str.contains("SAFETY CAR IN THIS LAP") & ~is_vsc_msg]
    for t in dates[msgs.str.contains("SAFETY CAR DEPLOYED") & ~is_vsc_msg]:
        later = sc_in_rows[sc_in_rows["date"] > t]
        if later.empty:
            end = session_end
        else:
            row = later.iloc[0]
            end = sc_end(row["date"], row.get("lap_number"))
        windows.append(Window("sc", t, min(end, next_after(t, red_starts))))
    vsc_end = dates[is_vsc_msg & msgs.str.contains("ENDING")].tolist()
    for t in dates[is_vsc_msg & msgs.str.contains("DEPLOYED")]:
        windows.append(Window("vsc", t, next_after(t, vsc_end)))
    for t in red_starts:
        windows.append(Window("red", t, red_end(t)))
    return windows


def deleted_laps(rc: pd.DataFrame) -> set[tuple[int, int]]:
    """(driver_number, lap_number) pairs whose lap/time was deleted (track limits...)."""
    out: set[tuple[int, int]] = set()
    for msg in rc.get("message", pd.Series(dtype=str)).dropna():
        m = _DELETED_RE.search(msg.upper())
        if m:
            out.add((int(m.group(1)), int(m.group(2))))
    return out


def yellow_windows(rc: pd.DataFrame, session_end: pd.Timestamp) -> list[Window]:
    """Yellow/double-yellow periods (any sector): YELLOW until the next CLEAR."""
    if rc.empty or "flag" not in rc:
        return []
    rc = rc.sort_values("date")
    flag = rc["flag"].fillna("").astype(str).str.upper()
    clears = rc["date"][flag.isin(["CLEAR", "GREEN"])].tolist()
    out = []
    for t in rc["date"][flag.isin(["YELLOW", "DOUBLE YELLOW"])]:
        later = [c for c in clears if c > t]
        out.append(Window("yellow", t, min(later) if later else session_end))
    return out


def _overlaps(start: pd.Series, end: pd.Series, windows: list[Window], kind: str) -> pd.Series:
    hit = pd.Series(False, index=start.index)
    for w in windows:
        if w.kind == kind:
            hit |= (start < w.end) & (end > w.start)
    return hit


def lap_exclusions(laps: pd.DataFrame, session_name: str, windows: list[Window]) -> pd.Series:
    """Exclusion reason per lap from timing data alone ('' = keep).

    ``laps`` needs driver_number, lap_number, date_start, lap_duration,
    is_pit_out_lap. The first matching reason wins, in the order listed below.
    Telemetry-based reasons are added later by the processing step.
    """
    orig_index = laps.index
    laps = laps.sort_values(["driver_number", "lap_number"])
    start = laps["date_start"]
    end = start + pd.to_timedelta(laps["lap_duration"], unit="s")
    pit_out = laps["is_pit_out_lap"].fillna(False).astype(bool)
    # In-lap = the lap right before an out-lap of the same driver.
    next_is_out = pit_out.groupby(laps["driver_number"]).shift(-1, fill_value=False).astype(bool)

    # Neutralisations come before pit flags: when the safety car is routed through
    # the pit lane every car is marked "pit out", and "safety_car" is the real cause.
    rules: list[tuple[str, pd.Series]] = [
        (NO_LAP_TIME, laps["lap_duration"].isna() | laps["date_start"].isna()),
        (RED_FLAG, _overlaps(start, end, windows, "red")),
        (SAFETY_CAR, _overlaps(start, end, windows, "sc")),
        (VSC, _overlaps(start, end, windows, "vsc")),
    ]
    if session_name == "Race":
        rules.append((RACE_LAP_1, laps["lap_number"] == 1))
    rules += [(PIT_OUT, pit_out), (PIT_IN, next_is_out)]
    reason = pd.Series("", index=laps.index, dtype=object)
    for name, mask in rules:
        reason = reason.mask((reason == "") & mask.fillna(False).astype(bool), name)
    return reason.reindex(orig_index)


def tyre_labels(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """compound, stint_number and tyre_age (laps) for each lap."""
    out = pd.DataFrame(index=laps.index, columns=["compound", "stint_number", "tyre_age"])
    out["compound"] = pd.Series(pd.NA, index=laps.index, dtype="string")
    out["stint_number"] = pd.Series(pd.NA, index=laps.index, dtype="Int64")
    out["tyre_age"] = pd.Series(pd.NA, index=laps.index, dtype="Int64")
    if stints.empty:
        return out
    for _, s in stints.iterrows():
        m = (
            (laps["driver_number"] == s["driver_number"])
            & (laps["lap_number"] >= s["lap_start"])
            & (laps["lap_number"] <= s["lap_end"])
        )
        out.loc[m, "compound"] = s["compound"]
        out.loc[m, "stint_number"] = s["stint_number"]
        age0 = s["tyre_age_at_start"] if pd.notna(s["tyre_age_at_start"]) else np.nan
        out.loc[m, "tyre_age"] = (age0 + laps.loc[m, "lap_number"] - s["lap_start"]).astype("Int64")
    return out


def push_ratio(laps: pd.DataFrame, session_name: str, valid: pd.Series) -> pd.Series:
    """Lap time relative to a reference, over valid laps only.

    Qualifying: the driver's best valid lap in the session.
    Race: the median valid lap of the driver's stint (falls back to the driver's
    median if stints are unknown).
    """
    t = laps["lap_duration"].where(valid)
    if session_name == "Qualifying":
        ref = t.groupby(laps["driver_number"]).transform("min")
    else:
        keys = [laps["driver_number"], laps["stint_number"].fillna(-1)]
        ref = t.groupby(keys).transform("median")
    return laps["lap_duration"] / ref


_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def epoch_s(x: pd.Series) -> np.ndarray:
    """UTC timestamps -> float seconds since the epoch (NaT -> NaN)."""
    return np.asarray((x - _EPOCH).dt.total_seconds(), dtype=float)


def mean_in_window(
    starts: pd.Series,
    ends: pd.Series,
    drivers: pd.Series,
    samples: pd.DataFrame,
    value: str,
) -> pd.Series:
    """Mean of ``samples[value]`` for the same driver within each lap window."""
    out = pd.Series(np.nan, index=starts.index)
    if samples.empty or value not in samples:
        return out
    vals = pd.to_numeric(samples[value], errors="coerce")
    t_all = epoch_s(samples["date"])
    a_all, b_all = epoch_s(starts), epoch_s(ends)
    for drv, idx in drivers.groupby(drivers).groups.items():
        sel = (samples["driver_number"] == drv).to_numpy()
        t = t_all[sel]
        v = vals[sel].to_numpy(dtype=float)
        order = np.argsort(t)
        t, v = t[order], v[order]
        for i in idx:
            j = starts.index.get_loc(i)
            if np.isnan(a_all[j]) or np.isnan(b_all[j]):
                continue
            lo = np.searchsorted(t, a_all[j], "left")
            hi = np.searchsorted(t, b_all[j], "right")
            if hi > lo and np.isfinite(v[lo:hi]).any():
                out[i] = np.nanmean(v[lo:hi])
    return out
