"""2025 vs 2026 comparison on every circuit raced in both seasons.

For each circuit the 2025 qualifying track map is the **reference**: 2026 distances
are mapped onto it by matching corners (``f1el.track.segment.align``), so profiles,
corner speeds and event positions line up even when the x/y scale differs.

Only dry push laps are used (``use`` column): slick tyres, and in qualifying the
laps within 2% of the driver's best, in the race the laps within 1% of the stint
median ("representative" laps, see ``configs/data.yaml``). Wet sessions (2025 Las
Vegas Q, 2026 Interlagos Q: all push laps on intermediates) drop out this way.
Races with fewer than ``MIN_RACE_VALID_LAPS`` valid laps are left out (2026 Monaco
and Hungary, degraded position data).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from f1el import config
from f1el.analysis import heuristics as h
from f1el.analysis import io
from f1el.data.storage import write_parquet
from f1el.track.segment import TrackMap, align, build_track_map, to_reference

log = logging.getLogger(__name__)

REF_SEASON = 2025
SEASONS = (2025, 2026)
EVENT_KINDS = ["lift_and_coast", "derate", "plateau"]
CORNER_WINDOW_M = 60.0
MIN_RACE_VALID_LAPS = 300
MIN_MAP_LAPS = 20
SLICKS = ("SOFT", "MEDIUM", "HARD")
PROFILE_STEP_M = 10.0


@dataclass
class CircuitResult:
    circuit: str
    maps: dict[int, TrackMap]
    laps: pd.DataFrame  # one row per lap (summary + metadata), all sessions
    events: pd.DataFrame
    profiles: pd.DataFrame  # season, session, ref_m, speed quantiles, event shares
    corners: pd.DataFrame  # per lap min speed at each reference corner
    straights: pd.DataFrame  # per lap max speed on each reference straight
    skipped: list[str] = field(default_factory=list)


def power_unit(team: pd.Series, season: int) -> pd.Series:
    pu = config.load("teams")["power_unit"].get(season, {})
    return team.map(pu).fillna("unknown")


def team_lineage(team: pd.Series) -> pd.Series:
    lin = config.load("teams").get("lineage", {})
    return team.replace(lin)


def usable(laps: pd.DataFrame) -> pd.Series:
    """Dry push laps: the laps every comparison is made on."""
    return laps["is_push"].astype(bool) & laps["compound"].isin(SLICKS)


def _session_ok(laps: pd.DataFrame, code: str) -> bool:
    n_valid = int((laps["exclusion"] == "").sum())
    return n_valid > 0 and (code == "Q" or n_valid >= MIN_RACE_VALID_LAPS)


def _windows_by_lap(
    df: pd.DataFrame, centres: np.ndarray, lo: np.ndarray, hi: np.ndarray, how: str
) -> pd.DataFrame:
    """Per lap: min/max speed of samples with map_m in [lo, hi) for each window."""
    m = df["map_m"].to_numpy()
    out = []
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        sel = (m >= a) & (m < b)
        if not sel.any():
            continue
        g = df.loc[sel].groupby(h.KEYS)["speed"]
        s = g.min() if how == "min" else g.max()
        out.append(s.rename("speed").reset_index().assign(number=k + 1, ref_m=centres[k]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def analyse_circuit(circuit: str) -> CircuitResult:
    maps: dict[int, TrackMap] = {}
    loaded: dict[tuple[int, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
    skipped = []
    for season in SEASONS:
        for code in ("Q", "R"):
            ref = io.find(season, circuit, code)
            if ref is None:
                skipped.append(f"{season} {code}: not in catalog")
                continue
            try:
                laps, res = io.load(ref)
            except FileNotFoundError:
                skipped.append(f"{season} {code}: not processed")
                continue
            if res.empty or not _session_ok(laps, code):
                skipped.append(
                    f"{season} {code}: {int((laps['exclusion'] == '').sum())} valid laps"
                )
                continue
            laps["use"] = usable(laps)
            loaded[(season, code)] = (laps, res)
        src = next(
            (
                loaded[(season, c)]
                for c in ("Q", "R")
                if (season, c) in loaded and loaded[(season, c)][0]["use"].sum() >= MIN_MAP_LAPS
            ),
            None,
        )
        if src is None:
            raise ValueError(f"{circuit} {season}: no session with dry laps for a track map")
        maps[season] = build_track_map(
            src[1], src[0].assign(is_push=src[0]["use"]), circuit, season
        )

    ref_map = maps[REF_SEASON]
    anchors = {s: align(m, ref_map) for s, m in maps.items()}
    # reference corners and straights, mapped into each season's distance
    rc = ref_map.corners["distance"].to_numpy()
    rs = ref_map.segments[ref_map.segments["kind"] == "straight"]

    lap_rows, ev_rows, prof_rows, corner_rows, straight_rows = [], [], [], [], []
    n_bins = round(ref_map.length_m / PROFILE_STEP_M)
    for (season, code), (laps, res) in loaded.items():
        tm = maps[season]
        a = anchors[season]
        df, ev, summ = h.analyse_session(res, tm)
        meta = laps[
            [
                *h.KEYS,
                "lap_duration",
                "is_push",
                "use",
                "push_ratio",
                "compound",
                "tyre_age",
                "in_traffic",
                "team",
                "driver",
                "rainfall",
            ]
        ]
        summ = summ.merge(meta, on=h.KEYS, how="left")
        summ = summ.assign(
            circuit=circuit,
            season=season,
            session=code,
            power_unit=power_unit(summ["team"], season),
            team_line=team_lineage(summ["team"]),
        )
        lap_rows.append(summ)
        push = set(map(tuple, summ.loc[summ["use"], h.KEYS].to_numpy()))
        if not ev.empty:
            ev = ev.assign(
                circuit=circuit,
                season=season,
                session=code,
                ref_start_m=to_reference(ev["map_start_m"].to_numpy(), a),
                ref_end_m=to_reference(ev["map_end_m"].to_numpy(), a),
            )
            ev_rows.append(ev.drop(columns=["i0", "i1"]))

        # profiles on the reference grid, push laps only
        flags = h.sample_flags(len(df), ev, EVENT_KINDS)
        is_push = np.fromiter(
            (k in push for k in zip(df["driver_number"], df["lap_number"], strict=True)),
            dtype=bool,
            count=len(df),
        )
        ref_m = to_reference(df["map_m"].to_numpy(), a)
        bins = np.clip((ref_m / PROFILE_STEP_M).astype(int), 0, n_bins - 1)
        p = pd.DataFrame(
            {"bin": bins, "speed": df["speed"].to_numpy(), "throttle": df["throttle"].to_numpy()}
            | {k: flags[k] for k in EVENT_KINDS}
            | {"braking": df["brake"].to_numpy() >= 50}
        )[is_push]
        g = p.groupby("bin")
        prof = pd.DataFrame(
            {
                "speed_q25": g["speed"].quantile(0.25),
                "speed_median": g["speed"].median(),
                "speed_q75": g["speed"].quantile(0.75),
                "throttle_median": g["throttle"].median(),
            }
            | {f"share_{k}": g[k].mean() for k in [*EVENT_KINDS, "braking"]}
        ).reset_index()
        prof["ref_m"] = prof["bin"] * PROFILE_STEP_M
        prof_rows.append(prof.assign(season=season, session=code, n_laps=len(push)))

        # corner minimum and straight maximum speeds at reference positions
        inv = (a[1], a[0])  # reference -> this season
        c_season = to_reference(rc, inv)
        cs = _windows_by_lap(df, rc, c_season - CORNER_WINDOW_M, c_season + CORNER_WINDOW_M, "min")
        if not cs.empty:
            corner_rows.append(cs.assign(season=season, session=code))
        st = _windows_by_lap(
            df,
            rs["start_m"].to_numpy(),
            to_reference(rs["start_m"].to_numpy(), inv),
            to_reference(rs["end_m"].to_numpy(), inv),
            "max",
        )
        if not st.empty:
            straight_rows.append(st.assign(season=season, session=code))

    def cat(rows: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    laps_all = cat(lap_rows)
    keys = laps_all[[*h.KEYS, "season", "session", "use", "team", "power_unit"]]
    corners = cat(corner_rows)
    straights = cat(straight_rows)
    if not corners.empty:
        corners = corners.merge(keys, on=[*h.KEYS, "season", "session"]).assign(circuit=circuit)
    if not straights.empty:
        straights = straights.merge(keys, on=[*h.KEYS, "season", "session"]).assign(circuit=circuit)
    return CircuitResult(
        circuit,
        maps,
        laps_all,
        cat(ev_rows),
        cat(prof_rows).assign(circuit=circuit),
        corners,
        straights,
        skipped,
    )


SUMMARY_COLS = {
    "lift_and_coast_m": "mean",
    "derate_m": "mean",
    "derate_dv": "mean",
    "plateau_m": "mean",
    "recharge_m": "mean",
    "brake_m": "mean",
    "partial_m": "mean",
    "full_throttle_m": "mean",
    "vmax": "mean",
    "lap_duration": "median",
}


def summarise(laps: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Means over dry push laps (``use``) per group, with lap counts."""
    p = laps[laps["use"]]
    g = p.groupby(by, observed=True)
    out = g.agg(**{k: (k, f) for k, f in SUMMARY_COLS.items()})
    out.insert(0, "laps", g.size())
    return out.reset_index()


def delta_table(summary: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """2026 minus 2025 for each metric, on groups present in both seasons."""
    idx = [c for c in by if c != "season"]
    w = summary.set_index([*idx, "season"]).unstack("season")
    out = pd.DataFrame(index=w.index)
    for k in ["laps", *SUMMARY_COLS]:
        if (k, 2025) in w and (k, 2026) in w:
            out[f"{k}_2025"] = w[(k, 2025)]
            out[f"{k}_2026"] = w[(k, 2026)]
            if k != "laps":
                out[f"{k}_delta"] = w[(k, 2026)] - w[(k, 2025)]
    return out.dropna(subset=["laps_2025", "laps_2026"]).reset_index()


def save_track(tm: TrackMap, out: Path) -> None:
    base = out / "tracks" / f"{tm.circuit}_{tm.season}"
    write_parquet(tm.profile, base.with_suffix(".profile.parquet"))
    write_parquet(tm.corners, base.with_suffix(".corners.parquet"))
    write_parquet(tm.segments, base.with_suffix(".segments.parquet"))


def run(circuits: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Analyse circuits and write ``data/derived/phase2/``; returns the tables."""
    circuits = circuits or io.shared_circuits()
    out = config.data_dir() / "derived" / "phase2"
    acc: dict[str, list[pd.DataFrame]] = {
        k: [] for k in ("laps", "events", "profiles", "corners", "straights")
    }
    notes = []
    for c in circuits:
        log.info("phase 2: %s", c)
        r = analyse_circuit(c)
        for tm in r.maps.values():
            save_track(tm, out)
        for k in acc:
            df = getattr(r, k)
            if not df.empty:
                acc[k].append(df)
        notes += [f"{c} {s}" for s in r.skipped]
    tables = {k: pd.concat(v, ignore_index=True) for k, v in acc.items() if v}
    for k, df in tables.items():
        write_parquet(df, out / f"{k}.parquet")
    tables["notes"] = pd.DataFrame({"note": notes})
    return tables
