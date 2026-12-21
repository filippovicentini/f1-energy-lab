"""Phase 2 CLI: ``python -m f1el.analysis [--circuit ...] [--no-figures]``.

Analyses every circuit raced in 2025 and 2026, writes the per-lap tables to
``data/derived/phase2/`` and the aggregated tables and figures to
``reports/phase2/`` (derived, aggregated data only).
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from f1el import config
from f1el.analysis import compare as cmp
from f1el.config import REPO_ROOT
from f1el.track.segment import TrackMap
from f1el.viz import figures as fg

OUT = REPO_ROOT / "reports" / "phase2"


def corner_table(corners: pd.DataFrame) -> pd.DataFrame:
    c = corners[corners["use"]]
    t = c.groupby(["circuit", "session", "number", "season"])["speed"].median().unstack("season")
    t = t.dropna().rename(columns={2025: "v2025", 2026: "v2026"}).reset_index()
    t["delta"] = t["v2026"] - t["v2025"]
    return t


def straight_table(straights: pd.DataFrame) -> pd.DataFrame:
    s = straights[straights["use"]]
    t = s.groupby(["circuit", "session", "number", "season"])["speed"].median().unstack("season")
    t = t.dropna().rename(columns={2025: "vmax2025", 2026: "vmax2026"}).reset_index()
    t["delta"] = t["vmax2026"] - t["vmax2025"]
    return t


def write_tables(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    OUT.mkdir(parents=True, exist_ok=True)
    laps = t["laps"]
    out = {
        "circuit_summary": cmp.summarise(laps, ["circuit", "session", "season"]),
        "team_summary": cmp.summarise(laps, ["circuit", "session", "season", "team"]),
        "power_unit_summary": cmp.summarise(laps, ["circuit", "session", "season", "power_unit"]),
        "corner_speeds": corner_table(t["corners"]),
        "straight_speeds": straight_table(t["straights"]),
    }
    out["circuit_delta"] = cmp.delta_table(out["circuit_summary"], ["circuit", "session", "season"])
    for k, df in out.items():
        df.to_csv(OUT / f"{k}.csv", index=False, float_format="%.4g")
    t["notes"].to_csv(OUT / "notes.csv", index=False)
    return out


def load_map(circuit: str, season: int) -> TrackMap:
    base = config.data_dir() / "derived" / "phase2" / "tracks" / f"{circuit}_{season}"
    prof = pd.read_parquet(base.with_suffix(".profile.parquet"))
    return TrackMap(
        circuit,
        season,
        float(prof["distance"].iloc[-1] + prof["distance"].diff().median()),
        prof,
        pd.read_parquet(base.with_suffix(".corners.parquet")),
        pd.read_parquet(base.with_suffix(".segments.parquet")),
        0,
    )


def write_figures(t: dict[str, pd.DataFrame], tables: dict[str, pd.DataFrame]) -> None:
    figs = OUT / "figures"
    deep = config.load("heuristics")["report"]["deep_dive"]
    prof = t["profiles"]
    for c in deep:
        ref = load_map(c, cmp.REF_SEASON)
        for s in ("Q", "R"):
            fg.save(fg.speed_profile(prof, ref, c, s), figs, f"{c}_{s}_speed")
        for kind in ("lift_and_coast", "derate"):
            fg.save(fg.event_map(prof, ref, c, "Q", kind), figs, f"{c}_Q_{kind}_map")
    d = tables["circuit_delta"]
    for s in ("Q", "R"):
        ds = d[d["session"] == s]
        fg.save(
            fg.circuit_dumbbell(ds, "lift_and_coast_m", f"lift-and-coast (m/lap, {s})"),
            figs,
            f"all_{s}_lift_and_coast",
        )
        fg.save(
            fg.circuit_dumbbell(ds, "derate_m", f"clipping, speed falling (m/lap, {s})"),
            figs,
            f"all_{s}_derate",
        )
    cs = tables["corner_speeds"]
    fg.save(fg.corner_speed_change(cs[cs["session"] == "Q"]), figs, "all_Q_corner_speed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m f1el.analysis", description=__doc__)
    ap.add_argument("--circuit", nargs="+", help="circuit slugs (default: all shared)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    t = cmp.run(args.circuit)
    tables = write_tables(t)
    if not args.no_figures:
        write_figures(t, tables)
    print(f"phase 2: {t['laps']['circuit'].nunique()} circuits -> {OUT}")
    for n in t["notes"]["note"]:
        print(f"  note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
