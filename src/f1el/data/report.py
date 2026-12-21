"""Dataset report: valid laps per event, exclusions, lap-length check, label
distributions. Writes derived, aggregated data only (no raw telemetry)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from f1el import config
from f1el.data.storage import SessionRef, processed_dir

# Acceptance criterion for distance (docs/decisions.md): the official length is
# measured on the centreline, the cars drive the shorter racing line, so the
# measured lap is checked for consistency rather than against the official value.
CONSISTENCY_TOLERANCE = 0.005  # session medians of one circuit within 0.5%
OFFICIAL_TOLERANCE = 0.03  # circuit median within 3% of the official length


def load_laps(refs: list[SessionRef]) -> pd.DataFrame:
    frames = []
    for r in refs:
        p = processed_dir("laps", r) / "laps.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def session_table(
    laps: pd.DataFrame, refs: list[SessionRef], errors: dict[str, str]
) -> pd.DataFrame:
    ref_len = {k: v["length_km"] * 1000 for k, v in config.load("circuits")["circuits"].items()}
    rows = []
    for r in refs:
        g = (
            laps[
                (laps.get("season") == r.season)
                & (laps.get("round") == r.round)
                & (laps.get("session") == r.code)
            ]
            if not laps.empty
            else laps
        )
        v = g[g["exclusion"] == ""] if len(g) else g
        med = float(v["length_m"].median()) if len(v) else np.nan
        rows.append(
            {
                "season": r.season,
                "round": r.round,
                "circuit": r.circuit,
                "event": r.event_name,
                "session": r.code,
                "laps": len(g),
                "valid": len(v),
                "push": int(g["is_push"].sum()) if len(g) else 0,
                "length_median_m": round(med, 1),
                "length_ref_m": ref_len[r.circuit],
                "length_err": med / ref_len[r.circuit] - 1,
                "speed_scale_median": float(v["speed_scale"].median()) if len(v) else np.nan,
                "car_gap_p99_s": float(v["car_max_gap_s"].quantile(0.99)) if len(v) else np.nan,
                "sentinel_samples": int(v["sentinel_samples"].sum()) if len(v) else 0,
                "error": errors.get(r.label(), ""),
            }
        )
    return pd.DataFrame(rows)


def length_consistency(sessions: pd.DataFrame) -> pd.DataFrame:
    """Per-circuit lap-length check on the session medians.

    ``spread`` is (max - min) / median over every session of the circuit with a
    measured length, so it covers Q vs R and 2025 vs 2026 at once. A circuit with a
    single measured session cannot be checked for consistency (``consistent`` NaN).
    """
    s = sessions.dropna(subset=["length_median_m"])
    rows = []
    for circuit, g in s.groupby("circuit", sort=True):
        med = float(g["length_median_m"].median())
        n = len(g)
        spread = (g["length_median_m"].max() - g["length_median_m"].min()) / med
        official_err = med / float(g["length_ref_m"].iloc[0]) - 1
        consistent = spread <= CONSISTENCY_TOLERANCE if n > 1 else np.nan
        rows.append(
            {
                "circuit": circuit,
                "sessions": n,
                "length_median_m": round(med, 1),
                "spread": spread if n > 1 else np.nan,
                "official_err": official_err,
                "consistent": consistent,
                "official_ok": abs(official_err) <= OFFICIAL_TOLERANCE,
            }
        )
    df = pd.DataFrame(rows)
    df["ok"] = (df["consistent"] != False) & df["official_ok"]  # noqa: E712 (NaN passes)
    return df


def _hist(
    ax: plt.Axes, data: pd.Series, title: str, bins: object, line: float | None = None
) -> None:
    ax.hist(data.dropna(), bins=bins, color="#4C72B0")  # type: ignore[arg-type]
    if line is not None:
        ax.axvline(line, color="#C44E52", ls="--", lw=1, label=f"threshold {line:g}")
        ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)


def label_figure(laps: pd.DataFrame, path: Path) -> None:
    cfg = config.load("data")
    lc, qc = cfg["labels"], cfg["quality"]
    v = laps[laps["exclusion"] == ""]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    qv, rv = v[v["session"] == "Q"], v[v["session"] == "R"]
    _hist(
        axes[0, 0],
        qv["push_ratio"],
        "Qualifying: lap / driver's best",
        np.linspace(1, 1.4, 81),
        lc["quali_push_max_ratio"],
    )
    _hist(
        axes[0, 1],
        rv["push_ratio"],
        "Race: lap / driver's stint median",
        np.linspace(0.95, 1.15, 81),
        lc["race_push_max_ratio"],
    )
    _hist(
        axes[0, 2],
        rv["gap_ahead_s"],
        "Race: mean gap to car ahead (s)",
        np.linspace(0, 10, 101),
        lc["traffic_gap_s"],
    )
    _hist(
        axes[1, 0],
        laps["car_max_gap_s"],
        "All laps: largest car-sample gap (s)",
        np.linspace(0, 5, 101),
        qc["max_sample_gap_s"],
    )
    _hist(
        axes[1, 1],
        laps["speed_scale"],
        "All laps: xy length / speed-integrated length",
        np.linspace(0.95, 1.05, 101),
    )
    axes[1, 1].axvline(1 - qc["max_speed_xy_mismatch"], color="#C44E52", ls="--", lw=1)
    axes[1, 1].axvline(1 + qc["max_speed_xy_mismatch"], color="#C44E52", ls="--", lw=1)
    err = v.groupby(["season", "circuit", "session"])["length_m"].median().reset_index()
    ref = {k: x["length_km"] * 1000 for k, x in config.load("circuits")["circuits"].items()}
    _hist(
        axes[1, 2],
        100 * (err["length_m"] / err["circuit"].map(ref) - 1),
        "Sessions: median lap length vs official (%)",
        np.linspace(-4, 4, 81),
    )
    for x in (-100 * OFFICIAL_TOLERANCE, 100 * OFFICIAL_TOLERANCE):
        axes[1, 2].axvline(x, color="#C44E52", ls="--", lw=1)
    fig.suptitle("Phase 1 label and quality distributions (valid laps unless stated)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(
    refs: list[SessionRef], errors: dict[str, str], issues: list[str], out_dir: Path
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    laps = load_laps(refs)
    sessions = session_table(laps, refs, errors)
    sessions.to_csv(out_dir / "sessions.csv", index=False, float_format="%.5g")
    circuits = length_consistency(sessions)
    circuits.to_csv(out_dir / "length_check.csv", index=False, float_format="%.5g")

    excl = pd.DataFrame()
    if not laps.empty:
        log_cols = [
            "season",
            "round",
            "circuit",
            "session",
            "driver_number",
            "lap_number",
            "exclusion",
        ]
        excluded = laps.loc[laps["exclusion"] != "", log_cols]
        excluded.to_parquet(config.data_dir() / "processed" / "exclusions.parquet", index=False)
        excl = (
            laps.assign(exclusion=laps["exclusion"].replace("", "valid"))
            .pivot_table(
                index=["season", "round", "circuit", "session"],
                columns="exclusion",
                values="lap_number",
                aggfunc="count",
                fill_value=0,
            )
            .reset_index()
        )
        excl.to_csv(out_dir / "exclusions.csv", index=False)
        label_figure(laps, out_dir / "label_distributions.png")

    by_event = sessions.pivot_table(
        index=["season", "round", "circuit"], columns="session", values="valid", fill_value=0
    ).reset_index()
    by_event.to_csv(out_dir / "valid_laps_by_event.csv", index=False)

    n_sessions = len(refs)
    n_processed = int((sessions["laps"] > 0).sum())
    n_errors = int((sessions["error"] != "").sum())
    n_len_ok = int(circuits["ok"].sum()) if len(circuits) else 0
    n_single = int(circuits["consistent"].isna().sum()) if len(circuits) else 0
    lines = ["# Phase 1 dataset report", ""]
    lines += [
        f"- Sessions in catalog: **{n_sessions}**; processed: **{n_processed}**; "
        f"with errors: **{n_errors}**",
        f"- Laps: **{int(sessions['laps'].sum())}**, valid: **{int(sessions['valid'].sum())}**, "
        f"push: **{int(sessions['push'].sum())}**",
        f"- Lap-length check (session medians of a circuit within "
        f"{CONSISTENCY_TOLERANCE:.1%} of each other, circuit within "
        f"{OFFICIAL_TOLERANCE:.0%} of official): **{n_len_ok}/{len(circuits)}** circuits "
        f"pass ({n_single} with a single session, official check only)",
        "",
        "## Valid laps per event",
        "",
        by_event.to_markdown(index=False),
        "",
        "## Lap-length check per circuit",
        "",
        circuits.assign(
            spread=lambda d: (100 * d["spread"]).round(2).astype(str) + "%",
            official_err=lambda d: (100 * d["official_err"]).round(2).astype(str) + "%",
        ).to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Lap length per session",
        "",
        sessions[
            [
                "season",
                "round",
                "circuit",
                "session",
                "valid",
                "length_median_m",
                "length_ref_m",
                "length_err",
                "speed_scale_median",
            ]
        ]
        .assign(length_err=lambda d: (100 * d["length_err"]).round(2).astype(str) + "%")
        .to_markdown(index=False, floatfmt=".4g"),
        "",
    ]
    if not excl.empty:
        totals = laps["exclusion"].replace("", "valid").value_counts()
        lines += [
            "## Exclusions (all sessions)",
            "",
            totals.rename("laps").to_frame().to_markdown(),
            "",
        ]
    if issues or errors:
        lines += ["## Catalog issues and errors", ""]
        lines += [f"- {i}" for i in issues] + [f"- {k}: {v}" for k, v in errors.items()]
        lines += [""]
    lines += ["![label distributions](label_distributions.png)", ""]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return sessions
