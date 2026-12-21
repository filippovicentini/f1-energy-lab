"""Plotly figures for the Phase 2 analysis (HTML with hover, PNG for the site)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from f1el.track.segment import TrackMap

# Categorical slots 1-2 of the reference palette (validated pair), fixed per season.
SEASON_COLOR = {2025: "#257de0", 2026: "#f47230"}
SEASON_FILL = {2025: "rgba(37,125,224,0.18)", 2026: "rgba(244,114,48,0.18)"}
# Sequential blue ramp, light -> dark (share of laps with an event at a point).
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
TRACK = "#c8c8c8"
SESSION_NAME = {"Q": "qualifying", "R": "race"}
KIND_NAME = {
    "lift_and_coast": "lift-and-coast",
    "derate": "clipping (speed falling at full throttle)",
    "plateau": "clipping or drag-limited plateau",
    "braking": "braking",
}


def _layout(fig: go.Figure, title: str, height: int = 480) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0.01, "font": {"size": 16, "color": TEXT}},
        template="plotly_white",
        font={"family": "Inter, Helvetica, Arial, sans-serif", "size": 12, "color": TEXT},
        height=height,
        margin={"l": 60, "r": 30, "t": 70, "b": 50},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right", "yanchor": "bottom"},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=TEXT_2)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=TEXT_2)
    return fig


def speed_profile(
    profiles: pd.DataFrame, ref_map: TrackMap, circuit: str, session: str
) -> go.Figure:
    """Median speed with IQR band, 2025 vs 2026, on the reference distance."""
    fig = go.Figure()
    for s in ref_map.segments[ref_map.segments["kind"] == "straight"].itertuples():
        fig.add_vrect(x0=s.start_m, x1=s.end_m, fillcolor="#f3f3f3", line_width=0, layer="below")
    p = profiles[(profiles["circuit"] == circuit) & (profiles["session"] == session)]
    for season in (2025, 2026):
        d = p[p["season"] == season].sort_values("ref_m")
        if d.empty:
            continue
        n = int(d["n_laps"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=np.r_[d["ref_m"], d["ref_m"][::-1]],
                y=np.r_[d["speed_q75"], d["speed_q25"][::-1]],
                fill="toself",
                fillcolor=SEASON_FILL[season],
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=d["ref_m"],
                y=d["speed_median"],
                name=f"{season} ({n} laps)",
                line={"color": SEASON_COLOR[season], "width": 2},
                hovertemplate=f"{season}: %{{y:.0f}} km/h<extra></extra>",
            )
        )
    for c in ref_map.corners.itertuples():
        fig.add_annotation(
            x=c.distance,
            y=1.0,
            yref="paper",
            text=f"C{c.number}",
            showarrow=False,
            font={"size": 10, "color": TEXT_2},
        )
    fig.update_xaxes(title="distance along the 2025 lap (m)")
    fig.update_yaxes(title="speed (km/h)")
    title = (
        f"{circuit}: median speed, {SESSION_NAME[session]} push laps "
        "(band: 25-75%, grey: straights)"
    )
    return _layout(fig, title)


def event_map(
    profiles: pd.DataFrame, ref_map: TrackMap, circuit: str, session: str, kind: str
) -> go.Figure:
    """Track coloured by the share of push laps with ``kind`` at each point."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("2025", "2026"), horizontal_spacing=0.02)
    prof = ref_map.profile
    p = profiles[(profiles["circuit"] == circuit) & (profiles["session"] == session)]
    col = f"share_{kind}"
    for i, season in enumerate((2025, 2026), start=1):
        fig.add_trace(
            go.Scatter(
                x=prof["x"],
                y=prof["y"],
                mode="lines",
                line={"color": TRACK, "width": 3},
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=i,
        )
        d = p[p["season"] == season]
        if d.empty:
            continue
        xy = prof.set_index(np.round(prof["distance"] / 10).astype(int))[["x", "y"]]
        d = d.assign(k=np.round(d["ref_m"] / 10).astype(int)).join(xy, on="k").dropna(subset=["x"])
        d = d[d[col] >= 0.05]
        fig.add_trace(
            go.Scatter(
                x=d["x"],
                y=d["y"],
                mode="markers",
                marker={
                    "size": 8,
                    "color": d[col],
                    "colorscale": [[k / (len(SEQ) - 1), c] for k, c in enumerate(SEQ)],
                    "cmin": 0,
                    "cmax": 1,
                    "showscale": i == 2,
                    "colorbar": {"title": "share of laps", "tickformat": ".0%"},
                },
                customdata=np.c_[d["ref_m"], d[col]],
                hovertemplate="%{customdata[0]:.0f} m: %{customdata[1]:.0%} of laps<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=i,
        )
        for c in ref_map.corners.itertuples():
            fig.add_annotation(
                x=c.x,
                y=c.y,
                text=f"C{c.number}",
                showarrow=False,
                font={"size": 9, "color": TEXT_2},
                xshift=10,
                row=1,
                col=i,
            )
    for i in (1, 2):
        fig.update_xaxes(visible=False, row=1, col=i)
        fig.update_yaxes(visible=False, scaleanchor=f"x{'' if i == 1 else i}", row=1, col=i)
    title = f"{circuit}: {KIND_NAME[kind]}, {SESSION_NAME[session]} push laps"
    fig = _layout(fig, title, height=520)
    fig.update_layout(hovermode="closest")
    return fig


def circuit_dumbbell(delta: pd.DataFrame, metric: str, label: str) -> go.Figure:
    """One row per circuit: 2025 and 2026 values of ``metric`` joined by a line."""
    d = delta.sort_values(f"{metric}_2026")
    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[r[f"{metric}_2025"], r[f"{metric}_2026"]],
                y=[r["circuit"]] * 2,
                mode="lines",
                line={"color": TRACK, "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for season in (2025, 2026):
        fig.add_trace(
            go.Scatter(
                x=d[f"{metric}_{season}"],
                y=d["circuit"],
                mode="markers",
                name=str(season),
                marker={
                    "size": 10,
                    "color": SEASON_COLOR[season],
                    "line": {"color": "white", "width": 2},
                },
                hovertemplate=f"%{{y}} {season}: %{{x:.0f}}<extra></extra>",
            )
        )
    fig.update_xaxes(title=label)
    fig = _layout(fig, f"{label}, 2025 vs 2026 (push-lap mean)", height=max(420, 26 * len(d) + 120))
    fig.update_layout(hovermode="closest")
    return fig


def corner_speed_change(corners: pd.DataFrame) -> go.Figure:
    """Per corner: 2025 minimum speed vs its change in 2026 (qualifying push laps)."""
    fig = go.Figure()
    fig.add_hline(y=0, line={"color": TEXT_2, "width": 1})
    fig.add_trace(
        go.Scatter(
            x=corners["v2025"],
            y=corners["delta"],
            mode="markers",
            marker={"size": 9, "color": SEASON_COLOR[2026], "line": {"color": "white", "width": 2}},
            customdata=np.c_[corners["circuit"], corners["number"]],
            hovertemplate=(
                "%{customdata[0]} C%{customdata[1]}: %{x:.0f} km/h in 2025, "
                "%{y:+.0f} km/h in 2026<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_xaxes(title="corner minimum speed in 2025 (km/h)")
    fig.update_yaxes(title="change in 2026 (km/h)")
    fig = _layout(fig, "Corner minimum speed: 2026 minus 2025, qualifying push laps")
    fig.update_layout(hovermode="closest")
    return fig


def save(fig: go.Figure, out: Path, name: str, png: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.write_html(out / f"{name}.html", include_plotlyjs="cdn", full_html=True)
    if png:
        fig.write_image(out / f"{name}.png", width=1100, height=fig.layout.height or 480, scale=2)


EVENT_FILL = {"lift_and_coast": "rgba(37,125,224,0.25)", "derate": "rgba(244,114,48,0.30)"}


def lap_trace(df: pd.DataFrame, events: pd.DataFrame, title: str) -> go.Figure:
    """One lap: speed and throttle, with lift-and-coast and derate stretches shaded."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06
    )
    for e in events[events["kind"].isin(list(EVENT_FILL))].itertuples():
        for row in (1, 2):
            fig.add_vrect(
                x0=e.start_m,
                x1=e.end_m,
                fillcolor=EVENT_FILL[str(e.kind)],
                line_width=0,
                layer="below",
                row=row,
                col=1,
            )
    fig.add_trace(
        go.Scatter(
            x=df["distance"],
            y=df["speed"],
            name="speed",
            line={"color": TEXT, "width": 2},
            hovertemplate="%{y:.0f} km/h<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["distance"],
            y=df["throttle"],
            name="throttle",
            line={"color": TEXT_2, "width": 2},
            hovertemplate="%{y:.0f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    # legend entries for the shading
    for kind, color in EVENT_FILL.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 12, "color": color, "symbol": "square"},
                name=KIND_NAME[kind],
            ),
            row=1,
            col=1,
        )
    fig.update_yaxes(title="speed (km/h)", row=1, col=1)
    fig.update_yaxes(title="throttle (%)", range=[-5, 105], row=2, col=1)
    fig.update_xaxes(title="distance (m)", row=2, col=1)
    return _layout(fig, title, height=520)
