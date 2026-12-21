"""Figures for the Phase 3 telemetry model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from f1el.viz.figures import SEASON_COLOR, TEXT, TEXT_2, _layout

METHOD_COLOR = {"model": "#257de0", "interp": "#f47230", "mean": "#00b894"}
METHOD_NAME = {
    "model": "transformer",
    "interp": "linear interpolation",
    "mean": "circuit mean profile",
}
MASK_FILL = "rgba(25,25,25,0.07)"


def loss_curves(history: list[dict[str, float]], title: str) -> go.Figure:
    h = pd.DataFrame(history)
    fig = go.Figure()
    for col, color in (("train", SEASON_COLOR[2025]), ("val", SEASON_COLOR[2026])):
        fig.add_trace(
            go.Scatter(
                x=h["epoch"],
                y=h[col],
                name=col,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 8},
            )
        )
    fig.update_xaxes(title="epoch")
    fig.update_yaxes(title="masked MSE (normalised units)")
    return _layout(fig, title, height=420)


def error_bars(summary: pd.DataFrame, columns: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    for method in ("model", "interp", "mean"):
        if method not in summary.index:
            continue
        fig.add_trace(
            go.Bar(
                x=columns,
                y=summary.loc[method, columns],
                name=METHOD_NAME[method],
                marker={"color": METHOD_COLOR[method], "line": {"color": "white", "width": 2}},
                hovertemplate="%{x}: %{y:.3f}<extra>" + METHOD_NAME[method] + "</extra>",
            )
        )
    fig.update_yaxes(title="MSE on masked tokens (normalised)")
    fig = _layout(fig, title, height=440)
    fig.update_layout(barmode="group", hovermode="closest")
    return fig


def reconstruction_example(
    distance: np.ndarray,
    truth: np.ndarray,
    preds: dict[str, np.ndarray],
    masked: np.ndarray,
    title: str,
    unit: str,
) -> go.Figure:
    """One channel of one lap: truth, model and interpolation over masked spans."""
    fig = go.Figure()
    is_m = np.r_[False, masked, False]
    d = np.diff(is_m.astype(int))
    step = float(np.median(np.diff(distance)))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        fig.add_vrect(
            x0=distance[a],
            x1=distance[b - 1] + step,
            fillcolor=MASK_FILL,
            line_width=0,
            layer="below",
        )
    fig.add_trace(
        go.Scatter(x=distance, y=truth, name="measured", line={"color": TEXT, "width": 2})
    )
    for k, v in preds.items():
        y = np.where(np.repeat(masked, len(v) // len(masked)), v, np.nan)
        fig.add_trace(
            go.Scatter(
                x=distance, y=y, name=METHOD_NAME[k], line={"color": METHOD_COLOR[k], "width": 2}
            )
        )
    fig.update_xaxes(title="distance (m)")
    fig.update_yaxes(title=unit)
    return _layout(fig, title + " (grey: masked)", height=440)


def anomaly_example(
    distance: np.ndarray,
    speed: np.ndarray,
    throttle: np.ndarray,
    token_score: np.ndarray,
    title: str,
) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, row_heights=[0.45, 0.25, 0.3], vertical_spacing=0.05
    )
    fig.add_trace(
        go.Scatter(x=distance, y=speed, name="speed", line={"color": TEXT, "width": 2}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=distance, y=throttle, name="throttle", line={"color": TEXT_2, "width": 2}),
        row=2,
        col=1,
    )
    p = len(distance) // len(token_score)
    centres = distance[p // 2 :: p][: len(token_score)]
    fig.add_trace(
        go.Bar(
            x=centres,
            y=token_score,
            name="anomaly score",
            marker={"color": SEASON_COLOR[2026]},
            width=float(np.median(np.diff(distance))) * p * 0.9,
        ),
        row=3,
        col=1,
    )
    fig.update_yaxes(title="speed (km/h)", row=1, col=1)
    fig.update_yaxes(title="throttle (%)", row=2, col=1)
    fig.update_yaxes(title="score", row=3, col=1)
    fig.update_xaxes(title="distance (m)", row=3, col=1)
    fig = _layout(fig, title, height=560)
    fig.update_layout(showlegend=False)
    return fig


def probing_bars(probe: pd.DataFrame, title: str) -> go.Figure:
    """Probe score per target: embedding vs raw features (AUC, accuracy or R^2)."""
    p = probe.copy()
    p["score"] = p["auc"].where(p["auc"].notna(), p["accuracy"]) if "auc" in p else p["accuracy"]
    if "r2" in p:
        p["score"] = p["score"].where(p["score"].notna(), p["r2"])
    p["metric"] = np.where(
        p.get("auc", pd.Series(np.nan, index=p.index)).notna(),
        "AUC",
        np.where(p.get("r2", pd.Series(np.nan, index=p.index)).notna(), "R²", "accuracy"),
    )
    p["label"] = p["target"] + " (" + p["metric"] + ")"
    fig = go.Figure()
    for feats, color in (("embedding", METHOD_COLOR["model"]), ("raw", METHOD_COLOR["interp"])):
        d = p[p["features"] == feats]
        fig.add_trace(
            go.Bar(
                y=d["label"],
                x=d["score"],
                orientation="h",
                name="lap embedding" if feats == "embedding" else "raw lap features",
                marker={"color": color, "line": {"color": "white", "width": 2}},
                hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            )
        )
    fig.update_xaxes(title="score on test circuits (higher is better)", range=[0, 1])
    fig = _layout(fig, title, height=460)
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig
