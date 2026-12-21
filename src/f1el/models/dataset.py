"""Token dataset for the telemetry model: every valid lap as a sequence of 50 m patches.

``build()`` turns the processed laps into one cache in ``data/derived/phase3/``:

- ``tokens.npy``: (n_tokens, patch_points, n_channels) float16, normalised. Missing
  samples (OpenF1 sentinel values) stay NaN and are left out of the loss.
- ``tokens.parquet``: per token, its lap, lap fraction, segment type (0 other,
  1 straight, 2 braking, 3 corner) and the Phase 2 event flags (for probing only).
- ``laps.parquet``: per lap, metadata, Phase 2 per-lap metrics, token range, split.

Normalisation: speed, rpm and slope-corrected acceleration are z-scored per circuit
over every lap of that circuit (no labels involved, so a held-out circuit uses its
own statistics); throttle, brake and gear are divided by fixed maxima.
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1el import config
from f1el.analysis import compare as cmp
from f1el.analysis import heuristics as h
from f1el.analysis import io
from f1el.track.segment import TrackMap, build_track_map, segment_at

log = logging.getLogger(__name__)

SEG_OTHER, SEG_STRAIGHT, SEG_BRAKING, SEG_CORNER = 0, 1, 2, 3
SEG_NAMES = ["other", "straight", "braking", "corner"]
LAP_COLS = [
    "season",
    "circuit",
    "session",
    "driver_number",
    "lap_number",
    "driver",
    "team",
    "lap_duration",
    "is_push",
    "compound",
    "tyre_age",
    "yellow_flag",
    "deleted",
    "rainfall",
    "in_traffic",
]


def cfg() -> dict[str, Any]:
    return config.load("model")


def channels() -> list[str]:
    d = cfg()["data"]
    return [*d["zscore_channels"], *d["scaled_channels"]]


def cache_dir() -> Path:
    return config.data_dir() / "derived" / "phase3"


def split_of(circuit: str) -> str:
    s = cfg()["data"]["split"]
    if circuit in s["test"]:
        return "test"
    if circuit in s["val"]:
        return "val"
    return "train"


def segment_types(df: pd.DataFrame, tm: TrackMap, corner_window_m: float) -> np.ndarray:
    m = df["map_m"].to_numpy()
    seg = np.full(len(df), SEG_OTHER, dtype=np.int8)
    seg[df["straight"].to_numpy() > 0] = SEG_STRAIGHT
    seg[segment_at(tm.segments, m, "braking") > 0] = SEG_BRAKING
    for apex in tm.corners["distance"].to_numpy():
        dist = np.abs((m - apex + tm.length_m / 2) % tm.length_m - tm.length_m / 2)
        seg[dist <= corner_window_m] = SEG_CORNER
    return seg


def _track_map(circuit: str, season: int) -> TrackMap | None:
    for code in ("Q", "R"):
        ref = io.find(season, circuit, code)
        if ref is None:
            continue
        try:
            laps, res = io.load(ref)
        except FileNotFoundError:
            continue
        use = cmp.usable(laps)
        if use.sum() >= cmp.MIN_MAP_LAPS and not res.empty:
            return build_track_map(res, laps.assign(is_push=use), circuit, season)
    return None


@dataclass
class _Session:
    laps: pd.DataFrame  # one row per tokenised lap
    raw: np.ndarray  # (n_tok, P, C) float32, not normalised
    tok: pd.DataFrame  # per token


def _tokenise(ref: Any, tm: TrackMap) -> _Session | None:
    c = cfg()["data"]
    p = int(c["patch_points"])
    laps, res = io.load(ref)
    if res.empty:
        return None
    df, ev, summ = h.analyse_session(res, tm)
    flags = h.sample_flags(len(df), ev, ["derate", "lift_and_coast"])
    seg = segment_types(df, tm, c["corner_window_m"])
    chans = channels()
    vals = df[chans].to_numpy(dtype=np.float32)
    lap_id = df["lap_id"].to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(lap_id)) + 1, len(df)]
    raws, toks, rows = [], [], []
    for a, b in itertools.pairwise(bounds):
        n_tok = (b - a) // p
        if n_tok < 8:
            continue
        sl = slice(a, a + n_tok * p)
        raws.append(vals[sl].reshape(n_tok, p, len(chans)))
        mid = a + np.arange(n_tok) * p + p // 2
        toks.append(
            pd.DataFrame(
                {
                    "frac": df["lap_fraction"].to_numpy()[mid].astype(np.float32),
                    "seg": seg[mid],
                    "derate": flags["derate"][sl].reshape(n_tok, p).any(axis=1),
                    "lift_and_coast": flags["lift_and_coast"][sl].reshape(n_tok, p).any(axis=1),
                }
            )
        )
        rows.append(
            {
                "driver_number": int(df["driver_number"].iat[a]),
                "lap_number": int(df["lap_number"].iat[a]),
                "n_tok": n_tok,
            }
        )
    if not rows:
        return None
    meta = pd.DataFrame(rows)
    keep = [k for k in LAP_COLS if k in laps.columns and k not in ("season", "circuit", "session")]
    meta = meta.merge(laps[keep], on=h.KEYS, how="left")
    metrics = summ[[*h.KEYS, "derate_m", "lift_and_coast_m", "plateau_m", "recharge_m"]]
    meta = meta.merge(metrics, on=h.KEYS, how="left")
    meta = meta.assign(
        season=ref.season,
        circuit=ref.circuit,
        session=ref.code,
        power_unit=cmp.power_unit(meta["team"], ref.season),
        use=cmp.usable(meta),
        split=split_of(ref.circuit),
    )
    return _Session(meta, np.concatenate(raws), pd.concat(toks, ignore_index=True))


def build(circuits: list[str] | None = None) -> Path:
    """Tokenise every processed session (or ``circuits``) into the cache."""
    c = cfg()["data"]
    chans = channels()
    nz = len(c["zscore_channels"])
    scale = np.array(list(c["scaled_channels"].values()), dtype=np.float32)
    by_circuit: dict[str, list[Any]] = {}
    for ref in io.catalog():
        if circuits and ref.circuit not in circuits:
            continue
        by_circuit.setdefault(ref.circuit, []).append(ref)

    all_tok, all_laps, all_meta, stats = [], [], [], {}
    offset = 0
    for circuit, refs in sorted(by_circuit.items()):
        sessions = []
        maps: dict[int, TrackMap | None] = {}
        for ref in refs:
            if ref.season not in maps:
                maps[ref.season] = _track_map(circuit, ref.season)
            tm = maps[ref.season]
            if tm is None:
                continue
            try:
                s = _tokenise(ref, tm)
            except FileNotFoundError:
                continue
            if s is not None:
                sessions.append(s)
        if not sessions:
            log.warning("%s: nothing to tokenise", circuit)
            continue
        raw = np.concatenate([s.raw for s in sessions])
        z = raw[..., :nz].reshape(-1, nz)
        mean, std = np.nanmean(z, axis=0), np.nanstd(z, axis=0) + 1e-6
        stats[circuit] = {
            ch: {"mean": float(m), "std": float(sd)}
            for ch, m, sd in zip(chans[:nz], mean, std, strict=True)
        }
        norm = raw.copy()
        norm[..., :nz] = (norm[..., :nz] - mean) / std
        norm[..., nz:] = norm[..., nz:] / scale
        all_tok.append(norm.astype(np.float16))
        for s in sessions:
            lap_tok = s.laps.assign(tok_start=offset + np.r_[0, np.cumsum(s.laps["n_tok"])[:-1]])
            offset += int(s.laps["n_tok"].sum())
            all_laps.append(lap_tok)
            all_meta.append(s.tok)
        log.info("%s: %d laps", circuit, sum(len(s.laps) for s in sessions))

    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    tokens = np.concatenate(all_tok)
    laps = pd.concat(all_laps, ignore_index=True)
    tok = pd.concat(all_meta, ignore_index=True)
    tok["lap_idx"] = np.repeat(np.arange(len(laps)), laps["n_tok"].to_numpy())
    np.save(out / "tokens.npy", tokens)
    tok.to_parquet(out / "tokens.parquet", index=False)
    laps.to_parquet(out / "laps.parquet", index=False)
    (out / "stats.json").write_text(
        json.dumps({"channels": chans, "circuits": stats}, indent=1), encoding="utf-8"
    )
    log.info("phase 3 cache: %d laps, %d tokens -> %s", len(laps), len(tokens), out)
    return out


@dataclass
class TokenData:
    """The cache in memory."""

    tokens: np.ndarray  # (n_tok, P, C) float16
    tok: pd.DataFrame
    laps: pd.DataFrame

    @classmethod
    def load(cls, path: Path | None = None) -> TokenData:
        path = path or cache_dir()
        return cls(
            np.load(path / "tokens.npy", mmap_mode="r"),
            pd.read_parquet(path / "tokens.parquet"),
            pd.read_parquet(path / "laps.parquet"),
        )

    def lap(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(values (T, P, C) float32, frac (T,), seg (T,)) of lap ``i``."""
        r = self.laps.iloc[i]
        a, n = int(r["tok_start"]), int(r["n_tok"])
        t = self.tok.iloc[a : a + n]
        return (
            np.asarray(self.tokens[a : a + n], dtype=np.float32),
            np.array(t["frac"].to_numpy(np.float32)),  # writable copies for torch
            np.array(t["seg"].to_numpy(np.int64)),
        )

    def indices(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.laps["split"].to_numpy() == split)
