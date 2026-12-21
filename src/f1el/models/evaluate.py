"""Evaluate a trained model on the held-out circuits.

- **Reconstruction**: same fixed span masks for the model and two baselines,
  linear interpolation across the masked points and the mean profile of the other
  laps of the same circuit/season/session (leave-one-out; normalised units, masked
  finite values only). The mean profile sees whole other laps of the same session,
  which the model never does on a test circuit: it is a strong reference, not a
  like-for-like baseline.
- **Anomaly score**: every token masked once (pass ``i % k``); token score = its
  reconstruction MSE; lap score = mean of the 3 worst tokens. Checked against labels
  the model never saw: yellow-flag laps and deleted laps (ROC AUC), with the same
  score from linear interpolation as baseline.
- **Probing**: linear models on frozen lap embeddings (CLS + mean token state) vs
  the same models on raw per-lap features; train on train circuits, score on test
  circuits. Plus a forecast: will the next straight clip, from the tokens before it.
- **Similar laps**: cosine nearest neighbours within a session, precision@k of
  finding the same driver, embeddings vs raw features.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1el.models.dataset import SEG_NAMES, SEG_STRAIGHT, TokenData, channels
from f1el.models.mae import Batch, TelemetryMAE, collate, span_mask
from f1el.models.train import device_and_dtype

log = logging.getLogger(__name__)
EVAL_SEED = 777


# --------------------------------------------------------------------------- helpers
def _batches(n: int, size: int) -> list[slice]:
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


@torch.no_grad()
def predict(
    model: TelemetryMAE,
    data: TokenData,
    laps: np.ndarray,
    masks: list[np.ndarray],
    batch_size: int = 64,
    device: str | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Reconstructions (T, P, C), CLS (n, D) and token states (T, D) per lap."""
    dev, amp = device_and_dtype(device)
    model = model.to(dev).eval()
    recs, clss, toks = [], [], []
    for sl in _batches(len(laps), batch_size):
        items = [(*data.lap(int(i)), m) for i, m in zip(laps[sl], masks[sl], strict=True)]
        b: Batch = collate(items).to(dev)
        with torch.autocast(dev.type, dtype=amp or torch.float32, enabled=amp is not None):
            rec, cls, tok = model(b)
        rec, cls, tok = (
            rec.float().cpu().numpy(),
            cls.float().cpu().numpy(),
            tok.float().cpu().numpy(),
        )
        for j, (_, f, _, _) in enumerate(items):
            n = len(f)
            recs.append(rec[j, :n])
            toks.append(tok[j, :n])
        clss.append(cls)
    return recs, np.concatenate(clss), toks


def linear_interp(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill the masked tokens of one lap by linear interpolation per channel."""
    t, p, c = values.shape
    flat = values.reshape(t * p, c).copy()
    masked = np.repeat(mask, p)
    x = np.arange(t * p)
    for ch in range(c):
        ok = ~masked & np.isfinite(flat[:, ch])
        if ok.sum() >= 2:
            flat[masked, ch] = np.interp(x[masked], x[ok], flat[ok, ch])
        else:
            flat[masked, ch] = 0.0
    return flat.reshape(t, p, c)


def mean_profiles(
    data: TokenData, laps: np.ndarray, bins: int = 200
) -> tuple[dict[tuple, np.ndarray], dict[tuple, np.ndarray]]:
    """Sum and count of patches per lap-fraction bin for each circuit/season/session.

    Kept as sums so that a lap's own contribution can be removed (leave-one-out).
    """
    meta = data.laps.iloc[laps]
    sums, counts = {}, {}
    for key, g in meta.groupby(["circuit", "season", "session"]):
        acc = np.zeros((bins, *data.tokens.shape[1:]))
        cnt = np.zeros((bins, *data.tokens.shape[1:]))
        for i in g.index:
            v, f, _ = data.lap(int(i))
            b = np.minimum((f * bins).astype(int), bins - 1)
            ok = np.isfinite(v)
            np.add.at(acc, b, np.where(ok, v, 0))
            np.add.at(cnt, b, ok)
        sums[key], counts[key] = acc, cnt
    return sums, counts


def mean_profile_without(
    v: np.ndarray, f: np.ndarray, acc: np.ndarray, cnt: np.ndarray, bins: int = 200
) -> np.ndarray:
    """Mean profile of the other laps of the session at this lap's tokens."""
    b = np.minimum((f * bins).astype(int), bins - 1)
    ok = np.isfinite(v)
    own_acc = np.zeros_like(acc)
    own_cnt = np.zeros_like(cnt)
    np.add.at(own_acc, b, np.where(ok, v, 0))
    np.add.at(own_cnt, b, ok)
    a, c = acc - own_acc, cnt - own_cnt
    mean = np.divide(a, c, out=np.zeros_like(a), where=c > 0)
    return mean[b]


def _masks(data: TokenData, laps: np.ndarray, cfg: dict[str, Any]) -> list[np.ndarray]:
    m = cfg["mask"]
    span = (int(m["span"][0]), int(m["span"][1]))
    return [
        span_mask(
            int(data.laps.iloc[int(i)]["n_tok"]),
            m["ratio"],
            span,
            np.random.default_rng((EVAL_SEED, int(i))),
        )
        for i in laps
    ]


# --------------------------------------------------------------------------- reconstruction
def reconstruction(
    model: TelemetryMAE, data: TokenData, laps: np.ndarray, cfg: dict[str, Any], **kw: Any
) -> pd.DataFrame:
    """Per masked token: squared error per channel for model, interpolation, mean."""
    masks = _masks(data, laps, cfg)
    recs, _, _ = predict(model, data, laps, masks, **kw)
    sums, counts = mean_profiles(data, laps)
    chans = channels()
    rows = []
    for i, m, rec in zip(laps, masks, recs, strict=True):
        v, f, s = data.lap(int(i))
        r = data.laps.iloc[int(i)]
        key = (r["circuit"], r["season"], r["session"])
        preds = {
            "model": rec,
            "interp": linear_interp(v, m),
            "mean": mean_profile_without(v, f, sums[key], counts[key]),
        }
        for name, pr in preds.items():
            err = (pr[m] - v[m]) ** 2  # (k, P, C), NaN where missing
            mse = np.nanmean(err, axis=1)  # (k, C)
            df = pd.DataFrame(mse, columns=chans)
            df["seg"] = s[m]
            df["method"] = name
            df["lap_idx"] = int(i)
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def reconstruction_summary(err: pd.DataFrame) -> pd.DataFrame:
    chans = channels()
    err = err.assign(
        all=err[chans].mean(axis=1), segment=err["seg"].map(dict(enumerate(SEG_NAMES)))
    )
    by_ch = err.groupby("method")[[*chans, "all"]].mean()
    by_seg = err.pivot_table(index="method", columns="segment", values="all", aggfunc="mean")
    return by_ch.join(by_seg)


# --------------------------------------------------------------------------- anomaly
def token_scores(
    model: TelemetryMAE, data: TokenData, laps: np.ndarray, passes: int, **kw: Any
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per lap, per token: MSE when that token is masked (model, interpolation)."""
    n_tok = data.laps.iloc[laps]["n_tok"].to_numpy()
    sm = [np.zeros(n) for n in n_tok]
    si = [np.zeros(n) for n in n_tok]
    for p in range(passes):
        masks = [np.arange(n) % passes == p for n in n_tok]
        recs, _, _ = predict(model, data, laps, masks, **kw)
        for j, (i, m, rec) in enumerate(zip(laps, masks, recs, strict=True)):
            v, _, _ = data.lap(int(i))
            sm[j][m] = np.nanmean((rec[m] - v[m]) ** 2, axis=(1, 2))
            si[j][m] = np.nanmean((linear_interp(v, m)[m] - v[m]) ** 2, axis=(1, 2))
    return sm, si


def lap_score(tok: np.ndarray, k: int = 3) -> float:
    return float(np.sort(np.nan_to_num(tok))[-k:].mean())


def anomaly_auc(
    meta: pd.DataFrame, score_model: np.ndarray, score_interp: np.ndarray
) -> dict[str, Any]:
    out = {}
    for label in ("yellow_flag", "deleted"):
        y = meta[label].fillna(False).astype(bool).to_numpy()
        if 0 < y.sum() < len(y):
            out[label] = {
                "positives": int(y.sum()),
                "laps": len(y),
                "auc_model": float(roc_auc_score(y, score_model)),
                "auc_interp": float(roc_auc_score(y, score_interp)),
            }
    return out


# --------------------------------------------------------------------------- probing
def raw_features(data: TokenData, laps: np.ndarray) -> np.ndarray:
    """Per lap: mean/std/q10/q50/q90 per channel, plus mean per channel per segment."""
    feats = []
    for i in laps:
        v, _, s = data.lap(int(i))
        pts = v.reshape(-1, v.shape[-1])
        f = [np.nanmean(pts, 0), np.nanstd(pts, 0), *np.nanpercentile(pts, [10, 50, 90], axis=0)]
        for k in range(len(SEG_NAMES)):
            sel = v[s == k].reshape(-1, v.shape[-1])
            f.append(np.nanmean(sel, 0) if len(sel) else np.zeros(v.shape[-1]))
        feats.append(np.concatenate(f))
    return np.nan_to_num(np.asarray(feats, dtype=np.float32))


def embeddings(model: TelemetryMAE, data: TokenData, laps: np.ndarray, **kw: Any) -> np.ndarray:
    """CLS and mean token state of unmasked laps, concatenated."""
    masks = [np.zeros(int(n), dtype=bool) for n in data.laps.iloc[laps]["n_tok"]]
    _, cls, toks = predict(model, data, laps, masks, **kw)
    mean_tok = np.stack([t.mean(0) for t in toks])
    return np.concatenate([cls, mean_tok], axis=1)


def _probe(
    kind: str, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray
) -> dict[str, float]:
    if kind == "regression":
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
        reg.fit(x_tr, y_tr)
        return {"r2": float(r2_score(y_te, reg.predict(x_te)))}
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    clf.fit(x_tr, y_tr)
    out = {"accuracy": float(accuracy_score(y_te, clf.predict(x_te)))}
    if len(np.unique(y_tr)) == 2:
        out["auc"] = float(roc_auc_score(y_te, clf.predict_proba(x_te)[:, 1]))
    _, counts = np.unique(y_te, return_counts=True)
    out["majority"] = float(counts.max() / counts.sum())
    return out


def probing(
    emb_tr: np.ndarray,
    raw_tr: np.ndarray,
    meta_tr: pd.DataFrame,
    emb_te: np.ndarray,
    raw_te: np.ndarray,
    meta_te: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    targets: list[tuple[str, str, Any]] = [
        ("season", "classification", lambda m: m["season"].to_numpy() == 2026),
        ("push lap", "classification", lambda m: m["is_push"].fillna(False).to_numpy(bool)),
        (
            "clipping m/lap (log)",
            "regression",
            lambda m: np.log1p(m["derate_m"].fillna(0).to_numpy()),
        ),
        (
            "lift-and-coast m/lap (log)",
            "regression",
            lambda m: np.log1p(m["lift_and_coast_m"].fillna(0).to_numpy()),
        ),
    ]
    for name, kind, fn in targets:
        y_tr, y_te = fn(meta_tr), fn(meta_te)
        for feats, (a, b) in (("embedding", (emb_tr, emb_te)), ("raw", (raw_tr, raw_te))):
            rows.append({"target": name, "features": feats} | _probe(kind, a, y_tr, b, y_te))
    # power-unit supplier, 2026 only
    s_tr, s_te = meta_tr["season"].to_numpy() == 2026, meta_te["season"].to_numpy() == 2026
    y_tr, y_te = meta_tr["power_unit"].to_numpy()[s_tr], meta_te["power_unit"].to_numpy()[s_te]
    for feats, (a, b) in (("embedding", (emb_tr, emb_te)), ("raw", (raw_tr, raw_te))):
        rows.append(
            {"target": "power unit (2026)", "features": feats}
            | _probe("classification", a[s_tr], y_tr, b[s_te], y_te)
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- forecast
def straight_starts(seg: np.ndarray, min_len: int = 4) -> list[tuple[int, int]]:
    """(start, end) token ranges of straights at least ``min_len`` tokens long."""
    is_s = np.r_[False, seg == SEG_STRAIGHT, False]
    d = np.diff(is_s.astype(int))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True)
        if b - a >= min_len
    ]


def forecast_features(
    model: TelemetryMAE, data: TokenData, laps: np.ndarray, context: int = 4, **kw: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per (lap, straight): model features, raw features, label, lap index.

    The model sees the lap up to the straight; every token from the straight on is
    masked. Label: any clipping (derate) token on the straight.
    """
    items, labels, owners = [], [], []
    for i in laps:
        _, f, s = data.lap(int(i))
        a0 = int(data.laps.iloc[int(i)]["tok_start"])
        der = data.tok["derate"].to_numpy()[a0 : a0 + len(f)]
        for a, b in straight_starts(s):
            if a < context + 2:
                continue
            items.append((int(i), a))
            labels.append(bool(der[a:b].any()))
            owners.append(int(i))
    if not items:
        empty = np.zeros((0, 1))
        return empty, empty, np.zeros(0, bool), np.zeros(0, int)
    lap_ids = np.array([i for i, _ in items])
    masks = []
    for i, a in items:
        n = int(data.laps.iloc[i]["n_tok"])
        m = np.zeros(n, dtype=bool)
        m[a:] = True
        masks.append(m)
    _, cls, toks = predict(model, data, lap_ids, masks, **kw)
    fm, fr = [], []
    for (i, a), cl, tk in zip(items, cls, toks, strict=True):
        v, f, _ = data.lap(i)
        fm.append(np.concatenate([cl, tk[a - context : a].mean(0)]))
        before = v[:a].reshape(-1, v.shape[-1])
        fr.append(
            np.concatenate(
                [
                    v[a - context : a].reshape(-1),
                    np.nanmean(before, 0),
                    np.nanstd(before, 0),
                    [f[a]],
                ]
            )
        )
    return (
        np.asarray(fm),
        np.nan_to_num(np.asarray(fr, dtype=np.float32)),
        np.asarray(labels),
        np.asarray(owners),
    )


# --------------------------------------------------------------------------- similarity
def knn_precision(x: np.ndarray, meta: pd.DataFrame, k: int) -> float:
    """Mean share of the k nearest laps (cosine, same session) by the same driver."""
    hits, total = 0, 0
    for _, g in meta.groupby(["circuit", "season", "session"]):
        idx = g.index.to_numpy()
        if len(idx) <= k:
            continue
        z = x[idx]
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        sim = z @ z.T
        np.fill_diagonal(sim, -np.inf)
        nn_idx = np.argsort(-sim, axis=1)[:, :k]
        drv = g["driver_number"].to_numpy()
        hits += int((drv[nn_idx] == drv[:, None]).sum())
        total += nn_idx.size
    return hits / max(total, 1)
