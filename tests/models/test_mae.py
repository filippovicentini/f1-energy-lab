from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from f1el import config  # noqa: E402
from f1el.models import dataset as ds  # noqa: E402
from f1el.models import evaluate as ev  # noqa: E402
from f1el.models.mae import TelemetryMAE, collate, masked_mse, span_mask  # noqa: E402
from f1el.models.train import train  # noqa: E402

P, C = 5, 6


def synthetic(n_laps: int = 48, n_tok: int = 40, seed: int = 0) -> ds.TokenData:
    """Smooth laps: each channel a phase-shifted sine of the lap fraction plus noise."""
    rng = np.random.default_rng(seed)
    toks, tok_meta, laps = [], [], []
    start = 0
    for i in range(n_laps):
        x = (np.arange(n_tok * P) + 0.5) / (n_tok * P)
        ch = np.stack([np.sin(2 * np.pi * (x + k / C)) for k in range(C)], axis=1)
        ch += 0.05 * rng.standard_normal(ch.shape)
        toks.append(ch.reshape(n_tok, P, C).astype(np.float16))
        frac = x.reshape(n_tok, P).mean(1)
        tok_meta.append(
            pd.DataFrame(
                {
                    "frac": frac,
                    "seg": (np.arange(n_tok) // 10) % 4,
                    "derate": False,
                    "lift_and_coast": False,
                }
            )
        )
        laps.append(
            {
                "n_tok": n_tok,
                "tok_start": start,
                "split": "val" if i % 4 == 0 else "train",
                "driver_number": i % 3,
                "circuit": "c",
                "season": 2026,
                "session": "Q",
            }
        )
        start += n_tok
    return ds.TokenData(
        np.concatenate(toks), pd.concat(tok_meta, ignore_index=True), pd.DataFrame(laps)
    )


def test_span_mask_ratio_and_spans() -> None:
    m = span_mask(100, 0.5, (1, 4), np.random.default_rng(0))
    assert 50 <= m.sum() <= 53
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])))
    assert runs[::2].max() <= 8  # adjacent spans can merge, but stay short


def test_collate_pads_and_loss_ignores_padding_nan_and_visible() -> None:
    a = (
        np.ones((3, P, C), np.float32),
        np.zeros(3, np.float32),
        np.zeros(3, np.int64),
        np.array([1, 0, 0], bool),
    )
    v = np.ones((5, P, C), np.float32)
    v[0, 0, 0] = np.nan
    b = (v, np.zeros(5, np.float32), np.zeros(5, np.int64), np.array([1, 0, 0, 0, 1], bool))
    batch = collate([a, b])
    assert batch.x.shape == (2, 5, P, C) and batch.pad[0].tolist() == [0, 0, 0, 1, 1]
    pred = torch.ones_like(batch.x)
    assert masked_mse(pred, batch).item() == 0.0  # NaN target skipped
    pred[0, 1] = 5.0  # visible token: not in the loss
    pred[0, 4] = 5.0  # padding: not in the loss
    assert masked_mse(pred, batch).item() == 0.0
    pred[1, 4] = 3.0  # masked token: error 2^2
    assert masked_mse(pred, batch).item() > 0.0


def test_model_shapes() -> None:
    m = TelemetryMAE(P, C, d_model=32, n_heads=4, enc_layers=1, dec_layers=1)
    d = synthetic(4)
    items = [(*d.lap(i), np.zeros(40, bool)) for i in range(2)]
    rec, cls, tok = m(collate(items))
    assert rec.shape == (2, 40, P, C) and cls.shape == (2, 32) and tok.shape == (2, 40, 32)


def test_tiny_training_reduces_validation_loss(tmp_path: Path) -> None:
    over = {
        "model": {"d_model": 32, "n_heads": 4, "enc_layers": 1, "dec_layers": 1, "dropout": 0.0},
        "train": {"epochs": 6, "batch_size": 8, "warmup_steps": 5, "lr": 3e-3, "patience": 10},
    }
    m = train("tiny", over, data=synthetic(), device="cpu", out_root=tmp_path)
    h = m["history"]
    assert h[-1]["val"] < 0.5 * h[0]["val"]
    assert (tmp_path / "tiny" / "best.pt").exists()


def test_linear_interp_is_exact_on_a_line() -> None:
    v = np.repeat(np.arange(20 * P, dtype=np.float32)[:, None], C, axis=1).reshape(20, P, C)
    m = np.zeros(20, bool)
    m[5:9] = True
    assert np.allclose(ev.linear_interp(v, m), v)


def test_mean_profile_leaves_the_lap_out() -> None:
    d = synthetic(3, n_tok=10)
    sums, counts = ev.mean_profiles(d, np.arange(3))
    v, f, _ = d.lap(0)
    loo = ev.mean_profile_without(v, f, sums[("c", 2026, "Q")], counts[("c", 2026, "Q")])
    others = np.mean([d.lap(i)[0] for i in (1, 2)], axis=0)
    assert np.allclose(loo, others, atol=1e-3)


def test_knn_and_straights() -> None:
    meta = pd.DataFrame(
        {"circuit": "c", "season": 2026, "session": "Q", "driver_number": np.repeat([1, 2], 10)}
    )
    x = np.r_[np.zeros((10, 3)), np.ones((10, 3))] + 0.01 * np.random.default_rng(
        0
    ).standard_normal((20, 3))
    assert ev.knn_precision(x, meta, 5) == 1.0
    seg = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1])
    assert ev.straight_starts(seg) == [(0, 4), (8, 13)]


def test_split_keeps_circuits_apart() -> None:
    s = config.load("model")["data"]["split"]
    assert not set(s["test"]) & set(s["val"])
    assert ds.split_of(s["test"][0]) == "test" and ds.split_of("monza") == "train"
