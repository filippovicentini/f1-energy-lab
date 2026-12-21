"""Training loop: AdamW, warmup + cosine, bf16 autocast on CUDA, TensorBoard logs.

Outputs in ``runs/phase3/<name>/``: ``best.pt`` (lowest validation loss),
``config.json``, ``metrics.json`` (per-epoch losses) and TensorBoard event files.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from f1el import config
from f1el.config import REPO_ROOT
from f1el.models.dataset import TokenData
from f1el.models.mae import Batch, TelemetryMAE, build_model, collate, masked_mse, span_mask

log = logging.getLogger(__name__)
RUNS = REPO_ROOT / "runs" / "phase3"


class LapDataset(Dataset[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
    """Laps of one split with span masks: random each epoch, or fixed per lap."""

    def __init__(
        self, data: TokenData, idx: np.ndarray, mask_cfg: dict[str, Any], fixed_seed: int | None
    ) -> None:
        self.data, self.idx = data, idx
        self.ratio = float(mask_cfg["ratio"])
        self.span = (int(mask_cfg["span"][0]), int(mask_cfg["span"][1]))
        self.fixed_seed = fixed_seed
        self.rng = np.random.default_rng()

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lap = int(self.idx[i])
        v, f, s = self.data.lap(lap)
        rng = (
            np.random.default_rng((self.fixed_seed, lap))
            if self.fixed_seed is not None
            else self.rng
        )
        return v, f, s, span_mask(len(f), self.ratio, self.span, rng)


def device_and_dtype(device: str | None = None) -> tuple[torch.device, torch.dtype | None]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else None
    return dev, amp


def evaluate_loss(
    model: TelemetryMAE, loader: DataLoader[Any], dev: torch.device, amp: torch.dtype | None
) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            b: Batch = batch.to(dev)
            with torch.autocast(dev.type, dtype=amp or torch.float32, enabled=amp is not None):
                pred, _, _ = model(b)
            tot += masked_mse(pred, b).item() * len(b.frac)
            n += len(b.frac)
    return tot / max(n, 1)


def train(
    name: str,
    overrides: dict[str, Any] | None = None,
    limit: int | None = None,
    device: str | None = None,
    data: TokenData | None = None,
    out_root: Path = RUNS,
) -> dict[str, Any]:
    """Train a model; returns the metrics. ``limit`` caps laps per split (smoke runs)."""
    cfg = copy.deepcopy(config.load("model"))
    for section, values in (overrides or {}).items():
        cfg[section].update(values)
    tc = cfg["train"]
    torch.manual_seed(tc["seed"])
    rng = np.random.default_rng(tc["seed"])
    data = data or TokenData.load()
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    idx = {s: data.indices(s) for s in ("train", "val")}
    if limit:
        idx = {s: rng.permutation(v)[:limit] for s, v in idx.items()}
    nw = int(tc["num_workers"])
    train_dl = DataLoader(
        LapDataset(data, idx["train"], cfg["mask"], None),
        batch_size=tc["batch_size"],
        shuffle=True,
        collate_fn=collate,
        num_workers=nw,
        drop_last=len(idx["train"]) > tc["batch_size"],
    )
    val_dl = DataLoader(
        LapDataset(data, idx["val"], cfg["mask"], fixed_seed=12345),
        batch_size=tc["batch_size"],
        collate_fn=collate,
        num_workers=nw,
    )
    p, c = data.tokens.shape[1:]
    dev, amp = device_and_dtype(device)
    model = build_model(cfg["model"], p, c).to(dev)
    n_params = sum(t.numel() for t in model.parameters())
    log.info("model: %.2fM parameters on %s (amp %s)", n_params / 1e6, dev, amp)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    total = tc["epochs"] * len(train_dl)
    warm = min(tc["warmup_steps"], max(1, total // 10))

    def lr_at(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer: Any = SummaryWriter(out)
    except ImportError:  # pragma: no cover
        writer = None

    history: list[dict[str, float]] = []
    best, bad, step = math.inf, 0, 0
    t0 = time.time()
    for epoch in range(tc["epochs"]):
        model.train()
        run, n = 0.0, 0
        for batch in train_dl:
            b: Batch = batch.to(dev)
            with torch.autocast(dev.type, dtype=amp or torch.float32, enabled=amp is not None):
                pred, _, _ = model(b)
            loss = masked_mse(pred, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            n += 1
            if writer and step % 50 == 0:
                writer.add_scalar("loss/train_step", loss.item(), step)
                writer.add_scalar("lr", sched.get_last_lr()[0], step)
        val = evaluate_loss(model, val_dl, dev, amp)
        rec = {"epoch": epoch + 1, "train": run / max(n, 1), "val": val, "step": step}
        history.append(rec)
        if writer:
            writer.add_scalars("loss/epoch", {"train": rec["train"], "val": val}, epoch + 1)
        log.info(
            "epoch %d: train %.4f val %.4f (%.0f s)", epoch + 1, rec["train"], val, time.time() - t0
        )
        if val < best - 1e-5:
            best, bad = val, 0
            torch.save(
                {"model": model.state_dict(), "config": cfg, "epoch": epoch + 1}, out / "best.pt"
            )
        else:
            bad += 1
            if bad >= tc["patience"]:
                log.info("early stop: no val improvement for %d epochs", bad)
                break
    if writer:
        writer.close()
    metrics = {
        "name": name,
        "params": n_params,
        "device": str(dev),
        "amp": str(amp),
        "best_val": best,
        "seconds": time.time() - t0,
        "history": history,
        "laps": {s: len(v) for s, v in idx.items()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    return metrics


def load_model(path: Path, device: str | None = None) -> tuple[TelemetryMAE, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    data_cfg = cfg["data"]
    n_ch = len(data_cfg["zscore_channels"]) + len(data_cfg["scaled_channels"])
    model = build_model(cfg["model"], int(data_cfg["patch_points"]), n_ch)
    model.load_state_dict(ck["model"])
    dev, _ = device_and_dtype(device)
    return model.to(dev).eval(), cfg
