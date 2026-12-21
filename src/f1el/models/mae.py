"""Masked-reconstruction transformer for lap telemetry (MAE style, BERT-style input).

A lap is a sequence of 50 m tokens; each token is a patch of ``P`` points by ``C``
channels. Masked tokens are replaced by a learned mask embedding, the encoder sees
the whole sequence (so the same encoder gives embeddings and anomaly scores on
unmasked laps), and a small decoder reconstructs every token's patch. The loss is
the MSE over the masked tokens' finite values.

Token input = patch projection + lap-position features (sin/cos of the lap
fraction) + segment-type embedding (other, straight, braking, corner). A learned
CLS token gives the lap embedding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

N_SEGMENT_TYPES = 4


@dataclass
class Batch:
    x: Tensor  # (B, T, P, C) normalised values, NaN = missing
    frac: Tensor  # (B, T)
    seg: Tensor  # (B, T) int64
    pad: Tensor  # (B, T) bool, True = padding
    mask: Tensor  # (B, T) bool, True = masked (to reconstruct)

    def to(self, device: torch.device | str) -> Batch:
        return Batch(*(t.to(device, non_blocking=True) for t in vars(self).values()))


def span_mask(n: int, ratio: float, span: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Boolean mask over ``n`` tokens with about ``ratio`` masked, in spans."""
    m = np.zeros(n, dtype=bool)
    target = max(1, round(ratio * n))
    while m.sum() < target:
        length = int(rng.integers(span[0], span[1] + 1))
        start = int(rng.integers(0, max(1, n - length + 1)))
        m[start : start + length] = True
    return m


def collate(
    items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Batch:
    """Pad laps (values, frac, seg, mask) to the longest in the batch."""
    t_max = max(len(f) for _, f, _, _ in items)
    b = len(items)
    p, c = items[0][0].shape[1:]
    x = torch.zeros(b, t_max, p, c)
    frac = torch.zeros(b, t_max)
    seg = torch.zeros(b, t_max, dtype=torch.long)
    pad = torch.ones(b, t_max, dtype=torch.bool)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, (v, f, s, m) in enumerate(items):
        n = len(f)
        x[i, :n] = torch.from_numpy(v)
        frac[i, :n] = torch.from_numpy(f)
        seg[i, :n] = torch.from_numpy(s)
        pad[i, :n] = False
        mask[i, :n] = torch.from_numpy(m)
    return Batch(x, frac, seg, pad, mask)


class TelemetryMAE(nn.Module):
    def __init__(
        self,
        patch_points: int,
        n_channels: int,
        d_model: int = 256,
        n_heads: int = 8,
        enc_layers: int = 6,
        dec_layers: int = 2,
        ff_mult: int = 4,
        dropout: float = 0.1,
        pos_harmonics: int = 16,
    ) -> None:
        super().__init__()
        self.p, self.c = patch_points, n_channels
        in_dim = patch_points * n_channels
        # values + "missing" indicators, so NaN samples are visible as such
        self.patch = nn.Linear(2 * in_dim, d_model)
        self.pos = nn.Linear(2 * pos_harmonics, d_model)
        self.seg = nn.Embedding(N_SEGMENT_TYPES, d_model)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        self.cls = nn.Parameter(torch.zeros(d_model))
        self.harmonics: Tensor
        self.register_buffer(
            "harmonics", torch.arange(1, pos_harmonics + 1, dtype=torch.float32), persistent=False
        )

        def stack(n: int) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model,
                n_heads,
                ff_mult * d_model,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)

        self.encoder = stack(enc_layers)
        self.enc_norm = nn.LayerNorm(d_model)
        self.decoder = stack(dec_layers)
        self.head = nn.Linear(d_model, in_dim)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def _pos(self, frac: Tensor) -> Tensor:
        ang = 2 * math.pi * frac.unsqueeze(-1) * self.harmonics
        return self.pos(torch.cat([ang.sin(), ang.cos()], dim=-1))

    def encode(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """(CLS embedding (B, D), token states (B, T, D)); masked tokens hidden."""
        b, t = batch.frac.shape
        x = batch.x.reshape(b, t, -1)
        missing = torch.isnan(x)
        x = torch.cat([torch.nan_to_num(x), missing.float()], dim=-1)
        h = self.patch(x)
        h = torch.where(batch.mask.unsqueeze(-1), self.mask_token.to(h.dtype), h)
        h = h + self._pos(batch.frac) + self.seg(batch.seg)
        h = torch.cat([self.cls.expand(b, 1, -1).to(h.dtype), h], dim=1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=h.device), batch.pad], 1)
        h = self.enc_norm(self.encoder(h, src_key_padding_mask=pad))
        return h[:, 0], h[:, 1:]

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor]:
        """(reconstruction (B, T, P, C), CLS (B, D), token states (B, T, D))."""
        cls, tok = self.encode(batch)
        d = self.decoder(tok, src_key_padding_mask=batch.pad)
        b, t = batch.frac.shape
        return self.head(d).reshape(b, t, self.p, self.c), cls, tok


def masked_mse(pred: Tensor, batch: Batch) -> Tensor:
    """MSE over masked, non-padding tokens' finite values."""
    sel = (batch.mask & ~batch.pad)[..., None, None] & ~torch.isnan(batch.x)
    diff = (pred.float() - torch.nan_to_num(batch.x)) ** 2
    return (diff * sel).sum() / sel.sum().clamp(min=1)


def build_model(cfg: dict[str, Any], patch_points: int, n_channels: int) -> TelemetryMAE:
    return TelemetryMAE(patch_points, n_channels, **cfg)
