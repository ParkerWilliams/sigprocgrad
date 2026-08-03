"""The encoder ``E`` and its EMA target (spec 5.3).

``E`` is the product of this project: a byte-level transformer over program source
text whose 64-dim output is the only thing the walk is allowed to move. It never
sees a waveform.

    6-layer transformer, d = 256, 4 heads, mean-pool -> LayerNorm -> linear -> z in R^64

Pooling covers BOS and the real bytes and excludes padding, so a short program is
not diluted by the pad region.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from ..config import AE, AECfg
from ..tokenizer import PAD

__all__ = ["Encoder", "EMATarget", "ema_tau"]


class Encoder(nn.Module):
    def __init__(self, cfg: AECfg = AE):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.body = nn.TransformerEncoder(layer, num_layers=cfg.enc_layers)
        self.pool_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.d_z)
        self.apply(_init)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids``: ``[B, L]`` long -> ``z``: ``[B, d_z]``."""
        b, length = ids.shape
        positions = torch.arange(length, device=ids.device)
        h = self.token(ids) + self.pos(positions)[None]
        pad = ids == PAD
        # a fully padded row would produce NaNs in attention; programs always have
        # a BOS so this cannot happen, but keep the guard honest
        h = self.body(h, src_key_padding_mask=pad)
        keep = (~pad).to(h.dtype).unsqueeze(-1)
        pooled = (h * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)
        return self.head(self.pool_norm(pooled))


def _init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)


class EMATarget(nn.Module):
    """``E_ema``: weights = EMA(E), never receives gradients (spec 5.3).

    This is the JEPA target. The predictor is trained to hit
    ``sg[E_ema(src_B)]``, so if the target moved with the online encoder the
    objective would admit the trivial solution of collapsing both.
    """

    def __init__(self, encoder: Encoder):
        super().__init__()
        self.module = copy.deepcopy(encoder)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module.eval()

    @torch.no_grad()
    def update(self, encoder: Encoder, tau: float) -> None:
        for target, online in zip(self.module.parameters(), encoder.parameters()):
            target.mul_(tau).add_(online.detach(), alpha=1.0 - tau)
        for target, online in zip(self.module.buffers(), encoder.buffers()):
            target.copy_(online)

    @torch.no_grad()
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.module(ids)


def ema_tau(step: int, total: int, cfg: AECfg = AE) -> float:
    """Cosine schedule from ``tau[0]`` to ``tau[1]`` (spec 5.3: 0.996 -> 0.9999)."""
    lo, hi = cfg.ema_tau
    frac = min(1.0, max(0.0, step / max(1, total)))
    return hi + 0.5 * (lo - hi) * (1.0 + math.cos(math.pi * frac))
