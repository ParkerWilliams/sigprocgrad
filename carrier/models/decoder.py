"""Conditional byte decoder ``D`` (spec 5.3, 5.4).

A 4-layer causal transformer that turns ``z`` back into program source text, with
``z`` supplied as ``n_prefix = 4`` soft prefix tokens. Two design points carried
over from v2 and kept deliberately:

* **Denoising.** It is trained on ``z + eps``, not on ``z``, with ``sigma_lat``
  calibrated to half the median nearest-neighbour distance among train embeddings.
  This is what lets the decoder act as a projection back onto the code manifold
  when the walk has pushed ``z`` off it.
* **Stop-gradient.** The decoder trains on detached ``z``, so it never shapes the
  encoder. The latent space is the encoder's product; the decoder only reads it.

At walk time the decoder is the *verification* path: whatever it emits is parsed
and literally executed, and that number is what gets reported (spec 6.3, 12).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AE, AECfg
from ..tokenizer import BOS, PAD

__all__ = ["TextDecoder", "reconstruction_loss"]


class TextDecoder(nn.Module):
    def __init__(self, cfg: AECfg = AE):
        super().__init__()
        self.cfg = cfg
        self.prefix = nn.Linear(cfg.d_z, cfg.n_prefix * cfg.d_model)
        self.token = nn.Embedding(cfg.vocab, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len + cfg.n_prefix, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=4 * cfg.d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.body = nn.TransformerEncoder(layer, num_layers=cfg.dec_layers)
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.vocab)
        nn.init.xavier_uniform_(self.prefix.weight)
        nn.init.zeros_(self.prefix.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def _embed(self, z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        prefix = self.prefix(z).reshape(b, self.cfg.n_prefix, self.cfg.d_model)
        h = torch.cat([prefix, self.token(ids)], dim=1)
        positions = torch.arange(h.shape[1], device=h.device)
        return h + self.pos(positions)[None]

    def forward(self, z: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Logits for the token *after* each sequence position: ``[B, L, vocab]``.

        ``ids``: ``[B, L]`` starting with BOS. Position ``j`` of the output predicts
        ``ids[:, j + 1]``.
        """
        h = self._embed(z, ids)
        length = h.shape[1]
        mask = torch.triu(
            torch.ones(length, length, device=h.device, dtype=torch.bool), diagonal=1
        )
        h = self.body(h, mask=mask, is_causal=False)
        return self.out(self.out_norm(h[:, self.cfg.n_prefix :]))

    @torch.no_grad()
    def greedy(self, z: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
        """Greedy decode from ``z``: ``[B, max_len]`` ids, PAD-filled after EOS.

        Straightforward re-forward per step (no KV cache). The whole sequence is
        under 450 tokens and this runs batched over episodes and nodes, which is
        what keeps M4 affordable (decision D6); a cache would be an optimisation,
        not a correctness change.
        """
        cfg = self.cfg
        max_len = max_len or cfg.max_len
        b = z.shape[0]
        ids = torch.full((b, max_len), PAD, dtype=torch.long, device=z.device)
        ids[:, 0] = BOS
        done = torch.zeros(b, dtype=torch.bool, device=z.device)
        for j in range(max_len - 1):
            logits = self.forward(z, ids[:, : j + 1])[:, -1]
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ids[:, j + 1] = nxt
            done = done | (nxt == PAD)
            if bool(done.all()):
                break
        return ids


def reconstruction_loss(
    logits: torch.Tensor, ids: torch.Tensor, lengths: torch.Tensor, cfg: AECfg = AE
) -> torch.Tensor:
    """Cross-entropy over the real bytes plus the first PAD as EOS (spec 5.4).

    ``ids`` is ``[BOS, b_0, ..., b_{L-1}, PAD, ...]`` so position ``j`` predicts
    ``ids[:, j+1]``; the supervised span is ``j = 0 .. L`` inclusive, whose last
    target is that first PAD.
    """
    targets = ids[:, 1:]
    logits = logits[:, : targets.shape[1]]
    positions = torch.arange(targets.shape[1], device=ids.device)[None, :]
    mask = positions <= lengths[:, None]  # <= includes the EOS position
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).reshape(targets.shape)
    return (loss * mask).sum() / mask.sum().clamp_min(1)
