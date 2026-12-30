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
    def _step_cached(
        self, h: torch.Tensor, caches: list[tuple[torch.Tensor, torch.Tensor] | None]
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run one prefill or single-token incremental step through ``self.body``."""
        b, t, d = h.shape
        n_heads = self.cfg.n_heads
        head_dim = d // n_heads
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.body.layers):
            h_norm = layer.norm1(h)
            attn = layer.self_attn
            qkv = F.linear(h_norm, attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(b, t, n_heads, head_dim).transpose(1, 2)
            k = k.view(b, t, n_heads, head_dim).transpose(1, 2)
            v = v.view(b, t, n_heads, head_dim).transpose(1, 2)
            prev = caches[idx]
            if prev is not None:
                k = torch.cat([prev[0], k], dim=2)
                v = torch.cat([prev[1], v], dim=2)
            new_caches.append((k, v))
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=(prev is None and t > 1))
            ctx = ctx.transpose(1, 2).contiguous().view(b, t, d)
            h = h + attn.out_proj(ctx)
            h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
        return h, new_caches

    @torch.no_grad()
    def greedy(
        self, z: torch.Tensor, max_len: int | None = None, use_cache: bool = True
    ) -> torch.Tensor:
        """Greedy decode from ``z``: ``[B, max_len]`` ids, PAD-filled after EOS.

        Uses an exact per-layer KV cache by default (identical to the full
        re-forward path ``use_cache=False`` up to float rounding, verified by unit
        test, and ~50x faster on CPU).
        """
        cfg = self.cfg
        max_len = max_len or cfg.max_len
        b = z.shape[0]
        ids = torch.full((b, max_len), PAD, dtype=torch.long, device=z.device)
        ids[:, 0] = BOS
        done = torch.zeros(b, dtype=torch.bool, device=z.device)
        if not use_cache:
            for j in range(max_len - 1):
                logits = self.forward(z, ids[:, : j + 1])[:, -1]
                nxt = logits.argmax(dim=-1)
                nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
                ids[:, j + 1] = nxt
                done = done | (nxt == PAD)
                if bool(done.all()):
                    break
            return ids

        # Prefill: [n_prefix soft tokens, BOS]
        prefix = self.prefix(z).reshape(b, cfg.n_prefix, cfg.d_model)
        bos_tok = self.token(ids[:, :1])
        h0 = torch.cat([prefix, bos_tok], dim=1)
        pos0 = torch.arange(h0.shape[1], device=z.device)
        h, caches = self._step_cached(h0 + self.pos(pos0)[None], [None] * len(self.body.layers))
        logits = self.out(self.out_norm(h[:, -1]))
        nxt = logits.argmax(dim=-1)
        ids[:, 1] = nxt
        done = done | (nxt == PAD)

        for j in range(1, max_len - 1):
            if bool(done.all()):
                break
            pos_idx = torch.full((1,), cfg.n_prefix + j, dtype=torch.long, device=z.device)
            hj = self.token(nxt[:, None]) + self.pos(pos_idx)[None]
            h, caches = self._step_cached(hj, caches)
            logits = self.out(self.out_norm(h[:, -1]))
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ids[:, j + 1] = nxt
            done = done | (nxt == PAD)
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
