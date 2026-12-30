"""Exact parity test for TextDecoder.greedy KV-cache vs uncached reference."""

from __future__ import annotations

import torch

from carrier.config import AECfg
from carrier.models.decoder import TextDecoder


def test_greedy_kv_cache_matches_uncached():
    torch.manual_seed(0)
    cfg = AECfg(d_model=64, n_heads=4, dec_layers=2, d_z=16, max_len=48, n_prefix=4)
    dec = TextDecoder(cfg).eval()
    z = torch.randn(4, cfg.d_z)
    out_cached = dec.greedy(z, max_len=40, use_cache=True)
    out_ref = dec.greedy(z, max_len=40, use_cache=False)
    assert torch.equal(out_cached, out_ref)
