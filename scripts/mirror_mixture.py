"""One backpropagation through two soft choices of real DSP programs.

Only the selection distribution is continuous. Return the original, unscaled
greedy programs for literal execution. Everything runs on CPU without weights.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr, si_snr_torch, trim_edges
from scripts.mirror_pairs import load_sources
from scripts.mirror_readout import ARMS, literal_source, open_panels
from scripts.repeated_source import impulse_responses
from scripts.report_mirror_retarget import published_grid

BANKS = ("grid", "prefix", "atlas", "atlas_grid", "prefix_grid", "union")
SCALES = ("raw", "peak", "impulse", "area", "input")


@lru_cache(maxsize=len(BANKS))
def programs(bank="union"):
    """Distinct canonical greedy outputs in a fixed, reproducible order."""
    if bank == "grid":
        return published_grid()
    if bank == "atlas":
        return tuple(load_sources()[0])
    if bank == "prefix":
        panels = open_panels()
        emitted = (literal_source(row) for arm in ARMS for row in panels[arm]["ids"])
        return tuple(dict.fromkeys(s for s in emitted if s is not None))
    parts = {"atlas_grid": ("atlas", "grid"), "prefix_grid": ("prefix", "grid"),
             "union": ("atlas", "grid", "prefix")}
    if bank not in parts:
        raise ValueError("unknown library")
    return tuple(dict.fromkeys(src for name in parts[bank] for src in programs(name)))


@lru_cache(maxsize=1)
def responses(bank="union"):
    """One real rFFT gain curve per program. Reuse the latest CPU table."""
    return torch.from_numpy(impulse_responses(programs(bank), SIGNAL.n))


def scale_for(gains, x, method):
    """Positive divisor for each program, shared by the two selection nodes.

    Input normalization uses the original waveform for both nodes. The other
    divisors are independent of the episode. Shape is (1, M) or (batch, M).
    """
    if method == "raw":
        return gains.new_ones(1, len(gains))
    if method == "area":
        return gains.abs().sum(dim=1)[None]
    if method == "peak":
        return gains.abs().amax(dim=1)[None]
    if method == "impulse":
        impulse = torch.fft.irfft(gains, n=x.shape[-1])
        return torch.linalg.vector_norm(impulse, dim=1)[None]
    if method == "input":
        power = torch.fft.rfft(x).abs().square()
        weights = torch.full_like(power[0], 2)
        weights[0] = 1
        if x.shape[-1] % 2 == 0:
            weights[-1] = 1
        return ((power * weights) @ gains.square().T / x.shape[-1]).sqrt()
    raise ValueError("unknown response normalization")


def relaxed(x, logits, gains, scale):
    """Batched cascade of program mixtures, differentiable in both sets of logits.

    x is (batch, samples), logits is (batch, nodes, programs), gains is
    (programs, rFFT bins). Each node applies its own convex mixture of scaled
    transfer functions. The product is exact for these linear filters.
    """
    weights = logits.softmax(-1) / scale[:, None, :]
    per_node = weights @ gains
    return torch.fft.irfft(torch.fft.rfft(x) * per_node.prod(dim=1), n=x.shape[-1])


@torch.enable_grad()
def gradients(x, target, gains, method="area", *, loss="snr", nodes=2):
    """Score the uniform mixture and differentiate with respect to zero logits."""
    if (x.ndim != 2 or x.shape != target.shape or gains.ndim != 2
            or not len(gains) or gains.shape[1] != x.shape[-1] // 2 + 1):
        raise ValueError("expected equally sized waveform batches and matching gains")
    if nodes not in (1, 2) or loss not in ("snr", "dot"):
        raise ValueError("unexpected number of nodes or objective")
    divisor = scale_for(gains, x, method)
    if not (torch.isfinite(divisor) & (divisor > 0)).all():
        raise ValueError("normalization requires finite nonzero responses")
    logits = x.new_zeros(len(x), nodes, len(gains), requires_grad=True)
    y = relaxed(x, logits, gains, divisor)
    values = si_snr_torch(y, target)
    score = values if loss == "snr" else (trim_edges(y) * trim_edges(target)).sum(dim=-1)
    grad, = torch.autograd.grad(score.sum(), logits)
    if not torch.isfinite(grad).all():
        raise FloatingPointError("non-finite choice gradient")
    return grad, values.detach()


def circle_keys(count, period=None):
    """Map ordered programs to equal-length 2D keys, one full turn by default."""
    if count < 2 or (period is not None and (not np.isfinite(period) or period < count)):
        raise ValueError("expected at least two keys and a period covering all keys")
    angle = 2 * torch.pi * torch.arange(count, dtype=torch.float64) / (period or count)
    return torch.stack((angle.cos(), angle.sin()), dim=1)


@torch.enable_grad()
def query_step(x, target, gains, keys, method="area"):
    """One gradient ascent step from two zero queries, one per node."""
    if keys.ndim != 2 or len(keys) != len(gains) or not torch.isfinite(keys).all():
        raise ValueError("expected a finite key vector per program")
    scale = scale_for(gains, x, method)
    queries = x.new_zeros(len(x), 2, keys.shape[1], requires_grad=True)
    y = relaxed(x, queries @ keys.T, gains, scale)
    direction, = torch.autograd.grad(si_snr_torch(y, target).sum(), queries)
    if not torch.isfinite(direction).all():
        raise FloatingPointError("non-finite query gradient")
    return direction


def choose_pair(x, target, *, bank="union", method="area", keys=None):
    """Run one supervised gradient step and return literal SI-SNR and both sources."""
    if not all(np.isrealobj(w) for w in (x, target)):
        raise ValueError("expected real signals")
    x, target = (np.asarray(w, dtype=np.float64) for w in (x, target))
    for wave in (x, target):
        if wave.shape != (SIGNAL.n,) or not np.isfinite(wave).all() or not np.any(trim_edges(wave)):
            raise ValueError(f"expected {SIGNAL.n} finite samples with nonzero energy")
    batch, truth = torch.from_numpy(x[None]), torch.from_numpy(target[None])
    gains = responses(bank)
    if keys is None:
        g, _ = gradients(batch, truth, gains, method)
    else:
        keys = torch.as_tensor(keys, dtype=batch.dtype)
        g = query_step(batch, truth, gains, keys, method) @ keys.T
    sources = programs(bank)
    pair = tuple(sources[i] for i in g[0].argmax(-1).tolist())
    return si_snr(run_cascade(pair, x), target), pair
