"""Exact spectral scoring of an LTI cascade, and a blind search built on it.

Every program in this grammar is a zero-phase magnitude mask, so the whole
cascade is one real response ``G = G_1 * G_2`` (each node clamped separately)
applied to the input spectrum. That makes SI-SNR a closed form in ``G`` with no
transform at all.

With ``X = rfft(x)``, ``S = rfft(s)`` and Parseval weights ``w_k`` (1 at DC and
Nyquist, 2 elsewhere):

    a = sum_k w_k G_k Re(X_k conj(S_k))     = N <y, s>
    b = sum_k w_k G_k^2 |X_k|^2             = N ||y||^2
    c = sum_k w_k |S_k|^2                   = N ||s||^2

    alpha = a / c,   ||alpha s||^2 = a^2 / c,   ||y - alpha s||^2 = b - a^2 / c

so ``SI-SNR = 10 log10( (a^2/c) / (b - a^2/c) )``. Two weighted dot products per
candidate instead of an FFT, which turns an exhaustive search from minutes into
milliseconds and lets the baselines be genuinely strong rather than nominally
present.

One caveat, stated because it matters: this closed form is the *untrimmed*
SI-SNR. The metric of record trims 256 samples from each end (spec 3.3), so
spectral scores are used only to *choose* candidates. Every number that leaves
this module for a report is re-scored by literal execution with the real trimmed
metric.

Nothing here uses ground truth about the episode's parameters -- only the
recovery target ``s``, which the walk also has (spec 2: the task is supervised;
we are testing gradient mechanics, not blind estimation). So B3 and the walk see
exactly the same information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import SIGNAL, Episode
from .exec_diff import denorm_all_families, response_diff, rfftfreq
from .grammar import FAMILIES, MAX_SLOTS

__all__ = [
    "SpectralStats",
    "spectral_stats",
    "si_snr_spectral",
    "node_responses",
    "slot_grid",
    "coarse_grid_search",
    "coordinate_refine",
]


@dataclass
class SpectralStats:
    """Per-episode spectra, precomputed once."""

    v_cross: torch.Tensor  # [B, F]  w_k * Re(X conj(S))
    v_power: torch.Tensor  # [B, F]  w_k * |X|^2
    c: torch.Tensor  # [B]     w_k * |S|^2 summed

    def to(self, device):
        return SpectralStats(self.v_cross.to(device), self.v_power.to(device), self.c.to(device))


def _parseval_weights(n: int, device, dtype) -> torch.Tensor:
    w = torch.full((n // 2 + 1,), 2.0, device=device, dtype=dtype)
    w[0] = 1.0
    if n % 2 == 0:
        w[-1] = 1.0
    return w


def spectral_stats(
    x: torch.Tensor, s: torch.Tensor, n: int | None = None
) -> SpectralStats:
    """``x``, ``s``: ``[B, n]`` -> the three sums above."""
    n = x.shape[-1] if n is None else n
    w = _parseval_weights(n, x.device, x.dtype)
    xf, sf = torch.fft.rfft(x, n=n), torch.fft.rfft(s, n=n)
    return SpectralStats(
        v_cross=w * (xf.real * sf.real + xf.imag * sf.imag),
        v_power=w * (xf.real**2 + xf.imag**2),
        c=(w * (sf.real**2 + sf.imag**2)).sum(dim=-1),
    )


def si_snr_spectral(g: torch.Tensor, stats: SpectralStats, eps: float = 1e-300):
    """Exact untrimmed SI-SNR in dB for response ``g``.

    ``g``: ``[B, F]`` or ``[B, K, F]`` (K candidates per episode). Returns
    ``[B]`` or ``[B, K]``.
    """
    if g.dim() == 2:
        vc, vp, c = stats.v_cross, stats.v_power, stats.c
    elif g.dim() == 3:
        vc = stats.v_cross.unsqueeze(1)
        vp = stats.v_power.unsqueeze(1)
        c = stats.c.unsqueeze(1)
    else:
        raise ValueError(f"g must be [B, F] or [B, K, F], got {tuple(g.shape)}")
    a = (g * vc).sum(dim=-1)
    b = (g * g * vp).sum(dim=-1)
    sig = a * a / c
    return 10.0 * torch.log10((sig + eps) / ((b - sig).clamp_min(0.0) + eps))


# --------------------------------------------------------------------------
# candidate grids
# --------------------------------------------------------------------------


def slot_grid(fid: int, n_centre: int = 12, n_width: int = 4, n_shape: int = 2) -> torch.Tensor:
    """A blind grid of normalised slot vectors for one family: ``[K, n_slots]``.

    Resolution is spent where it matters: the centre-frequency-like slot gets the
    most points because that is the needle. Endpoints are included, since the
    sharpest ``edge`` and the largest ``roll`` sit at the ends of their ranges.
    """
    fam = FAMILIES[fid]
    axes = []
    for slot in fam.slots:
        if slot.role == "centre":
            k = n_centre
        elif slot.role in ("width", "width_inv"):
            k = n_width
        else:
            k = n_shape
        axes.append(torch.linspace(0.0, 1.0, k, dtype=torch.float64))
    return torch.cartesian_prod(*axes).reshape(-1, fam.n_slots)


def node_responses(
    fid: int, grid_norm: torch.Tensor, f: torch.Tensor, soft: bool = False
) -> torch.Tensor:
    """Responses for a grid of normalised slot vectors: ``[K, F]``."""
    fam = FAMILIES[fid]
    padded = torch.zeros(grid_norm.shape[0], len(FAMILIES), MAX_SLOTS, dtype=grid_norm.dtype)
    padded[:, fid, : fam.n_slots] = grid_norm
    phys = denorm_all_families(padded)[:, fid, : fam.n_slots]
    return response_diff(fid, phys, f, soft=soft)


def coarse_grid_search(
    stats: SpectralStats,
    fids: tuple[int, ...],
    f: torch.Tensor,
    n_centre: int = 12,
    n_width: int = 4,
    n_shape: int = 2,
) -> torch.Tensor:
    """Exhaustive joint grid over all nodes. Returns ``[B, n_nodes, MAX_SLOTS]``.

    Exhaustive over the product grid, per episode, with no gradient and no FFT.
    """
    grids = [slot_grid(fid, n_centre, n_width, n_shape) for fid in fids]
    resp = [node_responses(fid, g, f) for fid, g in zip(fids, grids)]
    b = stats.c.shape[0]

    if len(fids) == 1:
        scores = si_snr_spectral(resp[0].unsqueeze(0).expand(b, -1, -1), stats)  # [B, K]
        pick = scores.argmax(dim=-1)
        out = torch.zeros(b, 1, MAX_SLOTS, dtype=torch.float64)
        out[:, 0, : grids[0].shape[1]] = grids[0][pick]
        return out

    if len(fids) != 2:
        raise NotImplementedError("coarse grid search covers 1 or 2 nodes")

    g1, g2 = resp
    # a_ij = sum_f G1_if v_f G2_jf, done per episode as two matmuls; this avoids
    # ever materialising the [K1, K2, F] product.
    best_i = torch.zeros(b, dtype=torch.long)
    best_j = torch.zeros(b, dtype=torch.long)
    for e in range(b):
        a = (g1 * stats.v_cross[e]) @ g2.T
        p = (g1 * g1 * stats.v_power[e]) @ (g2 * g2).T
        sig = a * a / stats.c[e]
        score = sig / (p - sig).clamp_min(1e-300)
        flat = score.reshape(-1).argmax()
        best_i[e] = flat // score.shape[1]
        best_j[e] = flat % score.shape[1]

    out = torch.zeros(b, 2, MAX_SLOTS, dtype=torch.float64)
    out[:, 0, : grids[0].shape[1]] = grids[0][best_i]
    out[:, 1, : grids[1].shape[1]] = grids[1][best_j]
    return out


def coordinate_refine(
    stats: SpectralStats,
    fids: tuple[int, ...],
    start_norm: torch.Tensor,
    f: torch.Tensor,
    n_values: int = 96,
    passes: int = 4,
) -> torch.Tensor:
    """Sweep one slot at a time on a fine grid, keeping the rest fixed.

    Exact scoring makes this cheap enough to run to convergence, and it fixes the
    thing gradient descent cannot: a centre frequency that starts far enough from
    ``f_s`` that a narrow passband sees no signal at all and has no gradient
    pointing home.
    """
    b = stats.c.shape[0]
    cur = start_norm.clone()
    values = torch.linspace(0.0, 1.0, n_values, dtype=torch.float64)

    def responses_for(node: int, norm: torch.Tensor) -> torch.Tensor:
        fid = fids[node]
        n_slots = FAMILIES[fid].n_slots
        return node_responses(fid, norm[:, node, :n_slots], f)

    for _ in range(passes):
        improved = False
        for node, fid in enumerate(fids):
            n_slots = FAMILIES[fid].n_slots
            others = [n for n in range(len(fids)) if n != node]
            g_other = torch.ones(b, f.shape[0], dtype=torch.float64)
            for o in others:
                g_other = g_other * responses_for(o, cur)
            for j in range(n_slots):
                trial = cur[:, node, :n_slots].unsqueeze(1).repeat(1, n_values, 1)
                trial[:, :, j] = values.unsqueeze(0)
                flat = trial.reshape(b * n_values, n_slots)
                padded = torch.zeros(flat.shape[0], len(FAMILIES), MAX_SLOTS, dtype=torch.float64)
                padded[:, fid, :n_slots] = flat
                phys = denorm_all_families(padded)[:, fid, :n_slots]
                g_node = response_diff(fid, phys, f, soft=False).reshape(b, n_values, -1)
                g_total = g_node * g_other.unsqueeze(1)
                scores = si_snr_spectral(g_total, stats)
                pick = scores.argmax(dim=-1)
                new = values[pick]
                if not torch.allclose(new, cur[:, node, j]):
                    improved = True
                cur[:, node, j] = new
        if not improved:
            break
    return cur


def blind_search(
    episodes: list[Episode],
    fids: tuple[int, ...],
    n_centre: int = 12,
    n_width: int = 4,
    n_shape: int = 2,
    n_values: int = 96,
    passes: int = 4,
    device: str = "cpu",
) -> torch.Tensor:
    """Coarse joint grid then coordinate refinement. Returns ``[B, n_nodes, MAX_SLOTS]``."""
    dtype = torch.float64
    x = torch.as_tensor(np.stack([e.x for e in episodes]), dtype=dtype, device=device)
    s = torch.as_tensor(np.stack([e.s for e in episodes]), dtype=dtype, device=device)
    stats = spectral_stats(x, s)
    f = rfftfreq(x.shape[-1], SIGNAL.fs, device=x.device, dtype=dtype)
    start = coarse_grid_search(stats, fids, f, n_centre, n_width, n_shape)
    return coordinate_refine(stats, fids, start, f, n_values, passes)
