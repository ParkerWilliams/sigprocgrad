"""The differentiable executor: the same closed-form responses, in torch (spec 4.3).

Identical math to the rendered source in :mod:`render`, float64, differentiable
with respect to both the slot parameters *and* the input signal. The second half
of that sentence is what makes the seam work: node 1's gradient arrives through
node 2's execution (spec 6.1).

Two deliberate differences from the literal executor, both documented in
``notes/decisions.md``:

* **Soft clamps** (spec 4.3). The hard ``min``/``max`` of the literal program
  creates zero-gradient plateaus, so here the floor and ceiling are softplus
  approximations. ``soft=False`` recovers the hard clamps exactly and is what
  the parity gate M1-G2 uses, so that gate tests the *formulas* rather than the
  clamp softness; the soft-vs-hard discrepancy is measured and reported
  separately.
* **Soft harmonic count** for ``comb_notch`` (decision D4), so that the
  otherwise-integer ``n_harm`` slot carries a gradient.

Batching: every function takes a leading batch dimension. Responses are built
as ``[B, n_freq]`` and applied with a single rfft/irfft pair. Because irfft is
linear, a *mixture* of families (the soft-family warmup of spec 6.2) is the
mixture of their responses -- one transform, not eight:

    sum_k w_k irfft(X * G_k) == irfft(X * sum_k w_k G_k)

which is exact, not an approximation.
"""

from __future__ import annotations

import argparse

import torch

from .config import GRAMMAR, SIGNAL, GrammarCfg
from .grammar import FAMILIES, FAMILY_BY_NAME, MAX_SLOTS, N_FAMILIES

__all__ = [
    "rfftfreq",
    "response_diff",
    "response_all_families",
    "apply_response",
    "run_diff",
    "run_diff_mixture",
    "soft_clamp",
    "denorm_torch",
    "denorm_all_families",
    "SLOT_LO",
    "SLOT_HI",
    "SLOT_IS_LOG2",
    "SLOT_MASK",
]

# ---------------------------------------------------------------------------
# slot denormalisation, per family, in torch
#
# Spec 12: "during soft-family warmup, denormalise each family's slots with that
# family's own ranges -- a shared denormalisation is a silent unit bug". These
# tables make that structural rather than a thing to remember.
# ---------------------------------------------------------------------------

SLOT_LO = torch.ones(N_FAMILIES, MAX_SLOTS, dtype=torch.float64)
SLOT_HI = torch.ones(N_FAMILIES, MAX_SLOTS, dtype=torch.float64)
SLOT_IS_LOG2 = torch.zeros(N_FAMILIES, MAX_SLOTS, dtype=torch.bool)
SLOT_MASK = torch.zeros(N_FAMILIES, MAX_SLOTS, dtype=torch.float64)
for _fam in FAMILIES:
    for _i, _slot in enumerate(_fam.slots):
        SLOT_LO[_fam.fid, _i] = _slot.lo
        SLOT_HI[_fam.fid, _i] = _slot.hi
        SLOT_IS_LOG2[_fam.fid, _i] = _slot.log2
        SLOT_MASK[_fam.fid, _i] = 1.0


def _tables(device, dtype):
    return (
        SLOT_LO.to(device=device, dtype=dtype),
        SLOT_HI.to(device=device, dtype=dtype),
        SLOT_IS_LOG2.to(device=device),
    )


def denorm_all_families(slots_norm: torch.Tensor) -> torch.Tensor:
    """``[B, N_FAMILIES, MAX_SLOTS]`` in [0,1] -> physical units, per family.

    Differentiable in ``slots_norm``; this is the link the task gradient travels
    from the executor back to the probe head (spec 6.1).
    """
    lo, hi, is_log2 = _tables(slots_norm.device, slots_norm.dtype)
    lin = lo + slots_norm * (hi - lo)
    log = torch.exp2(torch.log2(lo) + slots_norm * (torch.log2(hi) - torch.log2(lo)))
    return torch.where(is_log2, log, lin)


def denorm_torch(fid: int, slots_norm: torch.Tensor) -> torch.Tensor:
    """``[B, n_slots]`` normalised -> physical, for a single family."""
    fam = FAMILIES[fid]
    lo, hi, is_log2 = _tables(slots_norm.device, slots_norm.dtype)
    lo, hi, is_log2 = lo[fid, : fam.n_slots], hi[fid, : fam.n_slots], is_log2[fid, : fam.n_slots]
    lin = lo + slots_norm * (hi - lo)
    log = torch.exp2(torch.log2(lo) + slots_norm * (torch.log2(hi) - torch.log2(lo)))
    return torch.where(is_log2, log, lin)


def rfftfreq(n: int = SIGNAL.n, fs: float = SIGNAL.fs, device=None, dtype=torch.float64):
    return torch.fft.rfftfreq(n, d=1.0 / fs, device=device, dtype=dtype)


def soft_clamp(g: torch.Tensor, cfg: GrammarCfg = GRAMMAR, soft: bool = True):
    """``clip(g, FLOOR, CEIL)``, softened so the plateaus carry gradient."""
    if not soft:
        return torch.clamp(g, cfg.floor, cfg.ceil)
    beta = cfg.soft_beta
    g = cfg.floor + torch.nn.functional.softplus(g - cfg.floor, beta=beta)
    return cfg.ceil - torch.nn.functional.softplus(cfg.ceil - g, beta=beta)


def _pow(base: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """``base ** exponent`` with a non-negative base, matching the literal source."""
    return torch.pow(base, exponent)


def response_diff(
    fid: int,
    slots: torch.Tensor,
    f: torch.Tensor,
    cfg: GrammarCfg = GRAMMAR,
    soft: bool = True,
) -> torch.Tensor:
    """``G(f; theta)`` for one family.

    ``slots``: ``[B, n_slots]`` physical units. ``f``: ``[n_freq]`` or ``[B, n_freq]``.
    Returns ``[B, n_freq]``.
    """
    name = FAMILIES[fid].name
    if f.dim() == 1:
        f = f.unsqueeze(0)
    eps = cfg.f_eps
    f_safe = torch.clamp_min(f, eps)

    def s(i):  # slot i as a [B, 1] column so it broadcasts over frequency
        return slots[:, i : i + 1]

    if name == "lowpass":
        fc, roll = s(0), s(1)
        g = 1.0 / (1.0 + _pow(f / fc, 2.0 * roll))
    elif name == "highpass":
        fc, roll = s(0), s(1)
        g = 1.0 / (1.0 + _pow(fc / f_safe, 2.0 * roll))
    elif name in ("bandpass", "bandstop"):
        f0, bw, roll = s(0), s(1), s(2)
        f_lo = torch.clamp_min(f0 - bw / 2.0, eps)
        band = (
            1.0
            / (1.0 + _pow(f_lo / f_safe, 2.0 * roll))
            / (1.0 + _pow(f / (f0 + bw / 2.0), 2.0 * roll))
        )
        g = band if name == "bandpass" else 1.0 - band
    elif name == "comb_notch":
        f0, n_harm, bw = s(0), s(1), s(2)
        sigma = bw / cfg.comb_fwhm_to_sigma
        g = torch.ones_like(f * f0)
        n_max = int(FAMILIES[fid].slots[1].hi)
        for k in range(1, n_max + 1):
            # soft version of `k <= round(n_harm)` (decision D4), so the otherwise
            # integer slot carries a gradient; ``soft=False`` recovers the literal
            # program's hard rounding exactly, which is what the parity gate needs.
            if soft:
                w = torch.sigmoid(cfg.harm_beta * (n_harm + 0.5 - k))
            else:
                w = (torch.round(n_harm) >= k).to(f.dtype)
            # the above-Nyquist clip the literal source performs with
            # `if k*f0 < fs/2`. With f0 <= 50 and n_harm <= 6 this never binds;
            # it is here because the rendered source has it.
            below = (k * f0 < SIGNAL.nyquist_hz).to(f.dtype)
            notch = 1.0 - torch.exp(-((f - k * f0) ** 2) / (2.0 * sigma**2))
            g = g * (1.0 - w * below * (1.0 - notch))
    elif name == "gauss_smooth":
        sigma_f = s(0)
        g = torch.exp(-(f**2) / (2.0 * sigma_f**2))
    elif name == "band_mask":
        f0, bw, edge = s(0), s(1), s(2)
        g = (
            0.25
            * (1.0 + torch.tanh((f - f0 + bw / 2.0) / (2.0 * edge)))
            * (1.0 + torch.tanh((f0 + bw / 2.0 - f) / (2.0 * edge)))
        )
    elif name == "resonator":
        f0, q = s(0), s(1)
        gamma = torch.clamp_min(f0 / q, eps)
        g = 1.0 + (cfg.ceil - 1.0) / (1.0 + ((f - f0) / (gamma / 2.0)) ** 2)
    else:  # pragma: no cover -- FAMILIES is closed
        raise ValueError(f"unknown family {name!r}")

    return soft_clamp(g, cfg, soft=soft)


def response_all_families(
    slots_per_family: torch.Tensor,
    f: torch.Tensor,
    cfg: GrammarCfg = GRAMMAR,
    soft: bool = True,
) -> torch.Tensor:
    """Responses of all 8 families at once.

    ``slots_per_family``: ``[B, N_FAMILIES, MAX_SLOTS]`` in physical units, each
    family read with its own ranges (spec 12: a shared denormalisation is a
    silent unit bug). Returns ``[B, N_FAMILIES, n_freq]``.
    """
    outs = []
    for fam in FAMILIES:
        outs.append(
            response_diff(fam.fid, slots_per_family[:, fam.fid, : fam.n_slots], f, cfg, soft)
        )
    return torch.stack(outs, dim=1)


def apply_response(x: torch.Tensor, g: torch.Tensor, n: int | None = None) -> torch.Tensor:
    """Zero-phase magnitude masking: multiply spectrum, inverse FFT (spec 4.1)."""
    n = x.shape[-1] if n is None else n
    return torch.fft.irfft(torch.fft.rfft(x, n=n) * g, n=n)


def run_diff(
    fid: int,
    slots: torch.Tensor,
    x: torch.Tensor,
    fs: float = SIGNAL.fs,
    cfg: GrammarCfg = GRAMMAR,
    soft: bool = True,
) -> torch.Tensor:
    """One node, one family for the whole batch. ``x``: ``[B, n]``."""
    f = rfftfreq(x.shape[-1], fs, device=x.device, dtype=x.dtype)
    g = response_diff(fid, slots, f, cfg, soft)
    return apply_response(x, g, x.shape[-1])


def run_diff_per_item(
    fids: torch.Tensor,
    slots_per_family: torch.Tensor,
    x: torch.Tensor,
    fs: float = SIGNAL.fs,
    cfg: GrammarCfg = GRAMMAR,
    soft: bool = True,
) -> torch.Tensor:
    """One node, a *different* family per batch item (the hard regime of spec 6.1).

    ``fids``: ``[B]`` long. Selection happens on the responses, before the
    transform, so this still costs a single rfft/irfft pair.
    """
    f = rfftfreq(x.shape[-1], fs, device=x.device, dtype=x.dtype)
    g_all = response_all_families(slots_per_family, f, cfg, soft)  # [B, F, n_freq]
    idx = fids.view(-1, 1, 1).expand(-1, 1, g_all.shape[-1])
    g = torch.gather(g_all, 1, idx).squeeze(1)
    return apply_response(x, g, x.shape[-1])


def run_diff_mixture(
    weights: torch.Tensor,
    slots_per_family: torch.Tensor,
    x: torch.Tensor,
    fs: float = SIGNAL.fs,
    cfg: GrammarCfg = GRAMMAR,
    soft: bool = True,
) -> torch.Tensor:
    """The soft-family warmup of spec 6.2. ``weights``: ``[B, N_FAMILIES]``.

    Exactly equal to ``sum_k w_k run_diff(k, ...)`` by linearity of irfft.
    """
    f = rfftfreq(x.shape[-1], fs, device=x.device, dtype=x.dtype)
    g_all = response_all_families(slots_per_family, f, cfg, soft)  # [B, F, n_freq]
    g = (weights.unsqueeze(-1) * g_all).sum(dim=1)
    return apply_response(x, g, x.shape[-1])


def _smoke() -> None:
    import numpy as np

    from .exec_literal import run_literal
    from .grammar import Program, sample_program
    from .render import render

    rng = np.random.default_rng(0)
    x_np = rng.normal(size=SIGNAL.n)
    x = torch.as_tensor(x_np, dtype=torch.float64).unsqueeze(0)

    print("literal vs differentiable, hard clamps (the parity gate's comparison):")
    worst = 0.0
    for fam in FAMILIES:
        for _ in range(50):
            prog = sample_program(rng, fam.fid)
            y_lit = run_literal(render(prog), x_np)
            slots = torch.as_tensor([prog.slots], dtype=torch.float64)
            y_diff = run_diff(fam.fid, slots, x, soft=False)[0].numpy()
            rel = np.max(np.abs(y_lit - y_diff)) / np.max(np.abs(y_lit))
            worst = max(worst, rel)
        print(f"  {fam.name:13s} worst so far {worst:.3e}")

    print("\nsoft vs hard clamp discrepancy (beta = %g):" % GRAMMAR.soft_beta)
    for fam in FAMILIES:
        prog = sample_program(rng, fam.fid)
        slots = torch.as_tensor([prog.slots], dtype=torch.float64)
        f = rfftfreq()
        gh = response_diff(fam.fid, slots, f, soft=False)
        gs = response_diff(fam.fid, slots, f, soft=True)
        print(f"  {fam.name:13s} max |G_soft - G_hard| = {(gs - gh).abs().max():.3e}")

    print("\nmixture == weighted sum of single-family runs:")
    slots_pf = torch.zeros(1, N_FAMILIES, MAX_SLOTS, dtype=torch.float64)
    for fam in FAMILIES:
        p = sample_program(rng, fam.fid)
        slots_pf[0, fam.fid, : fam.n_slots] = torch.as_tensor(p.slots, dtype=torch.float64)
    w = torch.softmax(torch.randn(1, N_FAMILIES, dtype=torch.float64), dim=-1)
    mixed = run_diff_mixture(w, slots_pf, x)
    manual = sum(
        w[0, fam.fid] * run_diff(fam.fid, slots_pf[:, fam.fid, : fam.n_slots], x)
        for fam in FAMILIES
    )
    print(f"  max abs difference = {(mixed - manual).abs().max():.3e}")

    print("\ngradients reach slots and the input signal:")
    prog = Program(FAMILY_BY_NAME["band_mask"].fid, (110.0, 8.0, 0.8))
    slots = torch.tensor([prog.slots], dtype=torch.float64, requires_grad=True)
    xg = x.clone().requires_grad_(True)
    y = run_diff(prog.fid, slots, xg)
    y.pow(2).sum().backward()
    print(f"  d/dslots = {slots.grad.numpy()}")
    print(f"  d/dx norm = {xg.grad.norm().item():.4e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="differentiable executor")
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
