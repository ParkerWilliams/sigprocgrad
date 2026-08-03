"""SI-SNR, implemented once (spec 3.3).

    alpha       = <y, s> / <s, s>
    SI-SNR(y,s) = 10 log10( ||alpha s||^2 / ||y - alpha s||^2 )   [dB]

The first and last ``trim`` samples are discarded before the inner products;
the trim is part of the metric's definition here, not a post-hoc filter (spec
3.3 and the "known traps" note in spec 12).

Both a numpy and a torch implementation live here so they cannot drift; a
parity test pins them together.
"""

from __future__ import annotations

import numpy as np

from .config import SIGNAL

__all__ = ["si_snr", "si_snr_torch", "trim_edges"]

# added to numerator and denominator in the torch path only, so that a perfect
# or a fully orthogonal estimate yields a finite gradient. At the magnitudes
# involved (~1e-2) this is 28 orders of magnitude below the signal and does not
# affect any reported value.
_TORCH_EPS = 1e-30


def trim_edges(a, trim: int = SIGNAL.trim):
    """Drop ``trim`` samples from each end of the last axis."""
    if trim == 0:
        return a
    if a.shape[-1] <= 2 * trim:
        raise ValueError(f"cannot trim {trim} from each end of length {a.shape[-1]}")
    return a[..., trim:-trim]


def si_snr(y, s, trim: int = SIGNAL.trim) -> np.ndarray | float:
    """Scale-invariant SNR in dB. Broadcasting over leading axes.

    Returns ``+inf`` for a perfect (up to scale) estimate and ``-inf`` when the
    estimate is orthogonal to the target; both are honest answers and callers
    that need finite numbers should say what they want done about it.
    """
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    yt, st = trim_edges(y, trim), trim_edges(s, trim)
    ss = np.sum(st * st, axis=-1)
    if np.any(ss == 0):
        raise ValueError("target has zero energy after trimming")
    alpha = np.sum(yt * st, axis=-1) / ss
    target = alpha[..., None] * st
    num = np.sum(target * target, axis=-1)
    den = np.sum((yt - target) ** 2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10.0 * np.log10(num / den)
    out = np.where(den == 0, np.inf, out)
    out = np.where(num == 0, -np.inf, out)
    return out if out.ndim else float(out)


def si_snr_torch(y, s, trim: int = SIGNAL.trim):
    """Torch twin of :func:`si_snr`; differentiable w.r.t. ``y``.

    ``s`` is the ground-truth signal, so the walk loss is ``-si_snr_torch(...)``
    (spec 6.1).
    """
    import torch

    yt, st = trim_edges(y, trim), trim_edges(s, trim)
    ss = torch.sum(st * st, dim=-1, keepdim=True)
    alpha = torch.sum(yt * st, dim=-1, keepdim=True) / ss
    target = alpha * st
    num = torch.sum(target * target, dim=-1)
    den = torch.sum((yt - target) ** 2, dim=-1)
    return 10.0 * torch.log10((num + _TORCH_EPS) / (den + _TORCH_EPS))


def _smoke() -> None:
    rng = np.random.default_rng(0)
    n = SIGNAL.n
    t = np.arange(n) / SIGNAL.fs
    s = 0.2 * np.sin(2 * np.pi * 100.0 * t)
    noise = rng.normal(0.0, 0.02, n)
    print(f"si_snr(s, s)          = {si_snr(s, s)}")
    print(f"si_snr(-3.7 s, s)     = {si_snr(-3.7 * s, s)}")
    print(f"si_snr(s + noise, s)  = {si_snr(s + noise, s):.4f} dB")
    batch = np.stack([s + noise, s + 2 * noise, 5.0 * s])
    print(f"batched               = {np.round(si_snr(batch, s), 4)}")
    try:
        import torch
    except ImportError:
        print("torch not available; skipping parity")
        return
    a = si_snr(s + noise, s)
    b = si_snr_torch(
        torch.as_tensor(s + noise, dtype=torch.float64),
        torch.as_tensor(s, dtype=torch.float64),
    ).item()
    print(f"numpy/torch parity    = {abs(a - b):.3e}")


if __name__ == "__main__":
    _smoke()
