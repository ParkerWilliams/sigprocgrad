"""Outer frequency bounds for the two-filter exclusion on walk-dev.

Each gain lies between F and one after rescaling resonators. A positive
rescaling does not change SI-SNR. See reports/filter_limits.md for the
argument that these cases and the mask cases cover the entire grammar.
"""

from __future__ import annotations

import hashlib

import numpy as np

from carrier.config import GRAMMAR, SIGNAL
from carrier.grammar import FAMILIES, Program
from carrier.render import render
from scripts.mirror_witness import Region

F = GRAMMAR.floor
MIN = F**2
PAD = 1e-7
LOW = 0.0025
CUT = 10.0
PEAK = 0.3
NARROW = 5.0
TEMPLATES = "ce2b3951f65e5a11d62d19f7d76ae9a9fd9745c94f23b2e6e43c7b03002d601b"


def check_setup(problem):
    # A formula or legal slot range change requires reviewing the inequalities.
    sources = [render(Program(f.fid, tuple(getattr(s, edge) for s in f.slots)))
               for f in FAMILIES for edge in ("lo", "hi")]
    if ((F, GRAMMAR.ceil, GRAMMAR.comb_fwhm_to_sigma) != (0.0316, 4.0, 2.355)
            or (SIGNAL.n, SIGNAL.fs, SIGNAL.trim) != (8192, 1024.0, 256)
            or hashlib.sha256("".join(sources).encode()).hexdigest() != TEMPLATES):
        raise ValueError("bounds are specific to the current grammar and crop")
    f = problem.f
    if f[problem.peak] < 85 or not 1.125 <= f[problem.carrier] <= 1.5:
        raise ValueError("unexpected target or carrier bin")


def full(problem):
    return Region(np.full_like(problem.f, MIN), np.ones_like(problem.f))


def reduced(value, factor):
    """Square the logistic gain after decreasing its log odds by log(factor)."""
    root = np.sqrt(value)
    return value / (root + (1 - root) * factor)**2


def envelope(problem, kind, lo=MIN, hi=1.0):
    """A box of possible gains, conditional on the gain at the peak in [lo, hi]."""
    f, k, j = problem.f, problem.peak, problem.carrier
    center = f[k]
    box = full(problem)
    if kind == "opposite":
        return box
    if kind == "carrier":
        box.lower[j] = LOW
        return box
    if kind not in ("small", "broad", "rising", "stop"):
        raise ValueError(kind)
    # Near the peak a low-frequency comb can be replaced by one to within
    # PAD, including when there are two of them. The remaining gains obey
    # the stated log odds bound. Use the actual peak constraint at bin k.
    dist = abs(f - center)
    if kind == "broad":
        near = (dist <= 30) & (f >= 50)
        factor = np.exp(16 * abs(np.log(f[near] / center)))
    else:
        near = dist <= 6
        factor = np.exp(2 * dist[near])
    box.lower[near] = np.maximum(MIN, reduced(lo, factor) - PAD)
    box.upper[near] = np.minimum(1, reduced(min(1.0, hi + PAD), 1 / factor))
    box.lower[k], box.upper[k] = lo, hi
    if kind in ("rising", "stop"):
        # Any mask that is above its floor at CUT has a broad left side.
        # Cap the anchor of each such mask before applying the slow bound.
        cap = 1 / (1 + (1 - F) / F * np.exp(-16 * (center - CUT) / center))
        left = (f >= 50) & (f < center)
        lower = reduced(cap**2 * lo, (center / f[left])**16)
        box.lower[left] = np.maximum(box.lower[left], lower - PAD)
    if kind == "rising":
        box.upper[:j + 1] = LOW
    if kind == "stop":
        box.upper[:j + 1] = LOW / F
        box.upper[j] = LOW
        # The stop has its minimum below 13 Hz and upper edge below 101.5 Hz.
        # Combs in this case are already within PAD of one in this range.
        right = f > center
        box.lower[right] = np.maximum(box.lower[right], F * lo - PAD)
        high = f > 101.5
        lower = F / (1 + (101.5 / f[high])**2)
        box.lower[high] = np.maximum(box.lower[high], lower - PAD)
    return box


def sections(p):
    """Low, middle, near-peak and far-right bins used by the interval verifier."""
    f, center = p.f, p.f[p.peak]
    return (f < CUT, (f >= CUT) & (f < center - NARROW),
            abs(f - center) <= NARROW, f > center + NARROW)


def mixed_box(p, kind, gain):
    """One mask at its floor below CUT, the other filter at least gain at the peak."""
    box = full(p)
    f, k, j = p.f, p.peak, p.carrier
    low, middle, _, far = sections(p)
    box.upper[low] = F
    box.upper[j] = LOW
    if kind == "band":
        # A bandpass with gain >= 0.935 here has to be at its floor through
        # 4 Hz when the peak is >= 91 Hz. Otherwise use low-end monotonicity.
        if f[k] >= 91:
            box.upper[f <= 4] = MIN
        else:
            box.upper[:j + 1] = LOW
    if kind == "turn_early":
        box.rising = int(f.searchsorted(2)), int(f.searchsorted(CUT))
    if kind == "turn_late":
        box.upper[(f >= f[j]) & (f <= 2)] = LOW
    outside = middle | far
    x = f[outside]
    if kind == "comb":
        # A surviving comb has at most six teeth below 6 * 2.6 Hz.
        distance = np.maximum(0, x - 15.6)
        other = 1 - 6 * np.exp(-0.5 * (distance * 2.355 / 5)**2)
    else:
        if kind not in ("moderate", "band", "turn_early", "turn_late"):
            raise ValueError(kind)
        ratio = np.maximum(x / f[k], f[k] / x)**16
        other = gain / (gain + (1 - gain) * ratio)
        if kind in ("turn_early", "turn_late"):
            other[x >= f[k]] = gain
    box.lower[outside] = np.maximum(MIN, F * other)
    return box
