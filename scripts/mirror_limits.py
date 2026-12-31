"""Numerical exclusion of every legal pair on four walk-dev signals.

Recompute all bounds without trusting saved scores, subdivisions or optimizer
convergence. The CSV is a compact audit of this run. See filter_limits.md.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from scripts.mirror_envelopes import (
    F, MIN, PAD, PEAK, check_setup, envelope, full, mixed_box, sections,
)
from scripts.mirror_intervals import (
    LOG_FLOOR, LOG_MAX, LOG_MIN, certify, low_bounds, peak_bounds, sigmoid,
)
from scripts.mirror_pairs import DATA
from scripts.mirror_witness import MARGIN, Problem
from scripts.report_mirror_widths import write_csv

SEEDS = (67, 100, 156, 185)
GAP = 3.001
TABLE = DATA / "limits.csv"
SPLIT = 0.935


def broad(p, kind, lo, hi, depth=0):
    """Try one separating axis. On failure check both halves of the interval."""
    box = envelope(p, kind, lo, hi)
    result = p.positive(box, 400 if depth >= 5 else 165, search=True)
    if result is not None:
        q, _ = result
        return p.verify(q, box, 1), 1
    if depth >= 12:
        raise ValueError(f"inconclusive for {kind} at {lo}, {hi}")
    middle = (lo + hi) / 2
    a, n = broad(p, kind, lo, middle, depth + 1)
    b, m = broad(p, kind, middle, hi, depth + 1)
    return min(a, b), n + m


def mask(f, left, right):
    """A suggestion for finding an axis. Only the later inequalities matter."""
    return np.maximum(F, (1 + np.tanh(f - left)) * (1 + np.tanh(right - f)) / 4)


def weights(p, box, anchor, fixed, steps):
    """Fit to a narrower box, then compute the linear form independently."""
    box.lower[fixed] = box.upper[fixed] = anchor[fixed]
    q, _ = p.positive(box, steps, search=False)
    v, w = p.coefficients(q)
    if abs(w @ anchor - v @ p.forward(p.d * anchor)) > 1e-9:
        raise ValueError("inconsistent FFT projection")
    return w


def peak_minimum(p, w, lower, upper, target):
    """Prove a linear lower bound for one or two parameterized masks."""
    x = p.f[sections(p)[2]] - p.f[p.peak]
    count = len(lower) // 3
    # A log rejection odds smaller than -25 changes an edge by at most
    # exp(-25 + 10) over +/-5 Hz. Every other factor is at most one.
    error = 2 * count * np.exp(LOG_MIN + 2 * max(abs(x))) * abs(w).sum()
    least, boxes = certify(peak_bounds(w, x, count), lower, upper, target + error)
    return least - error, boxes


def two_masks(p, seed, span=None):
    """Both masks at the floor below 10 Hz, or exactly one above it at 10 Hz."""
    f, c = p.f, p.f[p.peak]
    low, middle, near, far = sections(p)
    box = full(p)
    lower, upper = [LOG_MIN, LOG_MIN, 0.1] * 2, [LOG_MAX, LOG_MAX, 2.0] * 2
    if span is None:
        # Anchor only the discovery problem. The checker varies all six slots.
        a, b = {100: (2.4375, 1.9375), 156: (2.032, 2.032)}.get(seed, (2, 2))
        anchor = mask(f, c - a, c + b)**2
        w = weights(p, box, anchor, low | near, 70)
        low_cost, visits = MIN * w[low].sum(), 1
    else:
        t0, t1, s0, s1 = span
        left = sigmoid(LOG_FLOOR + s0 * (t1 - f[middle]))
        right = sigmoid(LOG_MAX + s0 * (f[middle] - c))
        box.lower[middle] = np.maximum(MIN, F * left * right)
        anchor = mask(f, 3.14734, c + 1.92511) * mask(f, c - 2.05919, c + 1.92477)
        if not (seed == 100 and t0 < 0 and s0 == 1.4):
            anchor[low] = MIN
        w = weights(p, box, anchor, low | near, 60)
        # Below 10 Hz the narrow mask is exactly F. Pay for the wide mask's
        # right edge only on positive coefficients, using its smallest gain.
        right = sigmoid(LOG_MAX + s0 * (f[low] - c))
        coeff = F * w[low] * np.where(w[low] > 0, right, 1.0)
        low_cost, visits = certify(low_bounds(coeff, f[low]), [t0, s0], [t1, s1])
        upper[0] = max(LOG_MIN, LOG_FLOOR + s0 * (t1 - c))
        lower[2], upper[2] = s0, s1
    outside = middle | far
    cost = low_cost + w[outside] @ box.minimizing_gains(w)[outside]
    high_cost, n = peak_minimum(p, w[near], lower, upper, 0.0001 - cost)
    return cost + high_cost, n + visits


def mixed(p, kind, lo, hi):
    """A mask at the floor through 10 Hz and one slowly varying filter."""
    f, c = p.f, p.f[p.peak]
    near = sections(p)[2]
    box = mixed_box(p, kind, lo)
    left, right = (2.13, 1.62) if c == 91.25 else (1.71, 1.71)
    w = weights(p, box, mask(f, c - left, c + right), near, 120)
    cost = w[~near] @ box.minimizing_gains(w)[~near]
    # For the surviving comb the gain is within PAD of one in this window.
    if kind == "comb":
        cost -= PAD * abs(w[near]).sum()
    # Other gains at f are bounded via the change of log odds from the peak.
    # After multiplying by the signed weight, a tangent at hi is a lower
    # bound for both signs. Check both endpoints of this affine expression.
    ratio = np.maximum(f[near] / c, c / f[near])**16
    factor = np.where(w[near] >= 0, ratio, 1 / ratio)
    den = factor + (1 - factor) * hi
    least, visits = np.inf, 0
    for gain in sorted({lo, hi}):
        coeff = w[near] * (hi / den + (gain - hi) * factor / den**2)
        value, n = peak_minimum(p, coeff, [LOG_MIN, LOG_MIN, 0.1],
                                [LOG_MAX, LOG_MAX, 2.0], 0.00015 - cost)
        least = min(least, cost + value)
        visits += n
    return least, visits


def cases(p, seed):
    check_setup(p)
    yield "opposite", (p.verify(p.negative(), full(p), -1), 1)
    for kind in ("carrier", "small"):
        box = envelope(p, kind, MIN, PEAK)
        result = p.positive(box, 400, search=True)
        if result is None:
            raise ValueError(f"inconclusive for {kind}")
        yield kind, (p.verify(result[0], box, 1), 1)
    for kind in ("broad", "rising", "stop"):
        yield kind, broad(p, kind, PEAK, 1.0)
    yield "two_narrow", two_masks(p, seed)
    for t0, t1 in ((-10, 3), (3, 10)):
        for s0, s1 in ((0.1, 0.4), (0.4, 1.4), (1.4, 2.0)):
            name = f"one_wide_t{t0}_{t1}_s{s0}_{s1}"
            yield name, two_masks(p, seed, (t0, t1, s0, s1))
    yield "moderate", mixed(p, "moderate", PEAK, SPLIT)
    for kind in ("band", "turn_early", "turn_late"):
        yield kind, mixed(p, kind, SPLIT, 1.0)
    yield "comb", mixed(p, "comb", 1.0, 1.0)


def run(write=False):
    rows = []
    for seed in SEEDS:
        p = Problem(seed, GAP)
        for kind, (margin, count) in cases(p, seed):
            if not (np.isfinite(margin) and margin > MARGIN and count > 0):
                raise ValueError(f"failed exclusion on {seed}, {kind}")
            rows.append(dict(episode=seed, case=kind, boxes=count, margin=margin))
            print(seed, kind, count, f"{margin:.8g}", flush=True)
    if write:
        write_csv(TABLE, rows)
    with TABLE.open(newline="") as f:
        for old, row in zip(csv.DictReader(f), rows, strict=True):
            if (old["case"] != row["case"] or int(old["episode"]) != row["episode"]
                    or int(old["boxes"]) != row["boxes"]
                    or not np.isclose(float(old["margin"]), row["margin"], atol=1e-8)):
                raise ValueError(f"published audit differs at {row}")
    print(f"Verified all {len(rows)} cases at gap {GAP} dB for {SEEDS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the compact audit after checking every case")
    run(parser.parse_args().write)
