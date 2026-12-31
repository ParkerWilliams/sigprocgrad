"""A one-call control with arbitrary independent FFT gains in [F, 1].

The raw input residual supplies one direction. For each threshold, the two
linear inequalities have exact vertex minimizers. A verified lower bound on
gap suffices here even if a different direction could strengthen the bound.
"""

from __future__ import annotations

import argparse

import numpy as np

from carrier.config import SIGNAL
from carrier.metrics import trim_edges
from scripts.mirror_envelopes import F
from scripts.mirror_pairs import DATA, projection_weights
from scripts.mirror_witness import Problem, Region
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "single.csv"


def single_bound(seed):
    p = Problem(seed, 0)
    box = Region(np.full_like(p.d, F), np.ones_like(p.d))
    raw = trim_edges(p.x)
    residual = raw - (raw @ p.t) * p.t
    q = (1 - 1e-8) * residual / np.linalg.norm(residual)
    w = projection_weights(p.X, q, p.n)
    u = projection_weights(p.X, p.t, p.n)

    # For each output y the limiting inequality subtracts tau * |<t, y>|.
    # Bisection searches for a strong bound using this fixed direction.
    lo, hi = 0.0, 1_000.0
    for _ in range(42):
        tau = (lo + hi) / 2
        margin = min(a @ box.minimizing_gains(a) for a in (w - tau * u, w + tau * u))
        if margin > 1e-4:
            lo = tau
        else:
            hi = tau
    if lo <= 0:
        raise ValueError("no positive exclusion found")
    gap = np.floor(1000 * (p.cap + 20 * np.log10(lo))) / 1000
    p.tau = 10**((gap - p.cap) / 20)
    # Recompute both inequalities at the reported rounded threshold using
    # full FFTs and the actual time-domain minimizers.
    positive = p.verify(q, box, 1)
    negative = p.verify(q, box, -1)
    return dict(episode=seed, gap_lower=gap, positive=positive, negative=negative)


def run(write=False):
    rows = [single_bound(i) for i in range(SIGNAL.walk_dev_seeds[1])]
    if write:
        write_csv(TABLE, rows)
    stored = np.genfromtxt(TABLE, names=True, delimiter=",")
    for key in rows[0]:
        np.testing.assert_allclose(stored[key], [r[key] for r in rows], atol=1e-8, rtol=0)
    print("One-call gap lower bounds in dB (minimum, median, maximum)",
          np.percentile(stored["gap_lower"], [0, 50, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rebuild the audit")
    run(parser.parse_args().write)
