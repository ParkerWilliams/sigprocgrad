"""Rank real program alternatives and run a supervised two-node search.

For actual use, pass two equal-length waveforms to choose_pair. All
programs in the default library are verified zero-phase band masks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from carrier.exec_literal import run_cascade, run_literal
from carrier.metrics import si_snr
from scripts.mirror_vocabulary import coefficients, dictionary, rank, responses

# (reference for the direction, normalize the candidate by its full norm)
CONTROLS = {
    "gradient": ("gradient", True),
    "partner_raw": ("gradient", False),
    "slope_norm": ("slope", True),
    "slope": ("slope", False),
    "target_common": ("target", True),
    "target_raw": ("target", False),
    "target": ("target", True),
}
STEPS = 7


def select(sources, signals, pairs, free, rule, cache=None, block=256):
    """Return one program index per episode. Only the selected node changes."""
    ref, normalize = CONTROLS[rule]
    rows = []
    for (x, s), ab in zip(signals, pairs, strict=True):
        w = x if ab is None else run_literal(sources[ab[1 - free]], x)
        y = run_cascade([sources[k] for k in ab], x) if ref == "slope" else None
        coeffs = coefficients(w, s, y, ref)
        if normalize and ref == "slope":
            power = coefficients(w, s, None, "target")[1]
            coeffs = (*coeffs, power)
        rows.append(coeffs)
    matrix = [np.stack(col) for col in zip(*rows, strict=True)]
    best = np.full(len(rows), -np.inf)
    picks = np.zeros(len(rows), dtype=int)
    for offset in range(0, len(sources), block):
        h = responses(cache, sources[offset:offset + block], len(signals[0][0]))
        scores = rank(matrix, h, h**2, "gradient") if normalize else matrix[0] @ h.T
        idx = scores.argmax(axis=1)
        val = scores[np.arange(len(rows)), idx]
        better = val > best
        picks[better] = offset + idx[better]
        best[better] = val[better]
    return picks


def choose_pair(x, s, *, scans=STEPS, cache=None, sources=None):
    """Return the best literal score, its two sources and the score trace.

    x and s are one noisy input and its supervised target. Pass a directory
    as cache to reuse impulse responses between scans (0.86 GB at n=8192).
    An optional custom library must consist of canonical, commuting filters
    with real gains. The cache and rankings never use an oracle.
    """
    x, s = np.asarray(x, dtype=np.float64), np.asarray(s, dtype=np.float64)
    if x.ndim != 1 or x.shape != s.shape or not np.isfinite([x, s]).all():
        raise ValueError("expected finite 1-D input and target of equal length")
    if scans < 1:
        raise ValueError("need at least one scan")
    if sources is None:
        _, sources = dictionary()
    if not len(sources):
        raise ValueError("empty program library")
    if cache is not None:
        cache = Path(cache)
        cache.mkdir(exist_ok=True, parents=True)
    pair, best_sources, best = None, None, -np.inf
    history = []
    for step in range(scans):
        rule = "slope" if step else "gradient"
        k = int(select(sources, [(x, s)], [pair], step % 2, rule, cache)[0])
        if pair is None:
            pair = [k, k]
        pair[step % 2] = k
        current = tuple(sources[j] for j in pair)
        value = float(si_snr(run_cascade(current, x), s))
        history.append(value)
        if best_sources is None or value > best:
            best, best_sources = value, current
        if not np.isfinite(value):
            break
    return best, best_sources, history
