"""Form complementary band edges by copying one printed bandwidth per program.

The repeated-mask comparison considers the full Cartesian product of template
(center, edge) pairs and bandwidths. Only the supervised signal pair is used
for search. Generate the reference separately for reporting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import Program
from carrier.metrics import si_snr, trim_edges
from carrier.render import parse, render
from scripts.mirror_pairs import episode_data, load_sources, orthogonal_unit, projection_weights
from scripts.repeated_source import WIDTHS, impulse_responses, propose, uphill_bin


def masks():
    sources, ids = load_sources()
    parsed = {int(i): parse(src) for i, src in zip(ids, sources, strict=True)}
    return {i: p for i, p in parsed.items() if p.name == "band_mask"}


def vocabulary(bank):
    """Keep the first original source ID for each distinct template and donor."""
    template, donor = {}, {}
    for i, p in bank.items():
        c, w, e = p.slots
        template.setdefault((c, e), i)
        donor.setdefault(w, i)
    return template, donor


def copy_width(bank, recipe):
    i, j = recipe
    p = bank[i]
    c, _, e = p.slots
    return Program(p.fid, (c, bank[j].slots[1], e))


def edge_error(offset, edge):
    """Integrated absolute distance from one logistic transition to a hard step."""
    d = abs(offset)
    return d + 2 * edge * np.log1p(np.exp(-d / edge))


def bracket(template, donor, center, width):
    """Choose the lower edge from above center, the upper edge from below."""
    centers, edges = np.array(list(template)).T
    widths = np.array(list(donor))
    recipes = []
    for sign in (1, -1):
        distance = sign * (centers - center)
        eligible = (distance >= 0) & (distance <= center / 4)
        if not eligible.any():
            raise ValueError("missing a center on one side in the local vocabulary")
        desired = 2 * distance + width
        nearest = abs(desired[:, None] - widths).argmin(axis=1)
        error = edge_error((desired - widths[nearest]) / 2, edges)
        i = int(np.where(eligible, error, np.inf).argmin())
        recipes.append((list(template.values())[i], list(donor.values())[nearest[i]]))
    return recipes


def choose(bank, template, donor, x, s):
    """Four choices, retaining the single 4 Hz choice as a separate result."""
    k = uphill_bin(x, s)
    center = k * SIGNAL.fs / len(x)
    recipes = [bracket(template, donor, center, width) for width in WIDTHS]
    pairs = [[copy_width(bank, r) for r in ab] for ab in recipes]
    scores = [si_snr(run_cascade(list(map(render, pair)), x), s) for pair in pairs]
    fixed = WIDTHS.index(4)
    i = int(np.argmax(scores))
    # Repeats and direct writing are independent checks after selection.
    repeats = [run_cascade([render(p)] * 2, x) for p in pairs[fixed]]
    direct = propose(k, len(x))[fixed]
    row = dict(bin=k, peak=int(abs(np.fft.rfft(s)).argmax()),
               direct=si_snr(run_cascade([direct] * 2, x), s),
               fixed=recipes[fixed], scores=scores, chosen=recipes[i], width=WIDTHS[i],
               repeats=[si_snr(y, s) for y in repeats])
    return row, repeats


def projections(x, s, repeats):
    """Target and up to three orthogonal residual axes for screening repeats."""
    X = np.fft.rfft(x)
    t = trim_edges(s)
    axes = [t / np.linalg.norm(t)]
    for y in [x, *repeats]:
        v = orthogonal_unit(trim_edges(y), axes)
        if v is not None:
            axes.append(v)
    w = np.zeros((4, len(X)))
    for j, axis in enumerate(axes):
        w[j] = projection_weights(X, axis, len(x))
    return w


def grid_search(bank, recipes, waves, targets, rows, probes, block=256, verbose=False):
    """Best repeated width copy over the entire bank, in bounded RAM.

    The residual projections only reject losing pairs. Score all survivors
    under the trimmed metric and verify each winner via the printed function.
    """
    n = waves.shape[1]
    X = np.fft.rfft(waves)
    value = np.array([max(row["repeats"]) for row in rows])
    best = [row["fixed"][np.argmax(row["repeats"])] for row in rows]
    slack = (1 + np.linalg.norm(waves, axis=1)) * 1e-8
    counts = np.zeros(len(rows), dtype=int)
    for start in range(0, len(recipes), block):
        chunk = recipes[start:start + block]
        src = [render(copy_width(bank, recipe)) for recipe in chunk]
        repeated = impulse_responses(src, n)**2
        a, *residual = (w @ repeated.T for w in probes)
        upper = (abs(a) + slack[:, None]) * 10**(-value[:, None] / 20) + slack[:, None]
        possible = sum(axis**2 for axis in residual) <= upper**2
        counts += possible.sum(axis=1)
        i, j = np.nonzero(possible)
        for begin in range(0, len(i), 32):
            u = i[begin:begin + 32]
            v = j[begin:begin + 32]
            out = np.fft.irfft(X[u] * repeated[v], n=n)
            scores = si_snr(out, targets[u])
            # More than one improvement for one episode can share a batch.
            for p, q, score in zip(u, v, scores, strict=True):
                if score > value[p]:
                    best[p], value[p] = chunk[q], score
        if verbose:
            print(start + len(chunk), int(counts.sum()), flush=True)
    for i, (row, recipe) in enumerate(zip(rows, best, strict=True)):
        p = copy_width(bank, recipe)
        actual = si_snr(run_cascade([render(p)] * 2, waves[i]), targets[i])
        if abs(actual - value[i]) > 1e-7:
            raise ValueError("repeated-grid verification failed")
        row.update(grid=recipe, grid_score=actual, survivors=int(counts[i]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/widths"))
    args = parser.parse_args()
    bank = masks()
    template, donor = vocabulary(bank)
    grid = [(i, j) for i in template.values() for j in donor.values()]
    print(len(template), "templates x", len(donor), "widths =", len(grid), flush=True)
    episodes = list(episode_data(args.start, args.stop))
    rows, probes = [], []
    for seed, x, s, cap in episodes:
        row, repeats = choose(bank, template, donor, x, s)
        row.update(episode=seed, cap=cap)
        rows.append(row)
        probes.append(projections(x, s, repeats))
    waves, targets = (np.stack([ep[j] for ep in episodes]) for j in (1, 2))
    grid_search(bank, grid, waves, targets, rows, np.stack(probes, axis=1), verbose=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = args.out / f"{row['episode']:03}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    main()
