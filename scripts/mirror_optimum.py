"""Best achievable pair over every copied-width mask on walk-dev.

Use a single-mask necessary condition before the existing pair screen. It
relaxes the unknown partner to *any* per-bin gain between FLOOR and one,
so rejecting a first mask rules out all its partners. The screen applies
specifically to the band masks in this dictionary, not arbitrary families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import GRAMMAR
from carrier.metrics import si_snr, trim_edges
from scripts.mirror_pairs import (
    BANK, episode_data, finalists, orthogonal_unit, pair_scores, projection_weights,
)
from scripts.mirror_vocabulary import dictionary, responses, save


def necessary(x, s, incumbent):
    """If both linear forms on H_A are positive, no H_B can reach incumbent."""
    n = len(x)
    t = trim_edges(s)
    t = t / np.linalg.norm(t)
    q = orthogonal_unit(trim_edges(x), [t])
    if q is None:
        raise ValueError("input perfectly reconstructs target")
    X = np.fft.rfft(x)
    tau = 10**(-incumbent / 20)
    wq = projection_weights(X, q, n)
    wt = projection_weights(X, t, n)
    w = np.stack([wq - tau * wt, wq + tau * wt])
    # H_A is nonnegative. Minimize each term independently over H_B.
    bound = np.minimum(GRAMMAR.floor * w, w)
    return bound, 1e-8 * (1 + np.linalg.norm(x)) * (1 + tau)


def eligible(h, forms, slack):
    if h.min() < GRAMMAR.floor - 1e-10 or h.max() > 1 + 1e-10:
        raise ValueError("need non-amplifying responses within the mask floor")
    return ((forms @ h.T).reshape(-1, 2, len(h)) <= slack[:, None, None]).any(axis=1)


def solve_subset(x, s, h, incumbent):
    """Score all surviving diagonals and the possible off-diagonal improvements."""
    i, j, counts = finalists(x, s, h, h**2, incumbent)
    diag = np.arange(len(h))
    u, v = np.concatenate((diag, i)), np.concatenate((diag, j))
    scores = pair_scores(np.fft.rfft(x), s, h, u, v)
    k = int(scores.argmax())
    if scores[k] < incumbent - 1e-7:
        raise AssertionError("screen lost the incumbent")
    return int(u[k]), int(v[k]), float(scores[k]), counts


def prepare(sources, cache, folder, forms, slack, block=256):
    """Stream the impulse table in blocks. Each Boolean block can be resumed."""
    keep = np.empty((len(slack), len(sources)), dtype=bool)
    blocks = []
    for j in range(0, len(sources), block):
        chunk = sources[j:j + block]
        digest = hashlib.sha256("".join(chunk).encode()).hexdigest()
        path = cache / f"{SIGNAL.n}-{digest}.npy"
        blocks.append((j, j + len(chunk), path))
        flags = folder / f"eligible-{j}.npy"
        if not flags.exists() or not path.exists():
            h = responses(cache, chunk, SIGNAL.n)
            valid = eligible(h, forms, slack)
            tmp = flags.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, valid, allow_pickle=False)
            tmp.replace(flags)
        keep[:, j:j + len(chunk)] = np.load(flags, allow_pickle=False)
    return blocks, keep


def subset(blocks, ids):
    out = np.empty((len(ids), SIGNAL.n // 2 + 1))
    for start, stop, path in blocks:
        a, b = ids.searchsorted([start, stop])
        if a < b:
            h = np.load(path, mmap_mode="r", allow_pickle=False)
            out[a:b] = h[ids[a:b] - start]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/vocab"))
    args = parser.parse_args()
    path = args.out / "choices-0-200.json"
    warm = [r for r in json.loads(path.read_text()) if r["rule"] == "slope"]
    if [r["episode"] for r in warm] != list(range(200)):
        raise ValueError("first run python -m scripts.mirror_vocabulary")
    signature = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes() + path.read_bytes())
    folder = args.out / ("optimum-" + signature.hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    cache = next(args.out.glob("0-200-*/responses"), folder / "responses")
    cache.mkdir(exist_ok=True)
    keys, sources = dictionary()
    forms, slack, initial = [], [], []
    for i, x, s, _ in episode_data(0, 200):
        seed_pairs = warm[i]["ids"]
        values = [si_snr(run_cascade([sources[a], sources[b]], x), s) for a, b in seed_pairs]
        k = int(np.argmax(values))
        initial.append((seed_pairs[k], values[k]))
        w, tol = necessary(x, s, values[k])
        forms.extend(w)
        slack.append(tol)
    blocks, keep = prepare(sources, cache, folder, np.stack(forms), np.array(slack))
    del forms
    print("eligible masks per episode", np.quantile(keep.sum(axis=1), [0, 0.5, 1]), flush=True)
    output = [None] * len(warm)
    # Visit the prior misses first. The solve uses only waveforms and the incumbent.
    for i in sorted(range(len(warm)), key=lambda j: min(warm[j]["gaps"]), reverse=True):
        result = folder / f"{i:03}.json"
        if result.exists():
            output[i] = json.loads(result.read_text())
            continue
        _, x, s, cap = next(episode_data(i, i + 1))
        pair, value = initial[i]
        if not keep[i, pair].all():
            raise AssertionError("single-mask relaxation lost the incumbent")
        ids = np.flatnonzero(keep[i])
        h = subset(blocks, ids)
        a, b, score, counts = solve_subset(x, s, h, value)
        del h
        u, v = int(ids[a]), int(ids[b])
        actual = si_snr(run_cascade([sources[u], sources[v]], x), s)
        if not np.isfinite(actual) or abs(score - actual) > 1e-7:
            raise AssertionError("optimum failed source verification")
        row = dict(episode=i, a=keys[u], b=keys[v], eligible=len(ids),
                   counts=counts, gap=cap - actual, error=abs(score - actual))
        save(result, row)
        output[i] = row
        print(i, len(ids), counts[-1], round(cap - value, 4), round(cap - actual, 4), flush=True)
    save(args.out / "optimum.json", output)


if __name__ == "__main__":
    main()
