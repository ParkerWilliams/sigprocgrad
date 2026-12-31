"""Four bank scans over programs whose only edit copies an existing bandwidth.

No peak bin, target width or frequency labels. Candidate programs are created
before any supervision. Scores use execution of the actual selected sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.exec_literal import run_cascade, run_literal
from carrier.metrics import si_snr, trim_edges
from carrier.render import render
from scripts.mirror_pairs import BANK, episode_data, projection_weights, weights
from scripts.mirror_widths import copy_width, masks, vocabulary
from scripts.repeated_source import impulse_responses, response_gradient

RULES = ("gradient", "target", "slope", "bound", "projection")


def dictionary():
    bank = masks()
    templates, donors = vocabulary(bank)
    keys = [(a, b) for a in templates.values() for b in donors.values()]
    return keys, [render(copy_width(bank, pair)) for pair in keys]


def coefficients(w, s, y, rule):
    """Form one to three adjoint vectors, then score by matrix products."""
    n = len(w)
    spectrum = np.fft.rfft(w)
    power = weights(n) * abs(spectrum)**2
    if rule == "gradient":
        # Previous method at the output of the fixed partner.
        return response_gradient(w, s), power
    t = trim_edges(s)
    t = t / np.linalg.norm(t)
    if rule == "slope":
        # First derivative at the current *pair* toward a real replacement.
        z = trim_edges(y)
        a = t @ z
        residual = z - a * t
        q = t / a - residual / (residual @ residual)
        return (projection_weights(spectrum, q, n),)
    target = projection_weights(spectrum, t, n)
    if rule == "target":
        return target, power
    edge = y.copy()
    trim_edges(edge)[:] = 0
    cross = weights(n) * (spectrum * np.fft.rfft(edge).conj()).real
    return target, power, cross, edge @ edge


def rank(coeffs, h, h2, rule):
    """Scores are for ordering within a row. Bounds return correlation."""
    dot = coeffs[0] @ h.T
    if rule == "slope":
        return dot
    energy = coeffs[1] @ h2.T
    if rule in ("bound", "projection"):
        cross = coeffs[2] @ h.T
        base = coeffs[3][:, None]
        if rule == "bound":
            energy += base - 2 * cross
        else:
            # Subtract a lower bound on the energy in the discarded edges.
            energy -= np.divide(cross**2, base, where=base > 0, out=np.zeros_like(cross))
        dot = abs(dot)
    if np.any(energy <= 0):
        raise FloatingPointError("degenerate candidate energy")
    return dot / np.sqrt(energy)


def responses(cache, chunk, n):
    """Cache small blocks by source content. The full dictionary needs ~0.86 GB."""
    if cache is None:
        return impulse_responses(chunk, n)
    digest = hashlib.sha256("".join(chunk).encode()).hexdigest()
    path = cache / f"{n}-{digest}.npy"
    if not path.exists():
        arr = impulse_responses(chunk, n)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
        tmp.replace(path)
        return arr
    return np.load(path, allow_pickle=False)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def search(sources, pairs, folder=None, block=256):
    """One scan for each rule in each round. The optimizer sees (x,s) only."""
    n = len(pairs[0][0])
    size = len(pairs)
    result = {name: [] for name in RULES}
    if folder is not None:
        cache = folder / "responses"
        cache.mkdir(parents=True, exist_ok=True)
    else:
        cache = None
    for step in range(4):
        path = folder / f"round-{step}.json" if folder is not None else None
        if path is not None and path.exists():
            result = json.loads(path.read_text())
            continue
        active = RULES if step else ("gradient", "target")
        weights_by_rule = {}
        for name in active:
            rows = []
            for i, (x, s) in enumerate(pairs):
                if step:
                    a, b = result[name][-1][i][:2]
                    partner = a if step % 2 else b
                    w = run_literal(sources[partner], x)
                    y = run_cascade([sources[a], sources[b]], x)
                else:
                    w, y = x, None
                rows.append(coefficients(w, s, y, name))
            weights_by_rule[name] = [np.stack(col) for col in zip(*rows, strict=True)]
        del rows
        scan = folder / f"scan-{step}.json" if folder is not None else None
        if scan is not None and scan.exists():
            state = json.loads(scan.read_text())
            start = state["offset"]
            best = {name: np.array(state[name]) for name in active}
        else:
            start = 0
            best = {name: np.tile([-np.inf, -1.0], (size, 1)) for name in active}
        for j in range(start, len(sources), block):
            h = responses(cache, sources[j:j + block], n)
            h2 = h**2
            for name in active:
                table = rank(weights_by_rule[name], h, h2, name)
                idx = table.argmax(axis=1)
                value = table[np.arange(size), idx]
                improve = value > best[name][:, 0]
                best[name][improve, 0] = value[improve]
                best[name][improve, 1] = j + idx[improve]
            if scan is not None:
                save(scan, dict(offset=j + len(h), **{k: v.tolist() for k, v in best.items()}))
                if j % (10 * block) == 0:
                    print("round", step + 1, "scanned", j + len(h), flush=True)
        del weights_by_rule
        for name in RULES:
            selected = best[name if name in active else "gradient"]
            outcomes = []
            for i, (x, s) in enumerate(pairs):
                k = int(selected[i, 1])
                if step == 0:
                    a, b = k, k
                elif step % 2:
                    a, b = result[name][-1][i][0], k
                else:
                    a, b = k, result[name][-1][i][1]
                score = si_snr(run_cascade([sources[a], sources[b]], x), s)
                if step and name in ("bound", "projection"):
                    if score < result[name][-1][i][2] - 1e-7:
                        raise AssertionError("a tight lower bound worsened the accepted score")
                outcomes.append((a, b, score))
            result[name].append(outcomes)
        if path is not None:
            save(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/vocab"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes()).hexdigest()
    folder = args.out / f"{args.start}-{args.stop}-{signature[:16]}"
    folder.mkdir(exist_ok=True)
    episodes = list(episode_data(args.start, args.stop))
    keys, sources = dictionary()
    signals = [(x, s) for _, x, s, _ in episodes]
    results = search(sources, signals, folder)
    records = []
    for name, trials in results.items():
        gaps = []
        for i, (seed, _, _, cap) in enumerate(episodes):
            steps = [r[i] for r in trials]
            values = [cap - score for _, _, score in steps]
            a, b, _ = steps[np.argmin(values)]
            gaps.append(min(values))
            records.append(dict(episode=seed, rule=name, a=keys[a], b=keys[b],
                                gaps=values, ids=[[u, v] for u, v, _ in steps]))
        print(name, round(float(np.median(gaps)), 3), int((np.array(gaps) <= 3).sum()))
    save(args.out / f"choices-{args.start}-{args.stop}.json", records)


if __name__ == "__main__":
    main()
