"""Continue the current-pair gradient search to a repeated state or 32 scans."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.exec_literal import run_cascade, run_literal
from carrier.metrics import si_snr
from scripts.mirror_pairs import BANK, episode_data
from scripts.mirror_vocabulary import coefficients, dictionary, responses, save

LIMIT = 32


def revisits(path):
    """Return the earlier 1-based round with identical sources and next free node."""
    for i in range(len(path) - 3, -1, -2):
        if tuple(path[i]) == tuple(path[-1]):
            return i + 1
    return 0


def extend(sources, signals, paths, cache=None, folder=None, limit=LIMIT, block=256):
    """Extend every path with exactly the slope rule, even after it loses ground."""
    n = len(signals[0][0])
    paths = [[list(pair) for pair in path] for path in paths]
    if any(len(path) != 4 for path in paths) or len(paths) != len(signals):
        raise ValueError("expected four starting pairs per signal")
    for step in range(4, limit):
        active = [i for i, path in enumerate(paths) if not revisits(path)]
        if not active:
            break
        checkpoint = folder / f"scan-{step}.json" if folder else None
        if checkpoint is not None and checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            start = state["offset"]
            if state["active"] != active:
                raise ValueError("different starting states")
            values, picks = np.array(state["values"]), np.array(state["picks"])
        else:
            start = 0
            values = np.full(len(active), -np.inf)
            picks = np.zeros(len(active), dtype=int)
        free = step % 2
        if start < len(sources):
            rows = []
            for i in active:
                x, s = signals[i]
                ab = paths[i][-1]
                w = run_literal(sources[ab[1 - free]], x)
                y = run_cascade([sources[k] for k in ab], x)
                rows.append(coefficients(w, s, y, "slope")[0])
            grads = np.stack(rows)
            for j in range(start, len(sources), block):
                h = responses(cache, sources[j:j + block], n)
                scores = grads @ h.T
                k = scores.argmax(axis=1)
                v = scores[np.arange(len(active)), k]
                improve = v > values
                values[improve], picks[improve] = v[improve], j + k[improve]
                if checkpoint is not None and (j + len(h) == len(sources) or j % (8 * block) == 0):
                    save(checkpoint, dict(active=active, offset=j + len(h), values=values.tolist(),
                                          picks=picks.tolist()))
        for i, k in zip(active, picks, strict=True):
            pair = paths[i][-1].copy()
            pair[free] = int(k)
            paths[i].append(pair)
        if checkpoint is not None:
            print(step + 1, "active", len(active), flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/vocab"))
    args = parser.parse_args()
    path = args.out / "choices-0-200.json"
    warm = [r for r in json.loads(path.read_text()) if r["rule"] == "slope"]
    if [r["episode"] for r in warm] != list(range(200)):
        raise ValueError("first run python -m scripts.mirror_vocabulary")
    signature = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes() + path.read_bytes())
    folder = args.out / ("extension-" + signature.hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    cache = next(args.out.glob("0-200-*/responses"), folder / "responses")
    cache.mkdir(exist_ok=True)
    keys, sources = dictionary()
    signals = [(x, s) for _, x, s, _ in episode_data(0, 200)]
    paths = extend(sources, signals, [r["ids"] for r in warm], cache, folder)
    results = []
    for i, x, s, cap in episode_data(0, 200):
        values = []
        for a, b in paths[i]:
            gap = cap - si_snr(run_cascade([sources[a], sources[b]], x), s)
            values.append([*keys[a], *keys[b], gap])
        results.append(dict(episode=i, rows=values, revisit=revisits(paths[i])))
    save(args.out / "extension.json", results)
    print("Within 3 dB", sum(min(row[-1] for row in r["rows"]) <= 3 for r in results))


if __name__ == "__main__":
    main()
