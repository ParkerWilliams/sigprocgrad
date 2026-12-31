"""Exact one-node replacements for comparison with surrogate rankings.

Start from the same AA as the gradient rule. At each round fix one member
and find the best partner from the copied-width dictionary. This does not
optimize both choices jointly. The warm start comes from mirror_vocabulary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.exec_literal import run_cascade, run_literal
from carrier.metrics import si_snr
from scripts.mirror_pairs import BANK, episode_data
from scripts.mirror_vocabulary import dictionary, responses, save
from scripts.mirror_widths import projections


def replace(sources, signals, previous, step, cache=None, state_file=None, block=256):
    """Maximize the trimmed score over all replacements of the free node."""
    if step not in (1, 2, 3):
        raise ValueError("expected one of the three partner replacements")
    n = len(signals[0][0])
    waves, targets, probes = [], [], []
    free = step % 2
    for (x, s), old in zip(signals, previous, strict=True):
        fixed = old[1 - free]
        w = run_literal(sources[fixed], x)
        y = run_cascade([sources[j] for j in old[:2]], x)
        waves.append(w)
        targets.append(s)
        probes.append(projections(w, s, [y, x]))
    probes = np.stack(probes, axis=1)
    targets = np.stack(targets)
    X = np.fft.rfft(np.stack(waves))
    slack = (1 + np.linalg.norm(waves, axis=1))[:, None] * 1e-8
    del waves
    if state_file is not None and state_file.exists():
        state = json.loads(state_file.read_text())
        start = state["offset"]
        value, choice, count = (np.asarray(state[k]) for k in ("value", "choice", "count"))
    else:
        start = 0
        value = np.array([row[2] for row in previous])
        choice = np.array([row[free] for row in previous])
        count = np.zeros(len(value), dtype=int)
    for j in range(start, len(sources), block):
        h = responses(cache, sources[j:j + block], n)
        a, *resid = (w @ h.T for w in probes)
        threshold = (abs(a) + slack) * 10**(-value[:, None] / 20) + slack
        viable = sum(q**2 for q in resid) <= threshold**2
        count += viable.sum(axis=1)
        i, k = np.nonzero(viable)
        for first in range(0, len(i), 32):
            u, v = i[first:first + 32], k[first:first + 32]
            out = np.fft.irfft(X[u] * h[v], n=n)
            scores = si_snr(out, targets[u])
            for ep, idx, score in zip(u, v, scores, strict=True):
                if score > value[ep] + 1e-10:
                    choice[ep], value[ep] = j + idx, score
        if state_file is not None:
            save(state_file, dict(offset=j + len(h), choice=choice.tolist(),
                                  value=value.tolist(), count=count.tolist()))
            if j % (block * 10) == 0:
                print(step + 1, "scanned", j + len(h), "finalists", int(count.sum()), flush=True)
    result = []
    for i, (x, s) in enumerate(signals):
        chosen = list(previous[i][:2])
        chosen[free] = int(choice[i])
        score = si_snr(run_cascade([sources[k] for k in chosen], x), s)
        if abs(score - value[i]) > 1e-7:
            raise AssertionError("literal and screened scores disagree")
        result.append([*chosen, score])
    return result, count.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/vocab"))
    args = parser.parse_args()
    path = args.out / "choices-0-200.json"
    warm = [r for r in json.loads(path.read_text()) if r["rule"] == "gradient"]
    if [r["episode"] for r in warm] != list(range(200)):
        raise ValueError("first run python -m scripts.mirror_vocabulary")
    keys, sources = dictionary()
    signature = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes() + path.read_bytes())
    folder = args.out / ("coordinate-" + signature.hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    cache = next(args.out.glob("0-200-*/responses"), folder / "responses")
    cache.mkdir(exist_ok=True)
    signals, initial, caps = [], [], []
    for i, x, s, cap in episode_data(0, 200):
        a, b = warm[i]["ids"][0]
        score = si_snr(run_cascade([sources[a], sources[b]], x), s)
        if a != b or abs(cap - score - warm[i]["gaps"][0]) > 1e-7:
            raise ValueError("invalid warm start")
        signals.append((x, s))
        initial.append([a, b, score])
        caps.append(cap)
    rounds = [initial]
    counts = []
    for step in range(1, 4):
        final = folder / f"round-{step}.json"
        if not final.exists():
            trial, count = replace(sources, signals, rounds[-1], step, cache,
                                   folder / f"partial-{step}.json")
            save(final, dict(trial=trial, count=count))
        state = json.loads(final.read_text())
        rounds.append(state["trial"])
        counts.append(state["count"])
    rows = []
    for i, cap in enumerate(caps):
        a, b = rounds[-1][i][:2]
        rows.append(dict(episode=i, rule="exact", a=keys[a], b=keys[b],
                         gaps=[cap - r[i][2] for r in rounds],
                         ids=[r[i][:2] for r in rounds], finalists=[q[i] for q in counts]))
    save(args.out / "exact.json", rows)
    print("successes", (np.array([row["gaps"] for row in rows]) <= 3).sum(axis=0))


if __name__ == "__main__":
    main()
