"""Separate the reference waveform, candidate normalization and initialization.

Use a common AA, then run the 3 x 2 experiment for six replacements. Also
carry the original target-only start forward. Recompute the published arms
to check that these controls use the same choices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from scripts.mirror_choice import CONTROLS, STEPS, select
from scripts.mirror_pairs import BANK, episode_data
from scripts.mirror_vocabulary import dictionary, save


def compare(sources, signals, initial, rule, cache=None, folder=None):
    pairs = [list(pair) for pair in initial]
    if len(pairs) != len(signals) or any(a != b for a, b in pairs):
        raise ValueError("expected an AA warm start for every episode")
    path = [[ab] for ab in pairs]
    for step in range(1, STEPS):
        free = step % 2
        checkpoint = folder / f"{rule}-{step}.json" if folder else None
        if checkpoint is not None and checkpoint.exists():
            picks = json.loads(checkpoint.read_text())
        else:
            picks = select(sources, signals, pairs, free, rule, cache).tolist()
            if checkpoint is not None:
                save(checkpoint, picks)
        for i, choice in enumerate(picks):
            pair = pairs[i].copy()
            pair[free] = choice
            path[i].append(pair)
            pairs[i] = pair
    return path


def reject_losses(sources, keys, signals, initial, cache, folder):
    """Rank from the best accepted state. Record each trial, even when rejected."""
    current = [list(ab) for ab in initial]
    best = np.full(len(current), -np.inf)
    trials = [[] for _ in current]
    for step in range(STEPS):
        free = step % 2
        checkpoint = folder / f"reject-{step}.json"
        if step == 0:
            picks = [a for a, b in current]
        elif checkpoint.exists():
            picks = json.loads(checkpoint.read_text())
        else:
            picks = select(sources, signals, current, free, "slope", cache).tolist()
            save(checkpoint, picks)
        for i, (x, s) in enumerate(signals):
            ab = current[i].copy()
            ab[free] = picks[i]
            score = si_snr(run_cascade([sources[k] for k in ab], x), s)
            trials[i].append([*keys[picks[i]], score])
            if score > best[i] + 1e-9:
                current[i], best[i] = ab, score
    return trials


def rejection_rows(trials):
    for i, _, _, cap in episode_data(0, len(trials)):
        steps = [[a, b, cap - value] for a, b, value in trials[i]]
        yield dict(episode=i, rule="reject", steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/vocab"))
    args = parser.parse_args()
    path = args.out / "choices-0-200.json"
    warm = json.loads(path.read_text())
    signature = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes() + path.read_bytes())
    folder = args.out / ("ablation-" + signature.hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    cache = next(args.out.glob("0-200-*/responses"), folder / "responses")
    cache.mkdir(exist_ok=True)
    keys, sources = dictionary()
    signals = [(x, s) for _, x, s, _ in episode_data(0, 200)]
    results = []
    for rule in CONTROLS:
        start = "target" if rule == "target" else "gradient"
        initial = [r["ids"][0] for r in warm if r["rule"] == start]
        paths = compare(sources, signals, initial, rule, cache, folder)
        if rule in ("gradient", "slope", "target"):
            old = [r["ids"] for r in warm if r["rule"] == rule]
            np.testing.assert_array_equal([row[:4] for row in paths], old)
        gaps = []
        for i, x, s, cap in episode_data(0, 200):
            steps = []
            for j, pair in enumerate(paths[i]):
                gap = cap - si_snr(run_cascade([sources[k] for k in pair], x), s)
                steps.append([*keys[pair[j % 2]], gap])
            results.append(dict(episode=i, rule=rule, steps=steps))
            gaps.append([r[-1] for r in steps])
        best = np.minimum.accumulate(gaps, axis=1)
        print(rule, (best <= 3).sum(axis=0), np.median(best, axis=0).round(3), flush=True)
    save(args.out / "ablation.json", results)
    initial = [r["ids"][0] for r in warm if r["rule"] == "gradient"]
    trials = reject_losses(sources, keys, signals, initial, cache, folder)
    save(args.out / "rejection.json", list(rejection_rows(trials)))


if __name__ == "__main__":
    main()
