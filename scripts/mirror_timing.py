"""Measure post-initialization CPU cost on the same walk-dev starts and radii.

Run with --runs to time the walks again. The default checks the published
budget, count ranges and scores against the primary walk table.
CPU seconds depend on hardware. They are recorded observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from carrier.render import parse
from scripts.mirror_edits import Objective, response, walk
from scripts.mirror_pairs import DATA
from scripts.mirror_starts import experiment, fingerprint
from scripts.report_mirror_edits import WALKS
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "timing.csv"
BUDGETS = (("random", 50), ("additive", 50), ("slope", 50), ("target", 50),
           ("bound", 50), ("exact", 50), ("slope", 100), ("exact", 100), ("random", 400))


def measure(obj, initial, seed, cap, rule, steps):
    """Each walk starts with an empty impulse cache, including the short ones."""
    response.cache_clear()
    t = time.process_time_ns()
    _, path, counts = walk(obj, initial, seed, rule, steps)
    elapsed = (time.process_time_ns() - t) / 1e9
    return dict(episode=seed, rule=rule, rounds=steps, **counts,
                impulses=response.cache_info().misses, seconds=elapsed,
                gap=round(float(cap - path[-1]), 9))


def collect(folder):
    if any(os.environ.get(key) != "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("use OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 for the timing comparison")
    episodes, bank, starts = experiment()
    folder.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(Path(__file__).read_bytes() + fingerprint().encode()).hexdigest()
    # Exercise the scoring code before timing it. The per-walk response cache
    # is cleared again by measure. Shuffle execution order within each episode.
    _, x, s, _ = episodes[0]
    warm = Objective(x, s)
    for rule, _ in BUDGETS:
        walk(warm, parse(bank[starts["gradient"][0]]), 0, rule, 2)
    for i, x, s, cap in episodes:
        path = folder / f"{i:03}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["signature"] != signature or saved["episode"] != i:
                raise ValueError("different timing protocol or episode")
            rows = saved["rows"]
        else:
            initial = parse(bank[starts["gradient"][i]])
            obj = Objective(x, s)
            rows = [None] * len(BUDGETS)
            for j in np.random.default_rng([908, i]).permutation(len(rows)):
                rows[j] = measure(obj, initial, i, cap, *BUDGETS[j])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(signature=signature, episode=i, rows=rows), allow_nan=False))
            tmp.replace(path)
            print("episode", i, "CPU seconds", round(sum(r["seconds"] for r in rows), 3), flush=True)
        yield from rows


def verify(table, walks):
    for rule, budget in BUDGETS:
        rows = table[(table["rule"] == rule) & (table["rounds"] == budget)]
        original = walks[walks["rule"] == rule]
        np.testing.assert_array_equal(rows["episode"], np.arange(200))
        np.testing.assert_array_equal(rows["episode"], original["episode"])
        np.testing.assert_allclose(rows["gap"], original[f"gap_{budget}"], rtol=0, atol=1e-7)
        if not np.all(np.isfinite(rows["seconds"]) & (rows["seconds"] > 0)):
            raise ValueError("invalid timing")
        for key in ("ranked", "checked", "programs", "accepted"):
            if (rows[key] < 0).any() or (rows[key] > original[key]).any():
                raise ValueError(f"invalid {key} count")
            if budget == 400:
                np.testing.assert_array_equal(rows[key], original[key])
        if rule == "random" and (rows["impulses"] != 0).any():
            raise ValueError("random control should skip the impulse cache")
        print(rule, budget, int((rows["gap"] <= 3).sum()),
              *(float(np.median(rows[k])) for k in ("ranked", "checked", "impulses", "seconds")))
    if len(table) != 200 * len(BUDGETS):
        raise ValueError("unexpected rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="collect measurements in a new local directory")
    args = parser.parse_args()
    if args.runs:
        write_csv(TABLE, collect(args.runs))
    timing, walks = (np.genfromtxt(p, delimiter=",", names=True, dtype=None) for p in (TABLE, WALKS))
    verify(timing, walks)


if __name__ == "__main__":
    main()
