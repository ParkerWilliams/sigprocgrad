"""Separate the effect of a good starting program from the subsequent edits.

Use one fixed permutation of all 200 starting programs so the histogram is
unchanged. Also run a control that uses only target matching for both the
initial program and all subsequent edits. These are separate reruns, even
when two starts agree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.render import parse
from scripts import mirror_edits
from scripts.mirror_edits import Objective, measure
from scripts.mirror_pairs import BANK, episode_data, load_sources
from scripts.repeated_source import impulse_responses, rank_programs

# Published label -> (how to initialize, how to rank subsequent moves)
CONTROLS = {
    "shuffle_random": ("shuffle", "random"),
    "shuffle_slope": ("shuffle", "slope"),
    "target_only": ("target", "target"),
}


def fingerprint():
    data = Path(__file__).read_bytes() + Path(mirror_edits.__file__).read_bytes() + BANK.read_bytes()
    return hashlib.sha256(data).hexdigest()


def permutation(size):
    return np.random.default_rng(906).permutation(size)


def starters(sources, ids, waves, targets):
    """Choose from the original bank. Return zero-based decoder row IDs."""
    h = impulse_responses(sources, waves.shape[1])
    squared = h**2
    initial = {}
    for ref in ("gradient", "target"):
        scores = rank_programs(waves, targets, h, squared, ref)
        initial[ref] = ids[scores.argmax(axis=1)]
    initial["shuffle"] = initial["gradient"][permutation(len(waves))]
    return initial


def experiment():
    sources, ids = load_sources()
    episodes = list(episode_data(0, SIGNAL.walk_dev_seeds[1]))
    x, s = (np.stack([row[j] for row in episodes]) for j in (1, 2))
    starts = starters(sources, ids, x, s)
    return episodes, dict(zip(ids, sources, strict=True)), starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/starts"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=SIGNAL.walk_dev_seeds[1])
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= SIGNAL.walk_dev_seeds[1]:
        parser.error("expected a nonempty walk-dev interval")
    episodes, bank, starts = experiment()
    args.out.mkdir(parents=True, exist_ok=True)
    signature = fingerprint()
    for seed, x, s, cap in episodes[args.start:args.stop]:
        path = args.out / f"{seed:03}.json"
        row = dict(episode=seed, fingerprint=signature, results={})
        if path.exists():
            row = json.loads(path.read_text())
            if row["fingerprint"] != signature or row["episode"] != seed:
                raise ValueError("different starting protocol in output directory")
        obj = Objective(x, s)
        for name, (init, rule) in CONTROLS.items():
            if name in row["results"]:
                continue
            anchor = int(starts[init][seed])
            result = measure(obj, parse(bank[anchor]), seed, cap, rule)
            row["results"][name] = dict(initial=anchor, **result)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, name, anchor, result["first"], round(result["gaps"][-1], 4), flush=True)


if __name__ == "__main__":
    main()
