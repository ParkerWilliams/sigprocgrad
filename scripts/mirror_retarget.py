"""Request a grid of new frequencies from a single frozen decoder latent.

Use the ordinary 108 Hz readout in the prefix study as a donor. Ask for
other centers while keeping its two trailing values. No encoder, waveform,
task score or response metadata enters any of the subsequent updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from carrier.grammar import Program
from carrier.render import parse, render
from scripts.mirror_prefix import CENTERS, STOP, WEIGHTS, fingerprint, fit_prefix, load_frozen, request
from scripts.mirror_readout import ARCHIVE, literal_source, open_panels

DONOR = 108
PHASES = ("donor", "continue", "neighbor")
CALLS = 100
DEFAULT = Path("runs/mirror/retarget")


def donor(path=ARCHIVE):
    panel = open_panels(path)["prefix"]
    i = CENTERS.index(DONOR)
    src = literal_source(panel["ids"][i])
    if src is None or parse(src).slots != (108.2, 4.05, 0.5008):
        raise ValueError("unexpected donor")
    return torch.from_numpy(panel["z"][i].copy()), src


def goal(src, m):
    """Use the same center grid as the prefix experiment."""
    p = parse(src)
    if p.name != "band_mask":
        raise ValueError("expected a band mask")
    f = parse(request(m)[0]).slots[0]
    target = render(Program(p.fid, (f, *p.slots[1:])))
    return target, target[:target.index("\n", target.index("edge = ")) + 1]


def nearest(m, available, src):
    """Fewest changed bytes in the center, then the shortest distance in Hz."""
    def key(k):
        right = goal(src, k)[1]
        changes = sum(a != b for a, b in zip(left, right)) + abs(len(left) - len(right))
        return changes, abs(k - m), k
    left = goal(src, m)[1]
    return min(available, key=key)


def run(checkpoint, path, folder):
    torch.set_num_threads(1)
    _, decoder = load_frozen(checkpoint)
    z0, src = donor(path)
    if literal_source(decoder.greedy(z0[None])[0].numpy()) != src:
        raise ValueError("decoder did not reproduce the donor")
    signature = hashlib.sha256(Path(__file__).read_bytes() + fingerprint().encode()
                               + z0.numpy().tobytes()).hexdigest()
    best = {}
    for phase in PHASES:
        completed = {m: r for m, r in best.items() if r["margin"] >= STOP}
        sub = folder / phase
        sub.mkdir(exist_ok=True, parents=True)
        for m in CENTERS:
            if m in completed:
                continue
            origin, z = DONOR, z0
            if phase == "continue":
                origin, z = m, torch.tensor(best[m]["z"])
            if phase == "neighbor":
                origin = nearest(m, completed, src)
                z = torch.tensor(completed[origin]["z"])
            dest = sub / f"{m:03}.json"
            if dest.exists():
                row = json.loads(dest.read_text())
                if (row["signature"], row["origin"], row["m"], row["phase"]) != (signature, origin, m, phase):
                    raise ValueError("stale retargeting checkpoint")
            else:
                _, prefix = goal(src, m)
                t = time.process_time()
                fit = fit_prefix(decoder, z, prefix, budget=CALLS)
                row = dict(signature=signature, origin=origin, m=m, phase=phase,
                           margin=fit.margin, start_margin=fit.start_margin, calls=fit.calls,
                           best_at=fit.best_at, z=fit.z.tolist(), cpu=time.process_time() - t)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
                tmp.replace(dest)
                print(phase, m, origin, fit.calls, round(fit.margin, 6), round(row["cpu"], 3), flush=True)
            if m not in best or row["margin"] > best[m]["margin"]:
                best[m] = row
        print("after", phase, "positive", sum(r["margin"] > 0 for r in best.values()),
              "robust", sum(r["margin"] >= STOP for r in best.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    run(args.checkpoint, args.archive, args.out)
