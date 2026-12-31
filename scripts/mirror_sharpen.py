"""Check if a narrower target margin is enough to make the same decoder bytes win."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from scripts.mirror_prefix import CENTERS, STOP, WEIGHTS, fit_prefix, load_frozen
from scripts.mirror_readout import ARCHIVE
from scripts.mirror_retarget import CALLS, DEFAULT, donor, goal

SCALE = 5


class ScaledLoss(torch.nn.Module):
    """Scale logits only inside the fitting objective. All readout stays unscaled."""

    def __init__(self, decoder, scale):
        super().__init__()
        self.decoder = decoder
        self.cfg = decoder.cfg
        self.scale = scale

    def forward(self, z, ids):
        return self.scale * self.decoder(z, ids)


def sharpen(decoder, z, desired, scale=SCALE):
    """Record both margins in the original decoder's logit units."""
    fit = fit_prefix(ScaledLoss(decoder, scale).eval(), z, desired, budget=CALLS)
    fit.margin /= scale
    fit.start_margin /= scale
    return fit


def refine(folder, decoder, src):
    """Use exactly the same starts and evaluation limit as the continuation control."""
    dest = folder / "sharp"
    dest.mkdir(exist_ok=True, parents=True)
    for m in CENTERS:
        source = folder / "donor" / f"{m:03}.json"
        first = json.loads(source.read_text())
        if first["margin"] >= STOP:
            continue
        path = dest / source.name
        key = hashlib.sha256(source.read_bytes() + Path(__file__).read_bytes()).hexdigest()
        if path.exists():
            record = json.loads(path.read_text())
            if record["key"] != key:
                raise ValueError("stale margin refinement")
            continue
        _, prefix = goal(src, m)
        t = time.process_time()
        fit = sharpen(decoder, torch.tensor(first["z"]), prefix)
        row = dict(signature=first["signature"], key=key, m=m, phase="sharp", origin=m,
                   z=fit.z.tolist(), start_margin=fit.start_margin, margin=fit.margin,
                   best_at=fit.best_at, calls=fit.calls, cpu=time.process_time() - t)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(path)
        print(m, fit.calls, round(fit.start_margin, 6), round(fit.margin, 6), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, model = load_frozen(args.checkpoint)
    refine(args.out, model, donor(args.archive)[1])
