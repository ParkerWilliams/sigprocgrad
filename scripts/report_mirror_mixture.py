"""Recompute supervised program-choice gradients and replay literal source on walk-dev."""

from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from carrier.render import parse
from scripts.mirror_geometry import ENCODED, grid
from scripts.mirror_mixture import BANKS, SCALES, gradients, programs, responses
from scripts.mirror_pairs import DATA, episode_data
from scripts.report_mirror_prefix import verify_table
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "mixture.csv"
KEYS = DATA / "mixture_keys.csv"


def batches():
    episodes = list(episode_data(0, SIGNAL.walk_dev_seeds[1]))
    return tuple(torch.from_numpy(np.stack(col)) for col in list(zip(*episodes, strict=True))[1:])


def key_tables(encoded, fitted):
    """Fixed keys for the same 101 fitted program values. No task data."""
    rng = np.random.default_rng(197)
    random = rng.normal(size=fitted.shape)
    for name, data in (("encoder", encoded), ("fitted", fitted), ("random", random),
                       ("shuffled", encoded[rng.permutation(len(encoded))])):
        centered = torch.as_tensor(data, dtype=torch.float64)
        centered = centered - centered.mean(dim=0)
        yield name, centered
        yield name + "_unit", torch.nn.functional.normalize(centered)
        u, s, _ = torch.linalg.svd(centered, full_matrices=False)
        if s[-1] <= 1e-12 * s[0]:
            raise ValueError("key matrix is rank deficient")
        yield name + "_white", u


def one_step_keys(gradient, keys):
    """Differentiate zero queries and form the logits after one ascent step.

    For logits q @ keys.T, dS/dq = (dS/dlogits) @ keys. Any positive step
    size gives the same next argmax because the initial query is zero.
    """
    return gradient @ keys @ keys.T


def rows_for(bank, x, target, cap, local_keys):
    gains, source = responses(bank), programs(bank)
    rows = [dict(bank=bank, episode=i, size=len(source)) for i in range(len(x))]
    key_rows = [dict(episode=i) for i in range(len(x))] if bank == "grid" else []
    verified = {}

    def record(records, name, choices):
        if not torch.equal(choices[:, 0], choices[:, -1]):
            raise ValueError("unexpected symmetry breaking at the uniform start")
        picked = choices[:, 0].tolist()
        gaps = []
        for i, j in enumerate(picked):
            if not 0 <= j < len(source):
                raise ValueError("unexpected program index")
            if (i, j) not in verified:
                y = run_cascade([source[j], source[j]], x[i].numpy())
                score = si_snr(y, target[i].numpy())
                approx = torch.fft.irfft(torch.fft.rfft(x[i]) * gains[j].square(), n=SIGNAL.n)
                np.testing.assert_allclose(y, approx.numpy(), atol=1e-10, rtol=1e-10)
                verified[i, j] = round(float(cap[i]) - score, 9)
            gap = verified[i, j]
            records[i][name + "_index"] = j
            records[i][name + "_gap"] = gap
            gaps.append(gap)
        families = sorted({parse(source[j]).name for j in picked})
        print(bank, name, sum(g <= 3 for g in gaps), round(float(np.median(gaps)), 4),
              len(set(picked)), ",".join(families), flush=True)

    for method in SCALES:
        grad, soft = gradients(x, target, gains, method)
        record(rows, method, grad.argmax(dim=2))
        for row, gap in zip(rows, (cap - soft).tolist(), strict=True):
            row[method + "_soft_gap"] = round(gap, 9)
        if bank == "grid" and method == "area":
            if local_keys:
                with np.load(ENCODED, allow_pickle=False) as f:
                    encoded = f["z"]
                for name, keys in key_tables(encoded, grid()[0]):
                    updated = one_step_keys(grad, keys)
                    record(key_rows, name, updated.argmax(dim=2))
            else:
                # Replay literal choices from the key experiment. The latent
                # arrays themselves stay in the ignored local run directory.
                with KEYS.open(newline="") as f:
                    saved = list(csv.DictReader(f))
                for label in ("encoder", "fitted", "random", "shuffled"):
                    for suffix in ("", "_unit", "_white"):
                        name = label + suffix
                        indices = [int(row[name + "_index"]) for row in saved]
                        record(key_rows, name, torch.tensor(indices)[:, None])

    for method in ("raw", "impulse", "area"):
        grad, _ = gradients(x, target, gains, method, loss="dot")
        record(rows, method + "_dot", grad.argmax(dim=2))
    solo, _ = gradients(x, target, gains, "area", nodes=1)
    record(rows, "area_solo", solo.argmax(dim=2))
    return rows, key_rows


def run(write=False, local_keys=False):
    torch.set_num_threads(1)
    x, target, cap = batches()
    rows, key_rows = [], []
    for bank in BANKS:
        values, keys = rows_for(bank, x, target, cap, local_keys or write)
        rows.extend(values)
        key_rows.extend(keys)
    for path, table in ((TABLE, rows), (KEYS, key_rows)):
        if write:
            write_csv(path, table)
        verify_table(path, table)
    print("Verified", len(rows), "library cases and", len(key_rows), "key comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate both data tables")
    parser.add_argument("--local-keys", action="store_true", help="also recompute choices from local fitted vectors")
    args = parser.parse_args()
    run(args.write, args.local_keys)
