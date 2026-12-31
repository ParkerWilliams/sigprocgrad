"""Separate learned frequency order from query dimension and chance."""

from __future__ import annotations

import argparse
import csv

import numpy as np
import torch

from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from scripts.mirror_geometry import ENCODED, grid
from scripts.mirror_mixture import circle_keys, gradients, programs, query_step, responses
from scripts.mirror_pairs import DATA
from scripts.report_mirror_mixture import batches, key_tables
from scripts.report_mirror_prefix import verify_table
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "mixture_dimensions.csv"
ANGLES = DATA / "mixture_circle.csv"
DIMS = (1, 2, 4, 8, 16, 32, 64)
DRAWS = 512


def ordered(n, width):
    """First nonconstant orthonormal cosine modes in frequency-grid order."""
    position = np.arange(n)[:, None] + 0.5
    modes = np.arange(1, width + 1)
    return np.sqrt(2 / n) * np.cos(np.pi * position * modes / n)


def harmonics(n, width):
    """Matched sine and cosine columns. Each full pair gives equal row lengths."""
    x = 2 * np.pi * np.arange(n)[:, None] / n
    theta = x * np.arange(1, 1 + width // 2)
    return np.stack((np.cos(theta), np.sin(theta)), axis=2).reshape(n, width)


def circle_results(x, target, g, gaps):
    """Backpropagate to actual two-number queries. Compare with the chain rule."""
    result = [dict(episode=i) for i in range(len(x))]
    for period in (101, 110, 128, 200):
        keys = circle_keys(g.shape[1], period)
        q = query_step(x, target, responses("grid"), keys)
        torch.testing.assert_close(q[:, 0], q[:, 1])
        np.testing.assert_allclose(q[:, 0].numpy(), g @ keys.numpy(), rtol=1e-10, atol=1e-10)
        selected = (q[:, 0] @ keys.T).argmax(dim=1).numpy()
        for i, j in enumerate(selected):
            result[i][f"period{period}_index"] = int(j)
            result[i][f"period{period}_gap"] = round(float(gaps[i, j]), 9)
        print("Circle", period, int((gaps[np.arange(len(x)), selected] <= 3).sum()))
    return result


def count_hits(g, passes, basis, normalize=False):
    """Project the logit gradient into each nested set of query directions."""
    result = []
    for width in DIMS:
        keys = basis[:, :width]
        if normalize and width > 1:
            keys = keys / np.linalg.norm(keys, axis=1, keepdims=True)
        picks = (g @ keys @ keys.T).argmax(axis=1)
        result.append(int(passes[np.arange(len(g)), picks].sum()))
    return result


def measure(local):
    x, target, cap = batches()
    scores, _ = gradients(x, target, responses("grid"))
    torch.testing.assert_close(scores[:, 0], scores[:, 1])
    g = scores[:, 0].numpy()
    # Cache literal scores for evaluation only. No choice sees this matrix.
    gaps = np.column_stack([
        cap.numpy() - si_snr(run_cascade([src, src], x.numpy()), target.numpy())
        for src in programs("grid")
    ])
    circles = circle_results(x, target, g, gaps)
    passes = gaps <= 3
    shape = (g.shape[1], max(DIMS))
    fixed = count_hits(g, passes, ordered(*shape))
    unit = count_hits(g, passes, ordered(*shape), normalize=True)
    waves = harmonics(*shape)
    periodic = count_hits(g, passes, waves)
    if local:
        with np.load(ENCODED, allow_pickle=False) as f:
            keys = dict(key_tables(f["z"], grid()[0]))
        enc = keys["encoder_white"].numpy()
        enc_hits = count_hits(g, passes, enc)
        fitted_hits = count_hits(g, passes, keys["fitted_white"].numpy())
    rng = np.random.default_rng(9073)
    random_hits, permuted_hits, shuffled_waves = [], [], []
    for _ in range(DRAWS):
        raw = rng.normal(size=shape)
        q, _ = np.linalg.qr(raw - raw.mean(axis=0))
        random_hits.append(count_hits(g, passes, q))
        order = rng.permutation(shape[0])
        shuffled_waves.append(count_hits(g, passes, waves[order]))
        if local:
            permuted_hits.append(count_hits(g, passes, enc[order]))
    rows = []
    for i, width in enumerate(DIMS):
        random = np.asarray(random_hits)[:, i]
        wave_hits = np.asarray(shuffled_waves)[:, i]
        row = dict(dimensions=width, ordered=fixed[i], unit=unit[i] if width > 1 else "",
                   fourier=periodic[i], fourier_shuffled_median=float(np.median(wave_hits)),
                   fourier_shuffled_max=int(wave_hits.max()), draws=DRAWS,
                   random_min=int(random.min()), random_median=float(np.median(random)),
                   random_max=int(random.max()))
        if local:
            shuffle = np.asarray(permuted_hits)[:, i]
            row.update(encoder=enc_hits[i], fitted=fitted_hits[i],
                       random_ge_encoder=int(sum(random >= enc_hits[i])),
                       shuffle_min=int(shuffle.min()), shuffle_median=float(np.median(shuffle)),
                       shuffle_max=int(shuffle.max()),
                       shuffle_ge_encoder=int(sum(shuffle >= enc_hits[i])))
        rows.append(row)
    return rows, circles


def run(local_keys=False, write=False):
    torch.set_num_threads(1)
    rows, circles = measure(local_keys or write)
    if write:
        write_csv(TABLE, rows)
        write_csv(ANGLES, circles)
    verify_table(ANGLES, circles)
    if local_keys or write:
        verify_table(TABLE, rows)
    else:
        with TABLE.open(newline="") as f:
            for saved, row in zip(csv.DictReader(f), rows, strict=True):
                if any(saved[k] != str(v) for k, v in row.items()):
                    raise ValueError("ordered or Gaussian control changed")
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-keys", action="store_true", help="include local encoder and fitted keys")
    parser.add_argument("--write", action="store_true", help="regenerate using local vectors")
    args = parser.parse_args()
    run(args.local_keys, args.write)
