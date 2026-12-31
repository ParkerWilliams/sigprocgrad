"""Measure nearest neighbors, latent midpoints and storage precision.

Greedy readout uses the same frozen float32 model for every condition. Keep
raw model outputs local and publish a table of per-request comparisons.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from carrier.render import parse
from scripts.mirror_pairs import DATA
from scripts.mirror_prefix import CENTERS, WEIGHTS, load_frozen
from scripts.mirror_readout import greedy, literal_source
from scripts.report_mirror_prefix import verify_table
from scripts.mirror_retarget import DEFAULT
from scripts.report_mirror_retarget import lineage, load_attempts, published_grid
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "retarget_geometry.csv"
TOKENS = DEFAULT / "retarget_variants.npz"
ENCODED = DEFAULT / "retarget_encoder.npz"
OFFSETS = (1, 10)


def encode_again(encoder, decoder, expected):
    """Compare fresh encodings of the exact same 101 complete strings."""
    chunks = [encoder(torch.tensor(expected[i:i + 8], dtype=torch.long)).detach().numpy()
              for i in range(0, len(expected), 8)]
    z = np.concatenate(chunks)
    return z, greedy(decoder, z)


def check_encoder(z, expected, model=None, write=False):
    if model is not None:
        new_z, new_ids = encode_again(*model, expected)
        if write:
            np.savez_compressed(ENCODED, z=new_z, ids=new_ids)
    with np.load(ENCODED, allow_pickle=False) as f:
        original, codes = f["z"], f["ids"]
    if model is not None:
        np.testing.assert_allclose(new_z, original, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(new_ids, codes)
    for label, vectors in (("encoder", original), ("steered", z)):
        d = distances(vectors)
        lag = abs(np.argmin(d, axis=1) - np.arange(len(d)))
        print(label, "adjacent", sum(lag == 1), "same digit", sum(lag % 10 == 0),
              "median distance at 1 and 10", *(round(float(np.median(d.diagonal(n))), 5) for n in OFFSETS))
    emitted = list(map(literal_source, codes))
    valid = [src for src in emitted if src is not None]
    print("Re-encoded exact, canonical, unique", int((codes == expected).all(axis=1).sum()),
          len(valid), len(set(valid)))
    print("Median distance to re-encoding", float(np.median(np.linalg.norm(original - z, axis=1))))
    return codes


def grid():
    data = load_attempts()
    _, panels = lineage(data)
    idx = [panels["neighbor"][m] for m in CENTERS]
    return data["z"][idx], data["ids"][idx]


def distances(z):
    """Rows follow increasing requested integers. Disallow matching oneself."""
    u = z.astype(np.float64)
    d = np.linalg.norm(u[:, None] - u[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d


def changes(z):
    for n in OFFSETS:
        yield f"mid{n}", n, (z[:-2*n] + z[2*n:]) * 0.5
    for dtype in (torch.float16, torch.bfloat16):
        v = torch.from_numpy(z).to(dtype).float().numpy()
        yield str(dtype).split(".")[-1], 0, v


def compare(z, expected, variants):
    d = distances(z)
    emitted = list(map(literal_source, expected))
    offsets = [(label, offset) for label, offset, _ in changes(z)]
    for i, m in enumerate(CENTERS):
        j = int(np.argmin(d[i]))
        row = dict(request=m, nearest=CENTERS[j], distance=round(float(d[i, j]), 8))
        for label, offset in offsets:
            hit = valid = slots = error = ""
            if offset <= i < len(z) - offset:
                ids = variants[label][i - offset]
                src = literal_source(ids)
                hit = int(np.array_equal(ids, expected[i]))
                valid = int(src is not None)
                if src is not None:
                    p = parse(src)
                    slots = p.name + "|" + "|".join(map(str, p.slots))
                    if p.name == "band_mask":
                        error = round(abs(p.slots[0] - parse(emitted[i]).slots[0]), 6)
            row.update({label + "_exact": hit, label + "_valid": valid,
                        label + "_source": slots, label + "_error": error})
        yield row


def check_table():
    """Check and summarize the public readouts without intermediate vectors."""
    with TABLE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["request"]) for r in rows] != list(CENTERS):
        raise ValueError("incomplete geometry table")
    lag = np.array([abs(int(r["nearest"]) - int(r["request"])) for r in rows])
    if not lag.all() or any(int(r["nearest"]) not in CENTERS for r in rows):
        raise ValueError("invalid nearest neighbor")
    print("Neighbor at one step", sum(lag == 1), "same units digit", sum(lag % 10 == 0))
    expected = [parse(source) for source in published_grid()]
    for name, offset in (("mid1", 1), ("mid10", 10), ("float16", 0), ("bfloat16", 0)):
        errors = []
        valid = hits = 0
        for i, row in enumerate(rows):
            src = row[name + "_source"]
            if not offset <= i < len(rows) - offset:
                if any(row[name + "_" + k] for k in ("source", "valid", "exact", "error")):
                    raise ValueError("unexpected result at boundary")
                continue
            raw = src.split("|")
            slots = tuple(map(float, raw[1:]))
            error = round(abs(slots[0] - expected[i].slots[0]), 6) if raw[0] == "band_mask" else ""
            exact = raw[0] == expected[i].name and slots == expected[i].slots
            if (str(error) != row[name + "_error"] or int(row[name + "_valid"]) != bool(src)
                    or int(row[name + "_exact"]) != exact):
                raise ValueError("inconsistent geometry comparison")
            if error != "":
                errors.append(error)
            valid += bool(src)
            hits += exact
        print(name, len(rows) - 2 * offset, valid, hits, np.median(errors))


def run(checkpoint=None, write=False):
    if checkpoint is not None or write:
        z, expected = grid()
        torch.set_num_threads(1)
        encoder, model = load_frozen(checkpoint or WEIGHTS)
        variants = {}
        for name, _, vectors in changes(z):
            variants[name] = greedy(model, vectors)
            print(name, "decoded", len(vectors), flush=True)
        if write:
            np.savez_compressed(TOKENS, **variants)
        check_encoder(z, expected, (encoder, model), write)
        with np.load(TOKENS, allow_pickle=False) as archive:
            for name, ids in variants.items():
                np.testing.assert_array_equal(archive[name], ids)
        rows = list(compare(z, expected, variants))
        if write:
            write_csv(TABLE, rows)
        verify_table(TABLE, rows)
    check_table()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="also re-decode the latent variants")
    parser.add_argument("--write", action="store_true", help="rebuild the tokens and comparisons")
    args = parser.parse_args()
    run(args.checkpoint, args.write)
