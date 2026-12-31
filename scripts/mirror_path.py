"""Interpolate between two actual latents for one prefix and decode each point."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from carrier.oracle import oracle_cap
from carrier.render import parse
from carrier.signals import make_episode
from scripts.mirror_pairs import DATA
from scripts.mirror_prefix import CENTERS, WEIGHTS, load_frozen, request
from scripts.mirror_readout import greedy, literal_source, margin_at, open_panels
from scripts.report_mirror_prefix import center_request, literal_value, verify_table
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "prefix_path.csv"
EPISODE = 1
POINTS = 65


def path_rows(decoder):
    panels = open_panels()
    ep = make_episode(EPISODE)
    m = center_request(ep.x, ep.s)
    i = CENTERS.index(m)
    desired = request(m)[1]
    t = np.linspace(0, 1, POINTS, dtype=np.float32)[:, None]
    a, b = (panels[arm]["z"][i] for arm in ("initial", "prefix"))
    z = (1 - t) * a + t * b
    ids = greedy(decoder, z)
    np.testing.assert_array_equal(ids[0], panels["initial"]["ids"][i])
    np.testing.assert_array_equal(ids[-1], panels["prefix"]["ids"][i])
    cap = oracle_cap(ep)
    for j, vector in enumerate(z):
        src = literal_source(ids[j])
        margin = margin_at(decoder, vector, desired)
        if src is not None and abs(margin) > 1e-4 and (margin > 0) != src.startswith(desired):
            raise ValueError("prefix and greedy result disagree")
        yield dict(step=j, fraction=float(t[j, 0]), margin=round(margin, 8),
                   valid=int(src is not None), match=int(bool(src and src.startswith(desired))),
                   slots="|".join(map(str, parse(src).slots)) if src else "",
                   gap=round(cap - literal_value(src, src, ep.x, ep.s), 8) if src else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--write", action="store_true", help="rebuild the path from the decoder")
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, dec = load_frozen(args.checkpoint)
    records = list(path_rows(dec))
    if args.write:
        write_csv(TABLE, records)
    else:
        verify_table(TABLE, records)
    for row in records:
        if row["step"] == 0 or row["slots"] != records[row["step"] - 1]["slots"]:
            print(*row.values())
