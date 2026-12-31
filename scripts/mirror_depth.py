"""Separate transition shape and stopband attenuation in repeated masks.

Only the two-call diagonal is the benchmark. The three-call diagonal runs
the same canonical code once more. Off-diagonal gains are interventions in
the frequency domain, with no changes to the grammar or rendered source.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from carrier.config import GRAMMAR, SIGNAL
from carrier.exec_literal import run_literal
from carrier.grammar import FAMILY_BY_NAME, Program
from carrier.metrics import si_snr
from carrier.render import render
from scripts.mirror_pairs import DATA, episode_data
from scripts.report_mirror_widths import write_csv

WIDTHS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10, 12)
TABLE = DATA / "depth.csv"


def program(s, width=4):
    """Center the mask at the largest Fourier bin of the supplied clean target."""
    center = int(np.argmax(abs(np.fft.rfft(s)))) * SIGNAL.fs / len(s)
    return Program(FAMILY_BY_NAME["band_mask"].fid, (center, width, 0.5))


def gains(p, f):
    c, width, edge = p.slots
    a = np.tanh((f - c + width / 2) / (2 * edge))
    b = np.tanh((c + width / 2 - f) / (2 * edge))
    raw = (1 + a) * (1 + b) * 0.25
    for shape, floor in ((2, 2), (2, 3), (3, 2), (3, 3)):
        yield np.maximum(raw**shape, GRAMMAR.floor**floor)


def records(episodes):
    for seed, x, s, cap in episodes:
        f = np.fft.rfftfreq(len(x), 1 / SIGNAL.fs)
        X = np.fft.rfft(x)
        for width in WIDTHS:
            p = program(s, width)
            src = render(p)
            y = run_literal(src, x)
            y2 = run_literal(src, y)
            y3 = run_literal(src, y2)
            waves = np.fft.irfft(np.stack(list(gains(p, f))) * X, n=len(x))
            if not np.allclose(waves[[0, 3]], [y2, y3], rtol=0, atol=1e-11):
                raise ValueError("mismatch with repeated source execution")
            waves[0], waves[3] = y2, y3
            g22, g23, g32, g33 = (cap - si_snr(waves, s)).round(9)
            yield dict(episode=seed, center=p.slots[0], width=width,
                       two=g22, deeper_floor=g23, steeper=g32, three=g33)


def check(rows):
    with TABLE.open(newline="") as f:
        for stored, computed in zip(csv.DictReader(f), rows, strict=True):
            if stored.keys() != computed.keys():
                raise ValueError("unexpected columns")
            for key, value in computed.items():
                if not np.isclose(float(stored[key]), value, rtol=0, atol=1e-7):
                    raise ValueError(f"disagreement on {key} in {stored}")


def run(write):
    rows = list(records(episode_data(0, 200)))
    if write:
        write_csv(TABLE, rows)
    check(rows)
    for width in WIDTHS:
        print(width, end=" Hz")
        for key in ("two", "deeper_floor", "steeper", "three"):
            gaps = np.array([r[key] for r in rows if r["width"] == width])
            print(f"  {key} {sum(gaps <= 3)} / {np.median(gaps):+.4f} / {max(gaps):+.4f}", end="")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rebuild the table before checking")
    run(parser.parse_args().write)
