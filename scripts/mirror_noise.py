"""Replay fixed, already selected source on fresh noise for the same dev tones.

Nothing is optimized on the new inputs. Recompute the reference on each
redraw. Summarize by original episode to keep the paired comparisons intact.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import Program
from carrier.metrics import si_snr
from carrier.oracle import oracle_cap
from carrier.render import parse, render
from carrier.signals import make_episode
from scripts.mirror_choice import STEPS
from scripts.mirror_pairs import DATA, load_sources
from scripts.mirror_widths import copy_width, masks
from scripts.repeated_source import WIDTHS, propose
from scripts.report_mirror_edits import ALL_RULES, WALKS
from scripts.report_mirror_vocabulary import ABLATION
from scripts.report_mirror_widths import TABLE as COVERAGE, paired, stats, write_csv

DRAWS = 16
RULES = (*ALL_RULES, "dictionary", "direct")
TABLE = DATA / "redraws.csv"
SUMMARY = DATA / "redraws.json"


def redraws(ep, count=DRAWS):
    """Only the additive Gaussian sample changes. Never open a test episode."""
    if not 0 <= ep.seed < SIGNAL.walk_dev_seeds[1]:
        raise ValueError("expected a development episode")
    t = np.arange(len(ep.x)) / SIGNAL.fs
    carrier = ep.a_c * np.sin(2 * np.pi * ep.f_c * t + ep.phi_c)
    for j in range(count):
        rng = np.random.default_rng([907, ep.seed, j])
        x = carrier + ep.s + rng.normal(0, ep.sigma, len(t))
        yield replace(ep, x=x, raw_si_snr_db=float(si_snr(x, ep.s)))


def dictionary_pair(row, bank):
    """Select by the original recorded gaps, before the new signals exist."""
    gaps = [row[f"gap_{i}"] for i in range(1, STEPS + 1)]
    last = int(np.argmin(gaps)) + 1
    pair = []
    for i in range(1, last + 1):
        key = row[f"template_{i}"], row[f"donor_{i}"]
        src = render(copy_width(bank, key))
        if not pair:
            pair = [src, src]
        pair[(i - 1) % 2] = src
    return pair, min(gaps)


def fixed_pairs(walks, choice, direct, bank, templates):
    np.testing.assert_array_equal(walks["rule"], ALL_RULES)
    for row in walks:
        fid = parse(bank[row["initial"]]).fid
        pair = [render(Program(fid, tuple(map(float, row[k].split("|"))))) for k in ("a", "b")]
        yield row["rule"], pair, row["gap_400"]
    yield "dictionary", *dictionary_pair(choice, templates)
    src = propose(direct["gradient_bin"], SIGNAL.n)[WIDTHS.index(4)]
    yield "direct", [src, src], direct["direct_gap"]


def rows(walks, stop=SIGNAL.walk_dev_seeds[1]):
    sources, ids = load_sources()
    bank = dict(zip(ids, sources, strict=True))
    templates = masks()
    choices = np.genfromtxt(ABLATION, delimiter=",", names=True, dtype=None)
    choices = choices[choices["rule"] == "slope"]
    direct = np.genfromtxt(COVERAGE, delimiter=",", names=True, dtype=None)
    if not 0 < stop <= SIGNAL.walk_dev_seeds[1]:
        raise ValueError("invalid development range")
    for i in range(stop):
        if choices[i]["episode"] != i or direct[i]["episode"] != i:
            raise ValueError("misaligned choice tables")
        selected = list(fixed_pairs(walks[walks["episode"] == i], choices[i], direct[i], bank, templates))
        ep = make_episode(i)
        episodes = [ep, *redraws(ep)]
        caps = np.array([oracle_cap(e) for e in episodes])
        for rule, pair, expected in selected:
            gaps = caps - [si_snr(run_cascade(pair, e.x), e.s) for e in episodes]
            np.testing.assert_allclose(gaps[0], expected, atol=1e-7, rtol=0)
            if not np.isfinite(gaps).all():
                raise ValueError("invalid replay")
            fresh = gaps[1:]
            yield dict(episode=i, rule=rule, original_gap=round(float(gaps[0]), 9),
                       redraw_median=round(float(np.median(fresh)), 9),
                       redraw_worst=round(float(fresh.max()), 9), hits=int((fresh <= 3).sum()))


def summarize(table):
    report = {}
    for label, sl in (("pilot", slice(0, 20)), ("additional", slice(20, None)),
                      ("all", slice(None))):
        results = {}
        for rule in RULES:
            r = table[table["rule"] == rule][sl]
            old, new = r["original_gap"], r["redraw_median"]
            diff = paired(new, old)
            results[rule] = dict(original=stats(old), redraw_medians=stats(new),
                                 redraw_hits=int(r["hits"].sum()), trials=DRAWS * len(r),
                                 every_redraw=int((r["hits"] == DRAWS).sum()),
                                 deterioration_db=diff["median_gain_db"], ci95=diff["gain_ci95"])
        report[label] = results
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rebuild the published noise replay")
    args = parser.parse_args()
    walks = np.genfromtxt(WALKS, delimiter=",", names=True, dtype=None)
    fresh = list(rows(walks))
    if args.write:
        write_csv(TABLE, fresh)
    data = np.genfromtxt(TABLE, delimiter=",", names=True, dtype=None)
    for r, record in zip(data, fresh, strict=True):
        if r["episode"] != record["episode"] or r["rule"] != record["rule"] or r["hits"] != record["hits"]:
            raise ValueError("different replay counts or order")
        for key in ("original_gap", "redraw_median", "redraw_worst"):
            np.testing.assert_allclose(r[key], record[key], atol=1e-7, rtol=0)
    summary = summarize(data)
    if args.write:
        SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    elif summary != json.loads(SUMMARY.read_text()):
        raise ValueError("inconsistent published replay summary")
    for key, v in summary["all"].items():
        print(key, v["redraw_hits"], v["every_redraw"], v["deterioration_db"])


if __name__ == "__main__":
    main()
