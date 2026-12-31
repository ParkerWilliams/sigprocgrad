"""Trace when two copies of the same program first become distinct.

Instrument the original walk without changing the schedule or decisions.
Compare 400 additive rounds and the first 50 joint rounds with walks.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.metrics import trim_edges
from carrier.render import parse
from scripts.mirror_edits import Objective, response, walk
from scripts.mirror_pairs import DATA
from scripts.mirror_starts import experiment, fingerprint
from scripts.report_mirror_edits import WALKS
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "symmetry.csv"


class Trace(Objective):
    def __init__(self, x, s):
        super().__init__(x, s)
        self.choices = []

    def predict(self, pair, y, menu, rule):
        ranks = super().predict(pair, y, menu, rule)
        i = int(np.argmax(ranks))
        a, b = menu[i]
        before = trim_edges(y) @ self.t
        after = (response(a, self.n) * response(b, self.n)) @ self.target
        self.choices.append((pair, menu[i], float(ranks[i]), float(before), float(after)))
        return ranks


def inspect(obj, initial, seed, rule, steps):
    final, scores, counts = walk(obj, initial, seed, rule, steps)
    first_split = "none"
    tied = single = opposite = flips = accepted = 0
    least = np.inf
    # A skipped round cannot change the pair. The next observed state tells
    # us whether the proposal was accepted, even across empty menus.
    following = [c[0] for c in obj.choices[1:]] + [final]
    for (pair, proposed, slope, before, after), result in zip(obj.choices, following):
        if result not in (pair, proposed):
            raise ValueError("unexpected transition")
        changed = result != pair
        accepted += int(changed)
        if pair[0] != pair[1]:
            continue
        flips += int(before * after <= 0)
        least = min(least, abs(before), abs(after))
        if proposed[0] == proposed[1]:
            tied += 1
        else:
            one = pair[0] in proposed
            single += int(one)
            opposite += int(not one)
            if changed and first_split == "none":
                first_split = "single" if one else "opposite"
        if rule == "additive":
            if (proposed[0] == proposed[1]) != (slope > 0):
                raise ValueError("unexpected tie or sign in additive ranking")
    if counts["accepted"] != accepted or counts["checked"] != len(obj.choices):
        raise ValueError("inconsistent walk trace")
    return dict(checked=counts["checked"], tied=tied, single=single, opposite=opposite,
                flips=flips, min_projection=least, first_split=first_split), scores[-1]


def records(folder):
    episodes, bank, starts = experiment()
    folder.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(Path(__file__).read_bytes() + fingerprint().encode()).hexdigest()
    for seed, x, s, cap in episodes:
        path = folder / f"{seed:03}.json"
        if path.exists():
            data = json.loads(path.read_text())
            if data["signature"] != signature or data["row"]["episode"] != seed:
                raise ValueError("different symmetry protocol or episode")
            yield data["row"]
            continue
        p = parse(bank[starts["gradient"][seed]])
        add, v = inspect(Trace(x, s), p, seed, "additive", 400)
        joint, z = inspect(Trace(x, s), p, seed, "slope", 50)
        row = dict(episode=seed, **add, additive_gap_400=round(cap - v, 9),
                   joint_first_split=joint["first_split"], joint_gap_50=round(cap - z, 9))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(signature=signature, row=row), allow_nan=False))
        tmp.replace(path)
        print(seed, add["single"], add["flips"], joint["first_split"], flush=True)
        yield row


def verify(table, walks):
    np.testing.assert_array_equal(table["episode"], np.arange(200))
    a, b = [walks[walks["rule"] == rule] for rule in ("additive", "slope")]
    for arm, name, step in ((a, "additive_gap_400", 400), (b, "joint_gap_50", 50)):
        np.testing.assert_array_equal(arm["episode"], table["episode"])
        np.testing.assert_allclose(arm[f"gap_{step}"], table[name], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(a["checked"], table["checked"])
    np.testing.assert_array_equal(table["tied"] + table["single"] + table["opposite"], a["checked"])
    if not (np.all(table["first_split"] == "none") and np.all(a["a"] == a["b"])
            and not table["opposite"].any() and not table["flips"].any()
            and np.all(table["min_projection"] > 1e-8)):
        raise ValueError("the additive symmetry argument requires review")
    print("Additive checks, tied, single, flips", *(int(table[k].sum())
          for k in ("checked", "tied", "single", "flips")))
    print("First joint split within 50 rounds", np.unique(table["joint_first_split"], return_counts=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="rebuild with local checkpoints under RUNS")
    args = parser.parse_args()
    if args.runs:
        write_csv(TABLE, records(args.runs))
    verify(*(np.genfromtxt(p, delimiter=",", names=True, dtype=None) for p in (TABLE, WALKS)))
