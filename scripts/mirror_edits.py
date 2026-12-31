"""Supervised search over snapped edits of real two-node programs on walk-dev.

One shared gradient scan chooses an initial repeated program. Each round
proposes changes to one slot, ranks possible combinations, executes the
selected pair and retains it only on literal improvement. No model training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import Edit, Program, apply_edit
from carrier.metrics import si_snr, trim_edges
from carrier.render import parse, render
from scripts.mirror_pairs import BANK, episode_data, load_sources, projection_weights, weights
from scripts.repeated_source import impulse_responses, rank_programs

RULES = ("random", "additive", "slope", "target", "untrimmed", "bound",
         "single", "no_split", "tied", "exact")
CHECKPOINTS = (1, 4, 10, 25, 50, 100, 200, 400)
EPS = 1e-9
DB = 20.0 / np.log(10.0)


def nudge(p: Program, slot: int, delta: float) -> Program:
    return apply_edit(p, Edit("param_nudge", slot=slot, magnitude=delta))


def neighbors(pair, slot, radius, rule):
    """Up to eight proposals. Remove no-ops and commuting duplicates after printing."""
    a, b = pair
    seen = {frozenset(pair)}
    if rule == "tied":
        if a != b:
            raise ValueError("tied search needs repeated source")
        moves = [(d, d) for k in (1, 0.5, 0.25, 2) for d in (k, -k)]
    else:
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        if rule == "single":
            moves += [(u / 2, v / 2) for u, v in moves]
        else:
            moves += [(1, 1), (-1, -1)]
            if rule != "no_split":
                moves += [(1, -1), (-1, 1)]
    left = {u: nudge(a, slot, u * radius) if u else a for u in {m[0] for m in moves}}
    right = {v: nudge(b, slot, v * radius) if v else b for v in {m[1] for m in moves}}
    result = []
    for u, v in moves:
        new = left[u], right[v]
        key = frozenset(new)
        if key not in seen:
            seen.add(key)
            result.append(new)
    return result


@lru_cache(maxsize=1024)
def response(p, n):
    return impulse_responses([render(p)], n)[0]


def literal(pair, x):
    return run_cascade([render(p) for p in pair], x)


class Objective:
    """Rank edits from impulse responses without using the reference frequency."""

    def __init__(self, x, s):
        self.x, self.s, self.n = x, s, len(x)
        self.X = np.fft.rfft(x)
        self.power = weights(self.n) * abs(self.X)**2
        t = trim_edges(s)
        self.t = t / np.linalg.norm(t)
        self.target = projection_weights(self.X, self.t, self.n)
        self.full_target = weights(self.n) * (self.X * np.fft.rfft(s).conj()).real

    def predict(self, pair, y, menu, rule):
        """Larger is better. Slopes and lower bounds are improvements in dB."""
        n = self.n
        left = np.stack([response(a, n) for a, _ in menu])
        right = np.stack([response(b, n) for _, b in menu])
        new = left * right
        if rule == "exact":
            return si_snr(np.fft.irfft(self.X * new, n=n), self.s)
        if rule in ("target", "untrimmed"):
            # Trimmed target / full norm (as in repeated_source) or full correlation.
            w = self.target if rule == "target" else self.full_target
            return abs(new @ w) / np.sqrt(new**2 @ self.power)
        a0, b0 = (response(p, n) for p in pair)
        if rule == "additive":
            delta = (left - a0) * b0 + (right - b0) * a0
        else:
            delta = new - a0 * b0
        z = trim_edges(y)
        a = z @ self.t
        r = z - a * self.t
        energy = r @ r
        b = delta @ self.target
        h = delta @ projection_weights(self.X, r, n)
        if rule in ("slope", "additive"):
            return DB * (b / a - h / energy)
        if rule not in ("bound", "tied", "no_split", "single"):
            raise ValueError(rule)
        # The omitted edge energy is nonnegative. Use the full delta norm
        # to upper-bound the new trimmed residual power, hence lower-bound gain.
        den = energy + 2 * h + (delta**2 @ self.power) - b**2
        if np.any(den <= 0):
            raise FloatingPointError("degenerate residual energy")
        with np.errstate(divide="ignore"):
            return DB * (np.log(abs(1 + b / a)) - 0.5 * np.log(den / energy))


def walk(obj, initial, seed, rule, steps=CHECKPOINTS[-1]):
    """Same random radii and slot order across all rules. No early goal check."""
    a = initial
    pair = (a, a)
    y = literal(pair, obj.x)
    value = si_snr(y, obj.s)
    rng = np.random.default_rng([904, seed])
    radii = np.exp(rng.uniform(np.log(0.0002), np.log(0.15), steps))
    tie_rng = np.random.default_rng([905, seed])
    path = [value]
    trials = checks = accepted = 0
    programs = {a}
    for j, radius in enumerate(radii):
        menu = neighbors(pair, j % a.family.n_slots, radius, rule)
        if menu:
            if rule == "random":
                menu = [menu[int(tie_rng.integers(len(menu)))]]
                k = 0
            else:
                ranks = obj.predict(pair, y, menu, rule)
                k = int(np.argmax(ranks))
            trials += len(menu)
            programs.update(p for ab in menu for p in ab)
            new_y = literal(menu[k], obj.x)
            new_value = si_snr(new_y, obj.s)
            checks += 1
            if rule == "exact" and abs(new_value - ranks[k]) > 1e-7:
                raise AssertionError("literal and predicted endpoints disagree")
            if rule in ("bound", "tied", "no_split", "single"):
                if new_value - value < ranks[k] - 1e-7:
                    raise AssertionError("violated lower bound")
            if new_value > value + EPS:
                pair, value, y = menu[k], new_value, new_y
                accepted += 1
        path.append(value)
    return pair, np.array(path), dict(ranked=trials, checked=checks, accepted=accepted,
                                      programs=len(programs))


def measure(obj, initial, seed, cap, rule):
    pair, path, counts = walk(obj, initial, seed, rule)
    gaps = cap - path
    success = np.flatnonzero(gaps <= 3.0)
    gain = path[-1] - max(si_snr(literal((p, p), obj.x), obj.s) for p in pair)
    return dict(**counts, gaps=gaps[[0, *CHECKPOINTS]].tolist(),
                first=int(success[0]) if len(success) else None,
                advantage=float(gain), slots=[p.slots for p in pair])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/edits"))
    parser.add_argument("--rules", choices=RULES, nargs="+", default=RULES)
    args = parser.parse_args()
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes()).hexdigest()
    sources, ids = load_sources()
    H = impulse_responses(sources, SIGNAL.n)
    H2 = H**2
    args.out.mkdir(parents=True, exist_ok=True)
    for seed, x, s, cap in episode_data(args.start, args.stop):
        path = args.out / f"{seed:03}.json"
        row = {"episode": seed, "fingerprint": fingerprint, "results": {}}
        if path.exists():
            row = json.loads(path.read_text())
            if row["fingerprint"] != fingerprint or row["episode"] != seed:
                raise ValueError("different protocol in output directory")
        if all(rule in row["results"] for rule in args.rules):
            continue
        k = int(rank_programs(x[None], s[None], H, H2, "gradient").argmax())
        if "initial" in row and row["initial"] != ids[k]:
            raise ValueError("inconsistent starting program")
        row["initial"] = int(ids[k])
        obj = Objective(x, s)
        for rule in args.rules:
            if rule in row["results"]:
                continue
            started = time.process_time()
            result = measure(obj, parse(sources[k]), seed, cap, rule)
            row["results"][rule] = result
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, rule, *(round(v, 3) for v in result["gaps"]),
                  round(time.process_time() - started, 2), flush=True)


if __name__ == "__main__":
    main()
