"""Controlled one-step comparisons around the strongest repeated bank entry."""

from __future__ import annotations

import numpy as np

from carrier.metrics import si_snr
from carrier.render import parse
from scripts.mirror_edits import Objective, literal, nudge
from scripts.mirror_pairs import episode_data, load_sources
from scripts.report_mirror_widths import TABLE

RADII = (0.001, 0.003, 0.01, 0.03, 0.1)
MIN_GAIN = 0.1
TOL = 1e-6


def stencils(p):
    """Use exactly the same two new printed programs in all five comparisons."""
    for slot, u in enumerate(p.norm()):
        for radius in RADII:
            if min(u, 1 - u) < radius:
                continue
            plus, minus = (nudge(p, slot, sign * radius) for sign in (1, -1))
            if len({p, plus, minus}) == 3:
                yield slot, radius, [(plus, p), (p, minus), (plus, minus),
                                     (plus, plus), (minus, minus)]


def scan(obj, p):
    pair = p, p
    y = literal(pair, obj.x)
    value = si_snr(y, obj.s)
    rows = list(stencils(p))
    menu = [ab for _, _, moves in rows for ab in moves]
    delta = np.array([si_snr(literal(ab, obj.x), obj.s) - value for ab in menu])
    changes = delta.reshape(-1, 5)
    one = changes[:, :2].max(axis=1)
    split = changes[:, 2]
    tied = changes[:, 3:].max(axis=1)
    both_lose = one < -TOL
    hidden = both_lose & (split > MIN_GAIN)
    superior = split > np.maximum.reduce([one, tied, np.zeros_like(split)]) + MIN_GAIN
    record = dict(n=len(rows), both_lose=int(both_lose.sum()),
                  hidden=int(hidden.sum()), superior=int(superior.sum()),
                  one=float(one.max()), split=float(split.max()), tied=float(tied.max()))
    if hidden.any():
        i = int(np.where(hidden, split, -np.inf).argmax())
        slot, radius, _ = rows[i]
        record["example"] = dict(slot=slot, radius=radius, delta=changes[i].tolist(),
                                 prediction={})
    for rule in ("additive", "slope", "bound"):
        predictions = obj.predict(pair, y, menu, rule)
        if rule == "bound" and (predictions > delta + 1e-7).any():
            raise AssertionError("violated lower bound")
        good = predictions > TOL
        flagged = both_lose & good.reshape(-1, 5)[:, 2]
        if hidden.any():
            record["example"]["prediction"][rule] = float(predictions.reshape(-1, 5)[i, 2])
        record[rule] = dict(positive=int(good.sum()), false=int((good & (delta < -TOL)).sum()),
                            flagged=int(flagged.sum()), flagged_losses=int((flagged & (split < -TOL)).sum()),
                            hidden_up=int((hidden & flagged).sum()),
                            gain=float(delta[predictions.argmax()]))
    return value, record


def stencil_rows():
    """Read the best repeated sources from the published coverage diagnostic."""
    table = np.genfromtxt(TABLE, delimiter=",", dtype=None, names=True)
    sources, indices = load_sources()
    bank = dict(zip(indices, sources, strict=True))
    for i, x, s, cap in episode_data(0, len(table)):
        row = table[i]
        a = row["repeat_a"]
        if row["episode"] != i or a != row["repeat_b"]:
            raise ValueError("expected a repeated bank entry for this episode")
        value, record = scan(Objective(x, s), parse(bank[a]))
        if abs(cap - value - row["repeat_gap"]) > 1e-7:
            raise ValueError("initial scores disagree")
        result = dict(episode=i, initial=a)
        for key in ("n", "both_lose", "hidden", "superior", "one", "split", "tied"):
            result[key] = record[key]
        for rule in ("additive", "slope", "bound"):
            for name, number in record[rule].items():
                result[rule + "_" + name] = number
        ex = record.get("example", {})
        result.update(slot=ex.get("slot", -1), radius=ex.get("radius", 0))
        types = ("plus", "minus", "opposite", "both_plus", "both_minus")
        for j, key in enumerate(types):
            result[key] = ex["delta"][j] if ex else ""
        for rule in ("additive", "slope", "bound"):
            result[rule + "_opposite"] = ex["prediction"][rule] if ex else ""
        yield {k: round(v, 9) if isinstance(v, float) else v for k, v in result.items()}
