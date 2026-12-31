"""Make the 400-round walk results portable and replay their final sources.

With --runs runs/mirror, rebuild CSV and JSON outputs from per-episode caches.
Without it, verify the published end points, re-run the one-step comparisons
and recompute the statistics. No training data or model weights are needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.grammar import Program
from carrier.metrics import si_snr
from carrier.render import parse
from scripts import mirror_edits, mirror_starts
from scripts.mirror_edits import CHECKPOINTS, RULES, literal
from scripts.mirror_pairs import BANK, DATA, load_sources
from scripts.mirror_scan import stencil_rows
from scripts.mirror_starts import CONTROLS
from scripts.report_mirror_widths import paired, write_csv

WALKS = DATA / "walks.csv"
STENCILS = DATA / "one_step.csv"
SUMMARY = DATA / "edits.json"
BUDGETS = (0, *CHECKPOINTS)
ALL_RULES = (*RULES, *CONTROLS)


def walk_rows(root, stop=SIGNAL.walk_dev_seeds[1]):
    fingerprint = hashlib.sha256(Path(mirror_edits.__file__).read_bytes() + BANK.read_bytes()).hexdigest()
    start_hash = mirror_starts.fingerprint()
    for i in range(stop):
        row = json.loads((root / "edits" / f"{i:03}.json").read_text())
        controls = json.loads((root / "starts" / f"{i:03}.json").read_text())
        if row["episode"] != i or row["fingerprint"] != fingerprint:
            raise ValueError(f"wrong episode or stale cache for {i}")
        if controls["episode"] != i or controls["fingerprint"] != start_hash:
            raise ValueError(f"wrong episode or stale starting control for {i}")
        for key in ALL_RULES:
            result = (controls if key in CONTROLS else row)["results"][key]
            rec = dict(episode=i, initial=result.get("initial", row["initial"]), rule=key)
            for name in ("ranked", "checked", "programs", "accepted"):
                rec[name] = result[name]
            rec["first"] = -1 if result["first"] is None else result["first"]
            for step, gap in zip(BUDGETS, result["gaps"], strict=True):
                rec[f"gap_{step}"] = round(gap, 9)
            rec["advantage"] = round(result["advantage"], 9)
            for name, slots in zip(("a", "b"), result["slots"], strict=True):
                rec[name] = "|".join(map(str, slots))
            yield rec


def verify_walks(table):
    """Reconstruct the start, end and both repetition controls from source."""
    episodes, bank, starts = mirror_starts.experiment()
    if len(table) != len(ALL_RULES) * SIGNAL.walk_dev_seeds[1]:
        raise ValueError("incomplete walk table")
    if not np.isfinite([table[f"gap_{b}"] for b in BUDGETS]).all():
        raise ValueError("non-finite walk scores")
    for i, x, s, cap in episodes:
        rows = table[table["episode"] == i]
        np.testing.assert_array_equal(rows["rule"], ALL_RULES)
        for row in rows:
            init, rule = CONTROLS.get(row["rule"], ("gradient", row["rule"]))
            k = starts[init][i]
            if row["initial"] != k:
                raise ValueError(f"unexpected initial source for {i}")
            if init != "gradient" and k == starts["gradient"][i]:
                original = rows[rows["rule"] == rule][0]
                if any(row[col] != original[col] for col in table.dtype.names if col != "rule"):
                    raise ValueError("identical start and strategy failed to reproduce")
            p = parse(bank[k])
            initial = cap - si_snr(literal((p, p), x), s)
            pair = [Program(p.fid, tuple(map(float, row[side].split("|")))) for side in ("a", "b")]
            value = si_snr(literal(pair, x), s)
            repeat = max(si_snr(literal((q, q), x), s) for q in pair)
            np.testing.assert_allclose([initial, cap - value, value - repeat],
                                       [row["gap_0"], row["gap_400"], row["advantage"]],
                                       atol=1e-7, rtol=0)
            gaps = np.array([row[f"gap_{b}"] for b in BUDGETS])
            first = row["first"]
            if first < -1 or first > BUDGETS[-1]:
                raise ValueError("invalid first hit round")
            if not (0 <= row["accepted"] <= row["checked"] <= BUDGETS[-1] and
                    row["checked"] <= row["ranked"] <= 8 * row["checked"]):
                raise ValueError("invalid trial counts")
            if rule == "random" and row["ranked"] != row["checked"]:
                raise ValueError("random search must sample just one proposal")
            hits = (first >= 0) & (first <= np.array(BUDGETS))
            if (np.diff(gaps) > 1e-7).any() or not np.array_equal(gaps <= 3, hits):
                raise ValueError(f"inconsistent checkpoints in episode {i}")
            if row["rule"] == "tied" and pair[0] != pair[1]:
                raise ValueError("tied walk ended at distinct programs")


def describe_scan(r):
    out = dict(cells=int(r["n"].sum()), hidden_cells=int(r["hidden"].sum()),
               both_singles_lose=int(r["both_lose"].sum()),
               hidden_episodes=int((r["hidden"] > 0).sum()),
               superior_cells=int(r["superior"].sum()),
               superior_episodes=int((r["superior"] > 0).sum()),
               best_split_beats_others=int((r["split"] > np.maximum(r["one"], r["tied"]) + 0.1).sum()))
    for key in ("additive", "slope", "bound"):
        gains = r[key + "_gain"]
        out[key] = dict(predicted_up=int(r[key + "_positive"].sum()),
                        predicted_up_but_down=int(r[key + "_false"].sum()),
                        hidden_predicted_up=int(r[key + "_hidden_up"].sum()),
                        flagged_with_losing_singles=int(r[key + "_flagged"].sum()),
                        losses_with_losing_singles=int(r[key + "_flagged_losses"].sum()),
                        top_losses=int((gains < -1e-6).sum()),
                        top_median_gain_db=round(float(np.median(gains)), 6))
    compare = paired(-r["additive_gain"], -r["slope_gain"])
    out["joint_vs_additive"] = {k: compare[k] for k in ("median_gain_db", "gain_ci95")}
    gain = r["slope_gain"] - r["additive_gain"]
    out["joint_vs_additive"].update(wins=int((gain > 1e-6).sum()), losses=int((gain < -1e-6).sum()))
    return out


def mask_geometry(r):
    """Measure whether the two printed masks set different sides of the overlap."""
    a, b = [np.array([list(map(float, s.split("|"))) for s in r[k]]) for k in ("a", "b")]
    la, lb = a[:, 0] - a[:, 1] / 2, b[:, 0] - b[:, 1] / 2
    ra, rb = a[:, 0] + a[:, 1] / 2, b[:, 0] + b[:, 1] / 2
    width = np.minimum(ra, rb) - np.maximum(la, lb)
    tol = 1e-9
    split = ((la > lb + tol) & (ra > rb + tol)) | ((lb > la + tol) & (rb > ra + tol))
    return dict(different_sides=int((split & (width > tol)).sum()),
                both_sharpest=int(((a[:, 2] == 0.5) & (b[:, 2] == 0.5)).sum()),
                median_separation_hz=round(float(np.median(abs(a[:, 0] - b[:, 0]))), 6),
                median_overlap_hz=round(float(np.median(np.maximum(width, 0))), 6))


def describe_walk(r):
    first = np.where(r["first"] < 0, BUDGETS[-1] + 1, r["first"])
    half = int(np.sort(first)[(len(first) - 1) // 2])
    gaps = np.array([r[f"gap_{b}"] for b in BUDGETS])
    repeat = gaps[-1] + r["advantage"]
    return dict(within_3_db=(gaps <= 3).sum(axis=1).tolist(),
                best_member_repeated_hits=int((repeat <= 3).sum()),
                pair_only_hits=int(((gaps[-1] <= 3) & (repeat > 3)).sum()),
                repeat_only_hits=int(((gaps[-1] > 3) & (repeat <= 3)).sum()),
                beats_repeat_by_one_db=int((r["advantage"] > 1).sum()),
                median_db=np.round(np.median(gaps, axis=1), 6).tolist(),
                rounds_to_half=half if half <= BUDGETS[-1] else None,
                median_pair_advantage_db=round(float(np.median(r["advantage"])), 6),
                distinct_final_codes=int((r["a"] != r["b"]).sum()),
                median_cost={k: float(np.median(r[k]))
                             for k in ("ranked", "checked", "programs", "accepted")})


def summarize(scan, table):
    result = {"rounds": list(BUDGETS)}
    sources, ids = load_sources()
    bank = {k: parse(s).name for k, s in zip(ids, sources, strict=True)}
    for label, sl in (("pilot", slice(0, 20)), ("additional", slice(20, None)),
                      ("all", slice(None))):
        arms = {key: table[table["rule"] == key][sl] for key in ALL_RULES}
        comparisons = {}
        for a, b in (("random", "slope"), ("additive", "slope"), ("target", "slope"),
                     ("slope", "bound"), ("tied", "slope"), ("random", "bound"),
                     ("target", "bound"), ("untrimmed", "bound"), ("single", "bound"),
                     ("no_split", "bound"), ("tied", "bound"), ("bound", "exact"),
                     ("shuffle_random", "random"), ("shuffle_slope", "slope"),
                     ("shuffle_random", "shuffle_slope"), ("target_only", "slope")):
            comparisons[f"{a}_to_{b}"] = {
                str(step): paired(arms[a][f"gap_{step}"], arms[b][f"gap_{step}"])
                for step in (25, 50, 400)
            }
        starts = arms[RULES[0]]["initial"]
        names = [bank[k] for k in starts]
        if any(bank[i] != "band_mask" for arm in arms.values() for i in arm["initial"]):
            raise ValueError("the overlap diagnostic requires band masks throughout")
        result[label] = dict(n=len(scan[sl]), initial_programs=len(np.unique(starts)),
                             target_same_start=int((starts == arms["target_only"]["initial"]).sum()),
                             shuffle_same_start=int((starts == arms["shuffle_slope"]["initial"]).sum()),
                             initial_families={name: names.count(name) for name in sorted(set(names))},
                             one_step=describe_scan(scan[sl]),
                             walks={k: describe_walk(v) for k, v in arms.items()},
                             mask_geometry={k: mask_geometry(v) for k, v in arms.items()},
                             comparisons=comparisons)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="rebuild the published tables from raw results")
    args = parser.parse_args()
    if args.runs:
        write_csv(WALKS, walk_rows(args.runs))
        write_csv(STENCILS, stencil_rows())
    table, scan = (np.genfromtxt(f, delimiter=",", names=True, dtype=None) for f in (WALKS, STENCILS))
    if not args.runs:
        rows = list(stencil_rows())
        for name in scan.dtype.names:
            expected = [np.nan if r[name] == "" else r[name] for r in rows]
            np.testing.assert_allclose(scan[name], expected, atol=1e-7, rtol=0, equal_nan=True)
    verify_walks(table)
    result = summarize(scan, table)
    if args.runs:
        SUMMARY.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    elif result != json.loads(SUMMARY.read_text()):
        raise ValueError("inconsistent published summary")
    print("rounds", BUDGETS)
    for rule, record in result["all"]["walks"].items():
        print(rule, record["within_3_db"], record["median_db"][-1])


if __name__ == "__main__":
    main()
