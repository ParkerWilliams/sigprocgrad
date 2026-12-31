"""Publish and replay the dictionary experiments over copied numeric literals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import GRAMMAR
from carrier.metrics import si_snr, trim_edges
from scripts.mirror_choice import CONTROLS, STEPS
from scripts.mirror_extension import LIMIT, revisits
from scripts.mirror_pairs import DATA, episode_data, pair_scores, projection_weights
from scripts.mirror_vocabulary import RULES as SURROGATES, dictionary, responses
from scripts.report_mirror_widths import paired, stats, write_csv

TABLE = DATA / "dictionary.csv"
OPTIMA = DATA / "optima.csv"
EXTENSION = DATA / "continuation.csv"
ABLATION = DATA / "ablation.csv"
SUMMARY = DATA / "dictionary.json"
STATES = ("aa", "ab", "cb", "cd")
RULES = (*SURROGATES, "exact")
ARMS = (*CONTROLS, "reject")


def records(runs):
    keys, _ = dictionary()
    path = runs / "vocab" / f"choices-0-{SIGNAL.walk_dev_seeds[1]}.json"
    exact = json.loads((runs / "vocab" / "exact.json").read_text())
    for row in json.loads(path.read_text()) + exact:
        record = dict(episode=row["episode"], rule=row["rule"])
        for step, node in enumerate("abcd"):
            k = row["ids"][step][step % 2]
            record[node], record[node + "_donor"] = keys[k]
            record[STATES[step] + "_gap"] = round(row["gaps"][step], 9)
        record["screened_finalists"] = sum(row.get("finalists", []))
        yield record


def optimum_rows(runs):
    for row in json.loads((runs / "vocab" / "optimum.json").read_text()):
        yield dict(episode=row["episode"], a=row["a"][0], a_donor=row["a"][1],
                   b=row["b"][0], b_donor=row["b"][1], gap=round(row["gap"], 9),
                   eligible_masks=row["eligible"], finalists=row["counts"][-1],
                   error=row["error"])


def continuation_rows(runs):
    for row in json.loads((runs / "vocab" / "extension.json").read_text()):
        for step, (a, u, b, v, gap) in enumerate(row["rows"][3:], 4):
            yield dict(episode=row["episode"], step=step, a=a, a_donor=u, b=b, b_donor=v,
                       gap=round(gap, 9), revisit=row["revisit"] if step == len(row["rows"]) else 0)


def ablation_rows(runs):
    trials = json.loads((runs / "vocab" / "ablation.json").read_text())
    trials += json.loads((runs / "vocab" / "rejection.json").read_text())
    for row in trials:
        result = dict(episode=row["episode"], rule=row["rule"])
        for i, (a, donor, gap) in enumerate(row["steps"], 1):
            result[f"template_{i}"] = a
            result[f"donor_{i}"] = donor
            result[f"gap_{i}"] = round(gap, 9)
        yield result


def verify_controls(controls, rows, extra, library, x, s, cap, best):
    np.testing.assert_array_equal(controls["rule"], ARMS)
    early = {row["rule"]: row for row in rows}
    for r in controls:
        rule = r["rule"]
        start = early["target" if rule == "target" else "gradient"]
        ab = [(start["a"], start["a_donor"])] * 2
        accepted = np.inf
        for i in range(1, STEPS + 1):
            key = r[f"template_{i}"], r[f"donor_{i}"]
            if i == 1 and key != ab[0]:
                raise ValueError("wrong control start")
            before = ab.copy()
            ab[(i - 1) % 2] = key
            if rule in early and i <= 4:
                node = "abcd"[i - 1]
                if key != (early[rule][node], early[rule][node + "_donor"]):
                    raise ValueError("inconsistent control choices")
            if rule == "slope" and i >= 4 and i <= extra[-1]["step"]:
                row = extra[i - 4]
                if ab != [(row[k], row[k + "_donor"]) for k in "ab"]:
                    raise ValueError("control and continuation disagree")
            gap = cap - si_snr(run_cascade([library[k] for k in ab], x), s)
            np.testing.assert_allclose(gap, r[f"gap_{i}"], atol=1e-7, rtol=0)
            if gap < best - 1e-7:
                raise ValueError("control beat the optimum")
            if rule == "reject" and gap >= accepted - 1e-9:
                ab = before
            else:
                accepted = gap


def verify_extension(rows, start, library, x, s, cap, best):
    nodes = {k: (start[k], start[k + "_donor"]) for k in "abcd"}
    path = [[nodes[k] for k in state] for state in STATES]
    np.testing.assert_array_equal(rows["step"], np.arange(4, len(rows) + 4))
    if not len(rows) or rows[-1]["step"] > LIMIT:
        raise ValueError("invalid continuation length")
    for row in rows:
        ab = [(row[k], row[k + "_donor"]) for k in "ab"]
        if row["step"] == 4:
            if ab != path[-1]:
                raise ValueError("wrong starting pair")
        else:
            fixed = int(row["step"]) % 2
            if ab[fixed] != path[-1][fixed] or revisits(path):
                raise ValueError("wrong partner or continued after a repeated state")
            path.append(ab)
        gap = cap - si_snr(run_cascade([library[key] for key in ab], x), s)
        np.testing.assert_allclose(gap, row["gap"], atol=1e-7, rtol=0)
        if gap < best - 1e-7 or row["revisit"] != revisits(path):
            raise ValueError("invalid continuation or cycle")
    if len(path) < LIMIT and not revisits(path):
        raise ValueError("walk stopped too early")


def verify(data, optima, extra, ablation):
    keys, sources = dictionary()
    library = dict(zip(keys, sources, strict=True))
    if len(data) != len(RULES) * SIGNAL.walk_dev_seeds[1]:
        raise ValueError("incomplete dictionary comparison")
    episodes = np.arange(SIGNAL.walk_dev_seeds[1])
    np.testing.assert_array_equal(optima["episode"], episodes)
    np.testing.assert_array_equal(np.unique(extra["episode"]), episodes)
    np.testing.assert_array_equal(np.unique(ablation["episode"]), episodes)
    coverage = np.genfromtxt(DATA / "coverage.csv", names=True, dtype=None, delimiter=",")
    for key in ("grid_gap", "chosen_gap", "target_only_gap"):
        if (optima["gap"] > coverage[key] + 1e-7).any():
            raise ValueError(f"optimum lost to {key}")
    for i, x, s, cap in episode_data(0, SIGNAL.walk_dev_seeds[1]):
        solution = optima[i]
        pair = [library[solution[k], solution[k + "_donor"]] for k in "ab"]
        best = cap - si_snr(run_cascade(pair, x), s)
        np.testing.assert_allclose(solution["gap"], best, atol=1e-7, rtol=0)
        rows = data[data["episode"] == i]
        np.testing.assert_array_equal(rows["rule"], RULES)
        continued = extra[extra["episode"] == i]
        verify_extension(continued, rows[rows["rule"] == "slope"][0], library, x, s, cap, best)
        verify_controls(ablation[ablation["episode"] == i], rows, continued, library, x, s, cap, best)
        for row in rows:
            chosen = {c: library[row[c], row[c + "_donor"]] for c in "abcd"}
            gaps = [cap - si_snr(run_cascade([chosen[c] for c in pair], x), s)
                    for pair in STATES]
            np.testing.assert_allclose(gaps, [row[p + "_gap"] for p in STATES],
                                       atol=1e-7, rtol=0)
            if min(gaps) < best - 1e-7:
                raise ValueError("a four-scan result beat the optimum")
            if row["rule"] in ("bound", "projection", "exact") and (np.diff(gaps) > 1e-7).any():
                raise ValueError("a tight lower bound allowed a loss")
            if row["rule"] != "target":
                if (row["a"], row["a_donor"]) != (rows[0]["a"], rows[0]["a_donor"]):
                    raise ValueError("inconsistent warm starts")
                if row["ab_gap"] < rows[-1]["ab_gap"] - 1e-7:
                    raise ValueError("a surrogate beat the exact partner for the same A")


def extension_stats(extra, episodes, early, optimum):
    budgets = (7, 8, 16, LIMIT)
    curves = []
    stops, cycles = [], []
    for i, gap in zip(episodes, early, strict=True):
        r = extra[extra["episode"] == i]
        curves.append([min(gap, float(r["gap"][r["step"] <= b].min())) for b in budgets])
        stops.append(int(r["step"][-1]))
        if r["revisit"][-1]:
            cycles.append(int(r["step"][-1] - r["revisit"][-1]))
    best = np.stack(curves).T
    return dict(by_budget={str(n): stats(g) for n, g in zip(budgets, best, strict=True)},
                stopped_by_repeat=len(cycles), median_rounds=float(np.median(stops)), max_rounds=max(stops),
                cycle_lengths={str(c): cycles.count(c) for c in sorted(set(cycles))},
                gained_over_tenth_db=int((early - best[-1] > 0.1).sum()),
                headroom={k: dict(exact_matches=int((g - optimum < 1e-7).sum()),
                                  within_tenth_db=int((g - optimum <= 0.1).sum()),
                                  within_one_db=int((g - optimum <= 1).sum()),
                                  **paired(g, optimum))
                          for k, g in (("4", early), ("7", best[0]), (str(LIMIT), best[-1]))},
                change=paired(early, best[-1]))


def ablation_stats(data, sl):
    best = {}
    last = {}
    for name in ARMS:
        rows = data[data["rule"] == name][sl]
        gaps = np.stack([rows[f"gap_{i}"] for i in range(1, STEPS + 1)])
        best[name] = np.minimum.accumulate(gaps, axis=0)
        last[name] = stats(gaps[-1])
    pairs = (("target", "target_common"), ("target_common", "slope_norm"),
             ("gradient", "slope_norm"), ("partner_raw", "slope"),
             ("gradient", "partner_raw"), ("slope_norm", "slope"),
             ("target_common", "slope"), ("target", "slope"), ("reject", "slope"))
    gain = best["reject"][-1] - best["slope"][-1]
    return dict(last_proposal=last,
                gained_over_tenth_vs_reject=int((gain > 0.1).sum()),
                lost_over_tenth_vs_reject=int((gain < -0.1).sum()),
                running_best={k: [stats(r) for r in v] for k, v in best.items()},
                comparisons={a + "_to_" + b: {str(i): paired(best[a][i - 1], best[b][i - 1])
                                               for i in (4, STEPS)} for a, b in pairs})


def summarize(data, optima, extra, ablation):
    report = {}
    for label, sl in (("pilot", slice(0, 20)), ("additional", slice(20, None)),
                      ("all", slice(None))):
        best = {"optimum": optima["gap"][sl]}
        curves = {"optimum": dict(best=stats(best["optimum"]))}
        for name in RULES:
            arm = data[data["rule"] == name][sl]
            gaps = np.stack([arm[p + "_gap"] for p in STATES])
            best[name] = gaps.min(axis=0)
            curves[name] = dict(best=stats(best[name]), by_step=[stats(r) for r in gaps],
                                running_best=[stats(r) for r in np.minimum.accumulate(gaps, axis=0)],
                                steps_worse=int((np.diff(gaps, axis=0) > 1e-6).sum()))
        comparisons = (("gradient", "target"), ("gradient", "projection"),
                       ("target", "projection"), ("bound", "projection"),
                       ("gradient", "slope"), ("target", "slope"), ("slope", "exact"),
                       ("slope", "optimum"), ("exact", "optimum"))
        exact = data[data["rule"] == "exact"][sl]
        count = optima["eligible_masks"][sl]
        report[label] = dict(
            methods=curves,
            ablation=ablation_stats(ablation, sl),
            extension=extension_stats(extra, optima["episode"][sl], best["slope"], best["optimum"]),
            exact_finalists=int(exact["screened_finalists"].sum()),
            pair_candidates_after_mask_screen=int((count * (count + 1) // 2).sum()),
            pair_finalists=int(optima["finalists"][sl].sum()),
            max_literal_error_db=float(optima["error"][sl].max()),
            comparisons={a + "_to_" + b: paired(best[a], best[b]) for a, b in comparisons},
        )
    return report


def dense_check(seed, best_gap, cache=None):
    """Optional cross-check without any pair pruning. Can take several minutes."""
    _, x, s, cap = next(episode_data(seed, seed + 1))
    n = len(x)
    X = np.fft.rfft(x)
    t = trim_edges(s)
    t = t / np.linalg.norm(t)
    q = trim_edges(x) - t * (trim_edges(x) @ t)
    q /= np.linalg.norm(q)
    # Independent form of the single-mask bound. Let the partner be m +/- d
    # at each frequency. First bound its deviation from the midpoint.
    m, d = (1 + GRAMMAR.floor) / 2, (1 - GRAMMAR.floor) / 2
    tau = 10**(-(cap - max(3.0, best_gap) - 1e-7) / 20)
    rows = [projection_weights(X, q + sign * tau * t, n) for sign in (-1, 1)]
    forms = m * np.stack(rows) - d * np.abs(rows)
    tol = 1e-8 * (1 + np.linalg.norm(x)) * (1 + tau)
    _, sources = dictionary()
    keep = []
    for j in range(0, len(sources), 256):
        h = responses(cache, sources[j:j + 256], n)
        keep.append(h[(h @ forms.T <= tol).any(axis=1)])
    h = np.concatenate(keep)
    if not len(h):
        raise AssertionError("independent audit lost the published winner")
    # Score every remaining pair by inverse FFT, including repeated programs.
    u, v = np.triu_indices(len(h))
    gap = cap - pair_scores(X, s, h, u, v).max()
    np.testing.assert_allclose(gap, best_gap, atol=1e-7, rtol=0)
    print("dense check", seed, len(h), len(u), gap, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="rebuild the published tables from raw results")
    parser.add_argument("--dense", type=int, nargs="+", help="also score all surviving pairs for these seeds")
    args = parser.parse_args()
    if args.runs:
        write_csv(TABLE, records(args.runs))
        write_csv(OPTIMA, optimum_rows(args.runs))
        write_csv(EXTENSION, continuation_rows(args.runs))
        write_csv(ABLATION, ablation_rows(args.runs))
    data = np.genfromtxt(TABLE, delimiter=",", names=True, dtype=None)
    optima = np.genfromtxt(OPTIMA, delimiter=",", names=True, dtype=None)
    extra = np.genfromtxt(EXTENSION, delimiter=",", names=True, dtype=None)
    ablation = np.genfromtxt(ABLATION, delimiter=",", names=True, dtype=None)
    verify(data, optima, extra, ablation)
    summary = summarize(data, optima, extra, ablation)
    if args.runs:
        SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    elif summary != json.loads(SUMMARY.read_text()):
        raise ValueError("inconsistent dictionary summary")
    for key, values in summary["all"]["methods"].items():
        print(key, values["best"])
    for seed in args.dense or []:
        cache = next(Path("runs/mirror/vocab").glob("0-200-*/responses"), None)
        dense_check(seed, optima["gap"][seed], cache)


if __name__ == "__main__":
    main()
