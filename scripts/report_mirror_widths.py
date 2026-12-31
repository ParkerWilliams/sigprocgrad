"""Publish or independently replay the finite-library and width-copy results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from carrier.render import render
from scripts.mirror_pairs import DATA, episode_data, load_sources, pair_scores
from scripts.mirror_widths import bracket, choose, copy_width, masks, vocabulary
from scripts.repeated_source import WIDTHS, impulse_responses

TABLE = DATA / "coverage.csv"
SUMMARY = DATA / "coverage.json"


def target_only(bank, templates, donors, x, s):
    peak = int(abs(np.fft.rfft(s)).argmax())
    recipe = bracket(templates, donors, peak * SIGNAL.fs / len(s), 4)
    return si_snr(run_cascade([render(copy_width(bank, r)) for r in recipe], x), s)


def collect(runs):
    bank = masks()
    templates, donors = vocabulary(bank)
    for i, x, s, cap in episode_data(0, SIGNAL.walk_dev_seeds[1]):
        p, w = (json.loads((runs / stage / f"{i:03}.json").read_text())
                for stage in ("pairs", "widths"))
        if p["episode"] != i or w["episode"] != i:
            raise ValueError("misaligned episodes")
        np.testing.assert_allclose(cap, w["cap"], atol=1e-7, rtol=0)
        row = dict(episode=i, gradient_bin=w["bin"], target_bin=w["peak"],
                   finalists=p["survivors"][-1], grid_finalists=w["survivors"])
        for key in ("repeat", "gradient", "best"):
            row[key + "_a"], row[key + "_b"] = p[key]["ids"]
            row[key + "_gap"] = p[key]["gap"]
        row["max_error"] = max(p[key]["error"] for key in ("repeat", "gradient", "best"))
        row["grid_a"], row["grid_donor"] = w["grid"]
        row["grid_gap"] = cap - w["grid_score"]
        for key in ("fixed", "chosen"):
            for node, rec in zip(("a", "b"), w[key], strict=True):
                row[f"{key}_{node}"], row[f"{key}_{node}_donor"] = rec
        for width, value in zip(WIDTHS, w["scores"], strict=True):
            row[f"width{width}_gap"] = cap - value
        row.update(fixed_aa_gap=cap - w["repeats"][0], fixed_bb_gap=cap - w["repeats"][1],
                   chosen_width=w["width"], chosen_gap=cap - max(w["scores"]),
                   direct_gap=cap - w["direct"],
                   target_only_gap=cap - target_only(bank, templates, donors, x, s))
        yield {k: round(v, 9) if k.endswith("_gap") else v for k, v in row.items()}


def write_csv(path, records):
    rows = list(records)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(gaps):
    return dict(median_db=round(float(np.median(gaps)), 6),
                within_3_db=int((gaps <= 3).sum()), n=len(gaps))


def paired(a, b):
    """Paired episode bootstrap. Positive values favor the second method."""
    gain = a - b
    change = 100 * ((b <= 3).astype(int) - (a <= 3).astype(int))
    idx = np.random.default_rng(2718).integers(len(gain), size=(10000, len(gain)))

    def interval(v):
        return np.quantile(v, [0.025, 0.975]).round(5).tolist()

    return dict(median_gain_db=round(float(np.median(gain)), 5),
                gain_ci95=interval(np.median(gain[idx], axis=1)),
                success_change_pp=round(float(change.mean()), 5),
                change_ci95=interval(change[idx].mean(axis=1)),
                new_successes=int((change > 0).sum()), lost_successes=int((change < 0).sum()))


def summarize(data):
    result = {}
    for label, r in (("pilot", data[:20]), ("additional", data[20:]), ("all", data)):
        gaps = {k: r[k + "_gap"] for k in
                ("repeat", "gradient", "best", "grid", "width1", "width2", "width4",
                 "width8", "chosen", "direct", "target_only")}
        gaps["better_repeat_of_fixed"] = np.minimum(r["fixed_aa_gap"], r["fixed_bb_gap"])
        result[label] = {
            "methods": {k: stats(v) for k, v in gaps.items()},
            "gradient_peak_agreement": int((r["gradient_bin"] == r["target_bin"]).sum()),
            "pair_finalists": int(r["finalists"].sum()),
            "grid_finalists": int(r["grid_finalists"].sum()),
            "max_pair_error_db": float(r["max_error"].max()),
            "comparisons": {a + "_to_" + b: paired(gaps[a], gaps[b])
                            for a, b in (("gradient", "best"), ("best", "width4"),
                                         ("grid", "width4"), ("width4", "chosen"),
                                         ("better_repeat_of_fixed", "width4"))},
        }
    return result


def verify(data):
    """Replay every winning pair using the printed source, without the search cache."""
    sources, ids = load_sources()
    bank = dict(zip(ids, sources, strict=True))
    mask = masks()
    templates, donors = vocabulary(mask)
    np.testing.assert_array_equal(data["episode"], np.arange(SIGNAL.walk_dev_seeds[1]))
    for i, x, s, cap in episode_data(0, len(data)):
        r = data[i]
        if (r["repeat_a"] != r["repeat_b"]
                or r["best_gap"] > min(r["gradient_gap"], r["repeat_gap"]) + 1e-7
                or r["grid_gap"] > min(r["fixed_aa_gap"], r["fixed_bb_gap"]) + 1e-7):
            raise ValueError(f"invalid optimum at episode {i}")
        for name in ("repeat", "gradient", "best", "grid"):
            if name == "grid":
                fn = copy_width(mask, [r["grid_a"], r["grid_donor"]])
                pair = [render(fn)] * 2
            else:
                pair = [bank[r[name + suffix]] for suffix in ("_a", "_b")]
            actual = cap - si_snr(run_cascade(pair, x), s)
            np.testing.assert_allclose(actual, r[name + "_gap"], atol=1e-7, rtol=0)
        row, _ = choose(mask, templates, donors, x, s)
        for name in ("fixed", "chosen"):
            expected = [[r[name + "_" + side], r[name + "_" + side + "_donor"]]
                        for side in ("a", "b")]
            np.testing.assert_array_equal(row[name], expected)
        np.testing.assert_array_equal([row["bin"], row["peak"], row["width"]],
                                      [r["gradient_bin"], r["target_bin"], r["chosen_width"]])
        expected = [*[r[f"width{w}_gap"] for w in WIDTHS], r["fixed_aa_gap"],
                    r["fixed_bb_gap"], r["direct_gap"], r["chosen_gap"], r["target_only_gap"]]
        observed = [*row["scores"], *row["repeats"], row["direct"], max(row["scores"]),
                    target_only(mask, templates, donors, x, s)]
        np.testing.assert_allclose(cap - np.array(observed), expected, atol=1e-7, rtol=0)


def brute(data, seed):
    """Optional slow cross-check with no projections or pruning."""
    _, x, s, cap = next(episode_data(seed, seed + 1))
    sources, _ = load_sources()
    h = impulse_responses(sources, len(x))
    i, j = np.triu_indices(len(h))
    scores = pair_scores(np.fft.rfft(x), s, h, i, j)
    np.testing.assert_allclose(cap - scores.max(), data[seed]["best_gap"], atol=1e-7, rtol=0)
    print("Unpruned check passed", seed, len(i), cap - scores.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="rebuild the published tables from raw results")
    parser.add_argument("--brute", type=int, help="also check one full walk-dev library unpruned")
    args = parser.parse_args()
    if args.runs:
        write_csv(TABLE, collect(args.runs))
    data = np.genfromtxt(TABLE, delimiter=",", names=True, dtype=None)
    verify(data)
    result = summarize(data)
    if args.runs:
        SUMMARY.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    elif result != json.loads(SUMMARY.read_text()):
        raise ValueError("summary file disagrees with the per-episode rows")
    print(json.dumps(result["all"]["methods"], indent=2))
    if args.brute is not None:
        brute(data, args.brute)


if __name__ == "__main__":
    main()
