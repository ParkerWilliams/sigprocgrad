"""Use only canonical greedy source for supervised development evaluations.

The solver sees the noisy waveform and clean target. The oracle cap is used
after selection to report gaps. Main evaluation requires no model weights.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import Program
from carrier.metrics import si_snr
from carrier.render import is_canonical, parse, render
from scripts.mirror_pairs import DATA, episode_data, solve, weights
from scripts.mirror_prefix import CENTERS, fit_prefix, request
from scripts.mirror_readout import ARMS, TABLE, TUNED, literal_source, open_panels, rows
from scripts.repeated_source import impulse_responses, rank_programs, response_gradient, uphill_bin
from scripts.report_mirror_widths import paired, write_csv

SCORES = DATA / "prefix_scores.csv"
SUMMARY = DATA / "prefix.json"
LIMITS = (1, 2, 4, 8)
SELECTORS = ("direct", "slope", "target", "repeat", "alternate",
             *(f"joint{n}" for n in LIMITS), "best")
GROUPS = ("seed", *ARMS)


def center_request(x, s):
    """Discard the fractional Hz of the strongest uphill bin."""
    hz = uphill_bin(x, s) * SIGNAL.fs / len(x)
    return int(np.clip(hz, CENTERS.start, CENTERS.stop - 1))


def steer_one(x, s, encoder, decoder, **options):
    """Make a single frequency request from scratch, then decode normally.

    Return the integer request, the fit, and the full canonical source or None.
    The experiment uses a frozen CPU encoder and decoder in eval mode.
    """
    import torch
    from carrier.tokenizer import encode

    m = center_request(x, s)
    seed, prefix = request(m)
    with torch.no_grad():
        initial = encoder(torch.tensor(encode(seed))[None])[0]
    result = fit_prefix(decoder, initial, prefix, **options)
    emitted = decoder.greedy(result.z[None])[0].cpu().numpy()
    return m, result, literal_source(emitted)


def sources_for(panels, arm):
    """Index by requested integer, regardless of what was eventually printed."""
    if arm == "seed":
        return {m: request(m)[0] for m in CENTERS}
    return {m: literal_source(ids) for m, ids in zip(CENTERS, panels[arm]["ids"], strict=True)}


def unique_sources(sources):
    first = {}
    for m, src in sources.items():
        if src is not None:
            if not is_canonical(src):
                raise ValueError("noncanonical program")
            first.setdefault(src, m)
    if not first:
        raise ValueError("no canonical programs in grid")
    return list(first), list(first.values())


def choose_decoded(x, s, *, arm="prefix"):
    """Return a stored latent and its exact emitted code for two identical calls.

    Rank the full grid by the normalized output derivative for repetition.
    """
    panels = open_panels()
    if arm not in ARMS:
        raise ValueError("expected an archived decoder arm")
    sources, keys = unique_sources(sources_for(panels, arm))
    h = impulse_responses(sources, len(x))**2
    scores = rank_programs(np.asarray(x)[None], np.asarray(s)[None], h, h**2, "gradient")
    k = int(scores.argmax())
    return panels[arm]["z"][CENTERS.index(keys[k])].copy(), sources[k]


def pair_order(x, s, h, limit):
    """Rank complete, normalized two-call outputs by slope at the identity.

    h contains one real rFFT impulse response per program, shape (P, N//2+1).
    The numerator and full output energy both factor into weighted Gram matrices.
    """
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("expected a positive number of candidate pairs")
    h2 = h**2
    power = weights(len(x)) * abs(np.fft.rfft(x))**2
    energy = h2 @ (h2 * power).T
    if not np.all(np.isfinite(energy) & (energy > 0)):
        raise ValueError("need nonzero finite outputs")
    score = (h @ (h * response_gradient(x, s)).T) / np.sqrt(energy)
    a, b = np.triu_indices(len(h))
    keep = np.argsort(-score[a, b], kind="stable")[:limit]
    return list(zip(a[keep], b[keep], strict=True))


def choose_decoded_pair(x, s, *, arm="prefix", checks=8):
    """Run the top pairs by slope literally. Return score, two latents and source."""
    x, s = np.asarray(x, dtype=float), np.asarray(s, dtype=float)
    if x.ndim != 1 or x.shape != s.shape or not np.isfinite([x, s]).all():
        raise ValueError("expected finite 1-D input and target of equal length")
    if arm not in ARMS:
        raise ValueError("expected an archived decoder arm")
    panels = open_panels()
    sources, keys = unique_sources(sources_for(panels, arm))
    h = impulse_responses(sources, len(x))
    pairs = pair_order(x, s, h, checks)
    scores = [literal_value(sources[a], sources[b], x, s) for a, b in pairs]
    k = int(np.argmax(scores))
    z = panels[arm]["z"][[CENTERS.index(keys[j]) for j in pairs[k]]]
    return scores[k], z, tuple(sources[j] for j in pairs[k])


def literal_value(a, b, x, s):
    if not is_canonical(a) or not is_canonical(b):
        raise ValueError("invalid program")
    value = si_snr(run_cascade([a, b], x), s)
    if not np.isfinite(value):
        raise ValueError("non-finite score")
    return value


def suffix_control(src, seed, mode):
    """Diagnostic only. Hold the actual printed center or printed tail fixed."""
    if src is None:
        return None
    p, q = parse(src), parse(seed)
    if p.name != q.name:
        return None
    a, b = (p, q) if mode == "restore_tail" else (q, p)
    return render(Program(p.fid, (a.slots[0], *b.slots[1:])))


def score_grid(panels, arm, episodes):
    by_request = sources_for(panels, arm)
    sources, keys = unique_sources(by_request)
    h = impulse_responses(sources, SIGNAL.n)
    h2 = h**2
    x, s = [np.stack([record[k] for record in episodes]) for k in (1, 2)]
    choices = {rule: rank_programs(x, s, h2, h2**2, rule).argmax(axis=1)
               for rule in ("gradient", "target")}
    for j, (episode, wave, target, cap) in enumerate(episodes):
        m = center_request(wave, target)
        row = dict(arm=arm, episode=episode, direct=m)
        direct = by_request[m]
        # A missing direct proposal is a failure. Bank selectors can use the
        # other canonical programs, as in the complete decoder library study.
        row["direct_gap"] = (round(cap - literal_value(direct, direct, wave, target), 9)
                             if direct is not None else "")
        for mode in ("restore_tail", "restore_center"):
            changed = suffix_control(direct, request(m)[0], mode)
            row[mode + "_gap"] = (round(cap - literal_value(changed, changed, wave, target), 9)
                                 if changed is not None else "")
        for label, rule in (("slope", "gradient"), ("target", "target")):
            k = int(choices[rule][j])
            row[label] = keys[k]
            row[label + "_gap"] = round(cap - literal_value(sources[k], sources[k], wave, target), 9)
        pairs = pair_order(wave, target, h, max(LIMITS))
        scores = [literal_value(sources[a], sources[b], wave, target) for a, b in pairs]
        for n in LIMITS:
            label = f"joint{n}"
            k = int(np.argmax(scores[:n]))
            a, b = pairs[k]
            row[label + "_a"], row[label + "_b"] = keys[a], keys[b]
            row[label + "_gap"] = round(cap - scores[k], 9)
        winners, _ = solve(wave, target, h, h2)
        for name, (a, b, predicted) in winners.items():
            label = "alternate" if name == "gradient" else name
            row[label + "_a"], row[label + "_b"] = keys[a], keys[b]
            actual = literal_value(sources[a], sources[b], wave, target)
            if abs(actual - predicted) > 1e-7:
                raise ValueError("spectrum and source disagree")
            row[label + "_gap"] = round(cap - actual, 9)
        if row["best_gap"] > min(row[key + "_gap"] for key in SELECTORS[1:]) + 1e-7:
            raise ValueError("inconsistent pair optimum")
        yield row


def summarize(programs, results):
    report = {}
    for name in ARMS:
        arm_rows = [r for r in programs if r["arm"] == name]
        valid = [r for r in arm_rows if r["canonical"]]
        data = dict(total=len(arm_rows), valid=len(valid),
                    unique=len({(r["family"], r["slots"]) for r in valid}),
                    prefix=sum(r["prefix"] for r in arm_rows),
                    requested=sum(r["requested"] for r in arm_rows),
                    exact=sum(r["exact"] for r in arm_rows),
                    median_drift=round(float(np.median([r["drift"] for r in arm_rows])), 6))
        slots = np.array([list(map(float, r["slots"].split("|"))) for r in valid
                          if r["family"] == "band_mask"])
        if len(slots):
            data["band_masks"] = len(slots)
            data["bandwidth_percentiles"] = np.percentile(slots[:, 1], [0, 50, 90, 100]).round(6).tolist()
            data["edge_percentiles"] = np.percentile(slots[:, 2], [0, 50, 90, 100]).round(6).tolist()
        if name in TUNED:
            data.update(median_calls=int(np.median([r["calls"] for r in arm_rows])),
                        evaluations=sum(r["calls"] for r in arm_rows),
                        cpu_seconds=round(sum(r["cpu"] for r in arm_rows), 4),
                        best_at_start=sum(r["best_at"] == 1 for r in arm_rows))
        report[name] = data

    def gaps(name, key):
        v = [row[key + "_gap"] for row in results if row["arm"] == name]
        return np.array([float(g) if g != "" else np.inf for g in v])

    scores = {}
    for name in GROUPS:
        scores[name] = {}
        for key in (*SELECTORS, "restore_tail", "restore_center"):
            g = gaps(name, key)
            median = float(np.median(g))
            scores[name][key] = dict(hits=int((g <= 3).sum()), invalid=int((~np.isfinite(g)).sum()),
                                     median=round(median, 6) if np.isfinite(median) else None)

    comparisons = {}
    for name in ("initial", "random", "reverse", "ce", "line", "plain", "shared"):
        comparisons[name + "_to_prefix"] = paired(gaps(name, "slope"), gaps("prefix", "slope"))
    comparisons["slope_to_joint8"] = paired(gaps("prefix", "slope"), gaps("prefix", "joint8"))
    comparisons["initial_to_prefix_direct"] = paired(gaps("initial", "direct"), gaps("prefix", "direct"))
    comparisons["target_to_slope"] = paired(gaps("prefix", "target"), gaps("prefix", "slope"))
    return dict(programs=report, results=scores, comparisons=comparisons)


def verify_table(path, expected):
    with path.open(newline="") as f:
        for row, item in zip(csv.DictReader(f), expected, strict=True):
            if row.keys() != item.keys():
                raise ValueError("unexpected table header")
            for k, v in item.items():
                if isinstance(v, (float, np.floating)):
                    np.testing.assert_allclose(float(row[k]), v, rtol=0, atol=1e-7, err_msg=k)
                elif row[k] != str(v):
                    raise ValueError(f"mismatch in {k} of {path}")


def run(write):
    panels = open_panels()
    programs = list(rows(panels))
    verify_table(TABLE, programs)
    episodes = list(episode_data(0, SIGNAL.walk_dev_seeds[1]))
    results = []
    for arm in GROUPS:
        records = list(score_grid(panels, arm, episodes))
        results.extend(records)
        print(arm, *(sum(r[k + "_gap"] != "" and r[k + "_gap"] <= 3 for r in records)
                     for k in SELECTORS), flush=True)
    summary = summarize(programs, results)
    if write:
        write_csv(SCORES, results)
        SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    else:
        verify_table(SCORES, results)
        if summary != json.loads(SUMMARY.read_text()):
            raise ValueError("published report does not match the replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate scores and summary")
    run(parser.parse_args().write)
