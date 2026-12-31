"""Walk-dev control for filter depth versus distinct source programs.

Run from the repository root with .venv/bin/python -m scripts.repeated_source.
The optional --walk and --atlas arguments use existing latent1 artifacts.
No model or training job is required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade, run_literal
from carrier.grammar import FAMILY_BY_NAME, Program
from carrier.metrics import si_snr, trim_edges
from carrier.render import is_canonical, parse, render

MASK = FAMILY_BY_NAME["band_mask"]
WIDTHS = (1, 2, 4, 8)
STEPS = (0, 60, 200, 400)
N_DEV = 20


def response_gradient(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Derivative of trimmed SI-SNR w.r.t. real rFFT gains at the identity."""
    x, s = np.asarray(x, dtype=np.float64), np.asarray(s, dtype=np.float64)
    y, target = trim_edges(x), trim_edges(s)
    dot = y @ target
    if dot == 0:
        raise ValueError("SI-SNR gradient undefined at zero correlation")
    residual = y - dot / (target @ target) * target
    energy = residual @ residual
    if energy == 0:
        raise ValueError("SI-SNR gradient undefined at perfect reconstruction")
    # Trimming acts on the time-domain score, after the inverse FFT.
    q = np.zeros_like(x, dtype=np.float64)
    trim_edges(q)[:] = (20 / np.log(10)) * (target / dot - residual / energy)
    grad = (np.fft.rfft(q).conj() * np.fft.rfft(x)).real * (2 / len(x))
    # DC and, for even lengths, Nyquist each occur only once.
    grad[0] *= 0.5
    if len(x) % 2 == 0:
        grad[-1] *= 0.5
    return grad


def uphill_bin(x: np.ndarray, s: np.ndarray) -> int:
    """Pick the strongest legal uphill bin using only the supervised waveform pair."""
    freq = np.fft.rfftfreq(len(x), 1 / SIGNAL.fs)
    centre = MASK.slots[0]
    legal = (freq >= centre.lo) & (freq <= centre.hi)
    return int(np.where(legal, response_gradient(x, s), -np.inf).argmax())


def propose(bin_index: int, n: int) -> list[str]:
    f0 = bin_index * SIGNAL.fs / n
    edge = MASK.slots[2]
    return [render(Program(MASK.fid, (f0, width, edge.lo))) for width in WIDTHS]


def score(sources, x, s):
    """Only canonical programs may reach the literal executor."""
    if not all(map(is_canonical, sources)):
        return -np.inf
    return si_snr(run_cascade(sources, x), s)


def control(x, s, caps):
    rows = []
    for i, (wave, target) in enumerate(zip(x, s, strict=True)):
        k = uphill_bin(wave, target)
        candidates = propose(k, len(wave))
        scores = np.array([[score([src] * depth, wave, target) for src in candidates]
                           for depth in (1, 2)])
        if not np.isfinite(scores).all():
            raise ValueError(f"invalid control at development episode {i}")
        rows.append({
            "episode": i,
            "f0_hz": parse(candidates[0]).slots[0],
            "gradient_bin": k,
            "target_peak_bin": int(abs(np.fft.rfft(target)).argmax()),
            "once_db": (caps[i] - scores[0]).tolist(),
            "twice_db": (caps[i] - scores[1]).tolist(),
        })
    return rows


def summarize(gaps):
    gaps = np.asarray(gaps)
    return dict(median_db=float(np.median(gaps)), within_3_db=int((gaps <= 3).sum()),
                trials=len(gaps))


def replay(path, x, s, caps):
    """Re-score stored source verbatim. All choices stay inside one seed and episode."""
    walk = json.loads(path.read_text())
    records = walk["records"]
    if (walk["n"] != len(x) or walk["seeds"] != 3 or walk["switch"]
            or tuple(row["step"] for row in records) != STEPS):
        raise ValueError("expected latent1 fixed-family walk, 20 episodes x 3 seeds")
    result = {}
    for channel in ("text", "probe"):
        gaps = {key: [] for key in ("paired_4", "narrow_twice_4", "either_twice_8", "cross_16")}
        for i in range(len(x) * walk["seeds"]):
            j = i % len(x)
            pairs = [r["sources"][channel][2 * i:2 * i + 2] for r in records]
            matrix = np.array([[score([a, b], x[j], s[j]) for _, b in pairs]
                               for a, _ in pairs])
            sync = matrix.diagonal()
            saved = [np.inf if r[channel][i] is None else r[channel][i] for r in records]
            np.testing.assert_allclose(caps[j] - sync, saved, atol=1e-7, rtol=0)
            repeats = []
            narrow = []
            for pair in pairs:
                # Match the four original opportunities, including invalid pairs.
                # Choose using only printed bandwidth.
                idx = None
                if all(is_canonical(src) and parse(src).fid == MASK.fid for src in pair):
                    idx = np.argmin([parse(src).slots[1] for src in pair])
                doubled = [score([src, src], x[j], s[j]) for src in pair]
                repeats.extend(doubled)
                narrow.append(doubled[idx] if idx is not None else -np.inf)
            for key, best in (("paired_4", sync.max()), ("narrow_twice_4", max(narrow)),
                              ("either_twice_8", max(repeats)), ("cross_16", matrix.max())):
                gaps[key].append(caps[j] - best)
        result[channel] = {key: summarize(v) for key, v in gaps.items()}
        gains = np.subtract(gaps["paired_4"], gaps["cross_16"])
        result[channel]["cross_16"].update(gain_over_1_db=int((gains > 1).sum()),
                                          median_gain_db=float(np.median(gains)))
    return result


def impulse_responses(sources, n):
    """Recover these zero-phase filters from actual code, independent of the task."""
    impulse = np.zeros(n)
    impulse[0] = 1.0
    table = np.empty((len(sources), n // 2 + 1))
    for i, src in enumerate(sources):
        if not is_canonical(src):
            raise ValueError(f"noncanonical atlas entry {i}")
        response = np.fft.rfft(run_literal(src, impulse))
        if np.max(abs(response.imag)) > 1e-10:
            raise ValueError("this shortcut requires real frequency responses")
        table[i] = response.real
    return table


def rank_programs(waves, targets, responses, squared, rule):
    """Rank discrete programs at an identity slot given the other node's output.

    For SI-SNR the derivative along P(w)/||P(w)|| - w drops the w term
    by scale invariance. Parseval gives each full-window output norm cheaply.
    The target control substitutes the trimmed target for the score gradient.
    """
    spectrum = np.fft.rfft(waves)
    weights = np.full(spectrum.shape[1], 2.0)
    weights[0] = 1.0
    if waves.shape[1] % 2 == 0:
        weights[-1] = 1.0
    if rule == "gradient":
        directions = np.stack([response_gradient(w, t) for w, t in zip(waves, targets, strict=True)])
    elif rule == "target":
        padded = np.zeros_like(targets)
        trim_edges(padded)[:] = trim_edges(targets)
        directions = (np.fft.rfft(padded).conj() * spectrum).real * weights / waves.shape[1]
    else:
        raise ValueError(rule)
    norms = np.sqrt(((abs(spectrum)**2 * weights) @ squared.T) / waves.shape[1])
    return (directions @ responses.T) / norms


def partner_check(sources, responses, squared, x, s, rule, choices, pair_score):
    """Change A only while ranking B. Always verify with the original A and x."""
    first, second = map(np.asarray, choices[:2])
    controls = np.unique(first)
    if len(controls) < 2:
        return None
    alternatives = [[] for _ in first]
    changed = 0
    for src_id in controls:
        ids = np.flatnonzero(first != src_id)
        waves = run_literal(sources[src_id], x[ids])
        picks = rank_programs(waves, s[ids], responses, squared, rule).argmax(axis=1)
        changed += int((picks != second[ids]).sum())
        for i, k in zip(ids, picks, strict=True):
            alternatives[i].append(score([sources[first[i]], sources[k]], x[i], s[i]))
    # Give each other distinct partner equal weight regardless of its frequency.
    return dict(partners_per_episode=len(controls) - 1, changed_choices=changed,
                actual_partner_gain_db=(pair_score - np.median(alternatives, axis=1)).tolist())


def alternate(sources, responses, x, s, caps, rule):
    """Choose A, then try AA, AB, CB, CD. Each new choice sees one fixed partner."""
    squared = responses**2
    active = x
    choices, scores, pairs = [], [], []
    # In the static comparison A, B, C, D are simply the top four at the input.
    if rule == "static":
        initial = rank_programs(x, s, responses, squared, "gradient")
        order = np.argsort(-initial, axis=1, kind="stable")
    for step in range(4):
        if rule == "static":
            picked = order[:, step]
        else:
            picked = rank_programs(active, s, responses, squared, rule).argmax(axis=1)
        if step == 0:
            left = right = picked
        elif step % 2:
            right = picked
        else:
            left = picked
        choices.append(picked.tolist())
        pairs.append(np.stack([left, right], axis=1))
        scores.append([score([sources[a], sources[b]], x[i], s[i])
                       for i, (a, b) in enumerate(zip(left, right, strict=True))])
        if step < 3 and rule != "static":
            active = np.stack([run_literal(sources[k], x[i]) for i, k in enumerate(picked)])
    scores = np.array(scores)
    # Two extra literal checks per winner, strictly after selection.
    selected = np.array(pairs)[scores.argmax(axis=0), np.arange(len(x))]
    repeated = [max(score([sources[k]] * 2, x[i], s[i]) for k in pair)
                for i, pair in enumerate(selected)]
    advantage = scores.max(axis=0) - repeated
    result = dict(best=summarize(caps - scores.max(axis=0)),
                  rank_scores_per_episode=len(sources) * (1 if rule == "static" else 4),
                  by_step=[summarize(caps - v) for v in scores],
                  pair_advantage_db=advantage.tolist(),
                  picks_by_episode=np.array(choices).T.tolist(),
                  best_gap_db=(caps - scores.max(axis=0)).tolist())
    if rule != "static":
        result["partner_check"] = partner_check(
            sources, responses, squared, x, s, rule, choices, scores[1]
        )
    return result


def atlas_choices(folder, x, s, caps):
    """Only use pre-existing greedy decodes from the exact training anchors."""
    sources = []
    for start in range(0, 1600, 256):
        with np.load(folder / f"exact-{start}.npz", allow_pickle=False) as chunk:
            if len(sources) != start or not np.all(chunk["kind"] == "exact"):
                raise ValueError("unexpected atlas chunk")
            sources.extend(map(str, chunk["text"]))
    if len(sources) != 1600:
        raise ValueError("incomplete exact atlas")
    responses = impulse_responses(sources, x.shape[1])
    results = {}
    for size in (100, 400, 1600):
        results[size] = {
            rule: alternate(sources[:size], responses[:size], x, s, caps, rule)
            for rule in ("static", "gradient", "target")
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk", type=Path, help="optional local latent1 fixed walk JSON")
    parser.add_argument("--atlas", type=Path, help="optional latent1 atlas chunk directory")
    args = parser.parse_args()
    folder = Path("runs/episodes")
    with np.load(folder / "walk-dev.npz") as data:
        np.testing.assert_array_equal(data["seed"][:N_DEV], np.arange(N_DEV))
        x, s = data["x"][:N_DEV], data["s"][:N_DEV]
    oracle = json.loads((folder / "walk-dev_oracle.json").read_text())
    caps = np.array([oracle[str(i)] for i in range(N_DEV)])
    rows = control(x, s, caps)
    report = dict(widths_hz=WIDTHS, edge_hz=MASK.slots[2].lo, gap_by_episode=rows)
    for key in ("once_db", "twice_db"):
        gaps = np.array([row[key] for row in rows])
        report[key] = dict(best_of_four=summarize(gaps.min(axis=1)),
                           per_width=[summarize(v) for v in gaps.T])
    if args.walk:
        report["walk"] = args.walk.name
        report["replay"] = replay(args.walk, x, s, caps)
    if args.atlas:
        report["atlas"] = atlas_choices(args.atlas, x, s, caps)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
