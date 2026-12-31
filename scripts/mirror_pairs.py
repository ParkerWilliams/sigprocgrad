"""Search the finite greedy decoder library on walk-dev with the trimmed metric.

Run from the repository root with python -m scripts.mirror_pairs. NumPy only.
The program table stores the printed outputs, in atlas order, of the original
fixed MSE-40 decoder. No weights or training inputs are needed for replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import FAMILY_BY_NAME, Program
from carrier.metrics import si_snr, trim_edges
from carrier.oracle import oracle_cap
from carrier.render import is_canonical, render
from carrier.signals import make_episode
from scripts.repeated_source import impulse_responses, response_gradient

DATA = Path("reports/data/mirror_edits")
BANK = DATA / "greedy_programs.csv"
BANK_SHA = "4b2740f81b445eee485089662229004ccc328a7557be088a05669694612dc955"


def load_sources():
    """Reconstruct the exact decoder outputs and deduplicate in first-use order."""
    rows = []
    with BANK.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for name, *values in reader:
            family = FAMILY_BY_NAME[name]
            params = tuple(float(v) for v in values if v)
            rows.append(render(Program(family.fid, params)))
    if hashlib.sha256("".join(rows).encode()).hexdigest() != BANK_SHA:
        raise ValueError("program table differs from the 1,600 archived decoder outputs")
    lookup = {}
    for i, src in enumerate(rows):
        lookup.setdefault(src, i)
    return list(lookup), np.array(list(lookup.values()))


def episode_data(start, stop):
    """Re-create walk-dev only. The oracle is separate from the search inputs."""
    if not (0 <= start < stop <= SIGNAL.walk_dev_seeds[1]):
        raise ValueError("expected a nonempty walk-dev interval")
    for seed in range(start, stop):
        ep = make_episode(seed)
        yield seed, ep.x, ep.s, oracle_cap(ep)


def weights(n):
    out = np.full(n // 2 + 1, 2.0 / n)
    out[0] /= 2
    if n % 2 == 0:
        out[-1] /= 2
    return out


def projection_weights(X, v, n):
    """<trim(irfft(X * H_i * H_j)), v> = sum_k H_ik * w_k * H_jk."""
    padded = np.zeros(n)
    trim_edges(padded)[:] = v
    return weights(n) * (X * np.fft.rfft(padded).conj()).real


def partial_gram(H, H2, w, width):
    """Bound a weighted product by retaining large coefficients and Cauchy tails."""
    width = min(width, len(w))
    keep = np.argpartition(-abs(w), width - 1)[:width]
    partial = np.ascontiguousarray(H[:, keep])
    approx = (partial * w[keep]) @ partial.T
    tail = abs(w)
    tail[keep] = 0
    radius = np.sqrt(H2 @ tail)
    return approx, np.outer(radius, radius)


def orthogonal_unit(v, axes):
    v = v.copy()
    for _ in range(2):
        for axis in axes:
            v -= (v @ axis) * axis
    length = np.linalg.norm(v)
    return v / length if length > 1e-10 else None


def pair_scores(X, s, H, i, j):
    """Trimmed scores for arbitrary pairs, including the diagonal, in small batches."""
    values = np.empty(len(i))
    for start in range(0, len(i), 32):
        sl = slice(start, start + 32)
        y = np.fft.irfft(X * (H[i[sl]] * H[j[sl]]), n=len(s))
        values[sl] = si_snr(y, s)
    return values


def finalists(x, s, H, H2, incumbent, width=96, cutoff=256):
    """Conservative upper bounds on SI-SNR for all off-diagonal pairs.

    Write a for the projection on the unit target. The norm of projections on
    orthonormal residual axes is a lower bound on residual norm. Any candidate
    beating incumbent must therefore have projected norm <= |a| * 10^(-S/20).
    Retain borderline cases with slack far above measured float64 errors.
    """
    n = len(x)
    X = np.fft.rfft(x)
    target = trim_edges(s)
    target = target / np.linalg.norm(target)
    q = orthogonal_unit(trim_edges(x), [target])
    if q is None:
        raise ValueError("the identity already perfectly reconstructs this target")
    ratio = 10.0 ** (-incumbent / 20)
    slack = 1e-8 * (1.0 + np.linalg.norm(x))
    wt = projection_weights(X, target, n)
    wq = projection_weights(X, q, n)
    a, da = partial_gram(H, H2, wt, width)
    threshold = (abs(a) + da + slack) * ratio + slack
    del a, da
    b, db = partial_gram(H, H2, wq, width)
    i, j = np.nonzero(np.triu(abs(b) <= threshold + db, k=1))
    del b, db, threshold
    counts = [len(i)]
    if len(i) <= cutoff:
        return i, j, counts

    # Use all frequency bins for the survivors. Each new axis is derived from
    # surviving outputs, orthogonalized against the target and all prior axes.
    ids = np.union1d(i, j)
    sub = H[ids]
    u, v = np.searchsorted(ids, i), np.searchsorted(ids, j)
    signal = abs(((sub * wt) @ sub.T)[u, v])
    threshold2 = ((signal + slack) * ratio + slack)**2
    axes = [target, q]
    energy = np.zeros_like(signal)
    for depth in range(5):
        if depth:
            pos = np.linspace(0, len(u) - 1, min(256, len(u)), dtype=int)
            mean_response = (sub[u[pos]] * sub[v[pos]]).mean(axis=0)
            mean_y = trim_edges(np.fft.irfft(X * mean_response, n=n))
            q = orthogonal_unit(mean_y, axes)
            if q is None:
                break
            axes.append(q)
            wq = projection_weights(X, q, n)
        energy += ((sub * wq) @ sub.T)[u, v]**2
        keep = energy <= threshold2
        u, v = u[keep], v[keep]
        threshold2, energy = threshold2[keep], energy[keep]
        counts.append(len(u))
        if len(u) <= cutoff:
            break
    return ids[u], ids[v], counts


def gradient_choices(x, s, H, H2):
    """The same four alternating proposals as the repeated-source study."""
    X = np.fft.rfft(x)
    active = x
    picks = []
    for _ in range(4):
        grad = response_gradient(active, s)
        scale = np.sqrt(H2 @ (weights(len(x)) * abs(np.fft.rfft(active))**2))
        k = int(np.argmax((H @ grad) / scale))
        picks.append(k)
        active = np.fft.irfft(X * H[k], n=len(x))
    a, b, c, d = picks
    return [(a, a), (a, b), (c, b), (c, d)]


def solve(x, s, H, H2):
    """Return indices and scores. No oracle or signal-generation metadata here."""
    X = np.fft.rfft(x)
    diag = np.arange(len(H))
    rep = pair_scores(X, s, H, diag, diag)
    k = int(rep.argmax())
    candidates = gradient_choices(x, s, H, H2)
    scores = pair_scores(X, s, H, *np.array(candidates).T)
    p = int(scores.argmax())
    repeat = (k, k, float(rep[k]))
    gradient = (*candidates[p], float(scores[p]))
    best = max(repeat, gradient, key=lambda r: r[-1])
    i, j, counts = finalists(x, s, H, H2, best[-1])
    if len(i):
        scores = pair_scores(X, s, H, i, j)
        m = int(scores.argmax())
        if scores[m] > best[-1]:
            best = (int(i[m]), int(j[m]), float(scores[m]))
    return dict(repeat=repeat, gradient=gradient, best=best), counts


def evaluate(x, s, cap, sources, original, H, H2):
    winners, counts = solve(x, s, H, H2)
    row = {"survivors": counts}
    for name, (a, b, predicted) in winners.items():
        pair = [sources[a], sources[b]]
        if not all(map(is_canonical, pair)):
            raise ValueError("invalid source")
        actual = si_snr(run_cascade(pair, x), s)
        if not np.isfinite(actual) or abs(actual - predicted) > 1e-7:
            raise ValueError(f"literal execution differs from search by {actual - predicted}")
        row[name] = dict(ids=[int(original[a]), int(original[b])], gap=cap - actual,
                         error=abs(actual - predicted))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=200, help="exclusive walk-dev upper bound")
    parser.add_argument("--out", type=Path, default=Path("runs/mirror/pairs"))
    args = parser.parse_args()
    sources, original = load_sources()
    H = impulse_responses(sources, SIGNAL.n)
    H2 = H**2
    print(f"{len(H)} unique programs, {len(H)*(len(H)+1)//2} unordered pairs", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() + BANK.read_bytes()).hexdigest()
    for seed, x, s, cap in episode_data(args.start, args.stop):
        path = args.out / f"{seed:03}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old["fingerprint"] != fingerprint or old["episode"] != seed:
                raise ValueError("different protocol in output directory")
            continue
        started = time.process_time()
        row = evaluate(x, s, cap, sources, original, H, H2)
        row.update(episode=seed, fingerprint=fingerprint)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(path)
        print(seed, *(round(row[k]["gap"], 3) for k in ("gradient", "repeat", "best")),
              row["survivors"], round(time.process_time() - started, 2), flush=True)


if __name__ == "__main__":
    main()
