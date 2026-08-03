"""Run walks over episode sets, and the walk-based baselines (spec 7).

    E1  two-node walk from neutral init                      the headline
    B2  single-node walk, same protocol                      is composition required
    B4  two-node walk with the families fixed                mechanism ceiling
    B5  two-node walk with the pointwise autoencoder         the JEPA ablation

B3 (enumeration + direct parameter descent, no latents) lives in
:mod:`baselines` because it has nothing to do with the walk.

Walks are batched over episodes (decision D6). Batch composition cannot change a
result -- every operation in the walk is elementwise per item -- but the batch size
is recorded in each run's metadata anyway so a rerun is reproducible.

On B4's definition: spec 7.2 describes it as "fixed correct families (bandstop +
bandpass at true frequencies known), slots-only walk through latents". The
parenthetical is ambiguous about whether the frequencies are handed over or found;
"slots-only walk" says found, so that is what this implements -- routing is given,
slot values are walked. The families are *not* the spec's literal `bandstop +
bandpass` pair: M1-G4 measured that pair's ceiling at roughly 8 dB from the oracle
because a narrow Butterworth bandpass has a passband gain well under 1, so B4
would fail M3-G2 for a reason that has nothing to do with the mechanism under
test. B4 uses the best pair M1-G4 found instead. See notes/decisions.md D14.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import EXP, SIGNAL, Episode
from .grammar import FAMILY_BY_NAME
from .oracle import load_oracle_values, oracle_cap
from .signals import load_episode_set, make_episode_set
from .walk import WalkProtocol, record_to_json, walk_batch

__all__ = ["run_walks", "easy_episode", "B4_FAMILIES", "load_episodes_and_oracle"]

# best pair found by M1-G4's blind enumeration (18 of 20 episodes); see D14.
B4_FAMILIES = (FAMILY_BY_NAME["band_mask"].fid, FAMILY_BY_NAME["band_mask"].fid)


def easy_episode(episode: Episode) -> Episode:
    """The same episode with the carrier removed -- signal + noise only.

    Gate M3-G1 uses these to test the ``z -> slots -> execution`` path in isolation:
    one node is genuinely sufficient here, so a failure implicates the mechanism
    rather than the attenuation budget.
    """
    from dataclasses import replace

    t = np.arange(SIGNAL.n) / SIGNAL.fs
    carrier = episode.a_c * np.sin(2.0 * np.pi * episode.f_c * t + episode.phi_c)
    from .metrics import si_snr

    x = episode.x - carrier
    return replace(episode, x=x, raw_si_snr_db=float(si_snr(x, episode.s)))


def load_episodes_and_oracle(
    name: str, root: Path = Path("runs/episodes"), limit: int | None = None
) -> tuple[list[Episode], np.ndarray]:
    """Frozen episodes and their frozen oracle values (spec 3.4)."""
    root = Path(root)
    path = root / f"{name}.npz"
    if path.exists():
        episodes = load_episode_set(path)
        cached = load_oracle_values(root / f"{name}_oracle.json")
        oracle = np.array([cached[e.seed] for e in episodes])
    else:
        episodes = make_episode_set(name)
        oracle = np.array([oracle_cap(e) for e in episodes])
    if limit is not None:
        episodes, oracle = episodes[:limit], oracle[:limit]
    return episodes, oracle


def run_walks(
    bundle,
    episodes: list[Episode],
    oracle: np.ndarray,
    proto: WalkProtocol = WalkProtocol(),
    walk_seeds: tuple[int, ...] = (0,),
    batch_size: int = 50,
    out_jsonl: Path | None = None,
    tag: str = "run",
    progress: bool = True,
) -> list[dict]:
    """Walk every episode under every seed; append WalkRecords to JSONL."""
    rows: list[dict] = []
    handle = None
    if out_jsonl is not None:
        out_jsonl = Path(out_jsonl)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        handle = out_jsonl.open("w", encoding="utf-8")
    t0 = time.time()
    try:
        for seed in walk_seeds:
            for start in range(0, len(episodes), batch_size):
                chunk = episodes[start : start + batch_size]
                orc = oracle[start : start + batch_size]
                if progress:
                    print(
                        f"  [{tag}] seed {seed}  episodes {start}-{start + len(chunk) - 1}"
                        f"  ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                records = walk_batch(
                    bundle, chunk, orc, proto, walk_seed=seed, progress=progress
                )
                for record in records:
                    row = record_to_json(record)
                    row["tag"] = tag
                    rows.append(row)
                    if handle is not None:
                        handle.write(json.dumps(row) + "\n")
                        handle.flush()
    finally:
        if handle is not None:
            handle.close()
    return rows


def summarise(rows: list[dict]) -> dict:
    """Per-episode best and per-episode median across seeds, reported separately."""
    from collections import Counter

    by_episode: dict[int, list[dict]] = {}
    for row in rows:
        by_episode.setdefault(row["episode_seed"], []).append(row)

    best_gaps, median_gaps, labels = [], [], []
    for seed, group in sorted(by_episode.items()):
        gaps = np.array([g["best_gap_db"] for g in group], dtype=float)
        finite = gaps[np.isfinite(gaps)]
        best_gaps.append(float(finite.min()) if len(finite) else np.nan)
        median_gaps.append(float(np.median(finite)) if len(finite) else np.nan)
        labels.extend(g["label"] for g in group)

    best = np.array(best_gaps)
    med = np.array(median_gaps)
    ok_best = best[np.isfinite(best)]
    ok_med = med[np.isfinite(med)]
    bad = sum(1 for label in labels if label in ("diverged", "decode_invalid"))
    return {
        "n_episodes": len(by_episode),
        "n_walks": len(rows),
        "per_episode_best": {
            "median_gap_db": float(np.median(ok_best)) if len(ok_best) else None,
            "frac_within_3db": float(np.mean(ok_best <= 3.0)) if len(ok_best) else None,
            "frac_within_6db": float(np.mean(ok_best <= 6.0)) if len(ok_best) else None,
        },
        "per_episode_median": {
            "median_gap_db": float(np.median(ok_med)) if len(ok_med) else None,
            "frac_within_3db": float(np.mean(ok_med <= 3.0)) if len(ok_med) else None,
            "frac_within_6db": float(np.mean(ok_med <= 6.0)) if len(ok_med) else None,
        },
        "n_no_valid_result": int(np.sum(~np.isfinite(best))),
        "label_census": dict(Counter(labels).most_common()),
        "bad_fraction": bad / max(1, len(labels)),
        "family_pairs": dict(
            Counter(tuple(r["final_family_names"]) for r in rows).most_common(12).__iter__()
        )
        if rows
        else {},
    }


def bootstrap_ci(
    values: np.ndarray, statistic=np.median, n_resamples: int | None = None, ci: float | None = None,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI (spec 8: 95%, 10k resamples)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    n_resamples = n_resamples or EXP.bootstrap_resamples
    ci = ci or EXP.ci
    rng = np.random.default_rng([17, seed])
    draws = rng.integers(0, len(values), (n_resamples, len(values)))
    stats = statistic(values[draws], axis=1)
    lo = float(np.percentile(stats, 100 * (1 - ci) / 2))
    hi = float(np.percentile(stats, 100 * (1 + ci) / 2))
    return float(statistic(values)), lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description="run walks over an episode set")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--set", default="walk-dev", choices=["walk-dev", "test"])
    ap.add_argument("--variant", default="e1", choices=["e1", "b2", "b4"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--init", default="neutral", choices=["neutral", "random"])
    ap.add_argument("--out", type=Path, default=Path("runs/walks"))
    ap.add_argument("--device")
    args = ap.parse_args()

    from .train_ae import load_bundle

    bundle = load_bundle(args.checkpoint, args.device or "cuda")
    episodes, oracle = load_episodes_and_oracle(args.set, limit=args.limit)

    kw = {}
    if args.steps is not None:
        kw["steps"] = args.steps
        kw["cosine_decay_from"] = args.steps // 2
    if args.warmup is not None:
        kw["warmup_steps"] = args.warmup
    if args.lr is not None:
        kw["lr"] = args.lr
    if args.variant == "b2":
        kw["n_nodes"] = 1
    elif args.variant == "b4":
        kw["fixed_families"] = B4_FAMILIES
    proto = WalkProtocol(init=args.init, **kw)

    tag = f"{args.variant}_{args.set}"
    rows = run_walks(
        bundle, episodes, oracle, proto,
        walk_seeds=tuple(args.seeds), batch_size=args.batch,
        out_jsonl=args.out / f"{tag}.jsonl", tag=tag,
    )
    summary = summarise(rows)
    (args.out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
