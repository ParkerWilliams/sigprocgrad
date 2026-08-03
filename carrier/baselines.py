"""Baseline B3, and the ceiling measurement M1-G4 shares with it (spec 7.2).

B3 is enumeration plus direct parameter descent: every family combination, no
encoder and no latents, best combination kept. It is the brute-force skeptic --
the honest comparison against the latent walk is quality *and* compute, and the
spec expects B3 to win or tie at n = 8 (spec 7.2, falsification #4). So it is
built to be strong rather than nominally present:

1. an exhaustive coarse grid, scored exactly in the spectral domain (:mod:`search`)
2. coordinate refinement on a fine grid, also exact and also blind
3. gradient descent on the slot parameters through the differentiable executor,
   against the true trimmed objective
4. every candidate re-scored by **literal execution**, and the winner chosen on
   that number (spec 12 order of trust)

Stage 3 needs a small step size. Adam's first step is +/- lr regardless of
gradient magnitude, and in logit space lr = 0.15 moves a centre frequency by
about 25% -- straight off a narrow passband, after which no gradient points home.
Measured on 8 episodes with a known-good family pair, lr 0.15 lands 25 dB from
the oracle while lr 0.02 with cosine decay lands 1.3 dB *past* it.

Slots are optimised through a logit reparameterisation, so the search can never
leave the grammar's declared ranges -- the same bounding the probe head's sigmoid
gives the latent walk, which keeps the comparison fair.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import SIGNAL, Episode
from .exec_diff import denorm_torch, rfftfreq, run_diff
from .exec_literal import run_cascade
from .grammar import FAMILIES, MAX_SLOTS, N_FAMILIES, Program, denormalize_slots
from .metrics import si_snr, si_snr_torch
from .oracle import oracle_cap
from .render import render
from .search import coarse_grid_search, coordinate_refine, spectral_stats

__all__ = ["descent", "best_cascade", "b3_enumerate", "CascadeResult", "single_and_cascade_ceiling"]

_CLAMP = 1e-6


@dataclass(frozen=True)
class CascadeResult:
    """Outcome of searching one family combination, per episode."""

    fids: tuple[int, ...]
    slots_norm: np.ndarray  # [B, n_nodes, MAX_SLOTS]
    si_snr_literal_db: np.ndarray  # [B] literal execution of the rendered winner
    si_snr_diff_db: np.ndarray  # [B] what the differentiable executor scored
    programs: list[list[Program]]
    sources: list[list[str]]
    stage: list[str]  # which stage won, per episode

    def gap_db(self, oracle: np.ndarray) -> np.ndarray:
        return oracle - self.si_snr_literal_db


def _logit(u: torch.Tensor) -> torch.Tensor:
    return torch.logit(u.clamp(_CLAMP, 1.0 - _CLAMP))


def _cascade_diff(
    x: torch.Tensor, fids: tuple[int, ...], norm: torch.Tensor, soft: bool = True
) -> torch.Tensor:
    y = x
    for node, fid in enumerate(fids):
        n_slots = FAMILIES[fid].n_slots
        slots = denorm_torch(fid, norm[:, node, :n_slots])
        y = run_diff(fid, slots, y, soft=soft)
    return y


def descent(
    x: torch.Tensor,
    s: torch.Tensor,
    fids: tuple[int, ...],
    init_norm: torch.Tensor,
    steps: int = 200,
    lr0: float = 0.02,
    lr1: float = 0.001,
    soft: bool = True,
) -> torch.Tensor:
    """Adam on the slot parameters of a fixed family cascade, cosine-decayed.

    Optimises the true trimmed objective ``-SI-SNR``. Returns final normalised
    slots ``[B, n_nodes, MAX_SLOTS]``.
    """
    p = _logit(init_norm.clone()).requires_grad_(True)
    opt = torch.optim.Adam([p], lr=lr0)
    for t in range(steps):
        lr = lr1 + 0.5 * (lr0 - lr1) * (1.0 + np.cos(np.pi * t / max(1, steps)))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        y = _cascade_diff(x, fids, torch.sigmoid(p), soft=soft)
        (-si_snr_torch(y, s).sum()).backward()
        opt.step()
    return torch.sigmoid(p).detach()


def _literal_score(
    episodes: list[Episode], fids: tuple[int, ...], slots_norm: np.ndarray
) -> tuple[np.ndarray, list[list[Program]], list[list[str]]]:
    """Render each candidate and score it by literal execution."""
    scores, progs_all, srcs_all = [], [], []
    for i, ep in enumerate(episodes):
        progs, srcs = [], []
        for node, fid in enumerate(fids):
            n_slots = FAMILIES[fid].n_slots
            prog = Program(fid, denormalize_slots(fid, slots_norm[i, node, :n_slots]))
            progs.append(prog)
            srcs.append(render(prog))
        scores.append(si_snr(run_cascade(srcs, ep.x), ep.s))
        progs_all.append(progs)
        srcs_all.append(srcs)
    return np.array(scores), progs_all, srcs_all


def best_cascade(
    episodes: list[Episode],
    fids: tuple[int, ...],
    n_centre: int = 12,
    n_width: int = 4,
    n_shape: int = 2,
    n_values: int = 96,
    passes: int = 4,
    steps: int = 200,
    lr0: float = 0.02,
    lr1: float = 0.001,
    device: str = "cpu",
) -> CascadeResult:
    """Search one family combination; keep the literal-execution best per episode."""
    dtype = torch.float64
    x = torch.as_tensor(np.stack([e.x for e in episodes]), dtype=dtype, device=device)
    s = torch.as_tensor(np.stack([e.s for e in episodes]), dtype=dtype, device=device)
    stats = spectral_stats(x, s)
    f = rfftfreq(x.shape[-1], SIGNAL.fs, device=device, dtype=dtype)

    coarse = coarse_grid_search(stats, fids, f, n_centre, n_width, n_shape)
    refined = coordinate_refine(stats, fids, coarse, f, n_values, passes)
    polished = descent(x, s, fids, refined, steps=steps, lr0=lr0, lr1=lr1)

    candidates = {"grid": coarse, "coordinate": refined, "descent": polished}
    best_score = np.full(len(episodes), -np.inf)
    best_norm = np.zeros((len(episodes), len(fids), MAX_SLOTS))
    best_stage = ["none"] * len(episodes)
    for name, cand in candidates.items():
        cand_np = cand.cpu().numpy()
        score, _, _ = _literal_score(episodes, fids, cand_np)
        better = score > best_score
        for i in np.nonzero(better)[0]:
            best_stage[int(i)] = name
        best_norm[better] = cand_np[better]
        best_score = np.where(better, score, best_score)

    literal, progs, srcs = _literal_score(episodes, fids, best_norm)
    with torch.no_grad():
        y = _cascade_diff(
            x, fids, torch.as_tensor(best_norm, dtype=dtype, device=device), soft=True
        )
        diff_score = si_snr_torch(y, s).cpu().numpy()
    return CascadeResult(
        fids=fids,
        slots_norm=best_norm,
        si_snr_literal_db=literal,
        si_snr_diff_db=diff_score,
        programs=progs,
        sources=srcs,
        stage=best_stage,
    )


def b3_enumerate(
    episodes: list[Episode],
    n_nodes: int = 2,
    device: str = "cpu",
    verbose: bool = False,
    **kwargs,
) -> dict:
    """B3: enumerate every family combination, keep the per-episode best."""
    combos = list(itertools.product(range(N_FAMILIES), repeat=n_nodes))
    b = len(episodes)
    best = np.full(b, -np.inf)
    winner: list[tuple[int, ...]] = [combos[0]] * b
    sources: list[list[str]] = [[] for _ in range(b)]
    per_combo = {}
    t0 = time.time()
    for c, fids in enumerate(combos):
        res = best_cascade(episodes, fids, device=device, **kwargs)
        per_combo["+".join(FAMILIES[f].name for f in fids)] = {
            "median_si_snr_db": float(np.median(res.si_snr_literal_db)),
        }
        better = res.si_snr_literal_db > best
        for i in np.nonzero(better)[0]:
            winner[int(i)] = fids
            sources[int(i)] = res.sources[int(i)]
        best = np.where(better, res.si_snr_literal_db, best)
        if verbose and (c + 1) % 8 == 0:
            print(f"    {c + 1}/{len(combos)} combos, running best median "
                  f"{np.median(best):.2f} dB  ({time.time() - t0:.0f}s)")
    steps = kwargs.get("steps", 200)
    n_values = kwargs.get("n_values", 96)
    passes = kwargs.get("passes", 4)
    return {
        "si_snr_literal_db": best,
        "winner_fids": winner,
        "winner_names": [tuple(FAMILIES[f].name for f in w) for w in winner],
        "sources": sources,
        "compute": {
            "combos": len(combos),
            "descent_steps_per_combo": steps,
            "spectral_evals": len(combos) * b * (1 + n_nodes * MAX_SLOTS * n_values * passes),
            "executor_calls": len(combos) * steps * n_nodes * b,
            "wall_seconds": time.time() - t0,
            "episodes": b,
        },
    }


def single_and_cascade_ceiling(
    episodes: list[Episode], device: str = "cpu", verbose: bool = False, **kwargs
) -> dict:
    """Gate M1-G4: the best any single program, and any two-program cascade, can do.

    Both halves use the same blind search as B3, so this measures the grammar's
    arithmetic ceiling rather than the search's luck (spec 9, M1-G4).
    """
    oracle = np.array([oracle_cap(e) for e in episodes])
    if verbose:
        print("  single-node enumeration (8 families)")
    single = b3_enumerate(episodes, n_nodes=1, device=device, verbose=verbose, **kwargs)
    if verbose:
        print("  two-node enumeration (64 pairs)")
    cascade = b3_enumerate(episodes, n_nodes=2, device=device, verbose=verbose, **kwargs)
    gap1 = oracle - single["si_snr_literal_db"]
    gap2 = oracle - cascade["si_snr_literal_db"]
    return {
        "oracle_db": oracle,
        "single": single,
        "cascade": cascade,
        "gap_single_db": gap1,
        "gap_cascade_db": gap2,
    }


def _smoke() -> None:
    from .signals import make_episode

    episodes = [make_episode(s) for s in range(4)]
    oracle = np.array([oracle_cap(e) for e in episodes])
    print(f"4 episodes, oracle {np.round(oracle, 2)}")
    for fids in [(6,), (6, 6), (1, 6), (3, 2), (1, 2)]:
        names = " -> ".join(FAMILIES[f].name for f in fids)
        res = best_cascade(episodes, fids, steps=120, passes=2)
        gap = res.gap_db(oracle)
        print(f"  {names:24s} gap {np.round(gap, 2)}  won by {res.stage}")
        print(f"      ep0: " + " -> ".join(p.describe() for p in res.programs[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="baselines")
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
