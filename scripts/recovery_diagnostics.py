#!/usr/bin/env python3
"""Reproducible, resume-safe diagnostic suite for the SIGPROCGRAD / CARRIER recovery sprint.

Implements Parts A, B, and C from ``runs/RECOVERY_BRIEF.md`` on ``walk-dev``
episodes and held-out corpus programs ONLY (never touches frozen ``test``).

Usage:
    .venv/bin/python scripts/recovery_diagnostics.py --stage part_a
    .venv/bin/python scripts/recovery_diagnostics.py --stage part_b
    .venv/bin/python scripts/recovery_diagnostics.py --stage part_c
    .venv/bin/python scripts/recovery_diagnostics.py --stage all
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carrier.baselines import best_cascade, single_and_cascade_ceiling
from carrier.config import AE, AE_GATES, EXP, GRAMMAR, SIGNAL, WALK, Episode
from carrier.corpus import load_corpus
from carrier.episode_loop import B4_FAMILIES, easy_episode, load_episodes_and_oracle
from carrier.exec_diff import (
    apply_response,
    denorm_all_families,
    denorm_torch,
    response_all_families,
    response_diff,
    rfftfreq,
    run_diff,
)
from carrier.exec_literal import LiteralExecError, run_cascade, run_literal
from carrier.gates_ae import (
    _embed,
    _greedy_sources,
    _parse_or_none,
    gate_g1_g2,
    gate_g3_g4,
    gate_g5_g6_g8,
    gate_g7,
    gate_g9,
    gate_g10,
)
from carrier.gates_m1 import gate_g1, gate_g2_finite_diff, gate_g2_parity
from carrier.grammar import (
    FAMILIES,
    FAMILY_BY_NAME,
    MAX_SLOTS,
    N_FAMILIES,
    Program,
    denormalize_slots,
    neutral_program,
    normalize_slots,
    sample_program,
)
from carrier.metrics import si_snr, si_snr_torch
from carrier.oracle import oracle_cap
from carrier.render import ParseError, is_canonical, parse, render
from carrier.tokenizer import decode as tok_decode
from carrier.tokenizer import encode, ids_from_bytes
from carrier.train_ae import Batcher, load_bundle
from carrier.walk import (
    CARRIER_ROLE_FIDS,
    SELECT_ROLE_FIDS,
    WalkProtocol,
    _lr_at,
    _tau_at,
    classify,
    neutral_z,
    random_program_z,
)

OUT_DIR = REPO_ROOT / "runs" / "recovery_sprint"
DATA_DIR = REPO_ROOT / "reports" / "data"
LOG_PATH = OUT_DIR / "run.log"


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def save_json(path: Path, obj: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def load_cached(path: Path, force: bool) -> dict | None:
    if not force and path.exists():
        log(f"RESUME: skipping {path.name} (already exists)")
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def dist_stats(vals: np.ndarray | list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return {
            "n_total": int(len(arr)),
            "n_finite": 0,
            "median": None,
            "mean": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "min": None,
            "max": None,
            "iqr": None,
            "frac_le_3db": 0.0,
            "frac_le_6db": 0.0,
        }
    p25, p75 = float(np.percentile(fin, 25)), float(np.percentile(fin, 75))
    return {
        "n_total": int(len(arr)),
        "n_finite": int(len(fin)),
        "median": float(np.median(fin)),
        "mean": float(np.mean(fin)),
        "p10": float(np.percentile(fin, 10)),
        "p25": p25,
        "p75": p75,
        "p90": float(np.percentile(fin, 90)),
        "min": float(fin.min()),
        "max": float(fin.max()),
        "iqr": p75 - p25,
        "frac_le_3db": float(np.mean(fin <= 3.0)),
        "frac_le_6db": float(np.mean(fin <= 6.0)),
    }


def functional_node_metrics(src: str, ep: Episode) -> dict | None:
    """Measure a decoded node's frequency-response role directly (permutation-invariant).

    Computes carrier attenuation at ``f_c``, signal gain at ``f_s``, and
    passband fraction (fraction of spectrum with ``G(f) >= 0.5``).
    """
    try:
        prog = parse(src)
    except ParseError:
        return None
    f = rfftfreq(SIGNAL.n, SIGNAL.fs, dtype=torch.float64)
    slots = torch.as_tensor([prog.slots], dtype=torch.float64)
    with torch.no_grad():
        g = response_diff(prog.fid, slots, f, soft=False)[0].numpy()
    f_np = f.numpy()
    idx_c = int(np.argmin(np.abs(f_np - ep.f_c)))
    idx_s = int(np.argmin(np.abs(f_np - ep.f_s)))
    g_c = float(g[idx_c])
    g_s = float(g[idx_s])
    pass_frac = float(np.mean(g >= 0.5))
    # Out-of-band energy ratio outside [f_s - 5, f_s + 5] Hz
    oob = np.abs(f_np - ep.f_s) > 5.0
    oob_rms = float(np.sqrt(np.mean(g[oob] ** 2)))
    return {
        "family": prog.name,
        "fid": prog.fid,
        "slots": list(prog.slots),
        "carrier_attenuation_db": float(-20.0 * np.log10(max(g_c, 1e-12))),
        "signal_gain_db": float(20.0 * np.log10(max(g_s, 1e-12))),
        "passband_frac": pass_frac,
        "oob_rms": oob_rms,
    }


def score_permutation_invariant_division(sources: tuple[str, ...], ep: Episode) -> dict:
    """Score two-node division of labor permutation-invariantly (Section 3).

    Because the zero-phase LTI cascade commutes (G1*G2 == G2*G1), any functional
    specialization is identifiable only up to node permutation. We classify each
    decoded pair by:
      - ``both_reject_carrier``: both nodes attenuate f_c by >= 20 dB
      - ``both_pass_signal``: both nodes preserve f_s within 3 dB (gain >= -3 dB)
      - ``response_l2_diff``: ||G1 - G2||_2 / sqrt(F), distinguishing identical
        doubling (symmetric filter^2) from asymmetric specialization
      - ``broad_narrow_split``: one node has passband_frac >= 2x the other (and
        difference >= 0.15) while both pass f_s and suppress f_c
      - ``family_pair_unordered``: sorted tuple of family names
    """
    if len(sources) != 2:
        return {"valid": False}
    m1 = functional_node_metrics(sources[0], ep)
    m2 = functional_node_metrics(sources[1], ep)
    if m1 is None or m2 is None:
        return {"valid": False}

    f = rfftfreq(SIGNAL.n, SIGNAL.fs, dtype=torch.float64)
    p1, p2 = parse(sources[0]), parse(sources[1])
    with torch.no_grad():
        g1 = response_diff(p1.fid, torch.as_tensor([p1.slots], dtype=torch.float64), f, soft=False)[0].numpy()
        g2 = response_diff(p2.fid, torch.as_tensor([p2.slots], dtype=torch.float64), f, soft=False)[0].numpy()

    resp_rms_diff = float(np.sqrt(np.mean((g1 - g2) ** 2)))
    both_rej = (m1["carrier_attenuation_db"] >= 20.0) and (m2["carrier_attenuation_db"] >= 20.0)
    both_pass = (m1["signal_gain_db"] >= -3.0) and (m2["signal_gain_db"] >= -3.0)
    pf_hi = max(m1["passband_frac"], m2["passband_frac"])
    pf_lo = min(m1["passband_frac"], m2["passband_frac"])
    broad_narrow = bool(both_rej and both_pass and (pf_hi - pf_lo >= 0.15) and (pf_hi >= 2.0 * max(pf_lo, 1e-4)))
    near_identical = bool(resp_rms_diff < 0.05)

    names = sorted([m1["family"], m2["family"]])
    fids = {m1["fid"], m2["fid"]}
    unordered_named_split = bool(
        (m1["fid"] in CARRIER_ROLE_FIDS and m2["fid"] in SELECT_ROLE_FIDS)
        or (m2["fid"] in CARRIER_ROLE_FIDS and m1["fid"] in SELECT_ROLE_FIDS)
    )
    return {
        "valid": True,
        "node1": m1,
        "node2": m2,
        "family_pair_ordered": f"{m1['family']}+{m2['family']}",
        "family_pair_unordered": f"{names[0]}+{names[1]}",
        "response_rms_diff": resp_rms_diff,
        "near_identical_doubling": near_identical,
        "both_reject_carrier_20db": both_rej,
        "both_pass_signal": both_pass,
        "broad_narrow_split": broad_narrow,
        "unordered_named_role_split": unordered_named_split,
        "carrier_attenuation_sum_db": m1["carrier_attenuation_db"] + m2["carrier_attenuation_db"],
        "distinct_families": len(fids) == 2,
    }


# ==========================================================================
# PART A — Direct execution controls
# ==========================================================================


def verify_two_node_seam_gradients(
    episodes: list[Episode], n_cases: int = 120, eps: float = 1e-5, seed: int = 42
) -> dict:
    """Explicit finite-difference verification of BOTH node 1 (across seam) and node 2."""
    rng = np.random.default_rng(seed)
    n1_errs, n2_errs = [], []
    n1_errs_cont, n2_errs_cont = [], []
    n1_skipped = n2_skipped = 0
    per_family_n1: dict[str, list[float]] = {}
    per_family_n2: dict[str, list[float]] = {}

    for k in range(n_cases):
        ep = episodes[k % len(episodes)]
        x = torch.as_tensor(ep.x, dtype=torch.float64).unsqueeze(0)
        s = torch.as_tensor(ep.s, dtype=torch.float64).unsqueeze(0)
        fids = (int(rng.integers(N_FAMILIES)), int(rng.integers(N_FAMILIES)))
        norm = rng.uniform(0.15, 0.85, (1, 2, MAX_SLOTS))
        # Keep discrete comb_notch.n_harm away from half-integer step boundaries
        for node, fid in enumerate(fids):
            if FAMILIES[fid].name == "comb_notch":
                # snap n_harm to near-integer (1..6) inside interior [2..5]
                nh = float(rng.integers(2, 6)) + float(rng.uniform(-0.15, 0.15))
                norm[0, node, 1] = (nh - 1.0) / 5.0

        norm_t = torch.as_tensor(norm, dtype=torch.float64)

        def loss_of(p_t: torch.Tensor) -> torch.Tensor:
            y = x
            for node_i, fid_i in enumerate(fids):
                ns = FAMILIES[fid_i].n_slots
                y = run_diff(fid_i, denorm_torch(fid_i, p_t[:, node_i, :ns]), y, soft=True)
            return -si_snr_torch(y, s)[0]

        p = norm_t.clone().requires_grad_(True)
        loss_of(p).backward()
        analytic = p.grad[0].detach().clone()

        numeric = torch.zeros_like(analytic)
        for node_i, fid_i in enumerate(fids):
            for j in range(FAMILIES[fid_i].n_slots):
                plus, minus = norm_t.clone(), norm_t.clone()
                plus[0, node_i, j] += eps
                minus[0, node_i, j] -= eps
                with torch.no_grad():
                    numeric[node_i, j] = (loss_of(plus) - loss_of(minus)) / (2.0 * eps)

        for node_i, (errs, errs_cont, per_fam) in enumerate(
            ((n1_errs, n1_errs_cont, per_family_n1), (n2_errs, n2_errs_cont, per_family_n2))
        ):
            fid_i = fids[node_i]
            ns = FAMILIES[fid_i].n_slots
            a = analytic[node_i, :ns]
            b = numeric[node_i, :ns]
            if float(b.norm()) < 1e-6:
                if node_i == 0:
                    n1_skipped += 1
                else:
                    n2_skipped += 1
                continue
            rel = float((a - b).norm() / b.norm())
            errs.append(rel)
            per_fam.setdefault(FAMILIES[fid_i].name, []).append(rel)
            if FAMILIES[fid_i].name != "comb_notch":
                errs_cont.append(rel)

    def _summarize(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "n_scored": int(len(a)),
            "median": float(np.median(a)) if len(a) else None,
            "p90": float(np.percentile(a, 90)) if len(a) else None,
            "p95": float(np.percentile(a, 95)) if len(a) else None,
            "max": float(a.max()) if len(a) else None,
            "passed_p95_1e3": bool(len(a) > 0 and np.percentile(a, 95) < 1e-3),
        }

    return {
        "n_cases": n_cases,
        "eps": eps,
        "node1_across_seam": {
            **_summarize(n1_errs),
            "n_skipped_flat": n1_skipped,
            "continuous_only": _summarize(n1_errs_cont),
            "per_family_p95": {k: float(np.percentile(v, 95)) for k, v in sorted(per_family_n1.items())},
        },
        "node2_direct": {
            **_summarize(n2_errs),
            "n_skipped_flat": n2_skipped,
            "continuous_only": _summarize(n2_errs_cont),
            "per_family_p95": {k: float(np.percentile(v, 95)) for k, v in sorted(per_family_n2.items())},
        },
    }


def direct_slot_adam(
    episodes: list[Episode],
    oracle: np.ndarray,
    fids: tuple[int, ...],
    init_mode: str = "broad_blind",
    steps: int = 400,
    lr: float = 0.03,
    cosine_decay_from: int = 200,
    verify_every: int = 20,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Direct Adam on logit-parameterized physical slots with exact literal scoring."""
    t0 = time.time()
    b = len(episodes)
    n_nodes = len(fids)
    x = torch.as_tensor(np.stack([e.x for e in episodes]), dtype=torch.float64)
    s = torch.as_tensor(np.stack([e.s for e in episodes]), dtype=torch.float64)
    f = rfftfreq(x.shape[-1], SIGNAL.fs, dtype=torch.float64)

    all_gaps = []
    all_best_diff_gaps = []
    per_ep_best = np.full(b, np.inf)
    per_ep_gaps: list[list[float]] = [[] for _ in range(b)]
    grad_norms_n1, grad_norms_n2 = [], []
    divisions = []
    n_obj_evals = 0

    for seed in seeds:
        rng = np.random.default_rng([701, seed])
        init_norm = np.full((b, n_nodes, MAX_SLOTS), 0.5, dtype=np.float64)
        if init_mode == "broad_blind":
            # Near-transparent broad passband midpoint (no knowledge of f_s or f_c)
            for node, fid in enumerate(fids):
                fam = FAMILIES[fid]
                for j, sl in enumerate(fam.slots):
                    if sl.role == "centre":
                        init_norm[:, node, j] = 0.5
                    elif sl.role == "width":
                        init_norm[:, node, j] = 0.85
                    elif sl.role == "width_inv":
                        init_norm[:, node, j] = 0.15
                    else:
                        init_norm[:, node, j] = 0.3
            # Tiny jitter to break node symmetry (D15)
            init_norm += rng.normal(0.0, 0.02, init_norm.shape)
            init_norm = np.clip(init_norm, 0.02, 0.98)
        elif init_mode == "wide_soft_blind":
            # Blind (no f_c / f_s knowledge), but avoids tanh saturation: wide passband
            # covering [30, 400] Hz with maximal smooth edge (10 Hz) / gentle rolloff.
            for node, fid in enumerate(fids):
                fam = FAMILIES[fid]
                if fam.name == "band_mask":
                    # f0~215 Hz, bw~360 Hz -> f_lo~35 Hz, f_hi~395 Hz, edge~9 Hz
                    init_norm[:, node, 0] = 0.89
                    init_norm[:, node, 1] = 0.98
                    init_norm[:, node, 2] = 0.95
                elif fam.name == "highpass":
                    init_norm[:, node, 0] = 0.45  # fc ~ 22 Hz
                    init_norm[:, node, 1] = 0.25  # roll ~ 2.75
                else:
                    for j, sl in enumerate(fam.slots):
                        init_norm[:, node, j] = 0.85 if sl.role == "width" else (0.15 if sl.role == "width_inv" else 0.5)
            init_norm += rng.normal(0.0, 0.02, init_norm.shape)
            init_norm = np.clip(init_norm, 0.02, 0.98)
        elif init_mode == "random":
            init_norm = rng.uniform(0.10, 0.90, (b, n_nodes, MAX_SLOTS))
        else:
            raise ValueError(init_mode)

        p = torch.logit(torch.as_tensor(init_norm, dtype=torch.float64).clamp(1e-6, 1 - 1e-6)).requires_grad_(True)
        opt = torch.optim.Adam([p], lr=lr)

        best_lit_score = np.full(b, -np.inf)
        best_diff_score = np.full(b, -np.inf)
        best_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        g_norm_trace = []

        for step in range(steps):
            if step < cosine_decay_from:
                cur_lr = lr
            else:
                frac = (step - cosine_decay_from) / max(1, steps - cosine_decay_from)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))
            for group in opt.param_groups:
                group["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            norm_cur = torch.sigmoid(p)
            y = x
            for node, fid in enumerate(fids):
                ns = FAMILIES[fid].n_slots
                slots_phys = denorm_torch(fid, norm_cur[:, node, :ns])
                g = response_diff(fid, slots_phys, f, soft=True)
                y = apply_response(y, g, y.shape[-1])
            snr_diff = si_snr_torch(y, s)
            (-snr_diff.sum()).backward()
            n_obj_evals += b

            gn = p.grad.detach().norm(dim=-1).numpy()  # [B, n_nodes]
            g_norm_trace.append(gn)
            sd_np = snr_diff.detach().numpy()
            best_diff_score = np.maximum(best_diff_score, sd_np)
            opt.step()

            if (step % verify_every == 0 and step > 0) or step == steps - 1:
                nc = torch.sigmoid(p.detach()).numpy()
                for i, ep in enumerate(episodes):
                    srcs = []
                    for node, fid in enumerate(fids):
                        ns = FAMILIES[fid].n_slots
                        prog = Program(fid, denormalize_slots(fid, nc[i, node, :ns]))
                        srcs.append(render(prog))
                    sc = float(si_snr(run_cascade(srcs, ep.x), ep.s))
                    if sc > best_lit_score[i]:
                        best_lit_score[i] = sc
                        best_srcs[i] = tuple(srcs)

        gn_arr = np.stack(g_norm_trace, axis=0)  # [T, B, n_nodes]
        grad_norms_n1.append(float(np.median(gn_arr[:, :, 0])))
        if n_nodes == 2:
            grad_norms_n2.append(float(np.median(gn_arr[:, :, 1])))

        gaps = oracle - best_lit_score
        diff_gaps = oracle - best_diff_score
        all_gaps.extend(gaps.tolist())
        all_best_diff_gaps.extend(diff_gaps.tolist())
        for i in range(b):
            per_ep_gaps[i].append(float(gaps[i]))
            per_ep_best[i] = min(per_ep_best[i], float(gaps[i]))
            if n_nodes == 2:
                divisions.append(score_permutation_invariant_division(best_srcs[i], episodes[i]))

    wall = time.time() - t0
    per_ep_med = [float(np.median(g)) for g in per_ep_gaps]
    res = {
        "families": [FAMILIES[fid].name for fid in fids],
        "init_mode": init_mode,
        "steps": steps,
        "lr": lr,
        "n_episodes": b,
        "n_seeds": len(seeds),
        "wall_seconds": wall,
        "objective_evals_total": n_obj_evals,
        "all_walks_gap_db": dist_stats(all_gaps),
        "per_episode_best_gap_db": dist_stats(per_ep_best),
        "per_episode_median_gap_db": dist_stats(per_ep_med),
        "diff_exec_gap_db": dist_stats(all_best_diff_gaps),
        "median_grad_norm_node1": float(np.median(grad_norms_n1)),
        "median_grad_norm_node2": float(np.median(grad_norms_n2)) if grad_norms_n2 else None,
        "decode_valid_rate": 1.0,
    }
    if divisions:
        valid_div = [d for d in divisions if d.get("valid")]
        res["division_summary"] = {
            "n_scored": len(valid_div),
            "frac_both_reject_carrier_20db": float(np.mean([d["both_reject_carrier_20db"] for d in valid_div])),
            "frac_both_pass_signal": float(np.mean([d["both_pass_signal"] for d in valid_div])),
            "frac_broad_narrow_split": float(np.mean([d["broad_narrow_split"] for d in valid_div])),
            "frac_near_identical_doubling": float(np.mean([d["near_identical_doubling"] for d in valid_div])),
            "median_response_rms_diff": float(np.median([d["response_rms_diff"] for d in valid_div])),
        }
    return res


def run_part_a(n_episodes: int = 20, force: bool = False) -> dict:
    log(f"=== PART A: Direct execution controls (walk-dev episodes 0..{n_episodes - 1}) ===")
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=n_episodes)

    # A1: M1 gates + explicit two-node seam FD check
    p_a1 = OUT_DIR / "part_a_m1_gates.json"
    a1 = load_cached(p_a1, force)
    if a1 is None:
        t0 = time.time()
        log("Part A.1: Running M1-G1, M1-G2a parity, M1-G2b FD, and explicit node1/node2 seam FD check...")
        a1 = {
            "g1_roundtrip": gate_g1(n=2000, seed=0),
            "g2a_parity": gate_g2_parity(n=200, seed=0),
            "g2b_m1_fd": gate_g2_finite_diff(n=200, seed=0),
            "two_node_seam_fd": verify_two_node_seam_gradients(episodes, n_cases=120, eps=1e-5, seed=42),
            "wall_seconds": time.time() - t0,
        }
        save_json(p_a1, a1)
        log(
            f"Part A.1 done ({a1['wall_seconds']:.1f}s): parity={a1['g2a_parity']['max_relative_error']:.2e}, "
            f"node1_p95={a1['two_node_seam_fd']['node1_across_seam']['p95']:.2e}, "
            f"node2_p95={a1['two_node_seam_fd']['node2_direct']['p95']:.2e}"
        )

    # A2: Direct physical-slot descent on fixed known feasible families
    p_a2 = OUT_DIR / "part_a_direct_fixed.json"
    a2 = load_cached(p_a2, force)
    if a2 is None:
        t0 = time.time()
        log("Part A.2: Running fixed-family direct optimization controls (grid+descent & pure Adam)...")
        fixed_specs = [
            ("band_mask+band_mask", (FAMILY_BY_NAME["band_mask"].fid, FAMILY_BY_NAME["band_mask"].fid)),
            ("highpass+band_mask", (FAMILY_BY_NAME["highpass"].fid, FAMILY_BY_NAME["band_mask"].fid)),
            ("comb_notch+band_mask", (FAMILY_BY_NAME["comb_notch"].fid, FAMILY_BY_NAME["band_mask"].fid)),
            ("bandstop+bandpass", (FAMILY_BY_NAME["bandstop"].fid, FAMILY_BY_NAME["bandpass"].fid)),
            ("band_mask_single", (FAMILY_BY_NAME["band_mask"].fid,)),
        ]
        grid_results = {}
        blind_adam_results = {}
        random_adam_results = {}
        for label, fids in fixed_specs:
            t1 = time.time()
            res = best_cascade(episodes, fids, device="cpu")
            gaps = res.gap_db(oracle)
            div_list = [
                score_permutation_invariant_division(tuple(res.sources[i]), episodes[i])
                for i in range(n_episodes)
            ] if len(fids) == 2 else []
            grid_results[label] = {
                "families": [FAMILIES[f].name for f in fids],
                "wall_seconds": time.time() - t1,
                "gap_db": dist_stats(gaps),
                "per_episode_gaps": [float(g) for g in gaps],
                "stage_wins": dict(Counter(res.stage)),
                "diff_vs_literal_max_abs_db": float(np.max(np.abs(res.si_snr_diff_db - res.si_snr_literal_db))),
            }
            if div_list:
                grid_results[label]["division_summary"] = {
                    "frac_both_reject_carrier_20db": float(np.mean([d["both_reject_carrier_20db"] for d in div_list])),
                    "frac_broad_narrow_split": float(np.mean([d["broad_narrow_split"] for d in div_list])),
                    "frac_near_identical_doubling": float(np.mean([d["near_identical_doubling"] for d in div_list])),
                    "median_response_rms_diff": float(np.median([d["response_rms_diff"] for d in div_list])),
                }
            log(
                f"  fixed grid+descent {label:22s}: median gap={grid_results[label]['gap_db']['median']:6.2f} dB, "
                f"p90={grid_results[label]['gap_db']['p90']:6.2f} dB ({grid_results[label]['wall_seconds']:.1f}s)"
            )

            blind_adam_results[label] = direct_slot_adam(
                episodes, oracle, fids, init_mode="broad_blind", steps=400, lr=0.03, seeds=(0, 1, 2)
            )
            log(
                f"  fixed blind-Adam   {label:22s}: med(all)={blind_adam_results[label]['all_walks_gap_db']['median']:6.2f} dB, "
                f"med(best)={blind_adam_results[label]['per_episode_best_gap_db']['median']:6.2f} dB "
                f"({blind_adam_results[label]['wall_seconds']:.1f}s)"
            )

            random_adam_results[label] = direct_slot_adam(
                episodes, oracle, fids, init_mode="random", steps=400, lr=0.03, seeds=(0, 1, 2)
            )
            log(
                f"  fixed random-Adam  {label:22s}: med(all)={random_adam_results[label]['all_walks_gap_db']['median']:6.2f} dB, "
                f"med(best)={random_adam_results[label]['per_episode_best_gap_db']['median']:6.2f} dB "
                f"({random_adam_results[label]['wall_seconds']:.1f}s)"
            )

        a2 = {
            "n_episodes": n_episodes,
            "grid_plus_descent": grid_results,
            "blind_broad_adam_400": blind_adam_results,
            "random_adam_400": random_adam_results,
            "wall_seconds": time.time() - t0,
        }
        save_json(p_a2, a2)

    # A3: Full B3 enumeration (8 single families + 64 two-node pairs) & paired attenuation-budget check
    p_a3 = OUT_DIR / "part_a_b3_ceiling.json"
    a3 = load_cached(p_a3, force)
    if a3 is None:
        t0 = time.time()
        log(f"Part A.3: Running B3 full enumeration (8 single + 64 pairs) on {n_episodes} walk-dev episodes...")
        res = single_and_cascade_ceiling(episodes, device="cpu", verbose=True)
        g1 = res["gap_single_db"]
        g2 = res["gap_cascade_db"]
        margin = g1 - g2

        # Commutativity check on the 20 winning two-node programs (Section 3)
        comm_diffs = []
        div_list = []
        for i, ep in enumerate(episodes):
            s1, s2 = res["cascade"]["sources"][i]
            fwd = float(si_snr(run_cascade([s1, s2], ep.x), ep.s))
            rev = float(si_snr(run_cascade([s2, s1], ep.x), ep.s))
            comm_diffs.append(abs(fwd - rev))
            div_list.append(score_permutation_invariant_division((s1, s2), ep))

        a3 = {
            "n_episodes": n_episodes,
            "floor": GRAMMAR.floor,
            "floor_db": GRAMMAR.floor_db,
            "oracle_db": dist_stats(oracle),
            "single_node_gap_db": dist_stats(g1),
            "two_node_gap_db": dist_stats(g2),
            "per_episode_margin_db": dist_stats(margin),
            "per_episode_paired": [
                {
                    "seed": int(episodes[i].seed),
                    "oracle_db": float(oracle[i]),
                    "raw_db": float(episodes[i].raw_si_snr_db),
                    "single_gap_db": float(g1[i]),
                    "two_node_gap_db": float(g2[i]),
                    "margin_db": float(margin[i]),
                    "best_single": "+".join(res["single"]["winner_names"][i]),
                    "best_two_node": "+".join(res["cascade"]["winner_names"][i]),
                }
                for i in range(n_episodes)
            ],
            "m1_g4_single_passed": bool(float(np.median(g1)) >= EXP.g4_single_min_gap_db),
            "m1_g4_cascade_passed": bool(
                float(np.median(g2)) <= EXP.g4_cascade_max_median_gap_db
                and float(np.percentile(g2, 90)) <= EXP.g4_cascade_max_p90_gap_db
            ),
            "both_solved_2node_and_unsolved_1node_frac": float(np.mean((g2 <= 3.0) & (g1 >= 10.0))),
            "best_single_families": {
                "+".join(k): v for k, v in Counter(res["single"]["winner_names"]).most_common()
            },
            "best_cascade_pairs": {
                "+".join(k): v for k, v in Counter(res["cascade"]["winner_names"]).most_common()
            },
            "commutativity_max_abs_diff_db": float(max(comm_diffs)),
            "commutativity_median_abs_diff_db": float(np.median(comm_diffs)),
            "b3_division_summary": {
                "frac_both_reject_carrier_20db": float(np.mean([d["both_reject_carrier_20db"] for d in div_list])),
                "frac_broad_narrow_split": float(np.mean([d["broad_narrow_split"] for d in div_list])),
                "frac_near_identical_doubling": float(np.mean([d["near_identical_doubling"] for d in div_list])),
                "median_response_rms_diff": float(np.median([d["response_rms_diff"] for d in div_list])),
            },
            "single_compute": res["single"]["compute"],
            "cascade_compute": res["cascade"]["compute"],
            "wall_seconds": time.time() - t0,
        }
        save_json(p_a3, a3)
        log(
            f"Part A.3 done ({a3['wall_seconds']:.1f}s): 1-node med gap={a3['single_node_gap_db']['median']:.2f} dB, "
            f"2-node med gap={a3['two_node_gap_db']['median']:.2f} dB, "
            f"commutativity max diff={a3['commutativity_max_abs_diff_db']:.2e} dB"
        )

    out = {"m1_gates": a1, "direct_fixed": a2, "b3_ceiling": a3}
    save_json(DATA_DIR / "part_a_summary.json", out)
    return out


# ==========================================================================
# PART B — Latent geometry audit on existing checkpoints
# ==========================================================================


def _balanced_heldout_indices(corpus, per_family: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng([901, seed])
    pool = np.asarray(corpus.heldout_idx)
    fids = np.asarray(corpus.prog_fid)[pool]
    picks = []
    for fid in range(N_FAMILIES):
        sub = pool[fids == fid]
        k = min(per_family, len(sub))
        picks.append(np.sort(rng.choice(sub, k, replace=False)))
    return np.concatenate(picks)


def _effective_rank(z: torch.Tensor) -> tuple[float, list[float]]:
    centred = z.double() - z.double().mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centred)
    ev = sv**2
    total = float(ev.sum())
    if total <= 0:
        return 0.0, []
    pr = float(total**2 / float((ev**2).sum()))
    top_var = [float(ev[:k].sum() / total) for k in (1, 3, 8, 16, 24)]
    return pr, top_var


def _audit_single_checkpoint(
    ckpt_path: Path,
    tag: str,
    corpus,
    episodes: list[Episode],
    n_per_family_embed: int = 80,
    n_per_family_decode: int = 20,
    n_chords: int = 40,
    n_edit_cand: int = 512,
    n_jac_per_family: int = 48,
    n_nudge_per_family: int = 40,
) -> dict:
    t0 = time.time()
    log(f"Part B [{tag}]: Auditing {ckpt_path}...")
    bundle = load_bundle(ckpt_path, device="cpu")
    batcher = Batcher(corpus, "cpu", AE, seed=0)

    # 1. Embed balanced held-out set (8 * n_per_family_embed programs)
    idx_emb = _balanced_heldout_indices(corpus, n_per_family_embed, seed=0)
    batch = batcher.programs(idx_emb)
    z = _embed(bundle, batch["ids"], chunk=32)  # [N, 64]
    fids_np = batch["fid"].numpy()
    slots_np = batch["slots"].numpy()

    # Global & per-family effective rank + distance structure
    global_rank, global_var = _effective_rank(z)
    per_family_rank = {}
    centroids = []
    intra_nns = {}
    for fam in FAMILIES:
        sel = fids_np == fam.fid
        zf = z[sel]
        rf, vf = _effective_rank(zf)
        dmat = torch.cdist(zf, zf)
        dmat.fill_diagonal_(float("inf"))
        nn_med = float(dmat.min(dim=1).values.median())
        inter_f = float(dmat[torch.isfinite(dmat)].median())
        centroids.append(zf.mean(dim=0))
        intra_nns[fam.name] = nn_med
        per_family_rank[fam.name] = {
            "n": int(sel.sum()),
            "effective_rank": rf,
            "cum_var_top_1_3_8_16_24": vf,
            "median_nn": nn_med,
            "median_intra_dist": inter_f,
            "mean_dim_std": float(zf.std(0).mean()),
        }
    cent_t = torch.stack(centroids)
    cent_d = torch.cdist(cent_t, cent_t)
    cent_d.fill_diagonal_(float("inf"))
    inter_centroid_med = float(cent_d[torch.isfinite(cent_d)].median())

    # 2. Slot recovery on held-out programs: clean AND perturbed
    sig_lat = float(bundle.sigma_lat)
    med_inter = float(bundle.median_inter)
    noise_levels = {
        "clean": 0.0,
        "1x_sigma_lat": sig_lat,
        "3x_sigma_lat": 3.0 * sig_lat,
        "0.05x_median_inter": 0.05 * med_inter,
    }
    gen = torch.Generator(device="cpu").manual_seed(2026)
    base_eps = torch.randn(z.shape, generator=gen)
    slot_recovery = {}
    for lvl_name, scale in noise_levels.items():
        zn = z + scale * base_eps
        with torch.no_grad():
            logits, pred_all = bundle.probes(zn)
        fam_acc = float((logits.argmax(dim=-1) == batch["fid"]).float().mean())
        idx_g = batch["fid"].view(-1, 1, 1).expand(-1, 1, MAX_SLOTS)
        pred_true = torch.gather(pred_all, 1, idx_g).squeeze(1).numpy()
        per_slot_r2, per_slot_mae = {}, {}
        per_fam_acc = {}
        for fam in FAMILIES:
            sel = fids_np == fam.fid
            per_fam_acc[fam.name] = float((logits.argmax(dim=-1).numpy()[sel] == fam.fid).mean())
            for j, sl in enumerate(fam.slots):
                y_true, y_pred = slots_np[sel, j], pred_true[sel, j]
                var = float(np.var(y_true))
                r2 = 1.0 - float(np.mean((y_true - y_pred) ** 2)) / var if var > 0 else float("nan")
                mae = float(np.mean(np.abs(y_true - y_pred)))
                key = f"{fam.name}.{sl.name}"
                per_slot_r2[key] = r2
                per_slot_mae[key] = mae
        cont_r2s = [v for k, v in per_slot_r2.items() if k != "comb_notch.n_harm"]
        slot_recovery[lvl_name] = {
            "noise_std": scale,
            "family_acc": fam_acc,
            "per_family_acc": per_fam_acc,
            "worst_r2_all": float(min(per_slot_r2.values())),
            "worst_r2_continuous": float(min(cont_r2s)),
            "mean_r2_all": float(np.mean(list(per_slot_r2.values()))),
            "mean_r2_continuous": float(np.mean(cont_r2s)),
            "median_mae_all": float(np.median(list(per_slot_mae.values()))),
            "per_slot_r2": per_slot_r2,
            "per_slot_mae": per_slot_mae,
        }

    # 3. Local probe Jacobian J = d(slots)/dz per family (separating discrete n_harm)
    jacobian_stats = {}
    for fam in FAMILIES:
        sel_idx = np.nonzero(fids_np == fam.fid)[0][:n_jac_per_family]
        cont_slots = [j for j, sl in enumerate(fam.slots) if not sl.integer]
        disc_slots = [j for j, sl in enumerate(fam.slots) if sl.integer]
        sv_list, cond_list, cos_cross_list, frob_list = [], [], [], []
        disc_norms, disc_cos_cont = [], []
        for idx_i in sel_idx:
            zi = z[idx_i : idx_i + 1].detach().clone().requires_grad_(True)
            _, all_sl = bundle.probes(zi)
            rows = []
            for j in range(fam.n_slots):
                grad_j = torch.autograd.grad(all_sl[0, fam.fid, j], zi, retain_graph=(j < fam.n_slots - 1))[0][0]
                rows.append(grad_j.detach())
            J_all = torch.stack(rows, dim=0)  # [n_slots, 64]
            J_cont = J_all[cont_slots]
            sv = torch.linalg.svdvals(J_cont.double()).numpy()
            sv_list.append(sv)
            frob_list.append(float(torch.linalg.norm(J_cont)))
            if len(sv) >= 2:
                cond_list.append(float(sv[0] / max(sv[-1], 1e-12)))
                for a in range(len(cont_slots)):
                    for c_i in range(a + 1, len(cont_slots)):
                        cos_cross_list.append(
                            abs(float(F.cosine_similarity(J_cont[a], J_cont[c_i], dim=0)))
                        )
            for dj in disc_slots:
                jd = J_all[dj]
                disc_norms.append(float(jd.norm()))
                for cj in cont_slots:
                    disc_cos_cont.append(abs(float(F.cosine_similarity(jd, J_all[cj], dim=0))))

        sv_arr = np.asarray(sv_list)
        entry = {
            "n_samples": int(len(sel_idx)),
            "continuous_slot_names": [fam.slots[j].name for j in cont_slots],
            "sv_median": [float(x) for x in np.median(sv_arr, axis=0)],
            "sv_p10": [float(x) for x in np.percentile(sv_arr, 10, axis=0)],
            "sv_p90": [float(x) for x in np.percentile(sv_arr, 90, axis=0)],
            "frob_norm_median": float(np.median(frob_list)),
            "cond_median": float(np.median(cond_list)) if cond_list else 1.0,
            "cond_p90": float(np.percentile(cond_list, 90)) if cond_list else 1.0,
            "max_cross_slot_abs_cos_median": float(np.median(cos_cross_list)) if cos_cross_list else 0.0,
        }
        if disc_slots:
            entry["discrete_slot_names"] = [fam.slots[j].name for j in disc_slots]
            entry["discrete_grad_norm_median"] = float(np.median(disc_norms))
            entry["discrete_abs_cos_with_cont_median"] = float(np.median(disc_cos_cont))
        jacobian_stats[fam.name] = entry

    # Also evaluate OFF-FAMILY band_mask probe Jacobian at neutral init (gauss_smooth(150))
    z_neut = neutral_z(bundle, 1, 1)[0, 0:1].detach().clone().requires_grad_(True)
    logits_n, slots_n = bundle.probes(z_neut)
    bm_fid = FAMILY_BY_NAME["band_mask"].fid
    bm_rows = [
        torch.autograd.grad(slots_n[0, bm_fid, j], z_neut, retain_graph=(j < 2))[0][0].detach()
        for j in range(3)
    ]
    J_bm_neut = torch.stack(bm_rows, dim=0)
    sv_bm_neut = torch.linalg.svdvals(J_bm_neut.double()).numpy()
    off_family_neutral_bm = {
        "neutral_probe_family": FAMILIES[int(logits_n.argmax(-1))].name,
        "band_mask_slots_norm_at_neutral": [float(x) for x in slots_n[0, bm_fid].detach().numpy()],
        "band_mask_slots_phys_at_neutral": list(
            denormalize_slots(bm_fid, slots_n[0, bm_fid].detach().numpy())
        ),
        "band_mask_jacobian_sv_at_neutral": [float(x) for x in sv_bm_neut],
        "band_mask_jacobian_cond_at_neutral": float(sv_bm_neut[0] / max(sv_bm_neut[-1], 1e-12)),
    }

    # 4. Code-edit displacements through J vs matched-norm random directions
    # Reuse already-embedded z for A programs to halve encoder compute.
    rng = np.random.default_rng([902, 0])
    edit_za_idx, edit_pairs_b, edit_meta = [], [], []
    for fam in FAMILIES:
        local_idx = np.nonzero(fids_np == fam.fid)[0]
        for k in range(n_nudge_per_family):
            li = int(local_idx[k % len(local_idx)])
            prog = corpus.program(int(idx_emb[li]))
            slot_j = int(k % fam.n_slots)
            norm = prog.norm()
            step = float(rng.uniform(0.05, 0.25)) * (1.0 if rng.random() < 0.5 else -1.0)
            if not 0.0 <= norm[slot_j] + step <= 1.0:
                step = -step
            if not 0.0 <= norm[slot_j] + step <= 1.0:
                continue
            target = norm.copy()
            target[slot_j] += step
            prog_b = Program(prog.fid, denormalize_slots(prog.fid, target))
            actual_delta_s = prog_b.norm() - prog.norm()
            if abs(actual_delta_s[slot_j]) < 1e-4:
                continue
            edit_za_idx.append(li)
            edit_pairs_b.append(encode(render(prog_b)))
            edit_meta.append((fam.fid, fam.name, slot_j, fam.slots[slot_j].name, fam.slots[slot_j].integer, actual_delta_s))

    za_all = z[edit_za_idx]
    ids_b = torch.as_tensor(np.stack(edit_pairs_b))
    zb_all = _embed(bundle, ids_b, chunk=32)

    edit_align_cont, edit_align_disc = [], []
    rand_align_cont = []
    j_slot_cos_cont, rand_j_slot_cos_cont = [], []
    j_gain_cont, j_leak_cont, j_snr_vs_rand_cont = [], [], []
    rowspace_frac_cont = []
    per_slot_g10: dict[str, list[float]] = {}
    per_fam_edit: dict[str, dict[str, list[float]]] = {}
    r_gen = torch.Generator(device="cpu").manual_seed(903)

    for i, (fid, fname, slot_j, sname, is_int, delta_s) in enumerate(edit_meta):
        dz = (zb_all[i] - za_all[i]).detach()
        dz_norm = float(dz.norm())
        if dz_norm < 1e-12:
            continue
        zi = za_all[i : i + 1].detach().clone().requires_grad_(True)
        _, all_sl = bundle.probes(zi)
        ns = FAMILIES[fid].n_slots
        rows = [
            torch.autograd.grad(all_sl[0, fid, j], zi, retain_graph=(j < ns - 1))[0][0].detach()
            for j in range(ns)
        ]
        J = torch.stack(rows, dim=0)  # [ns, 64]
        j_row = J[slot_j]
        if float(j_row.norm()) < 1e-12:
            continue

        sgn = float(np.sign(delta_s[slot_j]))
        cos_g10 = float(F.cosine_similarity(dz, sgn * j_row, dim=0))
        per_slot_g10.setdefault(f"{fname}.{sname}", []).append(cos_g10)

        # J @ dz vs true delta_s
        j_dz = (J @ dz).numpy()
        j_dz_int = float(j_dz[slot_j])
        gain = j_dz_int / float(delta_s[slot_j])

        # Matched-norm random directions (8 draws)
        r_vecs = torch.randn(8, dz.shape[0], generator=r_gen)
        r_vecs = r_vecs / r_vecs.norm(dim=-1, keepdim=True) * dz_norm
        j_r = (r_vecs @ J.T).numpy()  # [8, ns]
        rand_cos_g10 = float(F.cosine_similarity(r_vecs, (sgn * j_row).unsqueeze(0), dim=-1).abs().mean())
        rand_intended_mag = float(np.mean(np.abs(j_r[:, slot_j])))
        snr_vs_rand = abs(j_dz_int) / max(rand_intended_mag, 1e-12)

        # Fraction of ||dz|| lying in the probe Jacobian row space
        q_basis, _ = torch.linalg.qr(J.T.double())
        proj = q_basis @ (q_basis.T @ dz.double())
        rs_frac = float(proj.norm() / dz.double().norm())

        if is_int:
            edit_align_disc.append(cos_g10)
        else:
            edit_align_cont.append(cos_g10)
            rand_align_cont.append(rand_cos_g10)
            j_gain_cont.append(gain)
            j_snr_vs_rand_cont.append(snr_vs_rand)
            rowspace_frac_cont.append(rs_frac)
            if ns >= 2:
                leak = float(np.linalg.norm(np.delete(j_dz, slot_j)) / max(abs(j_dz_int), 1e-12))
                j_leak_cont.append(leak)
                c_slot = float(np.dot(j_dz, delta_s) / (np.linalg.norm(j_dz) * np.linalg.norm(delta_s) + 1e-12))
                j_slot_cos_cont.append(c_slot)
                rc_slot = [
                    abs(float(np.dot(j_r[m], delta_s) / (np.linalg.norm(j_r[m]) * np.linalg.norm(delta_s) + 1e-12)))
                    for m in range(8)
                ]
                rand_j_slot_cos_cont.append(float(np.mean(rc_slot)))
                pf = per_fam_edit.setdefault(fname, {"g10": [], "j_slot_cos": [], "leak": [], "snr_vs_rand": []})
                pf["g10"].append(cos_g10)
                pf["j_slot_cos"].append(c_slot)
                pf["leak"].append(leak)
                pf["snr_vs_rand"].append(snr_vs_rand)
            else:
                pf = per_fam_edit.setdefault(fname, {"g10": [], "j_slot_cos": [], "leak": [], "snr_vs_rand": []})
                pf["g10"].append(cos_g10)
                pf["snr_vs_rand"].append(snr_vs_rand)

    edit_through_j = {
        "n_continuous_edits": len(edit_align_cont),
        "n_discrete_edits": len(edit_align_disc),
        "continuous": {
            "g10_cos_mean": float(np.mean(edit_align_cont)),
            "g10_cos_median": float(np.median(edit_align_cont)),
            "random_abs_cos_mean": float(np.mean(rand_align_cont)),
            "j_dz_vs_ds_cos_mean": float(np.mean(j_slot_cos_cont)),
            "j_dz_vs_ds_cos_median": float(np.median(j_slot_cos_cont)),
            "random_j_r_vs_ds_abs_cos_mean": float(np.mean(rand_j_slot_cos_cont)),
            "linearized_gain_median": float(np.median(j_gain_cont)),
            "cross_slot_leakage_median": float(np.median(j_leak_cont)),
            "signal_to_random_ratio_median": float(np.median(j_snr_vs_rand_cont)),
            "dz_in_J_rowspace_frac_median": float(np.median(rowspace_frac_cont)),
        },
        "discrete_n_harm": {
            "g10_cos_mean": float(np.mean(edit_align_disc)) if edit_align_disc else None,
            "g10_cos_median": float(np.median(edit_align_disc)) if edit_align_disc else None,
        },
        "per_slot_g10_mean": {k: float(np.mean(v)) for k, v in sorted(per_slot_g10.items())},
        "per_family": {
            fn: {
                "g10_mean": float(np.mean(d["g10"])),
                "j_slot_cos_mean": float(np.mean(d["j_slot_cos"])) if d["j_slot_cos"] else None,
                "leak_median": float(np.median(d["leak"])) if d["leak"] else None,
                "snr_vs_rand_median": float(np.median(d["snr_vs_rand"])),
            }
            for fn, d in sorted(per_fam_edit.items())
        },
    }

    # 5. Decode validity (G1), round-trip semantics (G2), and cross-family chords (G9)
    # Reuse already-embedded z slices to avoid redundant encoder passes.
    dec_local = []
    for fam in FAMILIES:
        dec_local.extend(np.nonzero(fids_np == fam.fid)[0][:n_per_family_decode].tolist())
    dec_local_arr = np.array(dec_local, dtype=int)
    z_dec = z[dec_local_arr]
    dec_fids = fids_np[dec_local_arr]
    dec_slots = slots_np[dec_local_arr]
    srcs_dec = _greedy_sources(bundle, z_dec, chunk=32)
    x_probe = episodes[0].x
    n_valid = n_exec = n_canon = n_sem = 0
    slot_errs_all = []
    per_fam_dec: dict[str, dict] = {}
    for i, src in enumerate(srcs_dec):
        tfid = int(dec_fids[i])
        fname = FAMILIES[tfid].name
        st = per_fam_dec.setdefault(fname, {"n": 0, "exec": 0, "fam_match": 0, "sem_1pct": 0, "slot_errs": []})
        st["n"] += 1
        prog = _parse_or_none(src)
        if prog is None:
            continue
        n_valid += 1
        try:
            run_literal(src, x_probe)
            n_exec += 1
            st["exec"] += 1
        except LiteralExecError:
            continue
        n_canon += int(is_canonical(src))
        if prog.fid != tfid:
            continue
        st["fam_match"] += 1
        want = dec_slots[i, : prog.family.n_slots]
        err = float(np.max(np.abs(prog.norm() - want)))
        slot_errs_all.append(err)
        st["slot_errs"].append(err)
        if err <= AE_GATES.g2_slot_tol_norm:
            n_sem += 1
            st["sem_1pct"] += 1

    total_dec = len(srcs_dec)
    decode_audit = {
        "n_decoded": total_dec,
        "g1_validity": n_exec / total_dec,
        "canonical_rate": n_canon / total_dec,
        "g2_roundtrip_1pct": n_sem / total_dec,
        "median_slot_err_norm": float(np.median(slot_errs_all)) if slot_errs_all else None,
        "p90_slot_err_norm": float(np.percentile(slot_errs_all, 90)) if slot_errs_all else None,
        "frac_within_0.002": float(np.mean(np.array(slot_errs_all) <= 0.002)) if slot_errs_all else None,
        "per_family": {
            fn: {
                "exec_rate": st["exec"] / st["n"],
                "fam_match_rate": st["fam_match"] / st["n"],
                "sem_1pct_rate": st["sem_1pct"] / st["n"],
                "median_slot_err": float(np.median(st["slot_errs"])) if st["slot_errs"] else None,
            }
            for fn, st in sorted(per_fam_dec.items())
        },
    }

    # Chords (G9) reusing embedded z
    rng_c = np.random.default_rng([11, 0])
    pairs_c = []
    n_emb = len(z)
    while len(pairs_c) < n_chords:
        i1, i2 = int(rng_c.integers(0, n_emb)), int(rng_c.integers(0, n_emb))
        if fids_np[i1] != fids_np[i2]:
            pairs_c.append((i1, i2))
    za_c = z[[p[0] for p in pairs_c]]
    zb_c = z[[p[1] for p in pairs_c]]
    ts = torch.linspace(0, 1, 11)[1:-1]
    z_chords = torch.cat([(1 - t) * za_c + t * zb_c for t in ts])
    chord_srcs = _greedy_sources(bundle, z_chords, chunk=32)
    chord_ok = 0
    for src in chord_srcs:
        if _parse_or_none(src) is not None:
            try:
                run_literal(src, x_probe)
                chord_ok += 1
            except LiteralExecError:
                pass
    g9_val = chord_ok / len(chord_srcs)

    # G5 / G6 / G8 (edit predictor retrieval, direction, sensitivity)
    batcher.rng = np.random.default_rng([7, 0])
    ed_batch = batcher.sample_edits(n_edit_cand)
    z_ea = _embed(bundle, ed_batch["ids_a"], chunk=32)
    z_eb = _embed(bundle, ed_batch["ids_b"], chunk=32)
    with torch.no_grad():
        pred_eb = bundle.predictor(z_ea, ed_batch["edit"])
    sim = F.normalize(pred_eb, dim=-1) @ F.normalize(z_eb, dim=-1).T
    g5_top1 = float((sim.argmax(dim=-1) == torch.arange(n_edit_cand)).float().mean())
    g6_dir = float(F.cosine_similarity(pred_eb - z_ea, z_eb - z_ea, dim=-1).mean())
    kind_nudge = ed_batch["edit"][:, 0] > 0.5
    nudge_move = float((z_eb - z_ea).norm(dim=-1)[kind_nudge].median())
    g8_ratio = nudge_move / med_inter if med_inter > 0 else float("nan")

    # 6. Predicted improvement from a latent step vs actual literal-execution improvement
    # Test on 16 easy single-node episodes (carrier removed) starting from band_mask/bandpass/highpass/resonator
    # AND 8 two-node full episodes starting from broad band_mask+band_mask
    easy_eps = [easy_episode(episodes[i]) for i in range(16)]
    f_grid = rfftfreq(SIGNAL.n, SIGNAL.fs, dtype=torch.float64)
    start_progs = []
    rng_s = np.random.default_rng([905, 0])
    for i, ep in enumerate(easy_eps):
        # Start near (but offset from) f_s so there is a clear, non-flat gradient!
        fam_name = ["band_mask", "bandpass", "resonator", "highpass"][i % 4]
        fid = FAMILY_BY_NAME[fam_name].fid
        offset = float(rng_s.choice([-1.0, 1.0]) * rng_s.uniform(12.0, 28.0))
        f_init = float(np.clip(ep.f_s + offset, 20.0, 300.0))
        if fam_name == "band_mask":
            p0 = Program(fid, (f_init, 60.0, 2.0))
        elif fam_name == "bandpass":
            p0 = Program(fid, (f_init, 50.0, 3.0))
        elif fam_name == "resonator":
            p0 = Program(fid, (f_init, 8.0))
        else:
            p0 = Program(fid, (float(np.clip(ep.f_s * 0.6, 10.0, 120.0)), 3.0))
        start_progs.append(p0)

    ids0 = torch.as_tensor(np.stack([encode(render(p)) for p in start_progs]))
    z0_all = _embed(bundle, ids0, chunk=16)
    srcs0_dec = _greedy_sources(bundle, z0_all, chunk=16)

    # Compute gradients at z0 on the easy episodes (using each program's true family)
    step_scales = {
        "1x_sigma_lat": max(sig_lat, 1e-4),
        "5x_sigma_lat": max(5.0 * sig_lat, 5e-4),
        "0.02x_inter": 0.02 * med_inter,
        "0.05x_inter": 0.05 * med_inter,
        "0.10x_inter": 0.10 * med_inter,
    }
    grads_z = []
    base_diff_snr = []
    base_lit_snr = []
    for i, (ep, p0) in enumerate(zip(easy_eps, start_progs)):
        zi = z0_all[i : i + 1].detach().clone().requires_grad_(True)
        _, slots_n = bundle.probes(zi)
        phys = denorm_torch(p0.fid, slots_n[:, p0.fid, : p0.family.n_slots].double())
        xt = torch.as_tensor(ep.x, dtype=torch.float64).unsqueeze(0)
        st = torch.as_tensor(ep.s, dtype=torch.float64).unsqueeze(0)
        y = run_diff(p0.fid, phys, xt, soft=True)
        snr_d = si_snr_torch(y, st)[0]
        (-snr_d).backward()
        grads_z.append(zi.grad[0].detach())
        base_diff_snr.append(float(snr_d.detach()))
        if srcs0_dec[i] is not None and _parse_or_none(srcs0_dec[i]) is not None:
            try:
                base_lit_snr.append(float(si_snr(run_literal(srcs0_dec[i], ep.x), ep.s)))
            except LiteralExecError:
                base_lit_snr.append(float("nan"))
        else:
            base_lit_snr.append(float("nan"))

    grads_t = torch.stack(grads_z)
    step_fidelity = {}
    for sname, eta in step_scales.items():
        dirs = -grads_t / grads_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        z1_all = z0_all + eta * dirs
        srcs1_dec = _greedy_sources(bundle, z1_all, chunk=16)

        pred_impr, lit_impr, probe_dec_mae = [], [], []
        n_ok = n_fam_kept = n_both_pos = n_sign_agree = 0
        for i, (ep, p0) in enumerate(zip(easy_eps, start_progs)):
            with torch.no_grad():
                logits1, slots1 = bundle.probes(z1_all[i : i + 1])
                pred_fid = int(logits1.argmax(-1))
                phys1 = denorm_torch(pred_fid, slots1[:, pred_fid, : FAMILIES[pred_fid].n_slots].double())
                xt = torch.as_tensor(ep.x, dtype=torch.float64).unsqueeze(0)
                st = torch.as_tensor(ep.s, dtype=torch.float64).unsqueeze(0)
                y1 = run_diff(pred_fid, phys1, xt, soft=True)
                d_pred = float(si_snr_torch(y1, st)[0]) - base_diff_snr[i]

            src1 = srcs1_dec[i]
            p1 = _parse_or_none(src1)
            if p1 is None or not np.isfinite(base_lit_snr[i]):
                continue
            try:
                lit1 = float(si_snr(run_literal(src1, ep.x), ep.s))
            except LiteralExecError:
                continue
            n_ok += 1
            if p1.fid == p0.fid:
                n_fam_kept += 1
            d_lit = lit1 - base_lit_snr[i]
            pred_impr.append(d_pred)
            lit_impr.append(d_lit)
            if d_pred > 0 and d_lit > 0:
                n_both_pos += 1
            if (d_pred > 0) == (d_lit > 0):
                n_sign_agree += 1
            if p1.fid == pred_fid:
                ps_norm = slots1[0, pred_fid, : p1.family.n_slots].numpy()
                probe_dec_mae.append(float(np.mean(np.abs(ps_norm - p1.norm()))))

        corr = (
            float(np.corrcoef(pred_impr, lit_impr)[0, 1])
            if len(pred_impr) >= 3 and np.std(pred_impr) > 1e-12 and np.std(lit_impr) > 1e-12
            else None
        )
        step_fidelity[sname] = {
            "eta": eta,
            "n_valid": n_ok,
            "n_total": len(easy_eps),
            "valid_rate": n_ok / len(easy_eps),
            "family_preserved_rate": n_fam_kept / max(1, n_ok),
            "pred_delta_snr_median_db": float(np.median(pred_impr)) if pred_impr else None,
            "literal_delta_snr_median_db": float(np.median(lit_impr)) if lit_impr else None,
            "sign_agreement_rate": n_sign_agree / max(1, n_ok),
            "both_positive_rate": n_both_pos / max(1, n_ok),
            "pearson_r": corr,
            "probe_vs_decoded_slot_mae_median": float(np.median(probe_dec_mae)) if probe_dec_mae else None,
        }

    # Assemble M2 gate summary
    g4_clean = slot_recovery["clean"]["worst_r2_all"]
    g4_noisy = slot_recovery["1x_sigma_lat"]["worst_r2_all"]
    g10_all = float(np.mean(edit_align_cont + edit_align_disc))
    m2_gates = {
        "G1_decode_validity": {"value": decode_audit["g1_validity"], "threshold": AE_GATES.g1_decode_validity, "passed": decode_audit["g1_validity"] >= AE_GATES.g1_decode_validity},
        "G2_roundtrip_1pct": {"value": decode_audit["g2_roundtrip_1pct"], "threshold": AE_GATES.g2_roundtrip_semantics, "passed": decode_audit["g2_roundtrip_1pct"] >= AE_GATES.g2_roundtrip_semantics},
        "G3_probe_family_acc": {"value": slot_recovery["clean"]["family_acc"], "threshold": AE_GATES.g3_probe_family_acc, "passed": slot_recovery["clean"]["family_acc"] >= AE_GATES.g3_probe_family_acc},
        "G4_probe_slot_r2_worst": {
            "value_clean": g4_clean,
            "value_noisy": g4_noisy,
            "mean_clean": slot_recovery["clean"]["mean_r2_all"],
            "worst_cont_clean": slot_recovery["clean"]["worst_r2_continuous"],
            "threshold": [AE_GATES.g4_slot_r2_clean, AE_GATES.g4_slot_r2_noisy],
            "passed": g4_clean >= AE_GATES.g4_slot_r2_clean and g4_noisy >= AE_GATES.g4_slot_r2_noisy,
        },
        "G5_edit_top1": {"value": g5_top1, "n_cand": n_edit_cand, "threshold": AE_GATES.g5_edit_retrieval_top1, "passed": g5_top1 >= AE_GATES.g5_edit_retrieval_top1},
        "G6_edit_direction_cos": {"value": g6_dir, "threshold": AE_GATES.g6_edit_direction_cos, "passed": g6_dir >= AE_GATES.g6_edit_direction_cos},
        "G7_effective_rank": {"value": global_rank, "threshold": AE_GATES.g7_effective_rank, "passed": global_rank >= AE_GATES.g7_effective_rank},
        "G8_edit_sensitivity": {"value": g8_ratio, "nudge_move": nudge_move, "median_inter": med_inter, "threshold": list(AE_GATES.g8_edit_sensitivity), "passed": AE_GATES.g8_edit_sensitivity[0] <= g8_ratio <= AE_GATES.g8_edit_sensitivity[1]},
        "G9_chord_validity": {"value": g9_val, "n_points": len(chord_srcs), "threshold": AE_GATES.g9_chord_validity, "passed": g9_val >= AE_GATES.g9_chord_validity},
        "G10_slot_direction_cos": {"value": g10_all, "continuous_mean": edit_through_j["continuous"]["g10_cos_mean"], "threshold": AE_GATES.g10_slot_direction_cos, "passed": g10_all >= AE_GATES.g10_slot_direction_cos},
    }

    result = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "meta": bundle.meta,
        "geometry": {
            "sigma_lat": sig_lat,
            "median_nn": float(bundle.median_nn),
            "median_inter": med_inter,
            "inter_centroid_median": inter_centroid_med,
            "global_effective_rank": global_rank,
            "global_cum_var_top_1_3_8_16_24": global_var,
            "per_family_rank": per_family_rank,
        },
        "m2_gates": m2_gates,
        "slot_recovery": slot_recovery,
        "decode_audit": decode_audit,
        "jacobian_per_family": jacobian_stats,
        "off_family_neutral_band_mask": off_family_neutral_bm,
        "edit_through_jacobian": edit_through_j,
        "step_predicted_vs_literal": step_fidelity,
        "wall_seconds": time.time() - t0,
    }
    del bundle
    gc.collect()
    log(
        f"Part B [{tag}] done ({result['wall_seconds']:.1f}s): "
        f"G1={decode_audit['g1_validity']:.3f}, G2={decode_audit['g2_roundtrip_1pct']:.3f} "
        f"(med_err={decode_audit['median_slot_err_norm']:.4f}), "
        f"G4_mean={slot_recovery['clean']['mean_r2_all']:.3f}/worst={g4_clean:.3f}, "
        f"G7_rank={global_rank:.2f}, G10={g10_all:.3f}"
    )
    return result


def run_part_b(force: bool = False) -> dict:
    log("=== PART B: Latent geometry audit on existing checkpoints ===")
    corpus = load_corpus(REPO_ROOT / "runs" / "corpus")
    episodes, _ = load_episodes_and_oracle("walk-dev", limit=20)

    targets = [
        ("ae_main_10k", REPO_ROOT / "runs" / "ae" / "best.pt"),
        ("ae_killed_10k", REPO_ROOT / "runs" / "_killed_ae_step10500" / "best.pt"),
        ("ab_noDisp_vic0.1_1.2k", REPO_ROOT / "runs" / "ab_noDisp_vic0.1" / "final.pt"),
        ("ab_disp0.25_vic1.0_1.2k", REPO_ROOT / "runs" / "ab_disp0.25_vic1.0" / "final.pt"),
        ("ab_disp_vic0.1_1.2k", REPO_ROOT / "runs" / "ab_disp_vic0.1" / "final.pt"),
        ("ae_traj_noDisp_1.5k", REPO_ROOT / "runs" / "ae_traj" / "final.pt"),
    ]

    results = {}
    for tag, ckpt in targets:
        cache_p = OUT_DIR / f"part_b_{tag}.json"
        cached = load_cached(cache_p, force)
        if cached is not None:
            results[tag] = cached
            continue
        res = _audit_single_checkpoint(
            ckpt,
            tag,
            corpus,
            episodes,
            n_per_family_embed=64,
            n_per_family_decode=16,
            n_chords=25,
            n_edit_cand=512 if tag in ("ae_main_10k", "ae_killed_10k", "ab_noDisp_vic0.1_1.2k", "ab_disp0.25_vic1.0_1.2k") else 256,
            n_jac_per_family=48,
            n_nudge_per_family=30,
        )
        save_json(cache_p, res)
        results[tag] = res

    save_json(DATA_DIR / "part_b_summary.json", results)
    return results


# ==========================================================================
# PART C — Isolate the two-node credit assignment problem
# ==========================================================================


def run_explicit_semantic_walk(
    episodes: list[Episode],
    oracle: np.ndarray,
    mode: str,  # 'fixed_bm' | 'fixed_hp_bm' | 'switch_warmup' | 'switch_hard'
    init_mode: str = "neutral_jitter",  # 'neutral_jitter' | 'random' | 'on_family_broad'
    steps: int = 400,
    lr: float = 0.03,
    cosine_decay_from: int = 200,
    warmup_steps: int = 60,
    tau: tuple[float, float] = (2.0, 0.1),
    verify_every: int = 20,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Arm 2 positive control: explicit semantic coordinates embedded orthogonally in R^64.

    Constructs a distortion-free 64-dim coordinate space where a fixed orthogonal
    projection ``Q in R^{64 x 32}`` reads exact ``(family_logits[8], slot_logits[8,3])``
    with zero probe error and exact ``render(Program(argmax, sigmoid(slots)))`` decoding.
    Uses the EXACT same Adam optimizer, LR schedule, soft-family warmup, hard argmax
    transition, and literal scoring as ``walk.py``.
    """
    t0 = time.time()
    b = len(episodes)
    n_nodes = 2
    x = torch.as_tensor(np.stack([e.x for e in episodes]), dtype=torch.float64)
    s = torch.as_tensor(np.stack([e.s for e in episodes]), dtype=torch.float64)
    f = rfftfreq(x.shape[-1], SIGNAL.fs, dtype=torch.float64)

    # Fixed orthogonal embedding Q: [64, 32] (8 family logits + 24 slot logits)
    gen_q = torch.Generator(device="cpu").manual_seed(12345)
    Q, _ = torch.linalg.qr(torch.randn(64, 32, generator=gen_q, dtype=torch.float64))

    fixed_fids: tuple[int, int] | None = None
    if mode == "fixed_bm":
        fixed_fids = (FAMILY_BY_NAME["band_mask"].fid, FAMILY_BY_NAME["band_mask"].fid)
        eff_warmup = 0
    elif mode == "fixed_hp_bm":
        fixed_fids = (FAMILY_BY_NAME["highpass"].fid, FAMILY_BY_NAME["band_mask"].fid)
        eff_warmup = 0
    elif mode == "switch_warmup":
        eff_warmup = warmup_steps
    elif mode == "switch_hard":
        eff_warmup = 0
    else:
        raise ValueError(mode)

    all_gaps, all_diff_gaps = [], []
    per_ep_best = np.full(b, np.inf)
    per_ep_gaps: list[list[float]] = [[] for _ in range(b)]
    labels = []
    grad_n1, grad_n2 = [], []
    flips_warmup_list, flips_hard_list = [], []
    divisions = []
    n_obj_evals = 0

    gs_fid = FAMILY_BY_NAME["gauss_smooth"].fid
    gs_norm = float(neutral_program().norm()[0])

    for seed in seeds:
        rng = np.random.default_rng([801, seed])
        # Build initial semantic coordinates u0: [B, 2, 32]
        u0 = np.zeros((b, n_nodes, 32), dtype=np.float64)
        if init_mode == "neutral_jitter":
            # Family logits favor gauss_smooth (margin ~1.5 so soft warmup can explore)
            u0[:, :, :8] = -0.5
            u0[:, :, gs_fid] = 1.0
            # All family slots start near midpoint (0.0 logit -> 0.5 norm), gauss_smooth at 150 Hz
            u0[:, :, 8:] = 0.0
            u0[:, :, 8 + gs_fid * 3 + 0] = float(np.log(gs_norm / (1.0 - gs_norm)))
            # Broad, soft-edge initial widths for band families so gradients exist
            for fam in FAMILIES:
                if fam.name == "band_mask":
                    u0[:, :, 8 + fam.fid * 3 + 0] = 2.09   # f0 ~ 215 Hz
                    u0[:, :, 8 + fam.fid * 3 + 1] = 3.89   # bw ~ 360 Hz
                    u0[:, :, 8 + fam.fid * 3 + 2] = 2.94   # edge ~ 9 Hz
                else:
                    for j, sl in enumerate(fam.slots):
                        if sl.role == "width":
                            u0[:, :, 8 + fam.fid * 3 + j] = 1.5
                        elif sl.role == "width_inv":
                            u0[:, :, 8 + fam.fid * 3 + j] = -1.5
            u0 += rng.normal(0.0, 0.1, u0.shape)
        elif init_mode == "on_family_broad":
            assert fixed_fids is not None
            u0[:, :, :8] = -1.0
            for node, fid in enumerate(fixed_fids):
                u0[:, node, fid] = 2.0
                if FAMILIES[fid].name == "band_mask":
                    u0[:, node, 8 + fid * 3 + 0] = 2.09   # f0 ~ 215 Hz
                    u0[:, node, 8 + fid * 3 + 1] = 3.89   # bw ~ 360 Hz
                    u0[:, node, 8 + fid * 3 + 2] = 2.94   # edge ~ 9 Hz
                elif FAMILIES[fid].name == "highpass":
                    u0[:, node, 8 + fid * 3 + 0] = -0.2   # fc ~ 22 Hz
                    u0[:, node, 8 + fid * 3 + 1] = -1.1   # roll ~ 2.75
                else:
                    for j, sl in enumerate(FAMILIES[fid].slots):
                        if sl.role == "width":
                            u0[:, node, 8 + fid * 3 + j] = 1.7
                        elif sl.role == "shape":
                            u0[:, node, 8 + fid * 3 + j] = -0.8
            u0 += rng.normal(0.0, 0.08, u0.shape)
        elif init_mode == "wide_soft_blind":
            # Blind (no f_c / f_s knowledge), but avoids tanh saturation: wide passband
            # covering [30, 400] Hz with maximal smooth edge (10 Hz) / gentle rolloff.
            for node, fid in enumerate(fids):
                fam = FAMILIES[fid]
                if fam.name == "band_mask":
                    # f0~215 Hz, bw~360 Hz -> f_lo~35 Hz, f_hi~395 Hz, edge~9 Hz
                    init_norm[:, node, 0] = 0.89
                    init_norm[:, node, 1] = 0.98
                    init_norm[:, node, 2] = 0.95
                elif fam.name == "highpass":
                    init_norm[:, node, 0] = 0.45  # fc ~ 22 Hz
                    init_norm[:, node, 1] = 0.25  # roll ~ 2.75
                else:
                    for j, sl in enumerate(fam.slots):
                        init_norm[:, node, j] = 0.85 if sl.role == "width" else (0.15 if sl.role == "width_inv" else 0.5)
            init_norm += rng.normal(0.0, 0.02, init_norm.shape)
            init_norm = np.clip(init_norm, 0.02, 0.98)
        elif init_mode == "random":
            u0[:, :, :8] = rng.normal(0.0, 0.5, (b, n_nodes, 8))
            u0[:, :, 8:] = rng.uniform(-1.5, 1.5, (b, n_nodes, 24))
        else:
            raise ValueError(init_mode)

        z = (torch.as_tensor(u0, dtype=torch.float64) @ Q.T).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)

        best_lit = np.full(b, -np.inf)
        best_diff = np.full(b, -np.inf)
        best_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        prev_fams = None
        flips_w = np.zeros(b, dtype=int)
        flips_h = np.zeros(b, dtype=int)
        gn_steps = []
        proto_ref = WalkProtocol(lr=lr, steps=steps, cosine_decay_from=cosine_decay_from, warmup_steps=eff_warmup, tau=tau)

        for step in range(steps):
            cur_tau = _tau_at(step, proto_ref) if step < eff_warmup else None
            for group in opt.param_groups:
                group["lr"] = _lr_at(step, proto_ref)

            opt.zero_grad(set_to_none=True)
            u = z @ Q  # [B, 2, 32]
            y = x
            step_fams = []
            for node in range(n_nodes):
                f_logits = u[:, node, :8]
                s_norm = torch.sigmoid(u[:, node, 8:].reshape(b, 8, 3))
                if fixed_fids is not None:
                    fid = fixed_fids[node]
                    ns = FAMILIES[fid].n_slots
                    phys = denorm_torch(fid, s_norm[:, fid, :ns])
                    g = response_diff(fid, phys, f, soft=True)
                    step_fams.append(np.full(b, fid, dtype=int))
                else:
                    phys_all = denorm_all_families(s_norm)
                    g_all = response_all_families(phys_all, f, GRAMMAR, soft=True)
                    fid_t = f_logits.argmax(dim=-1)
                    step_fams.append(fid_t.numpy())
                    if cur_tau is not None:
                        w = torch.softmax(f_logits / cur_tau, dim=-1)
                        g = (w.unsqueeze(-1) * g_all).sum(dim=1)
                    else:
                        idx_g = fid_t.view(-1, 1, 1).expand(-1, 1, g_all.shape[-1])
                        g = torch.gather(g_all, 1, idx_g).squeeze(1)
                y = apply_response(y, g, y.shape[-1])

            snr_d = si_snr_torch(y, s)
            (-snr_d.sum()).backward()
            n_obj_evals += b
            gn_steps.append(z.grad.detach().norm(dim=-1).numpy())
            best_diff = np.maximum(best_diff, snr_d.detach().numpy())
            opt.step()

            cur_fams = np.stack(step_fams, axis=1)  # [B, 2]
            if prev_fams is not None:
                changed = (cur_fams != prev_fams).sum(axis=1)
                if cur_tau is not None:
                    flips_w += changed
                else:
                    flips_h += changed
            prev_fams = cur_fams

            if (step % verify_every == 0 and step > 0) or step == steps - 1:
                with torch.no_grad():
                    u_v = z @ Q
                    for i, ep in enumerate(episodes):
                        srcs = []
                        for node in range(n_nodes):
                            fid = fixed_fids[node] if fixed_fids is not None else int(u_v[i, node, :8].argmax(-1))
                            sn = torch.sigmoid(u_v[i, node, 8 + fid * 3 : 8 + fid * 3 + FAMILIES[fid].n_slots]).numpy()
                            srcs.append(render(Program(fid, denormalize_slots(fid, sn))))
                        sc = float(si_snr(run_cascade(srcs, ep.x), ep.s))
                        if sc > best_lit[i]:
                            best_lit[i] = sc
                            best_srcs[i] = tuple(srcs)

        gn_arr = np.stack(gn_steps, axis=0)
        grad_n1.append(float(np.median(gn_arr[:, :, 0])))
        grad_n2.append(float(np.median(gn_arr[:, :, 1])))
        flips_warmup_list.extend(flips_w.tolist())
        flips_hard_list.extend(flips_h.tolist())

        gaps = oracle - best_lit
        diff_gaps = oracle - best_diff
        all_gaps.extend(gaps.tolist())
        all_diff_gaps.extend(diff_gaps.tolist())
        for i in range(b):
            per_ep_gaps[i].append(float(gaps[i]))
            per_ep_best[i] = min(per_ep_best[i], float(gaps[i]))
            div = score_permutation_invariant_division(best_srcs[i], episodes[i])
            divisions.append(div)
            # Classify
            if gaps[i] <= WALK.gap_ok_db:
                labels.append("converged_ok")
            elif gaps[i] <= WALK.gap_partial_db:
                labels.append("converged_partial")
            else:
                labels.append("stalled")

    wall = time.time() - t0
    valid_div = [d for d in divisions if d.get("valid")]
    return {
        "arm": f"explicit_semantic_{mode}_{init_mode}",
        "mode": mode,
        "init_mode": init_mode,
        "steps": steps,
        "lr": lr,
        "warmup_steps": eff_warmup,
        "n_episodes": b,
        "n_seeds": len(seeds),
        "wall_seconds": wall,
        "objective_evals_total": n_obj_evals,
        "all_walks_gap_db": dist_stats(all_gaps),
        "per_episode_best_gap_db": dist_stats(per_ep_best),
        "per_episode_median_gap_db": dist_stats([float(np.median(g)) for g in per_ep_gaps]),
        "diff_exec_gap_db": dist_stats(all_diff_gaps),
        "decode_valid_rate": 1.0,
        "label_census": dict(Counter(labels).most_common()),
        "median_grad_norm_node1": float(np.median(grad_n1)),
        "median_grad_norm_node2": float(np.median(grad_n2)),
        "flips_warmup_mean": float(np.mean(flips_warmup_list)),
        "flips_hard_mean": float(np.mean(flips_hard_list)),
        "division_summary": {
            "n_scored": len(valid_div),
            "frac_both_reject_carrier_20db": float(np.mean([d["both_reject_carrier_20db"] for d in valid_div])),
            "frac_both_pass_signal": float(np.mean([d["both_pass_signal"] for d in valid_div])),
            "frac_broad_narrow_split": float(np.mean([d["broad_narrow_split"] for d in valid_div])),
            "frac_near_identical_doubling": float(np.mean([d["near_identical_doubling"] for d in valid_div])),
            "frac_unordered_named_role_split": float(np.mean([d["unordered_named_role_split"] for d in valid_div])),
            "median_response_rms_diff": float(np.median([d["response_rms_diff"] for d in valid_div])),
            "top_unordered_family_pairs": dict(
                Counter(d["family_pair_unordered"] for d in valid_div).most_common(8)
            ),
        },
    }


def _on_family_broad_z(bundle, fids: tuple[int, ...], b: int, seed: int) -> torch.Tensor:
    """Initialize each node on-manifold inside its fixed family with a wide, soft-edge passband + small jitter."""
    rng = np.random.default_rng([850, seed])
    srcs = []
    for _ in range(b):
        for fid in fids:
            fam = FAMILIES[fid]
            if fam.name == "band_mask":
                norm = np.array([0.89, 0.98, 0.95], dtype=np.float64)
            elif fam.name == "highpass":
                norm = np.array([0.45, 0.25], dtype=np.float64)
            else:
                norm = np.full(fam.n_slots, 0.5, dtype=np.float64)
                for j, sl in enumerate(fam.slots):
                    if sl.role == "width":
                        norm[j] = 0.85
                    elif sl.role == "width_inv":
                        norm[j] = 0.15
                    elif sl.role == "shape":
                        norm[j] = 0.25
            norm = np.clip(norm + rng.normal(0.0, 0.02, fam.n_slots), 0.02, 0.98)
            srcs.append(render(Program(fid, denormalize_slots(fid, norm))))
    ids = torch.as_tensor(np.stack([encode(s) for s in srcs]), device=bundle.device)
    with torch.no_grad():
        z = _embed(bundle, ids, chunk=32).view(b, len(fids), -1)
    return z.contiguous()


def run_learned_z_walk(
    bundle,
    ckpt_tag: str,
    episodes: list[Episode],
    oracle: np.ndarray,
    arm_name: str,
    n_nodes: int = 2,
    fixed_families: tuple[int, ...] | None = None,
    init_mode: str = "neutral_jitter",  # 'neutral' | 'neutral_jitter' | 'random' | 'on_family_broad'
    warmup_steps: int = 60,
    steps: int = 400,
    lr: float = 0.03,
    cosine_decay_from: int = 200,
    verify_steps: tuple[int, ...] = (0, 60, 200, 399),
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Instrument-rich learned-z walk measuring BOTH probe/diffexec AND literal-decoded execution."""
    t0 = time.time()
    b = len(episodes)
    x = torch.as_tensor(np.stack([e.x for e in episodes]), dtype=torch.float64)
    s = torch.as_tensor(np.stack([e.s for e in episodes]), dtype=torch.float64)
    f = rfftfreq(x.shape[-1], SIGNAL.fs, dtype=torch.float64)
    proto = WalkProtocol(
        lr=lr,
        steps=steps,
        cosine_decay_from=cosine_decay_from,
        warmup_steps=warmup_steps if fixed_families is None else 0,
        n_nodes=n_nodes,
        init=init_mode if init_mode in ("neutral", "neutral_jitter", "random") else "neutral_jitter",
        fixed_families=fixed_families,
    )
    radius = proto.divergence_radius * (bundle.median_inter or 1.0)
    v_set = set(verify_steps)

    all_lit_gaps, all_diff_gaps, all_probe_hard_lit_gaps = [], [], []
    per_ep_best_lit = np.full(b, np.inf)
    per_ep_best_diff = np.full(b, np.inf)
    per_ep_lit: list[list[float]] = [[] for _ in range(b)]
    labels = []
    valid_checks = 0
    total_checks = 0
    valid_node_checks = 0
    fam_agree_checks = 0
    probe_vs_dec_maes = []
    grad_n1, grad_n2 = [], []
    flips_w_all, flips_h_all = [], []
    decoded_prog_changes = []
    final_decoded_prog_changes = []
    z_drifts = []
    divisions = []
    failure_examples = []
    n_obj_evals = 0

    for seed in seeds:
        if init_mode == "neutral":
            z_init = neutral_z(bundle, n_nodes, b, jitter=0.0, seed=seed)
        elif init_mode == "neutral_jitter":
            z_init = neutral_z(bundle, n_nodes, b, jitter=bundle.sigma_lat or 0.1, seed=seed)
        elif init_mode == "wide_soft_blind":
            # Blind (no f_c / f_s knowledge), but avoids tanh saturation: wide passband
            # covering [30, 400] Hz with maximal smooth edge (10 Hz) / gentle rolloff.
            for node, fid in enumerate(fids):
                fam = FAMILIES[fid]
                if fam.name == "band_mask":
                    # f0~215 Hz, bw~360 Hz -> f_lo~35 Hz, f_hi~395 Hz, edge~9 Hz
                    init_norm[:, node, 0] = 0.89
                    init_norm[:, node, 1] = 0.98
                    init_norm[:, node, 2] = 0.95
                elif fam.name == "highpass":
                    init_norm[:, node, 0] = 0.45  # fc ~ 22 Hz
                    init_norm[:, node, 1] = 0.25  # roll ~ 2.75
                else:
                    for j, sl in enumerate(fam.slots):
                        init_norm[:, node, j] = 0.85 if sl.role == "width" else (0.15 if sl.role == "width_inv" else 0.5)
            init_norm += rng.normal(0.0, 0.02, init_norm.shape)
            init_norm = np.clip(init_norm, 0.02, 0.98)
        elif init_mode == "random":
            z_init = random_program_z(bundle, n_nodes, b, seed=seed)
        elif init_mode == "on_family_broad":
            assert fixed_families is not None
            z_init = _on_family_broad_z(bundle, fixed_families, b, seed=seed)
        else:
            raise ValueError(init_mode)

        z = z_init.detach().clone().requires_grad_(True)
        z_init_det = z_init.detach().clone()
        opt = torch.optim.Adam([z], lr=lr)

        best_lit = np.full(b, -np.inf)
        best_diff = np.full(b, -np.inf)
        best_probe_hard_lit = np.full(b, -np.inf)
        best_z_by_diff = z_init_det.clone()
        best_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        init_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        final_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        diverged = np.zeros(b, dtype=bool)
        prev_fams = None
        flips_w = np.zeros(b, dtype=int)
        flips_h = np.zeros(b, dtype=int)
        gn_trace = []
        verif_valid_any = np.zeros(b, dtype=bool)

        def _do_verify(z_snap: torch.Tensor, step_idx: int, record_init: bool = False) -> None:
            nonlocal valid_checks, total_checks, valid_node_checks, fam_agree_checks
            with torch.no_grad():
                ids_dec = bundle.decoder.greedy(z_snap.reshape(b * n_nodes, -1), use_cache=True).cpu().numpy()
                p_logits_all, p_slots_all = bundle.probes(z_snap.reshape(b * n_nodes, -1))
                p_fids = p_logits_all.argmax(dim=-1).numpy()
                p_slots_np = p_slots_all.numpy()

            for i, ep in enumerate(episodes):
                srcs, ok = [], True
                probe_srcs = []
                for node in range(n_nodes):
                    flat_i = i * n_nodes + node
                    # Also render the probe's hard-chosen program directly (isolates decoder gap!)
                    pfid = fixed_families[node] if fixed_families is not None else int(p_fids[flat_i])
                    ps_norm = p_slots_np[flat_i, pfid, : FAMILIES[pfid].n_slots]
                    probe_srcs.append(render(Program(pfid, denormalize_slots(pfid, ps_norm))))

                    try:
                        src = tok_decode(ids_dec[flat_i])
                        prog = parse(src)
                    except (UnicodeDecodeError, ParseError, Exception) as exc:
                        if isinstance(exc, (UnicodeDecodeError, ParseError)):
                            srcs.append("")
                            ok = False
                            continue
                        raise
                    srcs.append(src)
                    valid_node_checks += 1
                    if prog.fid == int(p_fids[flat_i]):
                        fam_agree_checks += 1
                        mae = float(np.mean(np.abs(prog.norm() - p_slots_np[flat_i, prog.fid, : prog.family.n_slots])))
                        probe_vs_dec_maes.append(mae)

                # Score probe-rendered program literally (exact probe ceiling without TextDecoder!)
                try:
                    sc_probe = float(si_snr(run_cascade(probe_srcs, ep.x), ep.s))
                    if sc_probe > best_probe_hard_lit[i]:
                        best_probe_hard_lit[i] = sc_probe
                except LiteralExecError:
                    pass

                total_checks += 1
                if ok:
                    try:
                        sc = float(si_snr(run_cascade(srcs, ep.x), ep.s))
                    except LiteralExecError:
                        ok = False
                if ok:
                    valid_checks += 1
                    verif_valid_any[i] = True
                    if record_init:
                        init_srcs[i] = tuple(srcs)
                    if step_idx == steps - 1:
                        final_srcs[i] = tuple(srcs)
                    if sc > best_lit[i]:
                        best_lit[i] = sc
                        best_srcs[i] = tuple(srcs)

        # Verify at step 0 before optimization
        if 0 in v_set:
            _do_verify(z.detach(), 0, record_init=True)

        for step in range(steps):
            cur_tau = _tau_at(step, proto) if (fixed_families is None and step < proto.warmup_steps) else None
            for group in opt.param_groups:
                group["lr"] = _lr_at(step, proto)

            opt.zero_grad(set_to_none=True)
            y = x
            step_fams = []
            for node in range(n_nodes):
                logits, slots_norm = bundle.probes(z[:, node, :])
                if fixed_families is not None:
                    fid = fixed_families[node]
                    ns = FAMILIES[fid].n_slots
                    phys = denorm_torch(fid, slots_norm[:, fid, :ns].double())
                    g = response_diff(fid, phys, f, soft=True)
                    step_fams.append(np.full(b, fid, dtype=int))
                else:
                    phys = denorm_all_families(slots_norm.double())
                    g_all = response_all_families(phys, f, GRAMMAR, soft=True)
                    fid_t = logits.argmax(dim=-1)
                    step_fams.append(fid_t.numpy())
                    if cur_tau is not None:
                        w = torch.softmax(logits.double() / cur_tau, dim=-1)
                        g = (w.unsqueeze(-1) * g_all).sum(dim=1)
                    else:
                        idx_g = fid_t.view(-1, 1, 1).expand(-1, 1, g_all.shape[-1])
                        g = torch.gather(g_all, 1, idx_g).squeeze(1)
                y = apply_response(y, g, y.shape[-1])

            snr_d = si_snr_torch(y, s)
            (-snr_d.sum()).backward()
            n_obj_evals += b
            gn = z.grad.detach().norm(dim=-1).numpy()
            gn_trace.append(gn)

            sd_np = snr_d.detach().numpy()
            for i in range(b):
                if sd_np[i] > best_diff[i]:
                    best_diff[i] = sd_np[i]
                    best_z_by_diff[i] = z.detach()[i]

            with torch.no_grad():
                drift = (z.detach() - z_init_det).norm(dim=-1).max(dim=-1).values.numpy()
                diverged |= drift > radius
                if diverged.any():
                    z.grad[torch.as_tensor(diverged)] = 0.0
            opt.step()

            cur_fams = np.stack(step_fams, axis=1)
            if prev_fams is not None:
                changed = (cur_fams != prev_fams).sum(axis=1)
                if cur_tau is not None:
                    flips_w += changed
                else:
                    flips_h += changed
            prev_fams = cur_fams

            if step > 0 and step in v_set:
                _do_verify(z.detach(), step)

        # Also verify the best-by-differentiable-loss snapshot so we never miss a peak between verify points
        _do_verify(best_z_by_diff, -1)

        final_drift = (z.detach() - z_init_det).norm(dim=-1).max(dim=-1).values.numpy()
        z_drifts.extend(final_drift.tolist())
        gn_arr = np.stack(gn_trace, axis=0)
        grad_n1.append(float(np.median(gn_arr[:, :, 0])))
        if n_nodes == 2:
            grad_n2.append(float(np.median(gn_arr[:, :, 1])))
        flips_w_all.extend(flips_w.tolist())
        flips_h_all.extend(flips_h.tolist())

        for i, ep in enumerate(episodes):
            lit_gap = float(oracle[i] - best_lit[i]) if np.isfinite(best_lit[i]) else float("nan")
            diff_gap = float(oracle[i] - best_diff[i]) if np.isfinite(best_diff[i]) else float("nan")
            ph_gap = float(oracle[i] - best_probe_hard_lit[i]) if np.isfinite(best_probe_hard_lit[i]) else float("nan")
            all_lit_gaps.append(lit_gap)
            all_diff_gaps.append(diff_gap)
            all_probe_hard_lit_gaps.append(ph_gap)
            per_ep_lit[i].append(lit_gap)
            if np.isfinite(lit_gap):
                per_ep_best_lit[i] = min(per_ep_best_lit[i], lit_gap)
            if np.isfinite(diff_gap):
                per_ep_best_diff[i] = min(per_ep_best_diff[i], diff_gap)

            prog_changed = bool(best_srcs[i] and init_srcs[i] and best_srcs[i] != init_srcs[i])
            decoded_prog_changes.append(prog_changed)
            final_changed = bool(final_srcs[i] and init_srcs[i] and final_srcs[i] != init_srcs[i])
            final_decoded_prog_changes.append(final_changed)

            if diverged[i]:
                lbl = "diverged"
            elif not verif_valid_any[i] or not np.isfinite(lit_gap):
                lbl = "decode_invalid"
            elif lit_gap <= WALK.gap_ok_db:
                lbl = "converged_ok"
            elif lit_gap <= WALK.gap_partial_db:
                lbl = "converged_partial"
            else:
                lbl = "stalled"
            labels.append(lbl)

            if n_nodes == 2 and len(best_srcs[i]) == 2:
                div = score_permutation_invariant_division(best_srcs[i], ep)
                divisions.append(div)
            if len(failure_examples) < 5 and lbl not in ("converged_ok",):
                desc = []
                for src in best_srcs[i]:
                    p = _parse_or_none(src)
                    desc.append(p.describe() if p is not None else "<invalid>")
                failure_examples.append(
                    {
                        "episode_seed": int(ep.seed),
                        "walk_seed": int(seed),
                        "label": lbl,
                        "lit_gap_db": lit_gap if np.isfinite(lit_gap) else None,
                        "probe_hard_gap_db": ph_gap if np.isfinite(ph_gap) else None,
                        "diff_gap_db": diff_gap if np.isfinite(diff_gap) else None,
                        "z_drift": float(final_drift[i]),
                        "decoded_programs": desc,
                    }
                )

    wall = time.time() - t0
    valid_div = [d for d in divisions if d.get("valid")]
    res = {
        "arm": arm_name,
        "checkpoint_tag": ckpt_tag,
        "n_nodes": n_nodes,
        "fixed_families": [FAMILIES[f].name for f in fixed_families] if fixed_families else None,
        "init_mode": init_mode,
        "warmup_steps": proto.warmup_steps,
        "steps": steps,
        "lr": lr,
        "n_episodes": b,
        "n_seeds": len(seeds),
        "wall_seconds": wall,
        "objective_evals_total": n_obj_evals,
        "literal_decoded_gap_db": dist_stats(all_lit_gaps),
        "per_episode_best_literal_gap_db": dist_stats(per_ep_best_lit),
        "per_episode_median_literal_gap_db": dist_stats([float(np.nanmedian(g)) if np.any(np.isfinite(g)) else np.nan for g in per_ep_lit]),
        "probe_hard_rendered_gap_db": dist_stats(all_probe_hard_lit_gaps),
        "diff_exec_gap_db": dist_stats(all_diff_gaps),
        "per_episode_best_diff_gap_db": dist_stats(per_ep_best_diff),
        "decode_valid_check_rate": valid_checks / max(1, total_checks),
        "probe_vs_decoder_family_agree_rate": fam_agree_checks / max(1, valid_node_checks),
        "probe_vs_decoder_slot_mae_median": float(np.median(probe_vs_dec_maes)) if probe_vs_dec_maes else None,
        "decoded_program_changed_rate": float(np.mean(decoded_prog_changes)),
        "final_decoded_program_changed_rate": float(np.mean(final_decoded_prog_changes)),
        "label_census": dict(Counter(labels).most_common()),
        "median_grad_norm_node1": float(np.median(grad_n1)),
        "median_grad_norm_node2": float(np.median(grad_n2)) if grad_n2 else None,
        "flips_warmup_mean": float(np.mean(flips_w_all)),
        "flips_hard_mean": float(np.mean(flips_h_all)),
        "z_drift_median": float(np.median(z_drifts)),
        "z_drift_max": float(np.max(z_drifts)),
        "divergence_radius": radius,
        "failure_examples": failure_examples,
    }
    if valid_div:
        res["division_summary"] = {
            "n_scored": len(valid_div),
            "frac_both_reject_carrier_20db": float(np.mean([d["both_reject_carrier_20db"] for d in valid_div])),
            "frac_both_pass_signal": float(np.mean([d["both_pass_signal"] for d in valid_div])),
            "frac_broad_narrow_split": float(np.mean([d["broad_narrow_split"] for d in valid_div])),
            "frac_near_identical_doubling": float(np.mean([d["near_identical_doubling"] for d in valid_div])),
            "frac_unordered_named_role_split": float(np.mean([d["unordered_named_role_split"] for d in valid_div])),
            "median_response_rms_diff": float(np.median([d["response_rms_diff"] for d in valid_div])),
            "top_unordered_family_pairs": dict(
                Counter(d["family_pair_unordered"] for d in valid_div).most_common(8)
            ),
        }
    return res


def run_part_c(n_episodes: int = 20, force: bool = False) -> dict:
    log(f"=== PART C: Isolating two-node credit assignment (walk-dev 0..{n_episodes - 1}) ===")
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=n_episodes)
    easy_eps = [easy_episode(e) for e in episodes]
    easy_oracle = np.array([oracle_cap(e) for e in easy_eps])

    results = {}

    # Arm 1: Direct physical slots (reuse Part A.2 or compute directly)
    p_c1 = OUT_DIR / "part_c_arm1_direct.json"
    c1 = load_cached(p_c1, force)
    if c1 is None:
        log("Part C Arm 1: Direct physical slots (fixed families, 400-step Adam, 3 seeds)...")
        bm = FAMILY_BY_NAME["band_mask"].fid
        hp = FAMILY_BY_NAME["highpass"].fid
        c1 = {
            "bm_bm_broad_blind": direct_slot_adam(episodes, oracle, (bm, bm), "broad_blind", 400, 0.03, seeds=(0, 1, 2)),
            "bm_bm_wide_soft_blind": direct_slot_adam(episodes, oracle, (bm, bm), "wide_soft_blind", 400, 0.03, seeds=(0, 1, 2)),
            "bm_bm_wide_soft_lr0.1": direct_slot_adam(episodes, oracle, (bm, bm), "wide_soft_blind", 400, 0.10, seeds=(0, 1, 2)),
            "bm_bm_random": direct_slot_adam(episodes, oracle, (bm, bm), "random", 400, 0.03, seeds=(0, 1, 2)),
            "hp_bm_broad_blind": direct_slot_adam(episodes, oracle, (hp, bm), "broad_blind", 400, 0.03, seeds=(0, 1, 2)),
            "hp_bm_wide_soft_blind": direct_slot_adam(episodes, oracle, (hp, bm), "wide_soft_blind", 400, 0.03, seeds=(0, 1, 2)),
            "hp_bm_wide_soft_lr0.1": direct_slot_adam(episodes, oracle, (hp, bm), "wide_soft_blind", 400, 0.10, seeds=(0, 1, 2)),
            "single_bm_wide_soft": direct_slot_adam(episodes, oracle, (bm,), "wide_soft_blind", 400, 0.03, seeds=(0, 1, 2)),
            "easy_single_bm_wide_soft": direct_slot_adam(easy_eps, easy_oracle, (bm,), "wide_soft_blind", 400, 0.03, seeds=(0, 1, 2)),
        }
        save_json(p_c1, c1)
        for k, v in c1.items():
            log(f"  Arm1 [{k}]: lit med={v['all_walks_gap_db']['median']:.2f} dB, best med={v['per_episode_best_gap_db']['median']:.2f} dB")
    results["arm1_direct"] = c1

    # Arm 2: Explicit semantic coordinates positive control (R^64 orthogonal embedding)
    p_c2 = OUT_DIR / "part_c_arm2_semantic.json"
    c2 = load_cached(p_c2, force)
    if c2 is None:
        log("Part C Arm 2: Explicit semantic coordinates positive control (R^64, 400 steps, 3 seeds)...")
        c2 = {
            "fixed_bm_on_family_lr0.03": run_explicit_semantic_walk(episodes, oracle, "fixed_bm", "on_family_broad", lr=0.03, seeds=(0, 1, 2)),
            "fixed_bm_on_family_lr0.10": run_explicit_semantic_walk(episodes, oracle, "fixed_bm", "on_family_broad", lr=0.10, seeds=(0, 1, 2)),
            "fixed_hp_bm_on_family_lr0.03": run_explicit_semantic_walk(episodes, oracle, "fixed_hp_bm", "on_family_broad", lr=0.03, seeds=(0, 1, 2)),
            "switch_warmup_neutral_jitter_lr0.03": run_explicit_semantic_walk(episodes, oracle, "switch_warmup", "neutral_jitter", lr=0.03, seeds=(0, 1, 2)),
            "switch_warmup_neutral_jitter_lr0.10": run_explicit_semantic_walk(episodes, oracle, "switch_warmup", "neutral_jitter", lr=0.10, seeds=(0, 1, 2)),
            "switch_warmup_random_lr0.03": run_explicit_semantic_walk(episodes, oracle, "switch_warmup", "random", lr=0.03, seeds=(0, 1, 2)),
            "switch_hard_neutral_jitter_lr0.03": run_explicit_semantic_walk(episodes, oracle, "switch_hard", "neutral_jitter", lr=0.03, seeds=(0, 1, 2)),
            "switch_hard_random_lr0.03": run_explicit_semantic_walk(episodes, oracle, "switch_hard", "random", lr=0.03, seeds=(0, 1, 2)),
        }
        save_json(p_c2, c2)
        for k, v in c2.items():
            log(
                f"  Arm2 [{k}]: lit med={v['all_walks_gap_db']['median']:.2f} dB, "
                f"best med={v['per_episode_best_gap_db']['median']:.2f} dB, "
                f"solve<=3dB={v['all_walks_gap_db']['frac_le_3db']:.2f}"
            )
    results["arm2_semantic_control"] = c2

    # Arms 3 & 4 on primary edit-trained checkpoint: runs/ae/best.pt (step 9,999)
    p_c34 = OUT_DIR / "part_c_arm34_ae_main.json"
    c34 = load_cached(p_c34, force)
    if c34 is None:
        log("Part C Arms 3 & 4: Learned z walks on runs/ae/best.pt (20 eps x 3 seeds, 400 steps)...")
        bundle = load_bundle(REPO_ROOT / "runs" / "ae" / "best.pt", device="cpu")
        bm = FAMILY_BY_NAME["band_mask"].fid
        hp = FAMILY_BY_NAME["highpass"].fid
        arm_specs = [
            ("easy_1node_neutral_warmup", dict(episodes=easy_eps, oracle=easy_oracle, n_nodes=1, fixed_families=None, init_mode="neutral", warmup_steps=60, seeds=(0, 1, 2))),
            ("easy_1node_on_family_bm", dict(episodes=easy_eps, oracle=easy_oracle, n_nodes=1, fixed_families=(bm,), init_mode="on_family_broad", warmup_steps=0, seeds=(0, 1, 2))),
            ("arm3_b4_fixed_bm_neutral_jitter", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=(bm, bm), init_mode="neutral_jitter", warmup_steps=0, seeds=(0, 1, 2))),
            ("arm3_b4_fixed_bm_on_family", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=(bm, bm), init_mode="on_family_broad", warmup_steps=0, seeds=(0, 1, 2))),
            ("arm3_b4_fixed_bm_on_family_lr0.01", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=(bm, bm), init_mode="on_family_broad", warmup_steps=0, lr=0.01, seeds=(0, 1, 2))),
            ("arm3_b4_fixed_hp_bm_on_family", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=(hp, bm), init_mode="on_family_broad", warmup_steps=0, seeds=(0, 1, 2))),
            ("arm4_switch_warmup_neutral_exact", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="neutral", warmup_steps=60, seeds=(0,))),
            ("arm4_switch_warmup_neutral_jitter", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="neutral_jitter", warmup_steps=60, seeds=(0, 1, 2))),
            ("arm4_switch_warmup_neutral_jitter_lr0.01", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="neutral_jitter", warmup_steps=60, lr=0.01, seeds=(0, 1, 2))),
            ("arm4_switch_hard_neutral_jitter", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="neutral_jitter", warmup_steps=0, seeds=(0, 1, 2))),
            ("arm4_switch_warmup_random", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="random", warmup_steps=60, seeds=(0, 1, 2))),
            ("arm4_switch_hard_random", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="random", warmup_steps=0, seeds=(0, 1, 2))),
        ]
        c34 = {}
        for name, kw in arm_specs:
            sub_p = OUT_DIR / f"part_c_ae_main_{name}.json"
            sub = load_cached(sub_p, force)
            if sub is None:
                sub = run_learned_z_walk(bundle, "ae_main_10k", arm_name=name, **kw)
                save_json(sub_p, sub)
            c34[name] = sub
            log(
                f"  ae_main [{name}]: lit_med={sub['literal_decoded_gap_db']['median']} dB, "
                f"probe_hard_med={sub['probe_hard_rendered_gap_db']['median']} dB, "
                f"diff_med={sub['diff_exec_gap_db']['median']} dB, "
                f"valid={sub['decode_valid_check_rate']:.2f}, "
                f"fam_agree={sub['probe_vs_decoder_family_agree_rate']:.2f} ({sub['wall_seconds']:.1f}s)"
            )
        del bundle
        gc.collect()
        save_json(p_c34, c34)
    results["arm34_ae_main"] = c34

    # Arm 5 / Cross-checkpoint comparison: _killed_ae_step10500, ab_noDisp_vic0.1, ab_disp0.25_vic1.0, ab_disp_vic0.1
    p_c5 = OUT_DIR / "part_c_arm5_checkpoints.json"
    c5 = load_cached(p_c5, force)
    if c5 is None:
        log("Part C Arm 5: Cross-checkpoint comparison (lower-MSE 10k, no-displacement rank-49, disp0.25 rank-19.5, disp 1.2k)...")
        bm = FAMILY_BY_NAME["band_mask"].fid
        ckpts = [
            ("ae_killed_10k", REPO_ROOT / "runs" / "_killed_ae_step10500" / "best.pt"),
            ("ab_noDisp_vic0.1_1.2k", REPO_ROOT / "runs" / "ab_noDisp_vic0.1" / "final.pt"),
            ("ae_traj_noDisp_1.5k", REPO_ROOT / "runs" / "ae_traj" / "final.pt"),
            ("ab_disp0.25_vic1.0_1.2k", REPO_ROOT / "runs" / "ab_disp0.25_vic1.0" / "final.pt"),
            ("ab_disp_vic0.1_1.2k", REPO_ROOT / "runs" / "ab_disp_vic0.1" / "final.pt"),
        ]
        c5 = {"note": "No --pointwise (lambda_edit=0) B5 checkpoint exists locally; comparing high-rank w_disp=0 (ab_noDisp_vic0.1) and other existing checkpoints."}
        for ctag, cpath in ckpts:
            sub_ckpt_p = OUT_DIR / f"part_c_ckpt_{ctag}.json"
            sub_ckpt = load_cached(sub_ckpt_p, force)
            if sub_ckpt is None:
                bundle = load_bundle(cpath, device="cpu")
                sub_ckpt = {}
                for name, kw in [
                    ("b4_fixed_bm_on_family", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=(bm, bm), init_mode="on_family_broad", warmup_steps=0, seeds=(0, 1, 2))),
                    ("switch_warmup_neutral_jitter", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="neutral_jitter", warmup_steps=60, seeds=(0, 1, 2))),
                    ("switch_hard_random", dict(episodes=episodes, oracle=oracle, n_nodes=2, fixed_families=None, init_mode="random", warmup_steps=0, seeds=(0, 1, 2))),
                ]:
                    r = run_learned_z_walk(bundle, ctag, arm_name=f"{ctag}_{name}", **kw)
                    sub_ckpt[name] = r
                    log(
                        f"  {ctag} [{name}]: lit_med={r['literal_decoded_gap_db']['median']} dB, "
                        f"probe_hard_med={r['probe_hard_rendered_gap_db']['median']} dB, "
                        f"diff_med={r['diff_exec_gap_db']['median']} dB, "
                        f"valid={r['decode_valid_check_rate']:.2f} ({r['wall_seconds']:.1f}s)"
                    )
                del bundle
                gc.collect()
                save_json(sub_ckpt_p, sub_ckpt)
            c5[ctag] = sub_ckpt
        save_json(p_c5, c5)
    results["arm5_checkpoint_comparison"] = c5

    save_json(DATA_DIR / "part_c_summary.json", results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="SIGPROCGRAD recovery diagnostic suite")
    ap.add_argument("--stage", choices=["part_a", "part_b", "part_c", "all"], required=True)
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="ignore resume caches")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage in ("part_a", "all"):
        run_part_a(n_episodes=args.n_episodes, force=args.force)
    if args.stage in ("part_b", "all"):
        run_part_b(force=args.force)
    if args.stage in ("part_c", "all"):
        run_part_c(n_episodes=args.n_episodes, force=args.force)
    log(f"Stage {args.stage} completed cleanly.")


if __name__ == "__main__":
    main()
