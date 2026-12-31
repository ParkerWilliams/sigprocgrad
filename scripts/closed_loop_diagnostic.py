#!/usr/bin/env python3
"""CPU-only closed-loop latent optimization diagnostic for SIGPROCGRAD / CARRIER.

Starts from commit c01ac6e and compares three verified checkpoints with zero
new GPU spend, zero encoder training, and the frozen test set untouched:
  - ae_main_10k          (runs/ae/best.pt)
  - arm1_mse_w40_final   (runs/gpu_encsup_v1/checkpoints/arm1_mse_w40_final.pt)
  - arm2_sl1_w5_final    (runs/gpu_encsup_v1/checkpoints/arm2_sl1_w5_final.pt)

Stages (all resume-safe with atomic per-stage/per-arm JSON & NPZ caches):
  1. train_banks: Encode N=4,000 stratified training-corpus programs (500/fam)
     per checkpoint and calibrate typical 1-NN spacing (global & per-family).
  2. oracle_subs: Static B3 diagnostic parameter substitutions on the 20
     walk-dev B3 optimal (band_mask, band_mask) episodes (unchanged, +true f0,
     +true bw, +true edge, +true bw+edge, +true f0+bw, +true f0+edge) for BOTH
     probe_head and literal text_decoder.
  3. local_perturb: Paired signed local numerical perturbations (+-0.001,
     +-0.003, +-0.01) on held-out development programs:
       (3A) Source-perturbation round-trip E(P(u +- delta)) -> Probe & Decoder
       (3B) Latent gradient-directed step z0 + J^+(+-delta e_j) (and 1-slot
            gradient step) -> Probe & Decoder, plus OOD distance check.
  4. walks: Matched two-node Arm 3/4/5 closed-loop latent walks on walk-dev
     episodes 0..19 x 3 seeds (0, 1, 2), 400 steps, logging full trajectories
     of (a) differentiable predicted gap, (b) probe-rendered literal gap,
     (c) text-decoded literal gap, and (d) OOD distance d_nn / d_nn_train.
  5. plots: Generate publication-grade diagnostic & trajectory PNG figures
     under reports/figures/ and export compact summary JSON to reports/data/.

Usage:
    .venv/bin/python scripts/closed_loop_diagnostic.py --stage all
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carrier.config import AE, GRAMMAR, SIGNAL, WALK, Episode
from carrier.corpus import load_corpus
from carrier.episode_loop import load_episodes_and_oracle
from carrier.exec_diff import (
    apply_response,
    denorm_all_families,
    denorm_torch,
    response_all_families,
    response_diff,
    rfftfreq,
)
from carrier.exec_literal import LiteralExecError, run_cascade
from carrier.grammar import (
    FAMILIES,
    FAMILY_BY_NAME,
    MAX_SLOTS,
    N_FAMILIES,
    Program,
    denormalize_slots,
    normalize_slots,
)
from carrier.metrics import si_snr, si_snr_torch
from carrier.render import ParseError, parse, render
from carrier.tokenizer import decode as tok_decode
from carrier.tokenizer import encode, ids_from_bytes
from carrier.train_ae import load_bundle
from carrier.walk import WalkProtocol, _lr_at, _tau_at, neutral_z, random_program_z

OUT_DIR = REPO_ROOT / "runs" / "closed_loop_diag"
DATA_DIR = REPO_ROOT / "reports" / "data"
FIG_DIR = REPO_ROOT / "reports" / "figures"
LOG_PATH = OUT_DIR / "run.log"

BM_FID = FAMILY_BY_NAME["band_mask"].fid
BM_FAMILY = FAMILIES[BM_FID]

CHECKPOINTS = (
    ("ae_main_10k", REPO_ROOT / "runs" / "ae" / "best.pt"),
    ("arm1_mse_w40_final", REPO_ROOT / "runs" / "gpu_encsup_v1" / "checkpoints" / "arm1_mse_w40_final.pt"),
    ("arm2_sl1_w5_final", REPO_ROOT / "runs" / "gpu_encsup_v1" / "checkpoints" / "arm2_sl1_w5_final.pt"),
)

RUN_HEADER = """=== RESEARCH RUN: sigprocgrad-closed-loop-diag-2026-12-31 ===
Compute budget: CPU-only ($0 API / $0 GPU), ~65-75 min on 2 vCPUs
Host / Space:   herdr-do / sigprocgrad / main @ c01ac6e
Log / resume:   runs/closed_loop_diag/run.log (resume-safe atomic caches)
Report target:  reports/closed_loop_diagnostic.md -> linked in README.md
Pause policy:   Push results & stop with Decision Brief before any GPU spend
==========================================================="""


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def load_cached(path: Path, force: bool = False):
    if not force and path.exists():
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


def num_stats(vals: np.ndarray | list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return {"n": 0, "median": None, "mean": None, "p10": None, "p25": None, "p75": None, "p90": None}
    return {
        "n": int(len(fin)),
        "median": float(np.median(fin)),
        "mean": float(np.mean(fin)),
        "p10": float(np.percentile(fin, 10)),
        "p25": float(np.percentile(fin, 25)),
        "p75": float(np.percentile(fin, 75)),
        "p90": float(np.percentile(fin, 90)),
    }


@torch.no_grad()
def embed_ids(bundle, ids: torch.Tensor, chunk: int = 32) -> torch.Tensor:
    outs = []
    for i in range(0, len(ids), chunk):
        outs.append(bundle.encoder(ids[i : i + chunk].to(bundle.device)).float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def embed_sources(bundle, sources: list[str], chunk: int = 32) -> torch.Tensor:
    ids = torch.as_tensor(np.stack([encode(s) for s in sources]), dtype=torch.long)
    return embed_ids(bundle, ids, chunk=chunk)


@torch.no_grad()
def greedy_decode_chunked(bundle, z: torch.Tensor, chunk: int = 32) -> list[str]:
    out = []
    for i in range(0, len(z), chunk):
        ids = bundle.decoder.greedy(z[i : i + chunk].to(bundle.device), use_cache=True).cpu().numpy()
        for row in ids:
            try:
                out.append(tok_decode(row))
            except UnicodeDecodeError:
                out.append("")
    return out


def parse_or_none(src: str) -> Program | None:
    if not src:
        return None
    try:
        return parse(src)
    except (ParseError, UnicodeDecodeError):
        return None


def _on_family_broad_sources(fids: tuple[int, ...], b: int, seed: int) -> list[str]:
    """Exact deterministic on_family_broad initial programs from recovery_diagnostics.py."""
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
    return srcs


def score_division(sources: tuple[str, str], ep: Episode) -> dict:
    """Permutation-invariant role-division summary (matches recovery_diagnostics.py)."""
    p0, p1 = parse_or_none(sources[0]), parse_or_none(sources[1])
    if p0 is None or p1 is None:
        return {"valid": False}
    f = rfftfreq(SIGNAL.n, SIGNAL.fs, dtype=torch.float64)
    with torch.no_grad():
        g0 = response_diff(p0.fid, torch.as_tensor([p0.slots], dtype=torch.float64), f, soft=False)[0].numpy()
        g1 = response_diff(p1.fid, torch.as_tensor([p1.slots], dtype=torch.float64), f, soft=False)[0].numpy()
    f_np = f.numpy()
    i_c = int(np.argmin(np.abs(f_np - ep.f_c)))
    i_s = int(np.argmin(np.abs(f_np - ep.f_s)))
    c0_db = 20.0 * np.log10(max(float(g0[i_c]), 1e-12))
    c1_db = 20.0 * np.log10(max(float(g1[i_c]), 1e-12))
    s0_db = 20.0 * np.log10(max(float(g0[i_s]), 1e-12))
    s1_db = 20.0 * np.log10(max(float(g1[i_s]), 1e-12))
    pf0 = float(np.mean(g0 >= 0.5))
    pf1 = float(np.mean(g1 >= 0.5))
    rms_diff = float(np.sqrt(np.mean((g0 - g1) ** 2)))
    both_rej = bool(c0_db <= -20.0 and c1_db <= -20.0)
    both_pass = bool(s0_db >= -3.0 and s1_db >= -3.0)
    pf_hi, pf_lo = max(pf0, pf1), min(pf0, pf1)
    broad_narrow = bool(both_rej and both_pass and (pf_hi - pf_lo >= 0.15) and (pf_hi >= 2.0 * max(pf_lo, 1e-4)))
    pair = "+".join(sorted([p0.family.name, p1.family.name]))
    return {
        "valid": True,
        "family_pair_unordered": pair,
        "same_family": bool(p0.fid == p1.fid),
        "both_reject_carrier_20db": both_rej,
        "both_pass_signal": both_pass,
        "broad_narrow_split": broad_narrow,
        "near_identical_doubling": bool(rms_diff < 0.05),
        "response_rms_diff": rms_diff,
    }


# ==========================================================================
# STAGE 1: Training-distribution latent reference bank & 1-NN spacing
# ==========================================================================


def build_or_load_train_bank(
    ckpt_tag: str,
    ckpt_path: Path,
    corpus,
    per_family: int = 500,
    seed: int = 20261231,
    force: bool = False,
) -> dict:
    npz_path = OUT_DIR / f"train_bank_{ckpt_tag}.npz"
    meta_path = OUT_DIR / f"train_bank_{ckpt_tag}.json"
    if not force and npz_path.exists() and meta_path.exists():
        dat = np.load(npz_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "z": torch.from_numpy(dat["z"]),
            "fid": dat["fid"],
            "meta": meta,
        }

    t0 = time.time()
    log(f"Stage 1 [{ckpt_tag}]: Building training latent bank (N={per_family * N_FAMILIES}, {per_family}/family)...")
    rng = np.random.default_rng(seed)
    tr_pool = np.asarray(corpus.train_idx)
    tr_fids = np.asarray(corpus.prog_fid)[tr_pool]
    picks = []
    for fid in range(N_FAMILIES):
        sub = tr_pool[tr_fids == fid]
        picks.append(np.sort(rng.choice(sub, min(per_family, len(sub)), replace=False)))
    idx = np.concatenate(picks)
    fids = np.asarray(corpus.prog_fid)[idx]
    ids = torch.as_tensor(ids_from_bytes(corpus.prog_bytes[idx], corpus.prog_len[idx]), dtype=torch.long)

    bundle = load_bundle(ckpt_path, device="cpu")
    z = embed_ids(bundle, ids, chunk=32)  # [N, 64]

    # Exact global 1-NN distance among the training bank
    dmat = torch.cdist(z, z)
    dmat.fill_diagonal_(float("inf"))
    nn_global = dmat.min(dim=1).values.numpy()
    d_nn_global_med = float(np.median(nn_global))
    d_nn_global_p90 = float(np.percentile(nn_global, 90))
    d_nn_global_p95 = float(np.percentile(nn_global, 95))

    # Per-family 1-NN spacing
    per_fam_nn = {}
    for fam in FAMILIES:
        sel = fids == fam.fid
        zf = z[sel]
        dm_f = torch.cdist(zf, zf)
        dm_f.fill_diagonal_(float("inf"))
        nn_f = dm_f.min(dim=1).values.numpy()
        per_fam_nn[fam.name] = {
            "n": int(sel.sum()),
            "median": float(np.median(nn_f)),
            "p90": float(np.percentile(nn_f, 90)),
            "p95": float(np.percentile(nn_f, 95)),
            "mean": float(np.mean(nn_f)),
        }

    meta = {
        "ckpt_tag": ckpt_tag,
        "ckpt_path": str(ckpt_path.relative_to(REPO_ROOT)),
        "ckpt_sha256_12": sha256_file(ckpt_path)[:12],
        "n_bank": int(len(idx)),
        "per_family": int(per_family),
        "seed": int(seed),
        "d_nn_train_global_median": d_nn_global_med,
        "d_nn_train_global_p90": d_nn_global_p90,
        "d_nn_train_global_p95": d_nn_global_p95,
        "d_nn_train_per_family": per_fam_nn,
        "ckpt_stored_sigma_lat": float(bundle.sigma_lat),
        "ckpt_stored_median_nn": float(bundle.median_nn),
        "ckpt_stored_median_inter": float(bundle.median_inter),
        "wall_seconds": time.time() - t0,
    }
    np.savez_compressed(npz_path, z=z.numpy().astype(np.float32), fid=fids.astype(np.int64), idx=idx.astype(np.int64))
    save_json(meta_path, meta)
    log(
        f"Stage 1 [{ckpt_tag}] done ({meta['wall_seconds']:.1f}s): "
        f"d_nn_train_med={d_nn_global_med:.4f} (p90={d_nn_global_p90:.4f}), "
        f"bm_nn_med={per_fam_nn['band_mask']['median']:.4f}, "
        f"ckpt_med_nn={bundle.median_nn:.4f}, sigma_lat={bundle.sigma_lat:.4f}"
    )
    del bundle
    gc.collect()
    return {"z": z, "fid": fids, "meta": meta}


def compute_ood_distances(
    z_query: torch.Tensor,  # [M, 64]
    pred_fids: np.ndarray,  # [M]
    bank: dict,
) -> dict:
    """Compute 1-NN distances to training bank, normalized by typical training 1-NN spacing."""
    z_ref = bank["z"]
    ref_fids = bank["fid"]
    d_nn_global_med = bank["meta"]["d_nn_train_global_median"]
    per_fam_med = {FAMILIES[fid].fid: bank["meta"]["d_nn_train_per_family"][FAMILIES[fid].name]["median"] for fid in range(N_FAMILIES)}

    with torch.no_grad():
        d_all = torch.cdist(z_query.float().cpu(), z_ref)  # [M, N_ref]
        d_global = d_all.min(dim=1).values.numpy()
        d_same_fam = np.empty(len(z_query), dtype=np.float64)
        ratio_same_fam = np.empty(len(z_query), dtype=np.float64)
        for fid in range(N_FAMILIES):
            q_sel = pred_fids == fid
            if not np.any(q_sel):
                continue
            r_sel = ref_fids == fid
            dm = d_all[q_sel][:, r_sel].min(dim=1).values.numpy()
            d_same_fam[q_sel] = dm
            ratio_same_fam[q_sel] = dm / max(per_fam_med[fid], 1e-8)

    return {
        "d_nn_global": d_global,
        "ratio_global": d_global / max(d_nn_global_med, 1e-8),
        "d_nn_same_fam": d_same_fam,
        "ratio_same_fam": ratio_same_fam,
        "ratio_vs_ckpt_med_nn": d_global / max(bank["meta"]["ckpt_stored_median_nn"], 1e-8),
        "ratio_vs_sigma_lat": d_global / max(bank["meta"]["ckpt_stored_sigma_lat"], 1e-8),
    }


# ==========================================================================
# STAGE 2: Static B3 Oracle Parameter Substitutions (Requirement 4)
# ==========================================================================


def run_oracle_substitutions(episodes: list[Episode], oracle: np.ndarray, force: bool = False) -> dict:
    out_path = OUT_DIR / "stage2_oracle_subs.json"
    cached = load_cached(out_path, force)
    if cached is not None:
        log("Stage 2: Loaded cached static B3 oracle substitutions.")
        return cached

    t0 = time.time()
    log("=== STAGE 2: Static B3 Oracle Parameter Substitutions (walk-dev 0..19) ===")
    b3_path = REPO_ROOT / "runs" / "precision_diag" / "b3_opt_bm20.json"
    assert b3_path.exists(), f"Missing {b3_path}"
    b3 = json.loads(b3_path.read_text(encoding="utf-8"))
    sources_flat = b3["sources_flat"]  # 40 optimal band_mask programs (2 per episode)
    assert len(sources_flat) == 2 * len(episodes)

    true_progs = [parse(s) for s in sources_flat]
    true_norm = np.stack([p.norm() for p in true_progs], axis=0)  # [40, 3]
    true_phys = np.stack([np.asarray(p.slots, dtype=np.float64) for p in true_progs], axis=0)  # [40, 3]

    # Verify reference gaps
    ref_gaps = []
    for i, ep in enumerate(episodes):
        sc = float(si_snr(run_cascade([sources_flat[2 * i], sources_flat[2 * i + 1]], ep.x), ep.s))
        ref_gaps.append(float(oracle[i] - sc))

    # Factorial substitution specs: which slot indices (0=f0, 1=bw, 2=edge) to replace with true B3 value
    sub_specs = (
        ("unchanged", ()),
        ("replace_f0_only", (0,)),
        ("replace_bw_only", (1,)),
        ("replace_edge_only", (2,)),
        ("replace_bw_and_edge", (1, 2)),
        ("replace_f0_and_bw", (0, 1)),
        ("replace_f0_and_edge", (0, 2)),
        ("all_true_reference", (0, 1, 2)),
    )

    def eval_subs(pred_norm_40: np.ndarray, valid_40: np.ndarray, raw_srcs_40: list[str] | None = None) -> dict:
        out_modes = {}
        for mode_name, replace_idxs in sub_specs:
            ep_gaps = []
            valid_pairs = 0
            for i, ep in enumerate(episodes):
                if mode_name == "unchanged" and raw_srcs_40 is not None:
                    s0, s1 = raw_srcs_40[2 * i], raw_srcs_40[2 * i + 1]
                    if not (valid_40[2 * i] and valid_40[2 * i + 1]):
                        ep_gaps.append(float("nan"))
                        continue
                    try:
                        sc = float(si_snr(run_cascade([s0, s1], ep.x), ep.s))
                        ep_gaps.append(float(oracle[i] - sc))
                        valid_pairs += 1
                    except LiteralExecError:
                        ep_gaps.append(float("nan"))
                    continue

                if not (valid_40[2 * i] and valid_40[2 * i + 1]):
                    ep_gaps.append(float("nan"))
                    continue
                srcs_pair = []
                for node in range(2):
                    idx = 2 * i + node
                    u = np.clip(pred_norm_40[idx].copy(), 0.0, 1.0)
                    for rj in replace_idxs:
                        u[rj] = true_norm[idx, rj]
                    srcs_pair.append(render(Program(BM_FID, denormalize_slots(BM_FID, u))))
                try:
                    sc = float(si_snr(run_cascade(srcs_pair, ep.x), ep.s))
                    ep_gaps.append(float(oracle[i] - sc))
                    valid_pairs += 1
                except LiteralExecError:
                    ep_gaps.append(float("nan"))
            st = dist_stats(ep_gaps)
            st["valid_pair_rate"] = valid_pairs / len(episodes)
            st["per_episode_gaps_db"] = [None if not np.isfinite(g) else float(g) for g in ep_gaps]
            out_modes[mode_name] = st
        return out_modes

    results = {
        "n_episodes": len(episodes),
        "true_b3_reference_gap_db": dist_stats(ref_gaps),
        "true_b3_edge_stats": {
            "frac_at_exact_floor_0.5hz": float(np.mean(true_phys[:, 2] <= 0.5001)),
            "median_edge_hz": float(np.median(true_phys[:, 2])),
            "max_edge_hz": float(np.max(true_phys[:, 2])),
            "median_edge_norm": float(np.median(true_norm[:, 2])),
            "p90_edge_norm": float(np.percentile(true_norm[:, 2], 90)),
        },
        "checkpoints": {},
    }

    for ckpt_tag, ckpt_path in CHECKPOINTS:
        bundle = load_bundle(ckpt_path, device="cpu")
        z_opt = embed_sources(bundle, sources_flat, chunk=20)  # [40, 64]
        with torch.no_grad():
            logits, slots_all = bundle.probes(z_opt)
            pred_fids = logits.argmax(dim=-1).numpy()
            probe_bm_norm = slots_all[:, BM_FID, :3].numpy().astype(np.float64)

        dec_srcs = greedy_decode_chunked(bundle, z_opt, chunk=20)
        dec_norm = np.full((40, 3), np.nan, dtype=np.float64)
        dec_valid_bm = np.zeros(40, dtype=bool)
        dec_valid_any = np.zeros(40, dtype=bool)
        for j, src in enumerate(dec_srcs):
            p = parse_or_none(src)
            if p is not None:
                dec_valid_any[j] = True
                if p.fid == BM_FID:
                    dec_valid_bm[j] = True
                    dec_norm[j] = p.norm()

        probe_valid = np.ones(40, dtype=bool)
        probe_subs = eval_subs(probe_bm_norm, probe_valid, raw_srcs_40=None)
        dec_subs = eval_subs(dec_norm, dec_valid_bm, raw_srcs_40=dec_srcs)

        # Also record slot-level absolute errors for probe & decoder on the 40 B3 optimal programs
        def slot_err_block(u_pred: np.ndarray, mask: np.ndarray) -> dict:
            blk = {}
            for s_idx, s_name in enumerate(("f0", "bw", "edge")):
                err_n = np.abs(u_pred[mask, s_idx] - true_norm[mask, s_idx])
                signed_n = u_pred[mask, s_idx] - true_norm[mask, s_idx]
                phys_pred = np.array([denormalize_slots(BM_FID, np.clip(row, 0.0, 1.0))[s_idx] for row in u_pred[mask]])
                err_hz = np.abs(phys_pred - true_phys[mask, s_idx])
                blk[s_name] = {
                    "abs_err_norm_med": float(np.median(err_n)) if len(err_n) else None,
                    "abs_err_norm_p90": float(np.percentile(err_n, 90)) if len(err_n) else None,
                    "signed_bias_norm_med": float(np.median(signed_n)) if len(signed_n) else None,
                    "abs_err_hz_med": float(np.median(err_hz)) if len(err_hz) else None,
                    "frac_le_0.003": float(np.mean(err_n <= 0.003)) if len(err_n) else 0.0,
                }
            return blk

        results["checkpoints"][ckpt_tag] = {
            "ckpt_sha256_12": sha256_file(ckpt_path)[:12],
            "probe_bm_fam_rate": float(np.mean(pred_fids == BM_FID)),
            "decoder_valid_any_rate": float(np.mean(dec_valid_any)),
            "decoder_valid_bm_rate": float(np.mean(dec_valid_bm)),
            "probe_slot_errors": slot_err_block(probe_bm_norm, probe_valid),
            "decoder_slot_errors": slot_err_block(dec_norm, dec_valid_bm),
            "probe_substitutions": probe_subs,
            "decoder_substitutions": dec_subs,
        }
        log(
            f"Stage 2 [{ckpt_tag}]: "
            f"PROBE unch={probe_subs['unchanged']['median']:+.2f} "
            f"+f0={probe_subs['replace_f0_only']['median']:+.2f} "
            f"+bw={probe_subs['replace_bw_only']['median']:+.2f} "
            f"+edge={probe_subs['replace_edge_only']['median']:+.2f} "
            f"+bw+edge={probe_subs['replace_bw_and_edge']['median']:+.2f} | "
            f"DEC unch={dec_subs['unchanged']['median']:+.2f} "
            f"+f0={dec_subs['replace_f0_only']['median']:+.2f} "
            f"+bw={dec_subs['replace_bw_only']['median']:+.2f} "
            f"+edge={dec_subs['replace_edge_only']['median']:+.2f} "
            f"+bw+edge={dec_subs['replace_bw_and_edge']['median']:+.2f}"
        )
        del bundle
        gc.collect()

    results["wall_seconds"] = time.time() - t0
    save_json(out_path, results)
    return results


# ==========================================================================
# STAGE 3: Local Numerical Perturbation Tests (+-0.001, +-0.003, +-0.01)
# ==========================================================================


def _probe_jacobian_bm(bundle, z0: torch.Tensor) -> np.ndarray:
    """Exact Jacobian J = d(probe_slots_bm)/dz at z0 [64] -> [3, 64] numpy float64."""
    z_var = z0.detach().clone().float().requires_grad_(True)
    _, slots_all = bundle.probes(z_var.unsqueeze(0))
    s_bm = slots_all[0, BM_FID, :3]  # [3]
    rows = []
    for j in range(3):
        g = torch.autograd.grad(s_bm[j], z_var, retain_graph=(j < 2))[0]
        rows.append(g.detach().cpu().numpy().astype(np.float64))
    return np.stack(rows, axis=0)  # [3, 64]


def _summarize_perturbation_outcomes(
    u_base_hat: np.ndarray,      # [N, 3]
    u_plus_hat: np.ndarray,      # [N, 3]
    u_minus_hat: np.ndarray,     # [N, 3]
    valid_base: np.ndarray,      # [N]
    valid_plus: np.ndarray,      # [N]
    valid_minus: np.ndarray,     # [N]
    slot_j: int,
    du_plus_true: np.ndarray,    # [N] actual positive rendered delta (>0)
    du_minus_true: np.ndarray,   # [N] actual negative rendered delta (<0)
    fam_flip_plus: np.ndarray,   # [N] bool
    fam_flip_minus: np.ndarray,  # [N] bool
    extra_step_norms: np.ndarray | None = None,
) -> dict:
    """Measure signed direction accuracy, step-size gain, zero-movement rate, and cross-slot leakage."""
    ok_p = valid_base & valid_plus
    ok_m = valid_base & valid_minus
    ok_pair = valid_base & valid_plus & valid_minus

    # Signed individual moves (+delta and -delta combined)
    d_intended_p = u_plus_hat[ok_p, slot_j] - u_base_hat[ok_p, slot_j]
    d_intended_m = u_minus_hat[ok_m, slot_j] - u_base_hat[ok_m, slot_j]
    t_p = du_plus_true[ok_p]
    t_m = du_minus_true[ok_m]  # negative

    # Sign correctness (strictly moving in right direction, > 1e-7)
    sign_ok_p = d_intended_p > 1e-7
    sign_ok_m = d_intended_m < -1e-7
    sign_ok_all = np.concatenate([sign_ok_p, sign_ok_m]) if (len(sign_ok_p) + len(sign_ok_m)) else np.array([], dtype=bool)
    zero_move_all = np.concatenate([np.abs(d_intended_p) <= 1e-7, np.abs(d_intended_m) <= 1e-7]) if (len(d_intended_p) + len(d_intended_m)) else np.array([], dtype=bool)

    # Gain ratio: actual_move / intended_move (positive when moving in right direction; 1.0 = exact)
    gain_p = d_intended_p / np.maximum(np.abs(t_p), 1e-9)
    gain_m = (-d_intended_m) / np.maximum(np.abs(t_m), 1e-9)
    gain_all = np.concatenate([gain_p, gain_m]) if (len(gain_p) + len(gain_m)) else np.array([], dtype=float)
    abs_step_err = np.concatenate([np.abs(d_intended_p - t_p), np.abs(d_intended_m - t_m)]) if (len(d_intended_p) + len(d_intended_m)) else np.array([], dtype=float)

    # Paired (+delta vs -delta) differential check
    pair_diff = u_plus_hat[ok_pair, slot_j] - u_minus_hat[ok_pair, slot_j]
    pair_true = du_plus_true[ok_pair] - du_minus_true[ok_pair]
    pair_sign_ok = pair_diff > 1e-7
    pair_gain = pair_diff / np.maximum(pair_true, 1e-9)

    # Unintended changes in other slots k != slot_j
    other_cols = [k for k in range(3) if k != slot_j]
    leak_p = np.abs(u_plus_hat[ok_p][:, other_cols] - u_base_hat[ok_p][:, other_cols]).max(axis=1) if np.any(ok_p) else np.array([], dtype=float)
    leak_m = np.abs(u_minus_hat[ok_m][:, other_cols] - u_base_hat[ok_m][:, other_cols]).max(axis=1) if np.any(ok_m) else np.array([], dtype=float)
    leak_all = np.concatenate([leak_p, leak_m]) if (len(leak_p) + len(leak_m)) else np.array([], dtype=float)
    intended_mag = np.concatenate([np.abs(t_p), np.abs(t_m)]) if (len(t_p) + len(t_m)) else np.array([], dtype=float)
    leak_ratio_to_target = leak_all / np.maximum(intended_mag, 1e-9) if len(leak_all) else np.array([], dtype=float)

    res = {
        "n_base": int(len(valid_base)),
        "valid_signed_rate": float((ok_p.sum() + ok_m.sum()) / max(1, 2 * len(valid_base))),
        "valid_pair_rate": float(ok_pair.sum() / max(1, len(valid_base))),
        "family_flip_rate": float((fam_flip_plus.sum() + fam_flip_minus.sum()) / max(1, 2 * len(valid_base))),
        "signed_direction_acc": float(np.mean(sign_ok_all)) if len(sign_ok_all) else 0.0,
        "paired_direction_acc": float(np.mean(pair_sign_ok)) if len(pair_sign_ok) else 0.0,
        "zero_move_rate": float(np.mean(zero_move_all)) if len(zero_move_all) else 0.0,
        "gain_signed_median": float(np.median(gain_all)) if len(gain_all) else None,
        "gain_signed_iqr": [float(np.percentile(gain_all, 25)), float(np.percentile(gain_all, 75))] if len(gain_all) else None,
        "gain_paired_median": float(np.median(pair_gain)) if len(pair_gain) else None,
        "abs_step_err_median": float(np.median(abs_step_err)) if len(abs_step_err) else None,
        "unintended_max_other_slot_median": float(np.median(leak_all)) if len(leak_all) else None,
        "unintended_max_other_slot_p90": float(np.percentile(leak_all, 90)) if len(leak_all) else None,
        "unintended_to_target_ratio_median": float(np.median(leak_ratio_to_target)) if len(leak_ratio_to_target) else None,
    }
    if extra_step_norms is not None and len(extra_step_norms):
        res["latent_step_ratio_to_dnn_median"] = float(np.median(extra_step_norms))
    return res


def run_local_perturbations(
    corpus,
    banks: dict[str, dict],
    n_base_probe: int = 48,
    n_base_dec: int = 16,
    deltas: tuple[float, ...] = (0.001, 0.003, 0.01),
    seed: int = 20261231,
    force: bool = False,
) -> dict:
    out_path = OUT_DIR / "stage3_local_perturbations.json"
    cached = load_cached(out_path, force)
    if cached is not None:
        log("Stage 3: Loaded cached local numerical perturbation results.")
        return cached

    t0 = time.time()
    log(f"=== STAGE 3: Local Numerical Perturbations (deltas={deltas}, N_probe={n_base_probe}, N_dec={n_base_dec}) ===")

    # Select held-out band_mask programs safely inside [0.05, 0.95]^3 so u +- 0.01 stays in bounds
    pool = np.asarray(corpus.heldout_idx)
    fids = np.asarray(corpus.prog_fid)[pool]
    bm_pool = pool[fids == BM_FID]
    bm_slots = np.asarray(corpus.prog_slots_norm[bm_pool, :3], dtype=np.float64)
    interior = np.all((bm_slots >= 0.05) & (bm_slots <= 0.95), axis=1)
    bm_interior_idx = bm_pool[interior]
    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(bm_interior_idx, size=min(n_base_probe, len(bm_interior_idx)), replace=False))

    # Build canonical base programs & exact paired source perturbations
    base_srcs = [bytes(corpus.prog_bytes[i, : int(corpus.prog_len[i])]).decode("ascii") for i in chosen_idx]
    base_progs = [parse(s) for s in base_srcs]
    base_u = np.stack([p.norm() for p in base_progs], axis=0)  # [N, 3]
    N = len(base_srcs)

    # Pre-construct all paired perturbed sources and verify rendered distinctness
    pert_sources: dict[tuple[int, float, int], list[str]] = {}
    pert_du_true: dict[tuple[int, float, int], np.ndarray] = {}
    render_distinct_rates = {}
    for j, sname in enumerate(("f0", "bw", "edge")):
        for d in deltas:
            for sgn in (+1, -1):
                srcs_d, dus = [], []
                n_diff = 0
                for i in range(N):
                    u_new = base_u[i].copy()
                    u_new[j] = float(np.clip(u_new[j] + sgn * d, 0.0, 1.0))
                    p_new = Program(BM_FID, denormalize_slots(BM_FID, u_new))
                    src_new = render(p_new)
                    p_rt = parse(src_new)
                    srcs_d.append(src_new)
                    dus.append(float(p_rt.norm()[j] - base_u[i, j]))
                    if src_new != base_srcs[i]:
                        n_diff += 1
                pert_sources[(j, d, sgn)] = srcs_d
                pert_du_true[(j, d, sgn)] = np.asarray(dus, dtype=np.float64)
            render_distinct_rates[f"{sname}_d{d}"] = float(
                np.mean([
                    (pert_sources[(j, d, +1)][i] != base_srcs[i]) and (pert_sources[(j, d, -1)][i] != base_srcs[i])
                    for i in range(N)
                ])
            )

    log(f"Stage 3: Rendered distinctness across (slot, delta): {render_distinct_rates}")

    results = {
        "family": "band_mask",
        "source_pool": "runs/corpus heldout_idx (interior [0.05, 0.95]^3)",
        "n_base_probe": N,
        "n_base_decoder": min(n_base_dec, N),
        "deltas": list(deltas),
        "render_distinct_rates": render_distinct_rates,
        "checkpoints": {},
    }

    Nd = min(n_base_dec, N)

    for ckpt_tag, ckpt_path in CHECKPOINTS:
        t_c = time.time()
        bundle = load_bundle(ckpt_path, device="cpu")
        bank = banks[ckpt_tag]
        d_nn_bm = bank["meta"]["d_nn_train_per_family"]["band_mask"]["median"]

        # Base latents, base probe & base decoder outputs
        z_base = embed_sources(bundle, base_srcs, chunk=32)  # [N, 64]
        with torch.no_grad():
            lb, sb = bundle.probes(z_base)
            probe_base_fid = lb.argmax(dim=-1).numpy()
            # Rendered probe output (includes render->parse round-trip quantization!)
            probe_base_u = np.stack([
                parse(render(Program(BM_FID, denormalize_slots(BM_FID, np.clip(sb[i, BM_FID, :3].numpy(), 0.0, 1.0))))).norm()
                for i in range(N)
            ], axis=0)
            probe_base_valid = probe_base_fid == BM_FID

        dec_base_srcs = greedy_decode_chunked(bundle, z_base[:Nd], chunk=32)
        dec_base_u = np.full((Nd, 3), np.nan)
        dec_base_valid = np.zeros(Nd, dtype=bool)
        for i, src in enumerate(dec_base_srcs):
            p = parse_or_none(src)
            if p is not None and p.fid == BM_FID:
                dec_base_valid[i] = True
                dec_base_u[i] = p.norm()

        # Precompute exact local probe Jacobians J[i] in R^{3x64} for Test 3B
        jacs = [_probe_jacobian_bm(bundle, z_base[i]) for i in range(N)]
        pinvs = [np.linalg.pinv(J, rcond=1e-6) for J in jacs]  # [64, 3]

        test_3a_probe = {}
        test_3a_decoder = {}
        test_3b_pinv_probe = {}
        test_3b_pinv_decoder = {}
        test_3b_grad1_probe = {}
        test_3b_grad1_decoder = {}

        for j, sname in enumerate(("f0", "bw", "edge")):
            for d in deltas:
                key = f"{sname}_d{d}"

                # --- Test 3A: Encode paired perturbed source programs P(u +- d e_j) ---
                z_p = embed_sources(bundle, pert_sources[(j, d, +1)], chunk=32)
                z_m = embed_sources(bundle, pert_sources[(j, d, -1)], chunk=32)
                dz_ratio = np.concatenate([
                    (z_p - z_base).norm(dim=-1).numpy() / d_nn_bm,
                    (z_m - z_base).norm(dim=-1).numpy() / d_nn_bm,
                ])
                with torch.no_grad():
                    lp, sp = bundle.probes(z_p)
                    lm, sm = bundle.probes(z_m)
                    pf_p, pf_m = lp.argmax(dim=-1).numpy(), lm.argmax(dim=-1).numpy()
                    pu_p = np.stack([parse(render(Program(BM_FID, denormalize_slots(BM_FID, np.clip(sp[i, BM_FID, :3].numpy(), 0.0, 1.0))))).norm() for i in range(N)], axis=0)
                    pu_m = np.stack([parse(render(Program(BM_FID, denormalize_slots(BM_FID, np.clip(sm[i, BM_FID, :3].numpy(), 0.0, 1.0))))).norm() for i in range(N)], axis=0)

                test_3a_probe[key] = _summarize_perturbation_outcomes(
                    probe_base_u, pu_p, pu_m,
                    probe_base_valid, pf_p == BM_FID, pf_m == BM_FID,
                    j, pert_du_true[(j, d, +1)], pert_du_true[(j, d, -1)],
                    pf_p != BM_FID, pf_m != BM_FID,
                    extra_step_norms=dz_ratio,
                )

                # Test 3A Decoder on first Nd programs (batched + and - together)
                both_srcs = greedy_decode_chunked(bundle, torch.cat([z_p[:Nd], z_m[:Nd]], dim=0), chunk=32)
                dp_srcs, dm_srcs = both_srcs[:Nd], both_srcs[Nd:]
                du_p, dv_p, df_p = np.full((Nd, 3), np.nan), np.zeros(Nd, dtype=bool), np.zeros(Nd, dtype=bool)
                du_m, dv_m, df_m = np.full((Nd, 3), np.nan), np.zeros(Nd, dtype=bool), np.zeros(Nd, dtype=bool)
                for i in range(Nd):
                    pp = parse_or_none(dp_srcs[i])
                    if pp is not None:
                        if pp.fid == BM_FID:
                            dv_p[i] = True
                            du_p[i] = pp.norm()
                        else:
                            df_p[i] = True
                    pm = parse_or_none(dm_srcs[i])
                    if pm is not None:
                        if pm.fid == BM_FID:
                            dv_m[i] = True
                            du_m[i] = pm.norm()
                        else:
                            df_m[i] = True

                test_3a_decoder[key] = _summarize_perturbation_outcomes(
                    dec_base_u, du_p, du_m,
                    dec_base_valid, dv_p, dv_m,
                    j, pert_du_true[(j, d, +1)][:Nd], pert_du_true[(j, d, -1)][:Nd],
                    df_p, df_m,
                    extra_step_norms=dz_ratio,
                )

                # --- Test 3B: Latent gradient-directed step z' = z_base + dz ---
                # (i) Decoupled minimum-norm Jacobian step: dz = J^+ (sgn * d * e_j)
                # (ii) Raw 1-slot gradient step: dz = sgn * d * g_j / ||g_j||^2
                for step_kind, target_p_dict, target_d_dict in (
                    ("pinv", test_3b_pinv_probe, test_3b_pinv_decoder),
                    ("grad1", test_3b_grad1_probe, test_3b_grad1_decoder),
                ):
                    dz_arr = np.zeros((N, 64), dtype=np.float32)
                    for i in range(N):
                        if step_kind == "pinv":
                            dz_arr[i] = (pinvs[i][:, j] * d).astype(np.float32)
                        else:
                            gj = jacs[i][j]
                            dz_arr[i] = (gj / max(float(np.dot(gj, gj)), 1e-12) * d).astype(np.float32)
                    dz_t = torch.from_numpy(dz_arr)
                    z_sp = z_base + dz_t
                    z_sm = z_base - dz_t

                    step_ratio = (dz_t.norm(dim=-1).numpy() / d_nn_bm)
                    ood_sp = compute_ood_distances(z_sp, np.full(N, BM_FID), bank)["ratio_same_fam"]
                    ood_sm = compute_ood_distances(z_sm, np.full(N, BM_FID), bank)["ratio_same_fam"]

                    with torch.no_grad():
                        lp2, sp2 = bundle.probes(z_sp)
                        lm2, sm2 = bundle.probes(z_sm)
                        pf_p2, pf_m2 = lp2.argmax(dim=-1).numpy(), lm2.argmax(dim=-1).numpy()
                        pu_p2 = np.stack([parse(render(Program(BM_FID, denormalize_slots(BM_FID, np.clip(sp2[i, BM_FID, :3].numpy(), 0.0, 1.0))))).norm() for i in range(N)], axis=0)
                        pu_m2 = np.stack([parse(render(Program(BM_FID, denormalize_slots(BM_FID, np.clip(sm2[i, BM_FID, :3].numpy(), 0.0, 1.0))))).norm() for i in range(N)], axis=0)

                    res_p = _summarize_perturbation_outcomes(
                        probe_base_u, pu_p2, pu_m2,
                        probe_base_valid, pf_p2 == BM_FID, pf_m2 == BM_FID,
                        j, np.full(N, +d), np.full(N, -d),
                        pf_p2 != BM_FID, pf_m2 != BM_FID,
                        extra_step_norms=step_ratio,
                    )
                    res_p["ood_same_fam_ratio_median"] = float(np.median(np.concatenate([ood_sp, ood_sm])))
                    target_p_dict[key] = res_p

                    # Decoder on first Nd programs (only run grad1 decoder on f0 to keep CPU budget lean, pinv on all 3 slots)
                    if step_kind == "pinv" or j == 0:
                        both2_srcs = greedy_decode_chunked(bundle, torch.cat([z_sp[:Nd], z_sm[:Nd]], dim=0), chunk=32)
                        dp2_srcs, dm2_srcs = both2_srcs[:Nd], both2_srcs[Nd:]
                        du_p2, dv_p2, df_p2 = np.full((Nd, 3), np.nan), np.zeros(Nd, dtype=bool), np.zeros(Nd, dtype=bool)
                        du_m2, dv_m2, df_m2 = np.full((Nd, 3), np.nan), np.zeros(Nd, dtype=bool), np.zeros(Nd, dtype=bool)
                        for i in range(Nd):
                            pp = parse_or_none(dp2_srcs[i])
                            if pp is not None:
                                if pp.fid == BM_FID:
                                    dv_p2[i] = True
                                    du_p2[i] = pp.norm()
                                else:
                                    df_p2[i] = True
                            pm = parse_or_none(dm2_srcs[i])
                            if pm is not None:
                                if pm.fid == BM_FID:
                                    dv_m2[i] = True
                                    du_m2[i] = pm.norm()
                                else:
                                    df_m2[i] = True
                        res_d = _summarize_perturbation_outcomes(
                            dec_base_u, du_p2, du_m2,
                            dec_base_valid, dv_p2, dv_m2,
                            j, np.full(Nd, +d), np.full(Nd, -d),
                            df_p2, df_m2,
                            extra_step_norms=step_ratio[:Nd],
                        )
                        res_d["ood_same_fam_ratio_median"] = float(np.median(np.concatenate([ood_sp[:Nd], ood_sm[:Nd]])))
                        target_d_dict[key] = res_d

        results["checkpoints"][ckpt_tag] = {
            "ckpt_sha256_12": sha256_file(ckpt_path)[:12],
            "wall_seconds": time.time() - t_c,
            "test_3a_source_roundtrip_probe": test_3a_probe,
            "test_3a_source_roundtrip_decoder": test_3a_decoder,
            "test_3b_latent_pinv_probe": test_3b_pinv_probe,
            "test_3b_latent_pinv_decoder": test_3b_pinv_decoder,
            "test_3b_latent_grad1_probe": test_3b_grad1_probe,
            "test_3b_latent_grad1_decoder": test_3b_grad1_decoder,
        }
        log(
            f"Stage 3 [{ckpt_tag}] done ({time.time() - t_c:.1f}s) | f0_d0.003: "
            f"3A_probe(dir={test_3a_probe['f0_d0.003']['signed_direction_acc']:.2f}, gain={test_3a_probe['f0_d0.003']['gain_signed_median']:.2f}, leak={test_3a_probe['f0_d0.003']['unintended_max_other_slot_median']:.4f}) | "
            f"3A_dec(dir={test_3a_decoder['f0_d0.003']['signed_direction_acc']:.2f}, gain={test_3a_decoder['f0_d0.003']['gain_signed_median']:.2f}, zero={test_3a_decoder['f0_d0.003']['zero_move_rate']:.2f}) | "
            f"3B_pinv_probe(dir={test_3b_pinv_probe['f0_d0.003']['signed_direction_acc']:.2f}, gain={test_3b_pinv_probe['f0_d0.003']['gain_signed_median']:.2f}, leak={test_3b_pinv_probe['f0_d0.003']['unintended_max_other_slot_median']:.5f}) | "
            f"3B_pinv_dec(dir={test_3b_pinv_decoder['f0_d0.003']['signed_direction_acc']:.2f}, gain={test_3b_pinv_decoder['f0_d0.003']['gain_signed_median']:.2f}, zero={test_3b_pinv_decoder['f0_d0.003']['zero_move_rate']:.2f})"
        )
        del bundle
        gc.collect()

    results["wall_seconds"] = time.time() - t0
    save_json(out_path, results)
    return results


# ==========================================================================
# STAGE 4: Matched Closed-Loop Two-Node Walks (Requirements 1 & 2)
# ==========================================================================


def run_instrumented_walk_arm(
    bundle,
    ckpt_tag: str,
    bank: dict,
    episodes: list[Episode],
    oracle: np.ndarray,
    arm_name: str,
    fixed_families: tuple[int, int] | None,
    init_mode: str,
    warmup_steps: int,
    steps: int,
    lr: float,
    cosine_decay_from: int,
    verify_steps: tuple[int, ...],
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Matched Arm 3/4/5 closed-loop walk recording full trajectories of:
      1. diff_exec_gap_db       (model used for gradients: soft-mix during warmup, hard after)
      2. probe_rendered_gap_db  (literal execution of rendered probe program)
      3. text_decoded_gap_db    (literal execution of greedy TextDecoder program)
      4. ood_ratio_global / ood_ratio_same_fam (1-NN distance / training 1-NN spacing)
    """
    t0 = time.time()
    b = len(episodes)
    n_nodes = 2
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
    v_steps_list = list(verify_steps)
    v_set = set(v_steps_list)

    # Trajectory containers indexed by verify_step -> list across (seed, episode)
    traj_diff = {st: [] for st in v_steps_list}
    traj_diff_hard = {st: [] for st in v_steps_list}
    traj_probe_lit = {st: [] for st in v_steps_list}
    traj_dec_lit = {st: [] for st in v_steps_list}
    traj_dec_valid = {st: [] for st in v_steps_list}
    traj_fam_agree = {st: [] for st in v_steps_list}
    traj_slot_mae = {st: [] for st in v_steps_list}
    traj_ood_global_max = {st: [] for st in v_steps_list}
    traj_ood_same_fam_max = {st: [] for st in v_steps_list}
    traj_ood_global_mean = {st: [] for st in v_steps_list}
    traj_z_drift_ratio = {st: [] for st in v_steps_list}

    # Best-across-walk & final-step summaries (60 walks = 20 eps x 3 seeds)
    best_diff_all, best_probe_all, best_dec_all = [], [], []
    final_diff_all, final_probe_all, final_dec_all = [], [], []
    best_diff_step_all, best_probe_step_all, best_dec_step_all = [], [], []
    per_ep_best_diff = np.full(b, np.inf)
    per_ep_best_probe = np.full(b, np.inf)
    per_ep_best_dec = np.full(b, np.inf)
    per_ep_seed_records = []  # paired per-(episode, seed) details
    labels_dec = []
    labels_probe = []
    divisions_probe = []
    divisions_dec = []
    flips_w_all, flips_h_all = [], []
    grad_n1_all, grad_n2_all = [], []

    for seed in seeds:
        if init_mode == "neutral_jitter":
            z_init = neutral_z(bundle, n_nodes, b, jitter=bundle.sigma_lat or 0.1, seed=seed)
        elif init_mode == "random":
            z_init = random_program_z(bundle, n_nodes, b, seed=seed)
        elif init_mode == "on_family_broad":
            assert fixed_families is not None
            srcs_init = _on_family_broad_sources(fixed_families, b, seed=seed)
            z_init = embed_sources(bundle, srcs_init, chunk=32).view(b, n_nodes, -1).contiguous()
        else:
            raise ValueError(init_mode)

        z = z_init.detach().clone().requires_grad_(True)
        z_init_det = z_init.detach().clone()
        opt = torch.optim.Adam([z], lr=lr)

        best_diff_snr = np.full(b, -np.inf)
        best_diff_post_snr = np.full(b, -np.inf)
        best_probe_snr = np.full(b, -np.inf)
        best_dec_snr = np.full(b, -np.inf)
        best_diff_st = np.zeros(b, dtype=int)
        best_probe_st = np.zeros(b, dtype=int)
        best_dec_st = np.zeros(b, dtype=int)
        best_z_by_diff = z_init_det.clone()
        best_z_post_warmup = z_init_det.clone()
        best_probe_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        best_dec_srcs: list[tuple[str, ...]] = [() for _ in range(b)]
        final_diff_gap = np.full(b, np.nan)
        final_probe_gap = np.full(b, np.nan)
        final_dec_gap = np.full(b, np.nan)
        final_ood_max = np.full(b, np.nan)
        final_fams_probe = np.zeros((b, n_nodes), dtype=int)
        diverged = np.zeros(b, dtype=bool)
        verif_dec_valid_any = np.zeros(b, dtype=bool)
        prev_fams = None
        flips_w = np.zeros(b, dtype=int)
        flips_h = np.zeros(b, dtype=int)
        gn_trace = []

        def _eval_snapshot(z_snap: torch.Tensor, step_idx: int, cur_tau: float | None, record_traj: bool = True) -> None:
            with torch.no_grad():
                # 1. Exact differentiable forward pass at this z_snap (both active cur_tau and hard-argmax)
                y_active = x
                y_hard = x
                p_fids_nodes = []
                p_slots_nodes = []
                for node in range(n_nodes):
                    logits, slots_norm = bundle.probes(z_snap[:, node, :])
                    if fixed_families is not None:
                        fid = fixed_families[node]
                        ns = FAMILIES[fid].n_slots
                        phys = denorm_torch(fid, slots_norm[:, fid, :ns].double())
                        g_act = response_diff(fid, phys, f, soft=True)
                        g_h = g_act
                        fid_t = torch.full((b,), fid, dtype=torch.long)
                    else:
                        phys = denorm_all_families(slots_norm.double())
                        g_all = response_all_families(phys, f, GRAMMAR, soft=True)
                        fid_t = logits.argmax(dim=-1)
                        idx_g = fid_t.view(-1, 1, 1).expand(-1, 1, g_all.shape[-1])
                        g_h = torch.gather(g_all, 1, idx_g).squeeze(1)
                        if cur_tau is not None:
                            w = torch.softmax(logits.double() / cur_tau, dim=-1)
                            g_act = (w.unsqueeze(-1) * g_all).sum(dim=1)
                        else:
                            g_act = g_h
                    y_active = apply_response(y_active, g_act, y_active.shape[-1])
                    y_hard = apply_response(y_hard, g_h, y_hard.shape[-1])
                    p_fids_nodes.append(fid_t.numpy())
                    p_slots_nodes.append(slots_norm.numpy())

                snr_act = si_snr_torch(y_active, s).numpy()
                snr_hard = si_snr_torch(y_hard, s).numpy()

                # 2. OOD distance to training reference bank
                z_flat = z_snap.reshape(b * n_nodes, -1)
                fids_flat = np.stack(p_fids_nodes, axis=1).reshape(-1)
                ood = compute_ood_distances(z_flat, fids_flat, bank)
                ood_g = ood["ratio_global"].reshape(b, n_nodes)
                ood_sf = ood["ratio_same_fam"].reshape(b, n_nodes)
                drift_ratio = (z_snap - z_init_det).norm(dim=-1).max(dim=-1).values.numpy() / max(bundle.median_inter or 1.0, 1e-8)

                # 3. Greedy text decoder (KV-cached)
                dec_srcs_flat = greedy_decode_chunked(bundle, z_flat, chunk=40)

            for i, ep in enumerate(episodes):
                d_gap = float(oracle[i] - snr_act[i])
                dh_gap = float(oracle[i] - snr_hard[i])

                # Probe-rendered literal execution
                p_srcs = []
                for node in range(n_nodes):
                    pfid = int(p_fids_nodes[node][i])
                    ps_norm = p_slots_nodes[node][i, pfid, : FAMILIES[pfid].n_slots]
                    p_srcs.append(render(Program(pfid, denormalize_slots(pfid, ps_norm))))
                try:
                    sc_p = float(si_snr(run_cascade(p_srcs, ep.x), ep.s))
                    p_gap = float(oracle[i] - sc_p)
                    if sc_p > best_probe_snr[i]:
                        best_probe_snr[i] = sc_p
                        best_probe_st[i] = step_idx
                        best_probe_srcs[i] = tuple(p_srcs)
                except LiteralExecError:
                    p_gap = float("nan")

                # Text-decoded literal execution
                d_srcs, d_ok = [], True
                n_agree_i = 0
                maes_i = []
                for node in range(n_nodes):
                    src = dec_srcs_flat[i * n_nodes + node]
                    prog = parse_or_none(src)
                    if prog is None:
                        d_ok = False
                        d_srcs.append("")
                    else:
                        d_srcs.append(src)
                        pfid_raw = int(p_fids_nodes[node][i])
                        if prog.fid == pfid_raw:
                            n_agree_i += 1
                            p_sn = p_slots_nodes[node][i, prog.fid, : prog.family.n_slots]
                            maes_i.append(float(np.mean(np.abs(prog.norm() - p_sn))))

                if d_ok:
                    try:
                        sc_d = float(si_snr(run_cascade(d_srcs, ep.x), ep.s))
                        dec_gap = float(oracle[i] - sc_d)
                        verif_dec_valid_any[i] = True
                        if sc_d > best_dec_snr[i]:
                            best_dec_snr[i] = sc_d
                            best_dec_st[i] = step_idx
                            best_dec_srcs[i] = tuple(d_srcs)
                    except LiteralExecError:
                        d_ok = False
                        dec_gap = float("nan")
                else:
                    dec_gap = float("nan")

                if record_traj:
                    traj_diff[step_idx].append(d_gap)
                    traj_diff_hard[step_idx].append(dh_gap)
                    traj_probe_lit[step_idx].append(p_gap)
                    traj_dec_lit[step_idx].append(dec_gap)
                    traj_dec_valid[step_idx].append(1.0 if d_ok else 0.0)
                    traj_fam_agree[step_idx].append(n_agree_i / n_nodes)
                    if maes_i:
                        traj_slot_mae[step_idx].append(float(np.mean(maes_i)))
                    traj_ood_global_max[step_idx].append(float(np.max(ood_g[i])))
                    traj_ood_same_fam_max[step_idx].append(float(np.max(ood_sf[i])))
                    traj_ood_global_mean[step_idx].append(float(np.mean(ood_g[i])))
                    traj_z_drift_ratio[step_idx].append(float(drift_ratio[i]))

                if step_idx == steps - 1:
                    final_diff_gap[i] = d_gap
                    final_probe_gap[i] = p_gap
                    final_dec_gap[i] = dec_gap
                    final_ood_max[i] = float(np.max(ood_g[i]))
                    final_fams_probe[i] = [int(p_fids_nodes[node][i]) for node in range(n_nodes)]

        # Step 0 pre-update snapshot
        tau0 = _tau_at(0, proto) if (fixed_families is None and proto.warmup_steps > 0) else None
        if 0 in v_set:
            _eval_snapshot(z.detach(), 0, tau0, record_traj=True)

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
            gn_trace.append(z.grad.detach().norm(dim=-1).numpy())

            sd_np = snr_d.detach().numpy()
            for i in range(b):
                if sd_np[i] > best_diff_snr[i]:
                    best_diff_snr[i] = sd_np[i]
                    best_diff_st[i] = step
                    best_z_by_diff[i] = z.detach()[i]
                if step >= proto.warmup_steps and sd_np[i] > best_diff_post_snr[i]:
                    best_diff_post_snr[i] = sd_np[i]
                    best_z_post_warmup[i] = z.detach()[i]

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
                next_tau = _tau_at(step, proto) if (fixed_families is None and step < proto.warmup_steps) else None
                _eval_snapshot(z.detach(), step, next_tau, record_traj=True)

        # Also evaluate best-by-diff snapshot (and post-warmup best when warmup > 0)
        _eval_snapshot(best_z_by_diff, -1, None, record_traj=False)
        if proto.warmup_steps > 0:
            _eval_snapshot(best_z_post_warmup, -2, None, record_traj=False)

        gn_arr = np.stack(gn_trace, axis=0)
        grad_n1_all.append(float(np.median(gn_arr[:, :, 0])))
        grad_n2_all.append(float(np.median(gn_arr[:, :, 1])))
        flips_w_all.extend(flips_w.tolist())
        flips_h_all.extend(flips_h.tolist())

        for i, ep in enumerate(episodes):
            dg = float(oracle[i] - best_diff_snr[i]) if np.isfinite(best_diff_snr[i]) else float("nan")
            pg = float(oracle[i] - best_probe_snr[i]) if np.isfinite(best_probe_snr[i]) else float("nan")
            lg = float(oracle[i] - best_dec_snr[i]) if np.isfinite(best_dec_snr[i]) else float("nan")
            best_diff_all.append(dg)
            best_probe_all.append(pg)
            best_dec_all.append(lg)
            final_diff_all.append(float(final_diff_gap[i]))
            final_probe_all.append(float(final_probe_gap[i]))
            final_dec_all.append(float(final_dec_gap[i]))
            best_diff_step_all.append(int(best_diff_st[i]))
            best_probe_step_all.append(int(best_probe_st[i]))
            best_dec_step_all.append(int(best_dec_st[i]))
            if np.isfinite(dg):
                per_ep_best_diff[i] = min(per_ep_best_diff[i], dg)
            if np.isfinite(pg):
                per_ep_best_probe[i] = min(per_ep_best_probe[i], pg)
            if np.isfinite(lg):
                per_ep_best_dec[i] = min(per_ep_best_dec[i], lg)

            for lbl_list, gap_v, valid_flag in ((labels_dec, lg, verif_dec_valid_any[i]), (labels_probe, pg, np.isfinite(pg))):
                if diverged[i]:
                    lbl_list.append("diverged")
                elif not valid_flag or not np.isfinite(gap_v):
                    lbl_list.append("decode_invalid")
                elif gap_v <= WALK.gap_ok_db:
                    lbl_list.append("converged_ok")
                elif gap_v <= WALK.gap_partial_db:
                    lbl_list.append("converged_partial")
                else:
                    lbl_list.append("stalled")

            if len(best_probe_srcs[i]) == 2:
                divisions_probe.append(score_division(best_probe_srcs[i], ep))
            if len(best_dec_srcs[i]) == 2:
                divisions_dec.append(score_division(best_dec_srcs[i], ep))

            per_ep_seed_records.append({
                "episode_seed": int(ep.seed),
                "walk_seed": int(seed),
                "oracle_db": float(oracle[i]),
                "best_diff_gap_db": None if not np.isfinite(dg) else dg,
                "best_probe_gap_db": None if not np.isfinite(pg) else pg,
                "best_dec_gap_db": None if not np.isfinite(lg) else lg,
                "final_diff_gap_db": None if not np.isfinite(final_diff_gap[i]) else float(final_diff_gap[i]),
                "final_probe_gap_db": None if not np.isfinite(final_probe_gap[i]) else float(final_probe_gap[i]),
                "final_dec_gap_db": None if not np.isfinite(final_dec_gap[i]) else float(final_dec_gap[i]),
                "final_ood_global_max": None if not np.isfinite(final_ood_max[i]) else float(final_ood_max[i]),
                "final_families_probe": [FAMILIES[int(fid)].name for fid in final_fams_probe[i]],
                "diverged": bool(diverged[i]),
            })

    # Summarize trajectory by step
    trajectory = []
    for st in v_steps_list:
        d_arr = np.asarray(traj_diff[st], dtype=float)
        p_arr = np.asarray(traj_probe_lit[st], dtype=float)
        l_arr = np.asarray(traj_dec_lit[st], dtype=float)
        # Paired divergence gaps at this exact step
        probe_minus_diff = p_arr - d_arr
        dec_minus_probe = l_arr - p_arr
        trajectory.append({
            "step": int(st),
            "diff_exec_gap_db": dist_stats(d_arr),
            "diff_hard_gap_db": dist_stats(traj_diff_hard[st]),
            "probe_rendered_gap_db": dist_stats(p_arr),
            "text_decoded_gap_db": dist_stats(l_arr),
            "probe_minus_diff_db": num_stats(probe_minus_diff),
            "dec_minus_probe_db": num_stats(dec_minus_probe),
            "decode_valid_rate": float(np.mean(traj_dec_valid[st])),
            "probe_vs_dec_fam_agree_rate": float(np.mean(traj_fam_agree[st])),
            "probe_vs_dec_slot_mae_median": float(np.median(traj_slot_mae[st])) if traj_slot_mae[st] else None,
            "ood_global_max": num_stats(traj_ood_global_max[st]),
            "ood_same_fam_max": num_stats(traj_ood_same_fam_max[st]),
            "ood_global_mean": num_stats(traj_ood_global_mean[st]),
            "z_drift_over_med_inter": num_stats(traj_z_drift_ratio[st]),
        })

    # Per-episode paired summary (median & best over 3 seeds)
    per_episode_summary = []
    for i, ep in enumerate(episodes):
        ep_recs = [r for r in per_ep_seed_records if r["episode_seed"] == int(ep.seed)]
        p_vals = [r["best_probe_gap_db"] for r in ep_recs if r["best_probe_gap_db"] is not None]
        d_vals = [r["best_dec_gap_db"] for r in ep_recs if r["best_dec_gap_db"] is not None]
        df_vals = [r["best_diff_gap_db"] for r in ep_recs if r["best_diff_gap_db"] is not None]
        fp_vals = [r["final_probe_gap_db"] for r in ep_recs if r["final_probe_gap_db"] is not None]
        fd_vals = [r["final_dec_gap_db"] for r in ep_recs if r["final_dec_gap_db"] is not None]
        ood_vals = [r["final_ood_global_max"] for r in ep_recs if r["final_ood_global_max"] is not None]
        per_episode_summary.append({
            "episode_seed": int(ep.seed),
            "oracle_db": float(oracle[i]),
            "best_diff_med": float(np.median(df_vals)) if df_vals else None,
            "best_probe_med": float(np.median(p_vals)) if p_vals else None,
            "best_probe_min": float(np.min(p_vals)) if p_vals else None,
            "best_dec_med": float(np.median(d_vals)) if d_vals else None,
            "best_dec_min": float(np.min(d_vals)) if d_vals else None,
            "final_probe_med": float(np.median(fp_vals)) if fp_vals else None,
            "final_dec_med": float(np.median(fd_vals)) if fd_vals else None,
            "final_ood_global_max_med": float(np.median(ood_vals)) if ood_vals else None,
            "final_families_seed0": ep_recs[0]["final_families_probe"],
        })

    def summarize_div(divs: list[dict]) -> dict:
        v = [d for d in divs if d.get("valid")]
        if not v:
            return {"n_scored": 0}
        return {
            "n_scored": len(v),
            "frac_both_reject_carrier_20db": float(np.mean([d["both_reject_carrier_20db"] for d in v])),
            "frac_both_pass_signal": float(np.mean([d["both_pass_signal"] for d in v])),
            "frac_near_identical_doubling": float(np.mean([d["near_identical_doubling"] for d in v])),
            "top_family_pairs": dict(Counter(d["family_pair_unordered"] for d in v).most_common(6)),
        }

    wall = time.time() - t0
    return {
        "arm": arm_name,
        "checkpoint_tag": ckpt_tag,
        "fixed_families": [FAMILIES[f].name for f in fixed_families] if fixed_families else None,
        "init_mode": init_mode,
        "warmup_steps": proto.warmup_steps,
        "steps": steps,
        "lr": lr,
        "seeds": list(seeds),
        "n_episodes": b,
        "verify_steps": v_steps_list,
        "wall_seconds": wall,
        "best_diff_gap_db": dist_stats(best_diff_all),
        "best_probe_rendered_gap_db": dist_stats(best_probe_all),
        "best_text_decoded_gap_db": dist_stats(best_dec_all),
        "final_diff_gap_db": dist_stats(final_diff_all),
        "final_probe_rendered_gap_db": dist_stats(final_probe_all),
        "final_text_decoded_gap_db": dist_stats(final_dec_all),
        "per_episode_best_diff_gap_db": dist_stats(per_ep_best_diff),
        "per_episode_best_probe_gap_db": dist_stats(per_ep_best_probe),
        "per_episode_best_dec_gap_db": dist_stats(per_ep_best_dec),
        "label_census_probe": dict(Counter(labels_probe).most_common()),
        "label_census_decoder": dict(Counter(labels_dec).most_common()),
        "median_grad_norm_node1": float(np.median(grad_n1_all)),
        "median_grad_norm_node2": float(np.median(grad_n2_all)),
        "flips_warmup_mean": float(np.mean(flips_w_all)),
        "flips_hard_mean": float(np.mean(flips_h_all)),
        "division_probe": summarize_div(divisions_probe),
        "division_decoder": summarize_div(divisions_dec),
        "trajectory": trajectory,
        "per_episode_summary": per_episode_summary,
        "per_episode_seed_records": per_ep_seed_records,
    }


def run_all_walks(
    episodes: list[Episode],
    oracle: np.ndarray,
    banks: dict[str, dict],
    force: bool = False,
) -> dict:
    log("=== STAGE 4: Matched Arm 3/4/5 Closed-Loop Two-Node Walks (20 walk-dev eps x 3 seeds) ===")
    bm = FAMILY_BY_NAME["band_mask"].fid
    arm_configs = (
        (
            "arm3_fixed_bm_lr0.03",
            dict(fixed_families=(bm, bm), init_mode="on_family_broad", warmup_steps=0, steps=400, lr=0.03,
                 cosine_decay_from=200, verify_steps=(0, 20, 60, 120, 200, 300, 399), seeds=(0, 1, 2)),
        ),
        (
            "arm3_fixed_bm_lr0.01",
            dict(fixed_families=(bm, bm), init_mode="on_family_broad", warmup_steps=0, steps=400, lr=0.01,
                 cosine_decay_from=200, verify_steps=(0, 20, 60, 120, 200, 300, 399), seeds=(0, 1, 2)),
        ),
        (
            "arm4_switch_warmup_neutral_jitter",
            dict(fixed_families=None, init_mode="neutral_jitter", warmup_steps=60, steps=400, lr=0.03,
                 cosine_decay_from=200, verify_steps=(0, 20, 59, 60, 120, 200, 300, 399), seeds=(0, 1, 2)),
        ),
        (
            "arm5_switch_hard_random",
            dict(fixed_families=None, init_mode="random", warmup_steps=0, steps=400, lr=0.03,
                 cosine_decay_from=200, verify_steps=(0, 20, 60, 120, 200, 300, 399), seeds=(0, 1, 2)),
        ),
    )

    all_res: dict[str, dict] = {}
    for ckpt_tag, ckpt_path in CHECKPOINTS:
        all_res[ckpt_tag] = {}
        bundle = None
        for arm_name, kw in arm_configs:
            cache_p = OUT_DIR / f"walk_{ckpt_tag}_{arm_name}.json"
            cached = load_cached(cache_p, force)
            if cached is not None:
                res = cached
                log(
                    f"Stage 4 [{ckpt_tag} | {arm_name}] (cached): "
                    f"best diff={res['best_diff_gap_db']['median']:+.2f} probe={res['best_probe_rendered_gap_db']['median']:+.2f} "
                    f"dec={res['best_text_decoded_gap_db']['median']:+.2f} | "
                    f"final probe={res['final_probe_rendered_gap_db']['median']:+.2f} dec={res['final_text_decoded_gap_db']['median']:+.2f} "
                    f"ood399={res['trajectory'][-1]['ood_global_max']['median']:.2f}x"
                )
            else:
                if bundle is None:
                    bundle = load_bundle(ckpt_path, device="cpu")
                log(f"Stage 4 [{ckpt_tag} | {arm_name}]: Running 20 eps x 3 seeds x 400 steps...")
                res = run_instrumented_walk_arm(
                    bundle, ckpt_tag, banks[ckpt_tag], episodes, oracle, arm_name, **kw
                )
                save_json(cache_p, res)
                log(
                    f"Stage 4 [{ckpt_tag} | {arm_name}] DONE ({res['wall_seconds']:.1f}s): "
                    f"best diff={res['best_diff_gap_db']['median']:+.2f} probe={res['best_probe_rendered_gap_db']['median']:+.2f} "
                    f"dec={res['best_text_decoded_gap_db']['median']:+.2f} (<=3dB: p={res['best_probe_rendered_gap_db']['frac_le_3db']*100:.0f}%, d={res['best_text_decoded_gap_db']['frac_le_3db']*100:.0f}%) | "
                    f"final probe={res['final_probe_rendered_gap_db']['median']:+.2f} dec={res['final_text_decoded_gap_db']['median']:+.2f} "
                    f"ood399={res['trajectory'][-1]['ood_global_max']['median']:.2f}x valid399={res['trajectory'][-1]['decode_valid_rate']*100:.0f}%"
                )
            all_res[ckpt_tag][arm_name] = res
        if bundle is not None:
            del bundle
            gc.collect()

    save_json(OUT_DIR / "stage4_walks_all.json", all_res)
    return all_res


# ==========================================================================
# STAGE 5: Trajectory & Diagnostic Plots
# ==========================================================================


def generate_plots(oracle_subs: dict, local_pert: dict, walks: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    ckpt_order = ["ae_main_10k", "arm1_mse_w40_final", "arm2_sl1_w5_final"]
    ckpt_labels = {
        "ae_main_10k": "ae_main_10k (baseline)",
        "arm1_mse_w40_final": "arm1_mse_w40 (40x MSE)",
        "arm2_sl1_w5_final": "arm2_sl1_w5 (5x SL1)",
    }
    colors = {
        "diff": "#1f77b4",
        "probe": "#2ca02c",
        "dec": "#d62728",
        "ood": "#9467bd",
    }

    # --- Figure 1: Trajectory curves across Arms 3 (lr=0.01), 4 (warmup switch), 5 (hard random) ---
    arm_rows = [
        ("arm3_fixed_bm_lr0.01", "Arm 3: Fixed band_mask (lr=0.01)"),
        ("arm3_fixed_bm_lr0.03", "Arm 3: Fixed band_mask (lr=0.03)"),
        ("arm4_switch_warmup_neutral_jitter", "Arm 4: Free Switch + Warmup (neutral+jitter)"),
        ("arm5_switch_hard_random", "Arm 5: Free Switch Hard (random init)"),
    ]
    fig, axes = plt.subplots(len(arm_rows), 3, figsize=(15.5, 13.5), sharex=True)
    for r, (arm_key, arm_title) in enumerate(arm_rows):
        for c, ck in enumerate(ckpt_order):
            ax = axes[r, c]
            tr = walks[ck][arm_key]["trajectory"]
            xs = [t["step"] for t in tr]
            y_diff = [t["diff_exec_gap_db"]["median"] for t in tr]
            y_probe = [t["probe_rendered_gap_db"]["median"] for t in tr]
            y_dec = [t["text_decoded_gap_db"]["median"] for t in tr]
            p25_p = [t["probe_rendered_gap_db"]["p25"] for t in tr]
            p75_p = [t["probe_rendered_gap_db"]["p75"] for t in tr]
            ood_m = [t["ood_global_max"]["median"] for t in tr]

            ax.plot(xs, y_diff, "-o", ms=3.5, lw=1.8, color=colors["diff"], label="DiffExec predicted")
            ax.plot(xs, y_probe, "--s", ms=3.5, lw=1.8, color=colors["probe"], label="Probe-rendered literal")
            ax.fill_between(xs, p25_p, p75_p, color=colors["probe"], alpha=0.12)
            ax.plot(xs, y_dec, "-^", ms=4.0, lw=1.8, color=colors["dec"], label="TextDecoder literal")
            ax.axhline(3.0, color="#666666", ls=":", lw=1.0, label="3 dB gate")
            ax.axhline(-0.83, color="#111111", ls="-.", lw=0.9, alpha=0.7, label="Direct Adam oracle (-0.83 dB)")
            if arm_key == "arm4_switch_warmup_neutral_jitter":
                ax.axvline(60, color="#888888", ls="--", lw=0.9, alpha=0.7)

            ax.set_ylim(-5, 65)
            ax.grid(True, alpha=0.25)
            if r == 0:
                ax.set_title(ckpt_labels[ck], fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{arm_title}\nSI-SNR Gap vs Oracle (dB)", fontsize=8.5)
            if r == len(arm_rows) - 1:
                ax.set_xlabel("Optimization Step", fontsize=9)

            # Secondary axis for OOD distance ratio
            ax2 = ax.twinx()
            ax2.plot(xs, ood_m, ":d", ms=3.0, lw=1.3, color=colors["ood"], alpha=0.85, label="OOD d_nn / d_nn_train")
            ax2.set_ylim(0, max(12.0, max(ood_m) * 1.15))
            if c == 2:
                ax2.set_ylabel("OOD max d_nn / d_nn_train", color=colors["ood"], fontsize=8.5)
            ax2.tick_params(axis="y", labelcolor=colors["ood"], labelsize=8)

            if r == 0 and c == 0:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8, framealpha=0.88)

    fig.suptitle("Closed-Loop Two-Node Latent Walks: Predicted vs Probe-Rendered vs Text-Decoded Gap & OOD Drift", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    p1 = FIG_DIR / "closed_loop_trajectories.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(str(p1.relative_to(REPO_ROOT)))

    # --- Figure 2: Paired Per-Episode Best Probe vs Decoder Gaps & OOD Divergence ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Per-episode Arm 3 (lr=0.01) best probe vs best decoder across checkpoints
    ax = axes[0]
    eps_x = np.arange(20)
    for ck, col, mk in (
        ("ae_main_10k", "#7f7f7f", "o"),
        ("arm1_mse_w40_final", "#1f77b4", "s"),
        ("arm2_sl1_w5_final", "#2ca02c", "^"),
    ):
        ep_s = walks[ck]["arm3_fixed_bm_lr0.01"]["per_episode_summary"]
        y_p = [e["best_probe_med"] for e in ep_s]
        y_d = [e["best_dec_med"] for e in ep_s]
        ax.plot(eps_x, y_p, f"-{mk}", ms=4.5, lw=1.4, color=col, label=f"{ck} (probe)")
        ax.plot(eps_x, y_d, f":{mk}", ms=3.5, lw=1.1, color=col, alpha=0.65, label=f"{ck} (dec)")
    ax.axhline(3.0, color="#444444", ls="--", lw=1.0)
    ax.set_xlabel("walk-dev Episode Seed (0..19)")
    ax.set_ylabel("Median Best Gap over 3 Seeds (dB)")
    ax.set_title("Arm 3 (fixed bm, lr=0.01): Per-Episode Probe vs Decoder")
    ax.set_ylim(-3, 55)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2, loc="upper right")

    # Panel B: Per-episode Arm 4 (switch_warmup) best probe vs decoder
    ax = axes[1]
    for ck, col, mk in (
        ("ae_main_10k", "#7f7f7f", "o"),
        ("arm1_mse_w40_final", "#1f77b4", "s"),
        ("arm2_sl1_w5_final", "#2ca02c", "^"),
    ):
        ep_s = walks[ck]["arm4_switch_warmup_neutral_jitter"]["per_episode_summary"]
        y_p = [e["best_probe_med"] for e in ep_s]
        y_d = [e["best_dec_med"] for e in ep_s]
        ax.plot(eps_x, y_p, f"-{mk}", ms=4.5, lw=1.4, color=col, label=f"{ck} (probe)")
        ax.plot(eps_x, y_d, f":{mk}", ms=3.5, lw=1.1, color=col, alpha=0.65, label=f"{ck} (dec)")
    ax.axhline(3.0, color="#444444", ls="--", lw=1.0)
    ax.set_xlabel("walk-dev Episode Seed (0..19)")
    ax.set_ylabel("Median Best Gap over 3 Seeds (dB)")
    ax.set_title("Arm 4 (free switch + warmup): Per-Episode Probe vs Decoder")
    ax.set_ylim(-3, 62)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2, loc="lower right")

    # Panel C: Final OOD distance ratio vs (Decoder - Probe) gap at step 399 (Arm 3 lr=0.01 & lr=0.03)
    ax = axes[2]
    for ck, col, mk in (
        ("ae_main_10k", "#7f7f7f", "o"),
        ("arm1_mse_w40_final", "#1f77b4", "s"),
        ("arm2_sl1_w5_final", "#2ca02c", "^"),
    ):
        ox, oy = [], []
        for ak in ("arm3_fixed_bm_lr0.01", "arm3_fixed_bm_lr0.03"):
            for r in walks[ck][ak]["per_episode_seed_records"]:
                if r["final_ood_global_max"] is not None and r["final_probe_gap_db"] is not None and r["final_dec_gap_db"] is not None:
                    ox.append(r["final_ood_global_max"])
                    oy.append(r["final_dec_gap_db"] - r["final_probe_gap_db"])
        ax.scatter(ox, oy, s=16, alpha=0.55, color=col, marker=mk, label=ck)
    ax.axhline(0.0, color="#444444", ls="--", lw=0.9)
    ax.axvline(2.0, color="#9467bd", ls=":", lw=1.0, label="2x train 1-NN")
    ax.set_xlabel("Final OOD Distance (max node d_nn / d_nn_train)")
    ax.set_ylabel("Decoder - Probe Gap at Step 399 (dB)")
    ax.set_title("Arm 3: OOD Drift vs Decoder-Probe Divergence")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    p2 = FIG_DIR / "closed_loop_per_episode_and_ood.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(str(p2.relative_to(REPO_ROOT)))

    # --- Figure 3: Local Perturbations (Req 3) & Static B3 Oracle Substitutions (Req 4) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # Panel A: Local perturbation f0 signed direction accuracy & gain (3A source vs 3B latent step)
    ax = axes[0]
    deltas_s = ["0.001", "0.003", "0.01"]
    x_pos = np.arange(len(deltas_s))
    w_bar = 0.13
    series = [
        ("ae_main_10k", "test_3b_latent_pinv_probe", "ae_main 3B-probe", "#999999", "--"),
        ("ae_main_10k", "test_3b_latent_pinv_decoder", "ae_main 3B-dec", "#444444", "-"),
        ("arm1_mse_w40_final", "test_3b_latent_pinv_probe", "arm1 3B-probe", "#6baed6", "--"),
        ("arm1_mse_w40_final", "test_3b_latent_pinv_decoder", "arm1 3B-dec", "#08519c", "-"),
        ("arm2_sl1_w5_final", "test_3b_latent_pinv_probe", "arm2 3B-probe", "#74c476", "--"),
        ("arm2_sl1_w5_final", "test_3b_latent_pinv_decoder", "arm2 3B-dec", "#006d2c", "-"),
    ]
    for k, (ck, field, lbl, col, ls) in enumerate(series):
        vals = [local_pert["checkpoints"][ck][field][f"f0_d{ds}"]["signed_direction_acc"] * 100.0 for ds in deltas_s]
        ax.plot(x_pos, vals, ls=ls, marker="o", lw=1.8, color=col, label=lbl)
    ax.axhline(50.0, color="#888888", ls=":", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"±{ds}" for ds in deltas_s])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Signed Direction Accuracy (%)")
    ax.set_xlabel("Intended f0 Step Size (norm units)")
    ax.set_title("Local Latent Step (3B J+): f0 Direction Acc")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right")

    # Panel B: Test 3A Source Round-Trip f0 gain (actual / intended) & cross-slot leakage
    ax = axes[1]
    for ck, col, mk in (
        ("ae_main_10k", "#7f7f7f", "o"),
        ("arm1_mse_w40_final", "#1f77b4", "s"),
        ("arm2_sl1_w5_final", "#2ca02c", "^"),
    ):
        g_p = [local_pert["checkpoints"][ck]["test_3a_source_roundtrip_probe"][f"f0_d{ds}"]["gain_signed_median"] for ds in deltas_s]
        g_d = [local_pert["checkpoints"][ck]["test_3a_source_roundtrip_decoder"][f"f0_d{ds}"]["gain_signed_median"] for ds in deltas_s]
        ax.plot(x_pos, g_p, f"-{mk}", lw=1.8, color=col, label=f"{ck} 3A-probe")
        ax.plot(x_pos, g_d, f":{mk}", lw=1.5, color=col, alpha=0.75, label=f"{ck} 3A-dec")
    ax.axhline(1.0, color="#111111", ls="--", lw=1.0, label="Ideal gain = 1.0")
    ax.axhline(0.0, color="#888888", ls=":", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"±{ds}" for ds in deltas_s])
    ax.set_ylabel("Median Gain (Δû_f0 / Δu_f0)")
    ax.set_xlabel("Source Perturbation Size (norm units)")
    ax.set_title("Source Round-Trip (3A): f0 Step Gain")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper left")

    # Panel C: Static B3 Oracle Substitutions (Probe & Decoder across checkpoints)
    ax = axes[2]
    sub_keys = ["unchanged", "replace_f0_only", "replace_bw_only", "replace_edge_only", "replace_bw_and_edge", "replace_f0_and_bw"]
    sub_lbls = ["Unchanged", "+true f0", "+true bw", "+true edge", "+true bw,edge", "+true f0,bw"]
    xs = np.arange(len(sub_keys))
    bar_specs = [
        ("ae_main_10k", "probe_substitutions", "ae_main probe", "#bdbdbd"),
        ("arm1_mse_w40_final", "probe_substitutions", "arm1 probe", "#6baed6"),
        ("arm2_sl1_w5_final", "probe_substitutions", "arm2 probe", "#31a354"),
        ("arm2_sl1_w5_final", "decoder_substitutions", "arm2 decoder", "#e6550d"),
    ]
    bw = 0.19
    for idx_b, (ck, field, lbl, col) in enumerate(bar_specs):
        ys = [oracle_subs["checkpoints"][ck][field][sk]["median"] for sk in sub_keys]
        ax.bar(xs + (idx_b - 1.5) * bw, ys, width=bw, color=col, label=lbl, edgecolor="#333333", linewidth=0.5)
    ax.axhline(3.0, color="#444444", ls="--", lw=1.0, label="3 dB gate")
    ax.axhline(-1.34, color="#111111", ls=":", lw=1.0, label="B3 ref (-1.34 dB)")
    ax.set_xticks(xs)
    ax.set_xticklabels(sub_lbls, rotation=22, ha="right", fontsize=8.0)
    ax.set_ylabel("Median Static B3 Gap vs Oracle (dB)")
    ax.set_title("Static B3 Oracle Substitutions (20 walk-dev eps)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper right")

    fig.tight_layout()
    p3 = FIG_DIR / "local_perturbation_and_oracle_subs.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(str(p3.relative_to(REPO_ROOT)))

    log(f"Stage 5: Generated {len(generated)} figures: {generated}")
    return generated


# ==========================================================================
# Main entrypoint
# ==========================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="SIGPROCGRAD closed-loop latent optimization diagnostic")
    ap.add_argument(
        "--stage",
        choices=["train_banks", "oracle_subs", "local_perturb", "walks", "plots", "all"],
        default="all",
    )
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="ignore resume caches")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if not LOG_PATH.exists():
        LOG_PATH.write_text(RUN_HEADER + "\n", encoding="utf-8")
    print(RUN_HEADER, flush=True)

    t_all = time.time()
    corpus = load_corpus()
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=args.n_episodes)

    # Stage 1: always ensure train banks exist (needed by stages 3 & 4)
    banks = {}
    for ckpt_tag, ckpt_path in CHECKPOINTS:
        banks[ckpt_tag] = build_or_load_train_bank(ckpt_tag, ckpt_path, corpus, per_family=500, force=args.force)

    oracle_subs = None
    local_pert = None
    walks = None

    if args.stage in ("oracle_subs", "all"):
        oracle_subs = run_oracle_substitutions(episodes, oracle, force=args.force)

    if args.stage in ("local_perturb", "all"):
        local_pert = run_local_perturbations(corpus, banks, force=args.force)

    if args.stage in ("walks", "all"):
        walks = run_all_walks(episodes, oracle, banks, force=args.force)

    if args.stage in ("plots", "all"):
        if oracle_subs is None:
            oracle_subs = json.loads((OUT_DIR / "stage2_oracle_subs.json").read_text(encoding="utf-8"))
        if local_pert is None:
            local_pert = json.loads((OUT_DIR / "stage3_local_perturbations.json").read_text(encoding="utf-8"))
        if walks is None:
            walks = json.loads((OUT_DIR / "stage4_walks_all.json").read_text(encoding="utf-8"))
        figs = generate_plots(oracle_subs, local_pert, walks)

        # Load direct-execution oracle references from recovery Part A & Part C
        part_a_b3 = json.loads((REPO_ROOT / "runs" / "recovery_sprint" / "part_a_b3_ceiling.json").read_text(encoding="utf-8"))
        part_c_arm1 = json.loads((REPO_ROOT / "runs" / "recovery_sprint" / "part_c_arm1_direct.json").read_text(encoding="utf-8"))
        part_c_arm2 = json.loads((REPO_ROOT / "runs" / "recovery_sprint" / "part_c_arm2_semantic.json").read_text(encoding="utf-8"))

        # Export compact committed summary JSON (drop raw 60-item per_episode_seed_records from top-level summary? Keep per_episode_summary + compact seed records!)
        summary = {
            "run_id": "sigprocgrad-closed-loop-diag-2026-12-31",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_base_commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT).decode().strip(),
            "compute_budget": "CPU-only ($0 API / $0 GPU)",
            "frozen_test_set": {
                "path": "runs/episodes/test.npz",
                "sha256": sha256_file(REPO_ROOT / "runs" / "episodes" / "test.npz"),
                "status": "UNTOUCHED (never opened or evaluated)",
            },
            "direct_execution_oracle_refs": {
                "b3_two_node_ceiling_gap_db": part_a_b3["two_node_gap_db"],
                "b3_single_node_ceiling_gap_db": part_a_b3["single_node_gap_db"],
                "b3_bm_bm_gap_db": oracle_subs["true_b3_reference_gap_db"],
                "arm1_direct_bm_bm_wide_soft_gap_db": part_c_arm1["bm_bm_wide_soft_blind"]["all_walks_gap_db"],
                "arm1_direct_bm_bm_wide_soft_per_ep_best": part_c_arm1["bm_bm_wide_soft_blind"]["per_episode_best_gap_db"],
                "arm2_semantic_fixed_bm_gap_db": part_c_arm2["fixed_bm_on_family_lr0.03"]["all_walks_gap_db"],
                "arm2_semantic_switch_warmup_gap_db": part_c_arm2["switch_warmup_neutral_jitter_lr0.03"]["all_walks_gap_db"],
            },
            "train_banks_meta": {k: v["meta"] for k, v in banks.items()},
            "stage2_oracle_substitutions": oracle_subs,
            "stage3_local_perturbations": local_pert,
            "stage4_closed_loop_walks": walks,
            "figures": figs,
            "total_wall_seconds": time.time() - t_all,
        }
        save_json(DATA_DIR / "closed_loop_diagnostic_summary.json", summary)
        log(f"ALL STAGES COMPLETE in {(time.time() - t_all) / 60.0:.2f} min -> reports/data/closed_loop_diagnostic_summary.json")


if __name__ == "__main__":
    main()
