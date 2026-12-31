#!/usr/bin/env python3
"""Part B & Part C: Controlled numerical-supervision continuation & representation eval.

Part B (Controlled Intervention):
  Starts two matched CPU-only continuation runs from identical copies of
  ae_main_10k (runs/ae/best.pt, sha=6083470fa713), with identical data stream,
  seeds, batch sizes, optimizer settings, LR schedule, EMA schedule, and step
  budget:
    - control:      w_slot = 1.0  (existing loss weights unchanged)
    - intervention: w_slot = W    (selected strictly from Part A gradient norms)
  All other weights (fam_ce=1.0, edit=1.0 with w_disp=0.5, vic=0.1), tokenizer,
  architecture, and family-switching mechanics are held strictly identical.
  TextDecoder is kept unchanged (frozen); Part A proved l_rec sends exact 0.0
  gradient to Encoder, so encoder/probe/predictor/EMA updates are mathematically
  identical while preserving the unchanged decoder for Part C compatibility logging.

  Uses the exact grouped parameter-neighborhood split from precision_diagnostic.py
  and excludes ALL validation cells AND their L_inf=0.015 guard band from both
  program and edit batches (neither A nor B may enter val+guard). Never trains
  on B3 optimal programs, episode targets, or runs/episodes/test.npz.

Part C (Representation Evaluation):
  Compares orig_ae_main_10k, control, and intervention identically on:
    1. Held-out band_mask numerical precision (grouped split N=600 / paired N=256
       + 1D [61-161 Hz] f0-band holdout) across probe_head, linear_ols,
       linear_ridge, mlp_1h_128, mlp_2h_128, and (separately) unchanged text_decoder.
    2. Static functional reconstruction on 20 optimal B3 (band_mask, band_mask)
       walk-dev episodes (target: median <= 3.0 dB; zero optimization).
    3. Edit-direction agreement (G6 overall / band_mask / other / unseen-val-cell),
       edit retrieval top-1 (G5), edit-through-Jacobian alignment (G10, rowspace,
       cross-slot leakage, kappa(J)), and all-8-family parameter coverage (G3,
       per-family/per-slot clean & noisy R^2, global & per-family effective rank).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carrier.config import AE, SALT_TRAIN
from carrier.corpus import load_corpus
from carrier.episode_loop import load_episodes_and_oracle
from carrier.exec_literal import LiteralExecError, run_cascade
from carrier.grammar import FAMILIES, FAMILY_BY_NAME, N_FAMILIES, Program, apply_edit, denormalize_slots, Edit
from carrier.metrics import si_snr
from carrier.models.encoder import EMATarget, ema_tau
from carrier.models.predictor import edit_loss
from carrier.render import render
from carrier.tokenizer import PAD, encode, ids_from_bytes
from carrier.train_ae import Batcher, calibrate_sigma, load_bundle, vic_loss

from scripts.encoder_supervision_part_a import _probe_split_losses, _trim_ids, build_safe_band_mask_pools
from scripts.precision_diagnostic import (
    BM_FID,
    LinearRegressor,
    MLPRegressor,
    build_grouped_band_mask_split,
    decode_and_parse_bm,
    dist_stats,
    fit_mlp_grouped_cv,
    fit_ridge_grouped_cv,
    gap_stats,
    load_or_build_b3_optimal_bm,
    norm_to_phys_bm,
    score_functional_cascade,
    score_slot_predictions,
)

OUT_DIR = REPO_ROOT / "runs" / "enc_sup_diag"
DATA_DIR = REPO_ROOT / "reports" / "data"
LOG_PATH = OUT_DIR / "run.log"
BASE_CKPT = REPO_ROOT / "runs" / "ae" / "best.pt"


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


@torch.no_grad()
def encode_chunked_trimmed(bundle, ids: torch.Tensor, chunk: int = 32) -> np.ndarray:
    """Exact chunked encoding with trailing all-PAD columns trimmed (max|Δz| < 1e-6)."""
    bundle.encoder.eval()
    zs = []
    for start in range(0, ids.shape[0], chunk):
        sub = _trim_ids(ids[start : start + chunk])
        zs.append(bundle.encoder(sub).float().cpu().numpy())
    return np.concatenate(zs, axis=0)


# --------------------------------------------------------------------------
# Part B: Matched Continuation Arms
# --------------------------------------------------------------------------


def build_shared_step_schedule(corpus, pools: dict, steps: int, batch_size: int, seed: int) -> dict:
    """Pre-generate identical deterministic batch & noise schedule for both arms."""
    a_idx = np.asarray(corpus.edit_a_idx)
    a_fid = np.asarray(corpus.prog_fid[a_idx])
    bm_a_edits = pools["bm_edit_idx"][a_fid[pools["bm_edit_idx"]] == BM_FID]
    ot_a_edits = pools["other_edit_idx"]
    assert len(bm_a_edits) > 0 and len(ot_a_edits) > 0

    # Extra explicit leakage assertion: zero overlap of sampled A with val+guard band_mask
    safe_bm_set = set(pools["safe_bm_prog"].tolist())
    assert set(a_idx[bm_a_edits].tolist()).issubset(safe_bm_set), "bm_a_edits leaked outside safe_bm_prog!"

    rng = np.random.default_rng(seed)
    n_bm = batch_size // 2
    n_ot = batch_size - n_bm
    e_idx_steps = np.empty((steps, batch_size), dtype=np.int64)
    for st in range(steps):
        eb = bm_a_edits[rng.integers(0, len(bm_a_edits), n_bm)]
        eo = ot_a_edits[rng.integers(0, len(ot_a_edits), n_ot)]
        e_idx_steps[st] = np.concatenate([eb, eo])

    g = torch.Generator(device="cpu").manual_seed(seed + 777)
    eps_steps = torch.randn((steps, batch_size, AE.d_z), generator=g, dtype=torch.float32)

    return {
        "e_idx_steps": e_idx_steps,
        "eps_steps": eps_steps,
        "n_bm_per_step": n_bm,
        "n_other_per_step": n_ot,
        "pool_sizes": {
            "bm_a_edits": int(len(bm_a_edits)),
            "unique_safe_bm_a": int(len(set(a_idx[bm_a_edits].tolist()))),
            "other_a_edits": int(len(ot_a_edits)),
        },
    }


def _lr_schedule(step: int, total_steps: int, lr_peak: float, lr_final: float = 3e-5, warmup: int = 20) -> float:
    if warmup > 0 and step < warmup:
        return lr_peak * float(step + 1) / float(warmup)
    frac = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return lr_final + 0.5 * (lr_peak - lr_final) * (1.0 + math.cos(math.pi * frac))


def run_continuation_arm(
    arm_name: str,
    w_slot: float,
    corpus,
    schedule: dict,
    steps: int,
    batch_size: int,
    lr_peak: float,
    seed: int,
    force: bool = False,
) -> Path:
    ckpt_out = OUT_DIR / f"ckpt_{arm_name}.pt"
    hist_out = OUT_DIR / f"history_{arm_name}.json"

    if not force and ckpt_out.exists() and hist_out.exists():
        meta_check = json.loads(hist_out.read_text(encoding="utf-8"))
        if (
            meta_check.get("steps_completed") == steps
            and abs(float(meta_check.get("w_slot", -1)) - float(w_slot)) < 1e-9
            and meta_check.get("batch_size") == batch_size
        ):
            log(f"RESUME: loaded completed Part B arm [{arm_name}] ({ckpt_out.name}, steps={steps}, w_slot={w_slot})")
            return ckpt_out

    t0 = time.time()
    base_sha = hashlib.sha256(BASE_CKPT.read_bytes()).hexdigest()[:12]
    log(f"=== Part B arm [{arm_name}]: base={BASE_CKPT.name} ({base_sha}), w_slot={w_slot}, steps={steps}, B={batch_size}, lr={lr_peak} ===")

    bundle = load_bundle(BASE_CKPT, device="cpu")
    for m in (bundle.encoder, bundle.probes, bundle.predictor):
        m.train()
    # Decoder strictly unchanged (Part A verified l_rec sends exact 0.0 grad to encoder)
    bundle.decoder.eval()
    for p in bundle.decoder.parameters():
        p.requires_grad_(False)

    ema = EMATarget(bundle.encoder)
    enc_init_vec = torch.cat([p.detach().reshape(-1).clone() for p in bundle.encoder.parameters()])

    params = (
        list(bundle.encoder.parameters())
        + list(bundle.probes.parameters())
        + list(bundle.predictor.parameters())
    )
    opt = torch.optim.AdamW(params, lr=lr_peak, weight_decay=AE.weight_decay)

    batcher = Batcher(corpus, "cpu", AE, seed=seed)
    a_idx_all = np.asarray(corpus.edit_a_idx)
    e_idx_steps = schedule["e_idx_steps"]
    eps_steps = schedule["eps_steps"]

    sigma_fixed = float(bundle.sigma_lat)
    w_disp = 0.5
    lambda_edit = float(AE.lambda_edit)
    lambda_vic = float(AE.lambda_vic)

    history = []
    for step in range(steps):
        lr_cur = _lr_schedule(step, steps, lr_peak=lr_peak, lr_final=AE.lr_final, warmup=20)
        for g in opt.param_groups:
            g["lr"] = lr_cur

        e_idx = e_idx_steps[step]
        a_i = a_idx_all[e_idx]
        prog = batcher.programs(a_i)
        ids_a = _trim_ids(prog["ids"])
        ids_b = _trim_ids(batcher._ids(corpus.edit_b_bytes[e_idx], np.asarray(corpus.edit_b_len[e_idx])))
        evec = torch.as_tensor(np.asarray(corpus.edit_vec[e_idx]).astype(np.float32))
        eps = eps_steps[step]

        opt.zero_grad(set_to_none=True)
        z = bundle.encoder(ids_a).float()
        z_noisy = z + eps * sigma_fixed

        ce_c, mse_c = _probe_split_losses(bundle.probes, z, prog["fid"], prog["slots"], prog["mask"])
        ce_n, mse_n = _probe_split_losses(bundle.probes, z_noisy, prog["fid"], prog["slots"], prog["mask"])
        l_fam = 0.5 * (ce_c + ce_n)
        l_slot = 0.5 * (mse_c + mse_n)
        l_vic, _ = vic_loss(z, AE)

        with torch.no_grad():
            z_b = ema(ids_b).float()
        pred = bundle.predictor(z, evec)
        l_edit, edit_stats = edit_loss(pred, z_b.detach(), z, w_disp)

        # Per-band_mask slot MSE logging (detached diagnostic only)
        with torch.no_grad():
            bm_mask = prog["fid"] == BM_FID
            _, all_s = bundle.probes(z)
            bm_mse = float(F.mse_loss(all_s[bm_mask, BM_FID, :3], prog["slots"][bm_mask, :3]).item()) if bm_mask.any() else float("nan")
            bm_f0_mae = float((all_s[bm_mask, BM_FID, 0] - prog["slots"][bm_mask, 0]).abs().mean().item()) if bm_mask.any() else float("nan")

        loss = l_fam + float(w_slot) * l_slot + lambda_edit * l_edit + lambda_vic * l_vic
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, AE.grad_clip).item())
        opt.step()

        # Continue EMA tau smoothly from step 10,000 of 40,000
        tau = ema_tau(10000 + step, AE.steps, AE)
        ema.update(bundle.encoder, tau)

        if step == 0 or (step + 1) % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                enc_cur_vec = torch.cat([p.detach().reshape(-1) for p in bundle.encoder.parameters()])
                enc_delta = float(torch.linalg.norm(enc_cur_vec - enc_init_vec).item())
            rec = {
                "step": step + 1,
                "lr": lr_cur,
                "loss_total": float(loss.item()),
                "slot_mse": float(l_slot.item()),
                "bm_slot_mse": bm_mse,
                "bm_f0_mae_train_batch": bm_f0_mae,
                "fam_ce": float(l_fam.item()),
                "edit_loss": float(l_edit.item()),
                "edit_abs": float(edit_stats["edit_abs"]),
                "edit_disp": float(edit_stats["edit_disp"]),
                "vic_loss": float(l_vic.item()),
                "grad_norm_pre_clip": gnorm,
                "enc_delta_l2": enc_delta,
                "elapsed_s": time.time() - t0,
            }
            history.append(rec)
            log(
                f"  [{arm_name}] step {step+1:4d}/{steps} ({rec['elapsed_s']:5.1f}s) | "
                f"slot_mse={rec['slot_mse']:.5f} (bm={rec['bm_slot_mse']:.5f}, bm_f0_mae={rec['bm_f0_mae_train_batch']:.4f}) | "
                f"fam_ce={rec['fam_ce']:.5f} | edit={rec['edit_loss']:.4f} (disp={rec['edit_disp']:.4f}) | "
                f"vic={rec['vic_loss']:.4f} | gnorm={rec['grad_norm_pre_clip']:.2f} | Δenc={rec['enc_delta_l2']:.3f}"
            )

    # Recalibrate geometry constants on safe training pool (1,024 samples for speed on CPU)
    t_cal = time.time()
    rng_cal = np.random.default_rng([SALT_TRAIN, 999])
    cal_idx = np.sort(corpus.train_idx[rng_cal.choice(len(corpus.train_idx), 1024, replace=False)])
    cal_ids = batcher.programs(cal_idx)["ids"]
    z_cal = torch.as_tensor(encode_chunked_trimmed(bundle, cal_ids, chunk=32), dtype=torch.float32)
    dist = torch.cdist(z_cal, z_cal)
    dist.fill_diagonal_(float("inf"))
    med_nn = float(dist.min(dim=1).values.median())
    med_inter = float(dist[torch.isfinite(dist)].median())
    bundle.sigma_lat = AE.sigma_lat_scale * med_nn
    bundle.median_nn = med_nn
    bundle.median_inter = med_inter
    bundle.meta = {
        "arm": arm_name,
        "base_checkpoint": str(BASE_CKPT.relative_to(REPO_ROOT)),
        "base_sha256_12": base_sha,
        "base_step": 9999,
        "continuation_steps": steps,
        "w_slot": float(w_slot),
        "w_fam": 1.0,
        "lambda_edit": lambda_edit,
        "w_disp": w_disp,
        "lambda_vic": lambda_vic,
        "batch_size": batch_size,
        "lr_peak": lr_peak,
        "decoder_frozen": True,
        "seed": seed,
        "wall_seconds": time.time() - t0,
    }
    bundle.save(ckpt_out)
    ckpt_sha = hashlib.sha256(ckpt_out.read_bytes()).hexdigest()[:12]
    payload = {
        **bundle.meta,
        "checkpoint": str(ckpt_out.relative_to(REPO_ROOT)),
        "sha256_12": ckpt_sha,
        "steps_completed": steps,
        "sigma_lat_recal": bundle.sigma_lat,
        "median_nn_recal": bundle.median_nn,
        "median_inter_recal": bundle.median_inter,
        "recal_seconds": time.time() - t_cal,
        "history": history,
    }
    save_json(hist_out, payload)
    log(
        f"=== Part B arm [{arm_name}] saved {ckpt_out.name} (sha={ckpt_sha}) in {payload['wall_seconds']:.1f}s "
        f"| sigma_lat={bundle.sigma_lat:.5f}, med_inter={bundle.median_inter:.3f} ==="
    )
    del bundle, ema, opt
    gc.collect()
    return ckpt_out


# --------------------------------------------------------------------------
# Part C: Representation Evaluation (Precision + Static B3 + Geometry/Coverage)
# --------------------------------------------------------------------------


def eval_geometry_and_coverage(bundle, tag: str, corpus, pools: dict, seed: int = 20261231) -> dict:
    """Measure all-8-family parameter coverage, edit-direction agreement, and Jacobian geometry."""
    t0 = time.time()
    bundle.eval()
    batcher = Batcher(corpus, "cpu", AE, seed=seed)
    rng = np.random.default_rng(seed)

    # 1. Balanced held-out set across all 8 families: 64 per family = 512 programs from heldout_idx
    ho = np.asarray(corpus.heldout_idx)
    ho_fids = np.asarray(corpus.prog_fid[ho])
    chosen = []
    for fam in FAMILIES:
        cand = ho[ho_fids == fam.fid]
        pick = np.sort(rng.choice(cand, size=min(64, len(cand)), replace=False))
        chosen.append(pick)
    ho_idx = np.concatenate(chosen)
    ho_prog = batcher.programs(ho_idx)
    z_ho = encode_chunked_trimmed(bundle, ho_prog["ids"], chunk=32)
    z_ho_t = torch.as_tensor(z_ho, dtype=torch.float32)

    # Clean and noisy (1x sigma_lat) probe predictions across all 8 families
    g_n = torch.Generator(device="cpu").manual_seed(seed + 19)
    z_ho_noisy_t = z_ho_t + torch.randn(z_ho_t.shape, generator=g_n) * float(bundle.sigma_lat)
    with torch.no_grad():
        logits_c, slots_c = bundle.probes(z_ho_t)
        logits_n, slots_n = bundle.probes(z_ho_noisy_t)
    pred_fid_c = logits_c.argmax(dim=-1).numpy()
    pred_fid_n = logits_n.argmax(dim=-1).numpy()
    true_fid = ho_prog["fid"].numpy()
    true_slots = ho_prog["slots"].numpy()

    # Global effective rank
    zc = z_ho - z_ho.mean(axis=0, keepdims=True)
    ev = np.linalg.svd(zc.astype(np.float64), compute_uv=False) ** 2
    global_eff_rank = float((ev.sum() ** 2) / max((ev**2).sum(), 1e-18))

    per_family = {}
    all_slot_r2_clean = []
    all_slot_r2_noisy = []
    for fam in FAMILIES:
        m = true_fid == fam.fid
        zf = z_ho[m]
        zfc = zf - zf.mean(axis=0, keepdims=True)
        evf = np.linalg.svd(zfc.astype(np.float64), compute_uv=False) ** 2
        fam_rank = float((evf.sum() ** 2) / max((evf**2).sum(), 1e-18))

        sc = slots_c[m, fam.fid, : fam.n_slots].numpy()
        sn = slots_n[m, fam.fid, : fam.n_slots].numpy()
        st = true_slots[m, : fam.n_slots]
        slot_stats = {}
        for j, sl in enumerate(fam.slots):
            var = float(np.var(st[:, j]))
            r2_c = float(1.0 - np.mean((sc[:, j] - st[:, j]) ** 2) / max(var, 1e-12))
            r2_n = float(1.0 - np.mean((sn[:, j] - st[:, j]) ** 2) / max(var, 1e-12))
            all_slot_r2_clean.append(r2_c)
            all_slot_r2_noisy.append(r2_n)
            slot_stats[sl.name] = {
                "r2_clean": r2_c,
                "r2_noisy": r2_n,
                "med_abs_err_clean": float(np.median(np.abs(sc[:, j] - st[:, j]))),
                "med_abs_err_noisy": float(np.median(np.abs(sn[:, j] - st[:, j]))),
            }
        per_family[fam.name] = {
            "n": int(m.sum()),
            "fam_acc_clean": float(np.mean(pred_fid_c[m] == fam.fid)),
            "fam_acc_noisy": float(np.mean(pred_fid_n[m] == fam.fid)),
            "eff_rank": fam_rank,
            "n_slots": fam.n_slots,
            "slots": slot_stats,
        }

    # 2. Edit-direction agreement (G6) & retrieval top-1 (G5)
    # Build 256 held-out band_mask nudge/set edits on heldout_idx + 256 held-out other-family edits
    # (100% unseen programs from heldout_idx, zero overlap with corpus train/val!)
    def _synth_heldout_edits(prog_indices: np.ndarray, n_edits: int, only_same_family: bool, seed_e: int):
        erng = np.random.default_rng(seed_e)
        ids_a_l, ids_b_l, evec_l, is_bm_l = [], [], [], []
        for _ in range(n_edits):
            idx = int(prog_indices[erng.integers(0, len(prog_indices))])
            prog_a = corpus.program(idx)
            fam = FAMILIES[prog_a.fid]
            if only_same_family:
                slot = int(erng.integers(0, fam.n_slots))
                step = float(np.exp(erng.uniform(np.log(0.01), np.log(0.30))))
                sign = 1.0 if erng.random() < 0.5 else -1.0
                cur = prog_a.norm()[slot]
                if cur + sign * step > 1.0 or cur + sign * step < 0.0:
                    sign = -sign
                ed = Edit(kind="param_nudge", target_fid=-1, slot=slot, magnitude=float(np.clip(sign * step, -1.0, 1.0)))
            else:
                from carrier.grammar import sample_edit
                ed = sample_edit(erng, prog_a)
            prog_b = apply_edit(prog_a, ed)
            ids_a_l.append(encode(render(prog_a)))
            ids_b_l.append(encode(render(prog_b)))
            evec_l.append(ed.to_vector())
            is_bm_l.append(prog_a.fid == BM_FID)
        return (
            torch.as_tensor(np.stack(ids_a_l)),
            torch.as_tensor(np.stack(ids_b_l)),
            torch.as_tensor(np.stack(evec_l), dtype=torch.float32),
            np.asarray(is_bm_l, dtype=bool),
        )

    bm_ho = ho[ho_fids == BM_FID]
    ot_ho = ho[ho_fids != BM_FID]
    ids_a_bm, ids_b_bm, ev_bm, _ = _synth_heldout_edits(bm_ho, 160, only_same_family=True, seed_e=seed + 301)
    ids_a_all, ids_b_all, ev_all, _ = _synth_heldout_edits(ho, 256, only_same_family=False, seed_e=seed + 302)

    def _score_edit_set(ids_a, ids_b, evec):
        za = torch.as_tensor(encode_chunked_trimmed(bundle, ids_a, chunk=32), dtype=torch.float32)
        zb = torch.as_tensor(encode_chunked_trimmed(bundle, ids_b, chunk=32), dtype=torch.float32)
        with torch.no_grad():
            pred = bundle.predictor(za, evec)
            dir_cos = F.cosine_similarity(pred - za, zb - za, dim=-1).numpy()
            abs_cos = F.cosine_similarity(pred, zb, dim=-1).numpy()
            sim = F.normalize(pred, dim=-1) @ F.normalize(zb, dim=-1).T
            top1 = float((sim.argmax(dim=-1) == torch.arange(len(sim))).float().mean().item())
            dz_norm = torch.linalg.norm(zb - za, dim=-1).numpy()
        return {
            "n": int(len(za)),
            "edit_direction_cos_mean": float(dir_cos.mean()),
            "edit_direction_cos_median": float(np.median(dir_cos)),
            "edit_abs_cos_mean": float(abs_cos.mean()),
            "edit_top1": top1,
            "dz_norm_median": float(np.median(dz_norm)),
        }

    edit_ho_all = _score_edit_set(ids_a_all, ids_b_all, ev_all)
    edit_ho_bm_nudge = _score_edit_set(ids_a_bm, ids_b_bm, ev_bm)

    # 3. Probe Jacobian conditioning & single-slot edit-through-J alignment on band_mask (48 held-out programs)
    bm_j_idx = bm_ho[:48]
    bm_j_progs = [corpus.program(int(i)) for i in bm_j_idx]
    bm_j_ids = torch.as_tensor(np.stack([encode(render(p)) for p in bm_j_progs]))
    z_bm_j = torch.as_tensor(encode_chunked_trimmed(bundle, bm_j_ids, chunk=32), dtype=torch.float32)

    kappas, cos_dz_j, cos_jdz_ds, leakages, rowspace_fracs, snr_vs_rand = [], [], [], [], [], []
    # Build 1 nudge per program (cycling slots 0, 1, 2)
    jrng = np.random.default_rng(seed + 404)
    nudge_b_ids, nudge_slots, nudge_ds = [], [], []
    for k, pa in enumerate(bm_j_progs):
        sl = k % 3
        u_a = pa.norm()
        step_dir = 1.0 if u_a[sl] < 0.5 else -1.0
        mag = step_dir * float(jrng.uniform(0.05, 0.15))
        pb = apply_edit(pa, Edit(kind="param_nudge", target_fid=-1, slot=sl, magnitude=mag))
        nudge_b_ids.append(encode(render(pb)))
        nudge_slots.append(sl)
        nudge_ds.append(np.asarray(pb.norm(), dtype=np.float64) - np.asarray(u_a, dtype=np.float64))
    z_bm_b = torch.as_tensor(encode_chunked_trimmed(bundle, torch.as_tensor(np.stack(nudge_b_ids)), chunk=32), dtype=torch.float32)

    for k in range(len(bm_j_progs)):
        zk = z_bm_j[k].detach().clone().requires_grad_(True)
        _, sl_out = bundle.probes(zk[None])
        s3 = sl_out[0, BM_FID, :3]
        J_rows = []
        for j in range(3):
            g = torch.autograd.grad(s3[j], zk, retain_graph=(j < 2))[0]
            J_rows.append(g.detach().numpy().astype(np.float64))
        J = np.stack(J_rows, axis=0)  # [3, 64]
        sv = np.linalg.svd(J, compute_uv=False)
        if sv[-1] > 1e-12:
            kappas.append(float(sv[0] / sv[-1]))

        dz = (z_bm_b[k] - z_bm_j[k]).numpy().astype(np.float64)
        dz_n = float(np.linalg.norm(dz))
        if dz_n < 1e-12:
            continue
        sl = nudge_slots[k]
        ds = nudge_ds[k]
        # Alignment of dz with target slot Jacobian row
        jj = J[sl]
        jj_n = float(np.linalg.norm(jj))
        if jj_n > 1e-12:
            c_dir = abs(float(np.dot(dz, jj) / (dz_n * jj_n)))
            cos_dz_j.append(c_dir)
        # J @ dz vs ds
        jdz = J @ dz
        jdz_n = float(np.linalg.norm(jdz))
        ds_n = float(np.linalg.norm(ds))
        if jdz_n > 1e-12 and ds_n > 1e-12:
            cos_jdz_ds.append(float(np.dot(jdz, ds) / (jdz_n * ds_n)))
        other_norm = float(np.linalg.norm(np.delete(jdz, sl)))
        leakages.append(other_norm / max(abs(float(jdz[sl])), 1e-12))
        # Rowspace fraction ||P_J dz|| / ||dz||
        Q, _ = np.linalg.qr(J.T)  # [64, 3]
        proj = Q @ (Q.T @ dz)
        rowspace_fracs.append(float(np.linalg.norm(proj) / dz_n))
        # SNR vs 8 matched-norm random directions
        r_dirs = jrng.normal(size=(8, dz.shape[0]))
        r_dirs = r_dirs / np.linalg.norm(r_dirs, axis=1, keepdims=True) * dz_n
        r_resp = float(np.mean(np.abs(r_dirs @ jj)))
        snr_vs_rand.append(abs(float(jdz[sl])) / max(r_resp, 1e-12))

    res = {
        "tag": tag,
        "global_eff_rank": global_eff_rank,
        "overall_fam_acc_clean": float(np.mean(pred_fid_c == true_fid)),
        "overall_fam_acc_noisy": float(np.mean(pred_fid_n == true_fid)),
        "all_slots_r2_clean_mean": float(np.mean(all_slot_r2_clean)),
        "all_slots_r2_clean_min": float(np.min(all_slot_r2_clean)),
        "all_slots_r2_noisy_mean": float(np.mean(all_slot_r2_noisy)),
        "all_slots_r2_noisy_min": float(np.min(all_slot_r2_noisy)),
        "per_family": per_family,
        "edit_heldout_all_families": edit_ho_all,
        "edit_heldout_band_mask_nudge": edit_ho_bm_nudge,
        "band_mask_jacobian_alignment": {
            "n": len(bm_j_progs),
            "kappa_median": float(np.median(kappas)) if kappas else None,
            "kappa_p90": float(np.percentile(kappas, 90)) if kappas else None,
            "cos_dz_Jslot_median": float(np.median(cos_dz_j)) if cos_dz_j else None,
            "cos_Jdz_ds_median": float(np.median(cos_jdz_ds)) if cos_jdz_ds else None,
            "cross_slot_leakage_median": float(np.median(leakages)) if leakages else None,
            "rowspace_frac_median": float(np.median(rowspace_fracs)) if rowspace_fracs else None,
            "edit_snr_vs_random_median": float(np.median(snr_vs_rand)) if snr_vs_rand else None,
        },
        "wall_seconds": time.time() - t0,
    }
    log(
        f"  [{tag}] GEOM/COV ({res['wall_seconds']:.1f}s): fam_acc={res['overall_fam_acc_clean']:.4f} | "
        f"slot_R2_mean={res['all_slots_r2_clean_mean']:.4f} (min={res['all_slots_r2_clean_min']:.4f}) | "
        f"rank={res['global_eff_rank']:.2f} (bm={per_family['band_mask']['eff_rank']:.2f}) | "
        f"G6_all={edit_ho_all['edit_direction_cos_mean']:.3f}, G6_bm={edit_ho_bm_nudge['edit_direction_cos_mean']:.3f} | "
        f"G5_all={edit_ho_all['edit_top1']:.3f} | "
        f"bm_G10_cos={res['band_mask_jacobian_alignment']['cos_dz_Jslot_median']:.3f}, "
        f"rowspace={res['band_mask_jacobian_alignment']['rowspace_frac_median']:.3f}, "
        f"kappa={res['band_mask_jacobian_alignment']['kappa_median']:.2f}"
    )
    return res


def eval_full_part_c_checkpoint(
    tag: str,
    ckpt_path: Path,
    corpus,
    pools: dict,
    split: dict,
    episodes,
    oracle: np.ndarray,
    b3_opt: dict,
    n_val_decode: int = 256,
    force: bool = False,
) -> dict:
    res_p = OUT_DIR / f"part_c_{tag}.json"
    if not force and res_p.exists():
        log(f"RESUME: loaded completed Part C eval for [{tag}]")
        return json.loads(res_p.read_text(encoding="utf-8"))

    t0 = time.time()
    sha12 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:12]
    log(f"=== Part C evaluation [{tag}] ({ckpt_path.name}, sha={sha12}) ===")
    bundle = load_bundle(ckpt_path, device="cpu")
    bundle.eval()

    # 1. Encode band_mask grouped split + 40 optimal B3 nodes (cached; reuse precision_diag cache for unchanged orig_ae_main_10k)
    lat_p = OUT_DIR / f"latents_{tag}.npz"
    prev_lat_p = REPO_ROOT / "runs" / "precision_diag" / "latents_ae_main_10k.npz"
    if not force and not lat_p.exists() and tag == "orig_ae_main_10k" and prev_lat_p.exists():
        lat_p = prev_lat_p
        log(f"  [{tag}] Reusing unchanged baseline latents from {prev_lat_p.relative_to(REPO_ROOT)}")
    if not force and lat_p.exists():
        d = np.load(lat_p)
        Z_train, Z_val, Z_opt = d["Z_train"], d["Z_val"], d["Z_opt"]
        probe_val, probe_val_fids = d["probe_val"], d["probe_val_fids"]
        probe_opt, probe_opt_fids = d["probe_opt"], d["probe_opt_fids"]
    else:
        t_enc = time.time()
        tr_ids = torch.as_tensor(
            ids_from_bytes(np.asarray(corpus.prog_bytes[split["train_idx"]]), np.asarray(corpus.prog_len[split["train_idx"]]))
        )
        va_ids = torch.as_tensor(
            ids_from_bytes(np.asarray(corpus.prog_bytes[split["val_idx"]]), np.asarray(corpus.prog_len[split["val_idx"]]))
        )
        opt_ids = torch.as_tensor(np.stack([encode(s) for s in b3_opt["sources_flat"]]))
        Z_train = encode_chunked_trimmed(bundle, tr_ids, chunk=32)
        Z_val = encode_chunked_trimmed(bundle, va_ids, chunk=32)
        Z_opt = encode_chunked_trimmed(bundle, opt_ids, chunk=32)
        with torch.no_grad():
            lv, sv = bundle.probes(torch.as_tensor(Z_val, dtype=torch.float32))
            probe_val = sv[:, BM_FID, :3].numpy().astype(np.float64)
            probe_val_fids = lv.argmax(dim=-1).numpy()
            lo, so = bundle.probes(torch.as_tensor(Z_opt, dtype=torch.float32))
            probe_opt = so[:, BM_FID, :3].numpy().astype(np.float64)
            probe_opt_fids = lo.argmax(dim=-1).numpy()
        np.savez(
            lat_p,
            Z_train=Z_train,
            Z_val=Z_val,
            Z_opt=Z_opt,
            probe_val=probe_val,
            probe_val_fids=probe_val_fids,
            probe_opt=probe_opt,
            probe_opt_fids=probe_opt_fids,
        )
        log(f"  [{tag}] Encoded 2,440 band_mask programs (trimmed) in {time.time()-t_enc:.1f}s")

    Y_train = split["train_slots"]
    Y_val = split["val_slots"]
    Y_opt = np.asarray(b3_opt["slots_norm_flat"], dtype=np.float64)
    train_cells = split["train_cells"]

    # 2. Separate unchanged TextDecoder readout on paired N=256 val + 40 opt (cached)
    val_dec_idx = np.linspace(0, len(Z_val) - 1, min(n_val_decode, len(Z_val)), dtype=int)
    dec_p = OUT_DIR / f"decodes_{tag}.json"
    prev_dec_p = REPO_ROOT / "runs" / "precision_diag" / "decodes_ae_main_10k.json"
    if not force and not dec_p.exists() and tag == "orig_ae_main_10k" and prev_dec_p.exists():
        dec_p = prev_dec_p
        log(f"  [{tag}] Reusing unchanged baseline decodes from {prev_dec_p.relative_to(REPO_ROOT)}")
    if not force and dec_p.exists():
        db = json.loads(dec_p.read_text(encoding="utf-8"))
        dec_val = {
            "sources": db["val_sources"],
            "parse_ok": np.asarray(db["val_parse_ok"], dtype=bool),
            "bm_ok": np.asarray(db["val_bm_ok"], dtype=bool),
            "parsed_slots": np.asarray(db["val_parsed_slots"], dtype=np.float64),
        }
        dec_opt = {
            "sources": db["opt_sources"],
            "parse_ok": np.asarray(db["opt_parse_ok"], dtype=bool),
            "bm_ok": np.asarray(db["opt_bm_ok"], dtype=bool),
            "parsed_slots": np.asarray(db["opt_parsed_slots"], dtype=np.float64),
        }
    else:
        t_dec = time.time()
        dec_val = decode_and_parse_bm(bundle, Z_val[val_dec_idx], chunk=32)
        dec_opt = decode_and_parse_bm(bundle, Z_opt, chunk=32)
        save_json(
            dec_p,
            {
                "val_dec_idx": val_dec_idx.tolist(),
                "val_sources": dec_val["sources"],
                "val_parse_ok": dec_val["parse_ok"].tolist(),
                "val_bm_ok": dec_val["bm_ok"].tolist(),
                "val_parsed_slots": dec_val["parsed_slots"].tolist(),
                "opt_sources": dec_opt["sources"],
                "opt_parse_ok": dec_opt["parse_ok"].tolist(),
                "opt_bm_ok": dec_opt["bm_ok"].tolist(),
                "opt_parsed_slots": dec_opt["parsed_slots"].tolist(),
            },
        )
        log(f"  [{tag}] Decoded {len(val_dec_idx)+40} unchanged-decoder sequences in {time.time()-t_dec:.1f}s")

    # 3. Fit OLS, grouped-CV Ridge, MLP-1h(128), MLP-2h(128,128) strictly on Z_train
    t_fit = time.time()
    m_ols = LinearRegressor(alpha=0.0).fit(Z_train, Y_train)
    m_ridge, ridge_cv = fit_ridge_grouped_cv(Z_train, Y_train, train_cells)
    m_mlp1, mlp1_cv = fit_mlp_grouped_cv(Z_train, Y_train, train_cells, hidden=(128,), epochs=450)
    m_mlp2, mlp2_cv = fit_mlp_grouped_cv(Z_train, Y_train, train_cells, hidden=(128, 128), epochs=450)
    regressors = {
        "linear_ols": m_ols,
        "linear_ridge": m_ridge,
        "mlp_1h_128": m_mlp1,
        "mlp_2h_128": m_mlp2,
    }
    log(
        f"  [{tag}] Regressors fit in {time.time()-t_fit:.1f}s "
        f"(ridge α={ridge_cv['best_alpha']}, mlp1 wd={mlp1_cv['best_weight_decay']}, mlp2 wd={mlp2_cv['best_weight_decay']})"
    )

    val_all_600 = {"probe_head": score_slot_predictions(Y_val, probe_val)}
    val_paired_256 = {
        "probe_head": score_slot_predictions(Y_val[val_dec_idx], probe_val[val_dec_idx]),
        "text_decoder_unchanged": {
            **score_slot_predictions(Y_val[val_dec_idx], dec_val["parsed_slots"], valid_mask=dec_val["bm_ok"]),
            "parse_valid_rate": float(np.mean(dec_val["parse_ok"])),
            "family_is_bm_rate": float(np.mean(dec_val["bm_ok"])),
        },
    }
    train_fit = {}
    for rname, reg in regressors.items():
        train_fit[rname] = score_slot_predictions(Y_train, reg.predict(Z_train))
        pv = reg.predict(Z_val)
        val_all_600[rname] = score_slot_predictions(Y_val, pv)
        val_paired_256[rname] = score_slot_predictions(Y_val[val_dec_idx], pv[val_dec_idx])

    for rname in ("probe_head", "linear_ols", "linear_ridge", "mlp_1h_128", "mlp_2h_128", "text_decoder_unchanged"):
        m = val_paired_256[rname]
        if m.get("n_valid", 0) == 0:
            log(f"  [{tag}] VAL(256) {rname:22s}: 0 valid")
            continue
        f0, bw, ed = m["per_slot"]["f0"], m["per_slot"]["bw"], m["per_slot"]["edge"]
        log(
            f"  [{tag}] VAL(256) {rname:22s}: f0_med={f0['abs_err_norm']['median']:.4f} ({f0['abs_err_hz']['median']:5.2f}Hz, "
            f"p90={f0['abs_err_norm']['p90']:.4f}, <=.003:{f0['frac_le_0.003_norm']:.3f}, R2={f0['r2']:.4f}) | "
            f"bw_med={bw['abs_err_norm']['median']:.4f} (R2={bw['r2']:.4f}) | "
            f"edge_med={ed['abs_err_norm']['median']:.4f} (R2={ed['r2']:.4f})"
        )

    # 4. 1D [61-161 Hz] f0-band holdout check
    Z_all2400 = np.concatenate([Z_train, Z_val], axis=0)
    Y_all2400 = np.concatenate([Y_train, Y_val], axis=0)
    f0_lo, f0_hi, f0_guard = 0.68, 0.84, 0.015
    f0_val_mask = (Y_all2400[:, 0] >= f0_lo) & (Y_all2400[:, 0] <= f0_hi)
    f0_tr_mask = (Y_all2400[:, 0] <= f0_lo - f0_guard) | (Y_all2400[:, 0] >= f0_hi + f0_guard)
    f0_holdout = {"band_norm": [f0_lo, f0_hi], "n_train": int(f0_tr_mask.sum()), "n_val": int(f0_val_mask.sum()), "models": {}}
    with torch.no_grad():
        _, s_f0v = bundle.probes(torch.as_tensor(Z_all2400[f0_val_mask], dtype=torch.float32))
        f0_holdout["models"]["probe_head"] = score_slot_predictions(Y_all2400[f0_val_mask], s_f0v[:, BM_FID, :3].numpy())
    for rname, reg in [
        ("linear_ols", LinearRegressor(0.0).fit(Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask])),
        ("linear_ridge", LinearRegressor(ridge_cv["best_alpha"]).fit(Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask])),
        ("mlp_1h_128", MLPRegressor((128,), mlp1_cv["best_weight_decay"], 450, 3e-3, 0).fit(Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask])),
    ]:
        f0_holdout["models"][rname] = score_slot_predictions(Y_all2400[f0_val_mask], reg.predict(Z_all2400[f0_val_mask]))

    # 5. Static functional reconstruction on 20 optimal B3 (band_mask, band_mask) episodes
    dec_opt_gaps = []
    dec_opt_valid = 0
    for i, ep in enumerate(episodes):
        if dec_opt["parse_ok"][2 * i] and dec_opt["parse_ok"][2 * i + 1]:
            try:
                sc = float(si_snr(run_cascade([dec_opt["sources"][2 * i], dec_opt["sources"][2 * i + 1]], ep.x), ep.s))
                dec_opt_gaps.append(float(oracle[i] - sc))
                dec_opt_valid += 1
            except LiteralExecError:
                dec_opt_gaps.append(float("nan"))
        else:
            dec_opt_gaps.append(float("nan"))

    static_func = {
        "true_optimal_b3": b3_opt["literal_gap_db"],
        "models": {
            "probe_head": {
                "functional_gap_db": score_functional_cascade(episodes, oracle, probe_opt),
                "slot_metrics_on_40_opt": score_slot_predictions(Y_opt, probe_opt),
                "probe_family_is_bm_rate": float(np.mean(probe_opt_fids == BM_FID)),
            },
            "text_decoder_unchanged": {
                "functional_gap_db": {**gap_stats(dec_opt_gaps), "valid_rate": dec_opt_valid / len(episodes)},
                "slot_metrics_on_40_opt": {
                    **score_slot_predictions(Y_opt, dec_opt["parsed_slots"], valid_mask=dec_opt["bm_ok"]),
                    "parse_valid_rate": float(np.mean(dec_opt["parse_ok"])),
                    "family_is_bm_rate": float(np.mean(dec_opt["bm_ok"])),
                },
            },
        },
    }
    for rname, reg in regressors.items():
        po = reg.predict(Z_opt)
        static_func["models"][rname] = {
            "functional_gap_db": score_functional_cascade(episodes, oracle, po),
            "slot_metrics_on_40_opt": score_slot_predictions(Y_opt, po),
        }

    for rname in ("probe_head", "linear_ols", "linear_ridge", "mlp_1h_128", "mlp_2h_128", "text_decoder_unchanged"):
        fm = static_func["models"][rname]
        fg = fm["functional_gap_db"]
        sm = fm["slot_metrics_on_40_opt"]
        if sm.get("n_valid", 0) == 0 or fg["median"] is None:
            log(f"  [{tag}] STATIC B3 {rname:22s}: valid={fg['valid_rate']:.2f}")
            continue
        f0 = sm["per_slot"]["f0"]
        log(
            f"  [{tag}] STATIC B3 {rname:22s}: gap_med={fg['median']:+6.2f} dB "
            f"[p10={fg['p10']:+5.2f}, p90={fg['p90']:+5.2f}] (<=3dB:{fg['frac_le_3db']:.2f}, valid:{fg['valid_rate']:.2f}) | "
            f"f0_err={f0['abs_err_norm']['median']:.4f} ({f0['abs_err_hz']['median']:.2f}Hz, <=.003:{f0['frac_le_0.003_norm']:.3f})"
        )

    # 6. Edit-direction geometry & all-8-family parameter coverage
    geom_cov = eval_geometry_and_coverage(bundle, tag, corpus, pools)

    result = {
        "tag": tag,
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "sha256_12": sha12,
        "checkpoint_meta": bundle.meta,
        "sigma_lat": float(bundle.sigma_lat),
        "median_nn": float(bundle.median_nn),
        "median_inter": float(bundle.median_inter),
        "cv_selection": {"linear_ridge": ridge_cv, "mlp_1h_128": mlp1_cv, "mlp_2h_128": mlp2_cv},
        "train_fit_metrics": train_fit,
        "val_all_600_metrics": val_all_600,
        "val_paired_256_metrics": val_paired_256,
        "f0_band_holdout_60_160hz": f0_holdout,
        "static_b3_functional_reconstruction": static_func,
        "geometry_and_all_family_coverage": geom_cov,
        "wall_seconds": time.time() - t0,
    }
    save_json(res_p, result)
    del bundle
    gc.collect()
    log(f"=== Part C [{tag}] finished in {result['wall_seconds']:.1f}s ===")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Part B & C: Controlled numerical supervision continuation & eval")
    ap.add_argument("--slot-weight", type=float, required=True, help="Fixed slot_mse multiplier chosen from Part A")
    ap.add_argument("--steps", type=int, default=250, help="Matched steps per arm")
    ap.add_argument("--batch-size", type=int, default=12, help="Matched shared-A batch size (50% bm / 50% other)")
    ap.add_argument("--lr", type=float, default=1e-4, help="Peak LR (with 20-step linear warmup) identical for both arms")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    corpus = load_corpus(REPO_ROOT / "runs" / "corpus")
    pools = build_safe_band_mask_pools(corpus)
    split = build_grouped_band_mask_split(
        corpus, n_train=1800, n_val=600, grid_shape=(10, 4, 4), val_cells_per_f0_bin=3, guard_margin=0.015, seed=20261230
    )
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=20)
    b3_opt = load_or_build_b3_optimal_bm(episodes, oracle, force=False)

    # Part B: Build identical step schedule and run both matched arms
    schedule = build_shared_step_schedule(corpus, pools, steps=args.steps, batch_size=args.batch_size, seed=args.seed)
    log(
        f"Part B matched schedule ready: steps={args.steps}, B={args.batch_size} "
        f"({schedule['n_bm_per_step']} bm + {schedule['n_other_per_step']} other per step), "
        f"lr={args.lr}, w_slot_control=1.0 vs w_slot_intervention={args.slot_weight}"
    )

    ckpt_ctrl = run_continuation_arm(
        "control", 1.0, corpus, schedule, args.steps, args.batch_size, args.lr, args.seed, force=args.force
    )
    ckpt_intv = run_continuation_arm(
        "intervention", args.slot_weight, corpus, schedule, args.steps, args.batch_size, args.lr, args.seed, force=args.force
    )

    # Part C: Evaluate orig_ae_main_10k, control, and intervention identically
    results = {
        "run_id": "sigprocgrad-enc-supervision-2026-12-31",
        "part_b_config": {
            "base_checkpoint": str(BASE_CKPT.relative_to(REPO_ROOT)),
            "base_sha256_12": hashlib.sha256(BASE_CKPT.read_bytes()).hexdigest()[:12],
            "w_slot_control": 1.0,
            "w_slot_intervention": float(args.slot_weight),
            "w_fam": 1.0,
            "lambda_edit": float(AE.lambda_edit),
            "w_disp": 0.5,
            "lambda_vic": float(AE.lambda_vic),
            "decoder_frozen": True,
            "steps_per_arm": args.steps,
            "batch_size": args.batch_size,
            "batch_mix": f"{schedule['n_bm_per_step']} band_mask + {schedule['n_other_per_step']} other-7-families (shared-A edits)",
            "lr_peak": args.lr,
            "lr_warmup_steps": 20,
            "lr_final": float(AE.lr_final),
            "weight_decay": float(AE.weight_decay),
            "grad_clip": float(AE.grad_clip),
            "seed": args.seed,
            "pool_sizes": schedule["pool_sizes"],
        },
        "grouped_split": split["meta"],
        "part_b_histories": {
            "control": json.loads((OUT_DIR / "history_control.json").read_text(encoding="utf-8")),
            "intervention": json.loads((OUT_DIR / "history_intervention.json").read_text(encoding="utf-8")),
        },
        "part_c_models": {},
    }
    for tag, ckpt_p in [
        ("orig_ae_main_10k", BASE_CKPT),
        ("control", ckpt_ctrl),
        ("intervention", ckpt_intv),
    ]:
        results["part_c_models"][tag] = eval_full_part_c_checkpoint(
            tag, ckpt_p, corpus, pools, split, episodes, oracle, b3_opt, n_val_decode=256, force=args.force
        )

    results["total_wall_seconds"] = time.time() - t_all
    save_json(DATA_DIR / "encoder_supervision_part_bc.json", results)

    # Write combined provenance manifest
    def _sh(cmd: str) -> str:
        return subprocess.check_output(cmd, shell=True, text=True).strip()

    part_a_summary = json.loads((DATA_DIR / "encoder_supervision_part_a.json").read_text(encoding="utf-8"))
    manifest = {
        "run_id": "sigprocgrad-enc-supervision-2026-12-31",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compute_budget": "CPU-only ($0 API / $0 GPU)",
        "wall_seconds_part_a": part_a_summary["wall_seconds"],
        "wall_seconds_part_bc": results["total_wall_seconds"],
        "total_wall_seconds": part_a_summary["wall_seconds"] + results["total_wall_seconds"],
        "herdr": {"host": platform.node(), "terminal": "t17", "space": "sigprocgrad / recovery-sprint"},
        "env": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "numpy": np.__version__,
        },
        "git_base_commit": "bb5cf49",
        "git_branch": _sh("git rev-parse --abbrev-ref HEAD"),
        "checkpoints": {
            "orig_ae_main_10k": {"path": "runs/ae/best.pt", "sha256_12": results["part_c_models"]["orig_ae_main_10k"]["sha256_12"]},
            "ae_traj_noDisp_1.5k_part_a_only": {
                "path": "runs/ae_traj/final.pt",
                "sha256_12": part_a_summary["checkpoints"]["ae_traj_noDisp_1.5k"]["sha256_12"],
            },
            "control": {"path": "runs/enc_sup_diag/ckpt_control.pt", "sha256_12": results["part_c_models"]["control"]["sha256_12"]},
            "intervention": {"path": "runs/enc_sup_diag/ckpt_intervention.pt", "sha256_12": results["part_c_models"]["intervention"]["sha256_12"]},
        },
        "frozen_test_set_status": "UNTOUCHED (runs/episodes/test.npz never opened or evaluated)",
        "commands": [
            ".venv/bin/python scripts/encoder_supervision_part_a.py --n-batches 8 --batch-size 16",
            f".venv/bin/python scripts/encoder_supervision_part_bc.py --slot-weight {args.slot_weight} --steps {args.steps} --batch-size {args.batch_size} --lr {args.lr}",
        ],
        "artifacts": {
            "script_part_a": "scripts/encoder_supervision_part_a.py",
            "script_part_bc": "scripts/encoder_supervision_part_bc.py",
            "data_part_a": "reports/data/encoder_supervision_part_a.json",
            "data_part_bc": "reports/data/encoder_supervision_part_bc.json",
            "report": "reports/encoder_supervision_diagnostic.md",
            "durable_log_gitignored": "runs/enc_sup_diag/run.log",
        },
    }
    save_json(REPO_ROOT / "reports" / "encoder_supervision_manifest.json", manifest)
    log(f"ALL PART B + C DONE in {results['total_wall_seconds']/60:.1f} min -> reports/data/encoder_supervision_part_bc.json")


if __name__ == "__main__":
    main()
