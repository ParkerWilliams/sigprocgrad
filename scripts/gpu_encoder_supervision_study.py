#!/usr/bin/env python3
"""GPU runner for Option A: Capped 2-arm full-family encoder numerical supervision study.

Runs on an ephemeral RunPod GPU pod managed exclusively by `herdr-gpu`.
Never touches runs/episodes/test.npz.

Modes:
  --mode smoke : Minimal live ping (builds small scale=0.05 corpus, trains 50 steps
                 at B=256 bf16 on CUDA, measures exact steps/sec & peak VRAM, checks
                 Part A gradient balance, writes smoke_summary.json).
  --mode full  : Option A 2-arm 10k-step full-family study from scratch (B=256, bf16):
                   - arm1_mse_w40 : slot_loss='mse',       slot_weight=40.0
                   - arm2_sl1_w5  : slot_loss='smooth_l1', slot_weight=5.0, beta=0.005
                 (Both arms calibrated from CPU Part A to ~1.1x edit gradient norm
                 parity at |e| ~ 0.02-0.03; all other weights, architecture, tokenizer,
                 edit loss, VICReg, and detached TextDecoder loss unchanged.)
                 Saves step_05000.pt + final.pt + best.pt, runs Part A gradient
                 balance audit and exact Part C representation evaluation (grouped
                 band_mask split N=600/256, 1D [61-161 Hz] holdout, static B3 on
                 walk-dev 0..19, all-8-family coverage & G6/G5/G10 geometry) at both
                 step 5k and step 10k, writing all artifacts to --out-dir.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carrier.baselines import best_cascade
from carrier.config import AE, SALT_TRAIN
from carrier.corpus import build_corpus, load_corpus
from carrier.episode_loop import load_episodes_and_oracle
from carrier.exec_literal import LiteralExecError, run_cascade
from carrier.grammar import FAMILIES, Edit, apply_edit, sample_edit
from carrier.metrics import si_snr
from carrier.models.decoder import reconstruction_loss
from carrier.models.predictor import edit_loss
from carrier.render import render
from carrier.tokenizer import PAD, encode, ids_from_bytes
from carrier.train_ae import Batcher, load_bundle, probe_loss, train, vic_loss

from scripts.precision_diagnostic import (
    BM_FID,
    LinearRegressor,
    MLPRegressor,
    build_grouped_band_mask_split,
    decode_and_parse_bm,
    fit_mlp_grouped_cv,
    fit_ridge_grouped_cv,
    gap_stats,
    score_functional_cascade,
    score_slot_predictions,
)

LOSS_NAMES = ("slot", "fam_ce", "edit", "vic", "rec")


def save_json(path: Path, obj: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def log(msg: str, log_path: Path | None = None) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


@torch.no_grad()
def encode_chunked_dev(bundle, ids: torch.Tensor, chunk: int = 64) -> np.ndarray:
    bundle.encoder.eval()
    dev = bundle.device
    zs = []
    for start in range(0, ids.shape[0], chunk):
        sub = ids[start : start + chunk].to(dev)
        non_pad = (sub != PAD).sum(dim=1)
        max_l = min(sub.shape[1], int(non_pad.max().item()) + 2)
        zs.append(bundle.encoder(sub[:, :max_l]).float().cpu().numpy())
    return np.concatenate(zs, axis=0)


def measure_gradient_balance_gpu(
    bundle,
    corpus,
    *,
    slot_weight: float,
    slot_loss: str,
    slot_huber_beta: float,
    w_disp: float = 0.5,
    lambda_edit: float = 1.0,
    lambda_vic: float = 0.1,
    n_batches: int = 4,
    batch_size: int = 32,
    seed: int = 20261231,
) -> dict:
    """Measure exact per-loss shared-encoder gradients on ordinary batches (GPU/CPU)."""
    dev = bundle.device
    for m in bundle.modules().values():
        m.train()
    enc_params = list(bundle.encoder.parameters())
    rng = np.random.default_rng(seed)
    batcher = Batcher(corpus, dev, AE, seed=seed)

    rows = []
    for bi in range(n_batches):
        p_idx = np.sort(corpus.train_idx[rng.integers(0, len(corpus.train_idx), batch_size)])
        e_idx = np.sort(rng.integers(0, corpus.n_edits, batch_size))
        prog = batcher.programs(p_idx)
        a_idx = np.asarray(corpus.edit_a_idx[e_idx])
        ids_a = batcher._ids(corpus.prog_bytes[a_idx], np.asarray(corpus.prog_len[a_idx]))
        ids_b = batcher._ids(corpus.edit_b_bytes[e_idx], np.asarray(corpus.edit_b_len[e_idx]))
        evec = torch.as_tensor(np.asarray(corpus.edit_vec[e_idx]).astype(np.float32), device=dev)

        g_w: dict[str, torch.Tensor] = {}
        g_unw: dict[str, torch.Tensor] = {}
        scalars: dict[str, float] = {}

        # Edit
        za = bundle.encoder(ids_a).float()
        with torch.no_grad():
            zb = bundle.encoder(ids_b).float()
        l_edit, _ = edit_loss(bundle.predictor(za, evec), zb.detach(), za, w_disp)
        scalars["edit"] = float(l_edit.item())
        ge = torch.autograd.grad(l_edit, enc_params, allow_unused=True)
        g_unw["edit"] = torch.cat([g.detach().reshape(-1).double().cpu() if g is not None else torch.zeros(p.numel(), dtype=torch.float64) for g, p in zip(ge, enc_params)])
        g_w["edit"] = g_unw["edit"] * lambda_edit
        del za, zb, l_edit, ge

        # Program losses (slot, fam_ce, vic)
        z = bundle.encoder(prog["ids"]).float()
        g_gen = torch.Generator(device="cpu").manual_seed(seed * 100 + bi)
        eps = torch.randn((batch_size, AE.d_z), generator=g_gen, dtype=torch.float32).to(dev)
        zn = z + eps * float(bundle.sigma_lat)
        zn_det = zn.detach()

        def _split(zz):
            logits, all_s = bundle.probes(zz)
            ce = F.cross_entropy(logits, prog["fid"])
            pk = torch.gather(all_s, 1, prog["fid"].view(-1, 1, 1).expand(-1, 1, all_s.shape[-1])).squeeze(1)
            denom = prog["mask"].sum().clamp_min(1)
            if slot_loss == "mse":
                sl = (((pk - prog["slots"]) ** 2) * prog["mask"]).sum() / denom
            else:
                sl = (F.smooth_l1_loss(pk, prog["slots"], beta=slot_huber_beta, reduction="none") * prog["mask"]).sum() / denom
            return ce, sl

        ce_c, sl_c = _split(z)
        ce_n, sl_n = _split(zn)
        l_fam = 0.5 * (ce_c + ce_n)
        l_slot = 0.5 * (sl_c + sl_n)
        l_vic, _ = vic_loss(z, AE)
        scalars["slot"] = float(l_slot.item())
        scalars["fam_ce"] = float(l_fam.item())
        scalars["vic"] = float(l_vic.item())

        for idx_k, (name, term, w) in enumerate((("slot", l_slot, slot_weight), ("fam_ce", l_fam, 1.0), ("vic", l_vic, lambda_vic))):
            gs = torch.autograd.grad(term, enc_params, retain_graph=(idx_k < 2), allow_unused=True)
            v = torch.cat([g.detach().reshape(-1).double().cpu() if g is not None else torch.zeros(p.numel(), dtype=torch.float64) for g, p in zip(gs, enc_params)])
            g_unw[name] = v
            g_w[name] = v * w
        del z, zn, ce_c, sl_c, ce_n, sl_n, l_fam, l_slot, l_vic

        # Verify rec == 0 on encoder
        logits_rec = bundle.decoder(zn_det, prog["ids"])
        l_rec = reconstruction_loss(logits_rec.float(), prog["ids"], prog["len"], AE)
        scalars["rec"] = float(l_rec.item())
        rec_g = torch.autograd.grad(l_rec, enc_params, allow_unused=True)
        assert all(g is None for g in rec_g), "Expected zero encoder gradient from detached l_rec!"
        del logits_rec, l_rec, rec_g, zn_det

        g_tot = g_w["slot"] + g_w["fam_ce"] + g_w["edit"] + g_w["vic"]
        tot_n = float(torch.linalg.norm(g_tot).item())
        tot_sq = max(float(torch.dot(g_tot, g_tot).item()), 1e-18)
        n_slot = float(torch.linalg.norm(g_w["slot"]).item())
        n_edit = float(torch.linalg.norm(g_w["edit"]).item())
        n_vic = float(torch.linalg.norm(g_w["vic"]).item())
        n_fam = float(torch.linalg.norm(g_w["fam_ce"]).item())
        cos_se = float(torch.dot(g_w["slot"], g_w["edit"]).item() / max(n_slot * n_edit, 1e-18))

        rows.append(
            {
                "scalars": scalars,
                "norm_w": {"slot": n_slot, "fam_ce": n_fam, "edit": n_edit, "vic": n_vic, "rec": 0.0, "total": tot_n},
                "norm_unw": {k: float(torch.linalg.norm(g_unw[k]).item()) for k in ("slot", "fam_ce", "edit", "vic")},
                "dot_share_sq": {k: float(torch.dot(g_w[k], g_tot).item() / tot_sq) for k in ("slot", "fam_ce", "edit", "vic")},
                "edit_to_slot_w_ratio": n_edit / max(n_slot, 1e-12),
                "cos_slot_edit": cos_se,
            }
        )

    bundle.eval()
    return {
        "n_batches": n_batches,
        "batch_size": batch_size,
        "slot_weight": slot_weight,
        "slot_loss": slot_loss,
        "slot_huber_beta": slot_huber_beta,
        "rec_verified_zero": True,
        "mean_norm_w": {k: float(np.mean([r["norm_w"][k] for r in rows])) for k in ("slot", "fam_ce", "edit", "vic", "rec", "total")},
        "mean_dot_share_sq": {k: float(np.mean([r["dot_share_sq"][k] for r in rows])) for k in ("slot", "fam_ce", "edit", "vic")},
        "mean_edit_to_slot_w_ratio": float(np.mean([r["edit_to_slot_w_ratio"] for r in rows])),
        "mean_cos_slot_edit": float(np.mean([r["cos_slot_edit"] for r in rows])),
    }


def eval_geometry_and_coverage_dev(bundle, corpus, seed: int = 20261231) -> dict:
    """All-8-family coverage (G3, clean/noisy slot R^2, rank) + G6/G5/G10 geometry."""
    bundle.eval()
    dev = bundle.device
    batcher = Batcher(corpus, "cpu", AE, seed=seed)
    rng = np.random.default_rng(seed)

    ho = np.asarray(corpus.heldout_idx)
    ho_fids = np.asarray(corpus.prog_fid[ho])
    chosen = [np.sort(rng.choice(ho[ho_fids == fam.fid], size=min(64, int((ho_fids == fam.fid).sum())), replace=False)) for fam in FAMILIES]
    ho_idx = np.concatenate(chosen)
    ho_prog = batcher.programs(ho_idx)
    z_ho = encode_chunked_dev(bundle, ho_prog["ids"], chunk=64)
    z_ho_t = torch.as_tensor(z_ho, dtype=torch.float32, device=dev)
    g_n = torch.Generator(device="cpu").manual_seed(seed + 19)
    z_ho_noisy_t = z_ho_t + torch.randn(z_ho_t.shape, generator=g_n).to(dev) * float(bundle.sigma_lat)
    with torch.no_grad():
        logits_c, slots_c = bundle.probes(z_ho_t)
        logits_n, slots_n = bundle.probes(z_ho_noisy_t)
    pred_fid_c = logits_c.argmax(dim=-1).cpu().numpy()
    pred_fid_n = logits_n.argmax(dim=-1).cpu().numpy()
    slots_c_np = slots_c.cpu().numpy()
    slots_n_np = slots_n.cpu().numpy()
    true_fid = ho_prog["fid"].numpy()
    true_slots = ho_prog["slots"].numpy()

    zc = z_ho - z_ho.mean(axis=0, keepdims=True)
    ev = np.linalg.svd(zc.astype(np.float64), compute_uv=False) ** 2
    global_eff_rank = float((ev.sum() ** 2) / max((ev**2).sum(), 1e-18))

    per_family = {}
    all_r2_c, all_r2_n = [], []
    for fam in FAMILIES:
        m = true_fid == fam.fid
        zf = z_ho[m]
        zfc = zf - zf.mean(axis=0, keepdims=True)
        evf = np.linalg.svd(zfc.astype(np.float64), compute_uv=False) ** 2
        fam_rank = float((evf.sum() ** 2) / max((evf**2).sum(), 1e-18))
        sc, sn, st = slots_c_np[m, fam.fid, : fam.n_slots], slots_n_np[m, fam.fid, : fam.n_slots], true_slots[m, : fam.n_slots]
        sl_dict = {}
        for j, sl in enumerate(fam.slots):
            var = float(np.var(st[:, j]))
            r2c = float(1.0 - np.mean((sc[:, j] - st[:, j]) ** 2) / max(var, 1e-12))
            r2n = float(1.0 - np.mean((sn[:, j] - st[:, j]) ** 2) / max(var, 1e-12))
            all_r2_c.append(r2c)
            all_r2_n.append(r2n)
            sl_dict[sl.name] = {
                "r2_clean": r2c,
                "r2_noisy": r2n,
                "med_abs_err_clean": float(np.median(np.abs(sc[:, j] - st[:, j]))),
                "med_abs_err_noisy": float(np.median(np.abs(sn[:, j] - st[:, j]))),
            }
        per_family[fam.name] = {
            "n": int(m.sum()),
            "fam_acc_clean": float(np.mean(pred_fid_c[m] == fam.fid)),
            "fam_acc_noisy": float(np.mean(pred_fid_n[m] == fam.fid)),
            "eff_rank": fam_rank,
            "n_slots": fam.n_slots,
            "slots": sl_dict,
        }

    def _synth_edits(prog_indices, n_edits, only_same_family, seed_e):
        erng = np.random.default_rng(seed_e)
        ia, ib, ev_l = [], [], []
        for _ in range(n_edits):
            prog_a = corpus.program(int(prog_indices[erng.integers(0, len(prog_indices))]))
            fam = FAMILIES[prog_a.fid]
            if only_same_family:
                slot = int(erng.integers(0, fam.n_slots))
                step = float(np.exp(erng.uniform(np.log(0.01), np.log(0.30))))
                sign = 1.0 if erng.random() < 0.5 else -1.0
                cur = prog_a.norm()[slot]
                if cur + sign * step > 1.0 or cur + sign * step < 0.0:
                    sign = -sign
                ed = Edit(kind="param_nudge", slot=slot, magnitude=float(np.clip(sign * step, -1.0, 1.0)))
            else:
                ed = sample_edit(erng, prog_a)
            prog_b = apply_edit(prog_a, ed)
            ia.append(encode(render(prog_a)))
            ib.append(encode(render(prog_b)))
            ev_l.append(ed.to_vector())
        return torch.as_tensor(np.stack(ia)), torch.as_tensor(np.stack(ib)), torch.as_tensor(np.stack(ev_l), dtype=torch.float32)

    bm_ho = ho[ho_fids == BM_FID]
    ia_all, ib_all, ev_all = _synth_edits(ho, 256, False, seed + 302)
    ia_bm, ib_bm, ev_bm = _synth_edits(bm_ho, 160, True, seed + 301)

    def _score_edits(ia, ib, ev_t):
        za = torch.as_tensor(encode_chunked_dev(bundle, ia, chunk=64), dtype=torch.float32, device=dev)
        zb = torch.as_tensor(encode_chunked_dev(bundle, ib, chunk=64), dtype=torch.float32, device=dev)
        with torch.no_grad():
            pred = bundle.predictor(za, ev_t.to(dev))
            dir_cos = F.cosine_similarity(pred - za, zb - za, dim=-1).cpu().numpy()
            sim = F.normalize(pred, dim=-1) @ F.normalize(zb, dim=-1).T
            top1 = float((sim.argmax(dim=-1) == torch.arange(len(sim), device=dev)).float().mean().item())
            dz_n = torch.linalg.norm(zb - za, dim=-1).cpu().numpy()
        return {
            "n": int(len(za)),
            "edit_direction_cos_mean": float(dir_cos.mean()),
            "edit_direction_cos_median": float(np.median(dir_cos)),
            "edit_top1": top1,
            "dz_norm_median": float(np.median(dz_n)),
        }

    # Jacobian alignment on 48 held-out band_mask programs
    bm_j_progs = [corpus.program(int(i)) for i in bm_ho[:48]]
    z_bm_j = torch.as_tensor(encode_chunked_dev(bundle, torch.as_tensor(np.stack([encode(render(p)) for p in bm_j_progs])), chunk=64), dtype=torch.float32, device=dev)
    jrng = np.random.default_rng(seed + 404)
    nb_ids, n_slots, n_ds = [], [], []
    for k, pa in enumerate(bm_j_progs):
        sl = k % 3
        u_a = pa.norm()
        mag = (1.0 if u_a[sl] < 0.5 else -1.0) * float(jrng.uniform(0.05, 0.15))
        pb = apply_edit(pa, Edit(kind="param_nudge", slot=sl, magnitude=mag))
        nb_ids.append(encode(render(pb)))
        n_slots.append(sl)
        n_ds.append(np.asarray(pb.norm(), dtype=np.float64) - np.asarray(u_a, dtype=np.float64))
    z_bm_b = torch.as_tensor(encode_chunked_dev(bundle, torch.as_tensor(np.stack(nb_ids)), chunk=64), dtype=torch.float32, device=dev)

    kappas, cos_dz_j, cos_jdz_ds, leaks, rowspaces, snrs = [], [], [], [], [], []
    for k in range(len(bm_j_progs)):
        zk = z_bm_j[k].detach().clone().requires_grad_(True)
        _, sl_out = bundle.probes(zk[None])
        s3 = sl_out[0, BM_FID, :3]
        J = np.stack([torch.autograd.grad(s3[j], zk, retain_graph=(j < 2))[0].detach().cpu().numpy().astype(np.float64) for j in range(3)], axis=0)
        sv = np.linalg.svd(J, compute_uv=False)
        if sv[-1] > 1e-12:
            kappas.append(float(sv[0] / sv[-1]))
        dz = (z_bm_b[k] - z_bm_j[k]).cpu().numpy().astype(np.float64)
        dz_n = float(np.linalg.norm(dz))
        if dz_n < 1e-12:
            continue
        sl, ds = n_slots[k], n_ds[k]
        jj = J[sl]
        if float(np.linalg.norm(jj)) > 1e-12:
            cos_dz_j.append(abs(float(np.dot(dz, jj) / (dz_n * float(np.linalg.norm(jj))))))
        jdz = J @ dz
        if float(np.linalg.norm(jdz)) > 1e-12 and float(np.linalg.norm(ds)) > 1e-12:
            cos_jdz_ds.append(float(np.dot(jdz, ds) / (float(np.linalg.norm(jdz)) * float(np.linalg.norm(ds)))))
        leaks.append(float(np.linalg.norm(np.delete(jdz, sl))) / max(abs(float(jdz[sl])), 1e-12))
        Q, _ = np.linalg.qr(J.T)
        rowspaces.append(float(np.linalg.norm(Q @ (Q.T @ dz)) / dz_n))
        r_dirs = jrng.normal(size=(8, dz.shape[0]))
        r_dirs = r_dirs / np.linalg.norm(r_dirs, axis=1, keepdims=True) * dz_n
        snrs.append(abs(float(jdz[sl])) / max(float(np.mean(np.abs(r_dirs @ jj))), 1e-12))

    return {
        "global_eff_rank": global_eff_rank,
        "overall_fam_acc_clean": float(np.mean(pred_fid_c == true_fid)),
        "overall_fam_acc_noisy": float(np.mean(pred_fid_n == true_fid)),
        "all_slots_r2_clean_mean": float(np.mean(all_r2_c)),
        "all_slots_r2_clean_min": float(np.min(all_r2_c)),
        "all_slots_r2_noisy_mean": float(np.mean(all_r2_n)),
        "all_slots_r2_noisy_min": float(np.min(all_r2_n)),
        "per_family": per_family,
        "edit_heldout_all_families": _score_edits(ia_all, ib_all, ev_all),
        "edit_heldout_band_mask_nudge": _score_edits(ia_bm, ib_bm, ev_bm),
        "band_mask_jacobian_alignment": {
            "kappa_median": float(np.median(kappas)) if kappas else None,
            "kappa_p90": float(np.percentile(kappas, 90)) if kappas else None,
            "cos_dz_Jslot_median": float(np.median(cos_dz_j)) if cos_dz_j else None,
            "cos_Jdz_ds_median": float(np.median(cos_jdz_ds)) if cos_jdz_ds else None,
            "cross_slot_leakage_median": float(np.median(leaks)) if leaks else None,
            "rowspace_frac_median": float(np.median(rowspaces)) if rowspaces else None,
            "edit_snr_vs_random_median": float(np.median(snrs)) if snrs else None,
        },
    }


def eval_checkpoint_full(
    tag: str,
    ckpt_path: Path,
    *,
    slot_weight: float,
    slot_loss: str,
    slot_huber_beta: float,
    corpus,
    split: dict,
    episodes,
    oracle: np.ndarray,
    b3_opt: dict,
    device: str,
    log_path: Path,
) -> dict:
    t0 = time.time()
    sha12 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:12]
    log(f"Evaluating [{tag}] ({ckpt_path.name}, sha={sha12}) on {device}...", log_path)
    bundle = load_bundle(ckpt_path, device=device)

    # 1. Part A gradient balance at this checkpoint
    grad_bal = measure_gradient_balance_gpu(
        bundle, corpus, slot_weight=slot_weight, slot_loss=slot_loss, slot_huber_beta=slot_huber_beta
    )
    bundle.eval()

    # 2. Encode band_mask grouped split + 40 opt B3 nodes
    tr_ids = torch.as_tensor(ids_from_bytes(np.asarray(corpus.prog_bytes[split["train_idx"]]), np.asarray(corpus.prog_len[split["train_idx"]])))
    va_ids = torch.as_tensor(ids_from_bytes(np.asarray(corpus.prog_bytes[split["val_idx"]]), np.asarray(corpus.prog_len[split["val_idx"]])))
    opt_ids = torch.as_tensor(np.stack([encode(s) for s in b3_opt["sources_flat"]]))

    Z_train = encode_chunked_dev(bundle, tr_ids, chunk=64)
    Z_val = encode_chunked_dev(bundle, va_ids, chunk=64)
    Z_opt = encode_chunked_dev(bundle, opt_ids, chunk=64)

    with torch.no_grad():
        lv, sv = bundle.probes(torch.as_tensor(Z_val, dtype=torch.float32, device=device))
        probe_val = sv[:, BM_FID, :3].cpu().numpy().astype(np.float64)
        lo, so = bundle.probes(torch.as_tensor(Z_opt, dtype=torch.float32, device=device))
        probe_opt = so[:, BM_FID, :3].cpu().numpy().astype(np.float64)
        probe_opt_fids = lo.argmax(dim=-1).cpu().numpy()

    Y_train, Y_val, Y_opt = split["train_slots"], split["val_slots"], np.asarray(b3_opt["slots_norm_flat"], dtype=np.float64)
    train_cells = split["train_cells"]

    # 3. Co-trained TextDecoder greedy decode on paired N=256 val + 40 opt
    val_dec_idx = np.linspace(0, len(Z_val) - 1, min(256, len(Z_val)), dtype=int)
    dec_val = decode_and_parse_bm(bundle, Z_val[val_dec_idx], chunk=64)
    dec_opt = decode_and_parse_bm(bundle, Z_opt, chunk=64)

    # 4. Regressors on Z_train (CPU — tiny 1800x64 fits in ~15s)
    m_ols = LinearRegressor(0.0).fit(Z_train, Y_train)
    m_ridge, ridge_cv = fit_ridge_grouped_cv(Z_train, Y_train, train_cells)
    m_mlp1, mlp1_cv = fit_mlp_grouped_cv(Z_train, Y_train, train_cells, hidden=(128,), epochs=450)
    m_mlp2, mlp2_cv = fit_mlp_grouped_cv(Z_train, Y_train, train_cells, hidden=(128, 128), epochs=450)
    regressors = {"linear_ols": m_ols, "linear_ridge": m_ridge, "mlp_1h_128": m_mlp1, "mlp_2h_128": m_mlp2}

    val_all_600 = {"probe_head": score_slot_predictions(Y_val, probe_val)}
    val_paired_256 = {
        "probe_head": score_slot_predictions(Y_val[val_dec_idx], probe_val[val_dec_idx]),
        "text_decoder": {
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

    # 5. 1D [61-161 Hz] holdout
    Z_all = np.concatenate([Z_train, Z_val], axis=0)
    Y_all = np.concatenate([Y_train, Y_val], axis=0)
    f0_val_m = (Y_all[:, 0] >= 0.68) & (Y_all[:, 0] <= 0.84)
    f0_tr_m = (Y_all[:, 0] <= 0.665) | (Y_all[:, 0] >= 0.855)
    f0_holdout = {"n_train": int(f0_tr_m.sum()), "n_val": int(f0_val_m.sum()), "models": {}}
    with torch.no_grad():
        _, s_f0 = bundle.probes(torch.as_tensor(Z_all[f0_val_m], dtype=torch.float32, device=device))
        f0_holdout["models"]["probe_head"] = score_slot_predictions(Y_all[f0_val_m], s_f0[:, BM_FID, :3].cpu().numpy())
    for rname, reg in [
        ("linear_ols", LinearRegressor(0.0).fit(Z_all[f0_tr_m], Y_all[f0_tr_m])),
        ("linear_ridge", LinearRegressor(ridge_cv["best_alpha"]).fit(Z_all[f0_tr_m], Y_all[f0_tr_m])),
        ("mlp_1h_128", MLPRegressor((128,), mlp1_cv["best_weight_decay"], 450, 3e-3, 0).fit(Z_all[f0_tr_m], Y_all[f0_tr_m])),
    ]:
        f0_holdout["models"][rname] = score_slot_predictions(Y_all[f0_val_m], reg.predict(Z_all[f0_val_m]))

    # 6. Static B3 functional reconstruction (walk-dev 0..19)
    dec_gaps, dec_v = [], 0
    for i, ep in enumerate(episodes):
        if dec_opt["parse_ok"][2 * i] and dec_opt["parse_ok"][2 * i + 1]:
            try:
                sc = float(si_snr(run_cascade([dec_opt["sources"][2 * i], dec_opt["sources"][2 * i + 1]], ep.x), ep.s))
                dec_gaps.append(float(oracle[i] - sc))
                dec_v += 1
            except LiteralExecError:
                dec_gaps.append(float("nan"))
        else:
            dec_gaps.append(float("nan"))

    static_func = {
        "true_optimal_b3": b3_opt["literal_gap_db"],
        "models": {
            "probe_head": {
                "functional_gap_db": score_functional_cascade(episodes, oracle, probe_opt),
                "slot_metrics_on_40_opt": score_slot_predictions(Y_opt, probe_opt),
                "probe_family_is_bm_rate": float(np.mean(probe_opt_fids == BM_FID)),
            },
            "text_decoder": {
                "functional_gap_db": {**gap_stats(dec_gaps), "valid_rate": dec_v / len(episodes)},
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

    # 7. Geometry & all-8-family coverage
    geom = eval_geometry_and_coverage_dev(bundle, corpus)

    ph_val = val_all_600["probe_head"]["per_slot"]["f0"]
    m1_val = val_all_600["mlp_1h_128"]["per_slot"]["f0"]
    ph_b3 = static_func["models"]["probe_head"]["functional_gap_db"]
    m1_b3 = static_func["models"]["mlp_1h_128"]["functional_gap_db"]
    dc_b3 = static_func["models"]["text_decoder"]["functional_gap_db"]
    log(
        f"  [{tag}] DONE ({time.time()-t0:.1f}s) | "
        f"val600 f0 med: probe={ph_val['abs_err_norm']['median']:.4f} (<=.003:{ph_val['frac_le_0.003_norm']:.3f}), "
        f"mlp1={m1_val['abs_err_norm']['median']:.4f} (<=.003:{m1_val['frac_le_0.003_norm']:.3f}) | "
        f"static B3: probe={ph_b3['median']:+.2f}dB (<=3:{ph_b3['frac_le_3db']:.2f}), "
        f"mlp1={m1_b3['median']:+.2f}dB (<=3:{m1_b3['frac_le_3db']:.2f}), "
        f"dec={dc_b3['median']:+.2f}dB | "
        f"all8 R2 mean={geom['all_slots_r2_clean_mean']:.4f} min={geom['all_slots_r2_clean_min']:.4f} | "
        f"G6_all={geom['edit_heldout_all_families']['edit_direction_cos_mean']:.3f} G6_bm={geom['edit_heldout_band_mask_nudge']['edit_direction_cos_mean']:.3f} | "
        f"edit/slot_w={grad_bal['mean_edit_to_slot_w_ratio']:.2f}x",
        log_path,
    )

    del bundle
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "tag": tag,
        "checkpoint": ckpt_path.name,
        "sha256_12": sha12,
        "gradient_balance": grad_bal,
        "train_fit_metrics": train_fit,
        "val_all_600_metrics": val_all_600,
        "val_paired_256_metrics": val_paired_256,
        "f0_band_holdout_60_160hz": f0_holdout,
        "static_b3_functional_reconstruction": static_func,
        "geometry_and_all_family_coverage": geom,
        "eval_wall_seconds": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU runner for Option A encoder numerical supervision study")
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/outputs"))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "gpu_run.log"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    log(
        f"Starting GPU study mode={args.mode} device={device} ({gpu_name}) "
        f"torch={torch.__version__} py={platform.python_version()} "
        f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')}",
        log_path,
    )
    if device != "cuda":
        raise RuntimeError("CUDA GPU expected on RunPod pod, but torch.cuda.is_available() is False!")

    t_all = time.time()

    if args.mode == "smoke":
        # Minimal live ping: quick scale=0.05 corpus + 50 full-batch (B=256) steps on CUDA
        corpus_dir = Path("/workspace/runs/corpus_smoke_gpu")
        if not (corpus_dir / "stats.json").exists():
            log("Building scale=0.05 smoke corpus...", log_path)
            build_corpus(corpus_dir, scale=0.05, verbose=True)
        corpus = load_corpus(corpus_dir)

        torch.cuda.reset_peak_memory_stats()
        t_tr = time.time()
        smoke_dir = Path("/workspace/runs/smoke_arm1")
        bundle = train(
            corpus_dir=corpus_dir,
            out_dir=smoke_dir,
            steps=50,
            batch_programs=args.batch,
            batch_edits=args.batch,
            device=device,
            seed=args.seed,
            log_every=10,
            eval_every=25,
            save_every=50,
            amp=True,
            w_displacement=0.5,
            slot_weight=40.0,
            slot_loss="mse",
        )
        tr_wall = time.time() - t_tr
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        steps_per_sec = 50.0 / max(tr_wall, 1e-6)
        est_10k_min = (10000.0 / max(steps_per_sec, 1e-6)) / 60.0

        grad_bal = measure_gradient_balance_gpu(
            bundle, corpus, slot_weight=40.0, slot_loss="mse", slot_huber_beta=0.005, n_batches=2, batch_size=32
        )
        summary = {
            "mode": "smoke",
            "status": "ok",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "batch_size": args.batch,
            "steps": 50,
            "train_wall_seconds": tr_wall,
            "steps_per_sec": steps_per_sec,
            "est_single_10k_arm_minutes": est_10k_min,
            "est_two_10k_arms_minutes": 2.0 * est_10k_min,
            "peak_vram_mb": peak_mb,
            "final_meta": bundle.meta,
            "gradient_balance_at_50": grad_bal,
            "total_wall_seconds": time.time() - t_all,
        }
        save_json(out_dir / "smoke_summary.json", summary)
        log(
            f"SMOKE OK: {steps_per_sec:.2f} steps/s | peak VRAM={peak_mb:.0f} MB | "
            f"est 10k arm={est_10k_min:.1f} min | est 2 arms={2*est_10k_min:.1f} min | "
            f"total={summary['total_wall_seconds']:.1f}s",
            log_path,
        )
        return

    # Full Option A study: 2 arms x 10k steps from scratch on full 150k corpus
    corpus_dir = Path("/workspace/runs/corpus")
    if not (corpus_dir / "stats.json").exists():
        log("Building full deterministic 150k corpus...", log_path)
        t_c = time.time()
        build_corpus(corpus_dir, scale=1.0, verbose=True)
        log(f"Corpus built in {time.time()-t_c:.1f}s", log_path)
    corpus = load_corpus(corpus_dir)

    log("Generating deterministic walk-dev episodes 0..19 + B3 optimal bm+bm...", log_path)
    t_ep = time.time()
    episodes, oracle = load_episodes_and_oracle("walk-dev", root=Path("/workspace/runs/episodes"), limit=20)
    res_b3 = best_cascade(episodes, (BM_FID, BM_FID), device="cpu")
    gaps_b3 = oracle - res_b3.si_snr_literal_db
    b3_opt = {
        "n_episodes": len(episodes),
        "literal_gap_db": gap_stats(gaps_b3),
        "sources_flat": [s for pair in res_b3.sources for s in pair],
        "slots_norm_flat": [list(p.norm()) for pair in res_b3.programs for p in pair],
    }
    log(f"B3 optimal bm+bm ready ({time.time()-t_ep:.1f}s): med gap = {b3_opt['literal_gap_db']['median']:.2f} dB", log_path)

    split = build_grouped_band_mask_split(
        corpus, n_train=1800, n_val=600, grid_shape=(10, 4, 4), val_cells_per_f0_bin=3, guard_margin=0.015, seed=20261230
    )

    arms = [
        {"name": "arm1_mse_w40", "slot_loss": "mse", "slot_weight": 40.0, "slot_huber_beta": 0.005},
        {"name": "arm2_sl1_w5", "slot_loss": "smooth_l1", "slot_weight": 5.0, "slot_huber_beta": 0.005},
    ]
    milestone_step = args.steps // 2

    ckpt_out_dir = out_dir / "checkpoints"
    ckpt_out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "mode": "full",
        "run_spec": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "steps": args.steps,
            "milestone_step": milestone_step,
            "batch": args.batch,
            "seed": args.seed,
            "w_disp": 0.5,
            "lambda_edit": 1.0,
            "lambda_vic": 0.1,
            "arms": arms,
        },
        "grouped_split": split["meta"],
        "b3_optimal_reference": b3_opt["literal_gap_db"],
        "arms": {},
    }

    for arm in arms:
        name = arm["name"]
        run_dir = Path("/workspace/runs") / name
        log(f"=== Training {name}: steps={args.steps}, B={args.batch}, {arm['slot_loss']} w={arm['slot_weight']} (beta={arm['slot_huber_beta']}) ===", log_path)
        torch.cuda.reset_peak_memory_stats()
        t_tr = time.time()
        train(
            corpus_dir=corpus_dir,
            out_dir=run_dir,
            steps=args.steps,
            batch_programs=args.batch,
            batch_edits=args.batch,
            device=device,
            seed=args.seed,
            log_every=200,
            eval_every=2000,
            save_every=2500,
            save_milestones=(milestone_step,),
            amp=True,
            w_displacement=0.5,
            slot_weight=arm["slot_weight"],
            slot_loss=arm["slot_loss"],
            slot_huber_beta=arm["slot_huber_beta"],
        )
        tr_wall = time.time() - t_tr
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        log(f"=== {name} trained in {tr_wall/60:.1f} min ({args.steps/max(tr_wall,1):.2f} steps/s, peak VRAM {peak_mb:.0f} MB) ===", log_path)

        # Copy compact checkpoints & history into out_dir immediately
        shutil.copy2(run_dir / "history.json", out_dir / f"history_{name}.json")
        m_ckpt = run_dir / f"step_{milestone_step:05d}.pt"
        f_ckpt = run_dir / "final.pt"
        shutil.copy2(m_ckpt, ckpt_out_dir / f"{name}_step{milestone_step}.pt")
        shutil.copy2(f_ckpt, ckpt_out_dir / f"{name}_final.pt")

        # Evaluate both step 5k and step 10k right on GPU
        ev_mid = eval_checkpoint_full(
            f"{name}_step{milestone_step}",
            m_ckpt,
            slot_weight=arm["slot_weight"],
            slot_loss=arm["slot_loss"],
            slot_huber_beta=arm["slot_huber_beta"],
            corpus=corpus,
            split=split,
            episodes=episodes,
            oracle=oracle,
            b3_opt=b3_opt,
            device=device,
            log_path=log_path,
        )
        ev_fin = eval_checkpoint_full(
            f"{name}_final",
            f_ckpt,
            slot_weight=arm["slot_weight"],
            slot_loss=arm["slot_loss"],
            slot_huber_beta=arm["slot_huber_beta"],
            corpus=corpus,
            split=split,
            episodes=episodes,
            oracle=oracle,
            b3_opt=b3_opt,
            device=device,
            log_path=log_path,
        )

        arm_rec = {
            **arm,
            "train_wall_seconds": tr_wall,
            "steps_per_sec": args.steps / max(tr_wall, 1e-6),
            "peak_vram_mb": peak_mb,
            "eval_milestone": ev_mid,
            "eval_final": ev_fin,
        }
        summary["arms"][name] = arm_rec
        save_json(out_dir / f"eval_{name}.json", arm_rec)
        # Update summary incrementally after each arm so partial runs still produce verified summary.json!
        summary["total_wall_seconds"] = time.time() - t_all
        save_json(out_dir / "summary.json", summary)

    log(f"ALL FULL STUDY COMPLETE in {summary['total_wall_seconds']/60:.1f} min -> {out_dir / 'summary.json'}", log_path)


if __name__ == "__main__":
    main()
