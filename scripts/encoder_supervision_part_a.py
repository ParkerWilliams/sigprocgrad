#!/usr/bin/env python3
"""Part A: Measure exact per-loss gradients reaching shared encoder parameters.

On identical ordinary training batches (and separately on band_mask-enriched
batches matching Part B's continuation batch distribution), measures the exact
separate gradients reaching shared encoder parameters from:
  1. Numeric parameter prediction loss (slot_mse: 0.5*(mse_clean + mse_noisy), w=1.0)
  2. Filter-family classification loss (fam_ce:   0.5*(ce_clean + ce_noisy),   w=1.0)
  3. Edit prediction loss              (edit:     abs+disp cosine,             w=1.0)
  4. Representation regularization     (vic:      VICReg var+cov,              w=0.1)
  5. Text reconstruction loss          (rec:      decoder CE on z_noisy.detach(), w=1.0 -> exact 0)

Records unweighted and actual weighted L2 norms, relative contributions,
per-submodule norms, and full pairwise cosine similarities across multiple
batches and both checkpoints (ae_main_10k and ae_traj_noDisp_1.5k).

Does NOT modify any existing checkpoints or touch runs/episodes/test.npz.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carrier.config import AE
from carrier.corpus import load_corpus
from carrier.grammar import FAMILY_BY_NAME
from carrier.models.decoder import reconstruction_loss
from carrier.models.predictor import edit_loss
from carrier.tokenizer import PAD
from carrier.train_ae import Batcher, load_bundle, vic_loss

OUT_DIR = REPO_ROOT / "runs" / "enc_sup_diag"
DATA_DIR = REPO_ROOT / "reports" / "data"
LOG_PATH = OUT_DIR / "run.log"
BM_FID = FAMILY_BY_NAME["band_mask"].fid

CHECKPOINTS = (
    ("ae_main_10k", REPO_ROOT / "runs" / "ae" / "best.pt", 0.5, 1.0, 0.1),
    ("ae_traj_noDisp_1.5k", REPO_ROOT / "runs" / "ae_traj" / "final.pt", 0.0, 1.0, 0.1),
)
LOSS_NAMES = ("slot_mse", "fam_ce", "edit", "vic", "rec")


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


def _trim_ids(ids: torch.Tensor) -> torch.Tensor:
    """Trim trailing all-PAD columns (bit-identical for Encoder/Decoder)."""
    non_pad = (ids != PAD).sum(dim=1)
    max_l = min(ids.shape[1], int(non_pad.max().item()) + 2)
    return ids[:, :max_l]


def _flatten_grads(grads: tuple[torch.Tensor | None, ...], params: list[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for g, p in zip(grads, params):
        if g is None:
            parts.append(torch.zeros(p.numel(), dtype=torch.float64))
        else:
            parts.append(g.detach().reshape(-1).double())
    return torch.cat(parts)


def _submodule_slices(named_params: list[tuple[str, torch.nn.Parameter]]) -> dict[str, list[tuple[int, int]]]:
    groups: dict[str, list[tuple[int, int]]] = {"embed": [], "body_early": [], "body_late": [], "head": []}
    offset = 0
    for name, p in named_params:
        n = p.numel()
        if name.startswith("token") or name.startswith("pos"):
            groups["embed"].append((offset, offset + n))
        elif name.startswith("body.layers.0") or name.startswith("body.layers.1") or name.startswith("body.layers.2"):
            groups["body_early"].append((offset, offset + n))
        elif name.startswith("body."):
            groups["body_late"].append((offset, offset + n))
        else:
            groups["head"].append((offset, offset + n))
        offset += n
    return groups


def _group_norm(vec: torch.Tensor, spans: list[tuple[int, int]]) -> float:
    s = 0.0
    for a, b in spans:
        v = vec[a:b]
        s += float(torch.dot(v, v).item())
    return float(np.sqrt(max(0.0, s)))


def _probe_split_losses(probes, z: torch.Tensor, fid: torch.Tensor, slots: torch.Tensor, mask: torch.Tensor):
    logits, all_slots = probes(z)
    ce = F.cross_entropy(logits, fid)
    picked = torch.gather(
        all_slots, 1, fid.view(-1, 1, 1).expand(-1, 1, all_slots.shape[-1])
    ).squeeze(1)
    se = ((picked - slots) ** 2) * mask
    mse = se.sum() / mask.sum().clamp_min(1)
    return ce, mse


def build_safe_band_mask_pools(corpus) -> dict:
    """Reproduce exact grouped split from scripts/precision_diagnostic.py to exclude val+guard."""
    from scripts.precision_diagnostic import build_grouped_band_mask_split

    split = build_grouped_band_mask_split(
        corpus, n_train=1800, n_val=600, grid_shape=(10, 4, 4), val_cells_per_f0_bin=3, guard_margin=0.015, seed=20261230
    )
    meta = split["meta"]
    val_cells = set(meta["val_cell_ids"])
    n0, n1, n2 = meta["grid_shape"]
    guard = meta["guard_margin_linf"]

    val_boxes = []
    for cid in val_cells:
        i0 = cid // (n1 * n2)
        rem = cid % (n1 * n2)
        i1, i2 = rem // n2, rem % n2
        val_boxes.append(
            (np.array([i0 / n0, i1 / n1, i2 / n2], dtype=np.float64), np.array([(i0 + 1) / n0, (i1 + 1) / n1, (i2 + 1) / n2], dtype=np.float64))
        )

    def _is_forbidden_bm(slots_3: np.ndarray) -> np.ndarray:
        b0 = np.clip((slots_3[:, 0] * n0).astype(int), 0, n0 - 1)
        b1 = np.clip((slots_3[:, 1] * n1).astype(int), 0, n1 - 1)
        b2 = np.clip((slots_3[:, 2] * n2).astype(int), 0, n2 - 1)
        cids = b0 * (n1 * n2) + b1 * n2 + b2
        forb = np.isin(cids, list(val_cells))
        for lo, hi in val_boxes:
            d_box = np.maximum(0.0, np.maximum(lo[None, :] - slots_3, slots_3 - hi[None, :])).max(axis=1)
            forb |= d_box < guard
        return forb

    tr = np.asarray(corpus.train_idx)
    fids = np.asarray(corpus.prog_fid[tr])
    bm_tr = tr[fids == BM_FID]
    bm_forb = _is_forbidden_bm(np.asarray(corpus.prog_slots_norm[bm_tr, :3], dtype=np.float64))
    safe_bm_prog = bm_tr[~bm_forb]
    other_prog = tr[fids != BM_FID]

    # Filter edits so neither A nor B lands in forbidden band_mask val+guard
    a_idx = np.asarray(corpus.edit_a_idx)
    a_fid = np.asarray(corpus.prog_fid[a_idx])
    b_fid = np.asarray(corpus.edit_b_fid)
    forb_edit = np.zeros(corpus.n_edits, dtype=bool)
    a_bm_pos = np.nonzero(a_fid == BM_FID)[0]
    forb_edit[a_bm_pos] |= _is_forbidden_bm(np.asarray(corpus.prog_slots_norm[a_idx[a_bm_pos], :3], dtype=np.float64))
    b_bm_pos = np.nonzero(b_fid == BM_FID)[0]
    forb_edit[b_bm_pos] |= _is_forbidden_bm(np.asarray(corpus.edit_b_slots_norm[b_bm_pos, :3], dtype=np.float64))

    safe_edit_mask = ~forb_edit
    bm_edit_idx = np.nonzero(safe_edit_mask & ((a_fid == BM_FID) | (b_fid == BM_FID)))[0]
    other_edit_idx = np.nonzero(safe_edit_mask & (a_fid != BM_FID) & (b_fid != BM_FID))[0]

    return {
        "safe_bm_prog": safe_bm_prog,
        "other_prog": other_prog,
        "bm_edit_idx": bm_edit_idx,
        "other_edit_idx": other_edit_idx,
        "n_forb_bm_prog": int(bm_forb.sum()),
        "n_forb_edits": int(forb_edit.sum()),
    }


def make_batches(corpus, pools: dict, mode: str, n_batches: int, batch_size: int, seed: int) -> list[dict]:
    """Generate deterministic identical batches reused across checkpoints."""
    rng = np.random.default_rng(seed)
    batcher = Batcher(corpus, "cpu", AE, seed=seed)
    batches = []
    for k in range(n_batches):
        if mode == "ordinary":
            p_idx = np.sort(corpus.train_idx[rng.integers(0, len(corpus.train_idx), batch_size)])
            e_idx = np.sort(rng.integers(0, corpus.n_edits, batch_size))
        elif mode == "bm_enriched_50_50":
            n_bm = batch_size // 2
            n_ot = batch_size - n_bm
            p_bm = pools["safe_bm_prog"][rng.integers(0, len(pools["safe_bm_prog"]), n_bm)]
            p_ot = pools["other_prog"][rng.integers(0, len(pools["other_prog"]), n_ot)]
            p_idx = np.sort(np.concatenate([p_bm, p_ot]))
            e_bm = pools["bm_edit_idx"][rng.integers(0, len(pools["bm_edit_idx"]), n_bm)]
            e_ot = pools["other_edit_idx"][rng.integers(0, len(pools["other_edit_idx"]), n_ot)]
            e_idx = np.sort(np.concatenate([e_bm, e_ot]))
        else:
            raise ValueError(mode)

        prog = batcher.programs(p_idx)
        a_idx = np.asarray(corpus.edit_a_idx[e_idx])
        ed = {
            "ids_a": batcher._ids(corpus.prog_bytes[a_idx], np.asarray(corpus.prog_len[a_idx])),
            "ids_b": batcher._ids(corpus.edit_b_bytes[e_idx], np.asarray(corpus.edit_b_len[e_idx])),
            "edit": torch.as_tensor(np.asarray(corpus.edit_vec[e_idx]).astype(np.float32)),
        }
        # Fixed unit Gaussian noise tensor so both checkpoints see identical noise draw scaled by sigma_lat
        noise_unit = torch.Generator(device="cpu").manual_seed(seed * 1000 + k)
        eps = torch.randn((batch_size, AE.d_z), generator=noise_unit, dtype=torch.float32)
        batches.append({"prog": prog, "ed": ed, "eps": eps})
    return batches


def measure_gradients_for_checkpoint(
    tag: str,
    ckpt_path: Path,
    w_disp: float,
    lambda_edit: float,
    lambda_vic: float,
    batches_by_mode: dict[str, list[dict]],
) -> dict:
    sha12 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:12]
    log(f"Part A [{tag}] ({ckpt_path.name}, sha={sha12}, w_disp={w_disp}, l_edit={lambda_edit}, l_vic={lambda_vic})")
    bundle = load_bundle(ckpt_path, device="cpu")
    for m in bundle.modules().values():
        m.train()

    named_enc = list(bundle.encoder.named_parameters())
    enc_params = [p for _, p in named_enc]
    sub_slices = _submodule_slices(named_enc)
    total_enc_params = sum(p.numel() for p in enc_params)

    weights = {
        "slot_mse": 1.0,
        "fam_ce": 1.0,
        "edit": float(lambda_edit),
        "vic": float(lambda_vic),
        "rec": 1.0,
    }

    mode_results = {}
    for mode, batches in batches_by_mode.items():
        per_batch = []
        for bi, b in enumerate(batches):
            t_b = time.time()
            prog, ed, eps = b["prog"], b["ed"], b["eps"]
            ids_p = _trim_ids(prog["ids"])
            ids_a = _trim_ids(ed["ids_a"])
            ids_b = _trim_ids(ed["ids_b"])

            g_unw: dict[str, torch.Tensor] = {}
            g_w: dict[str, torch.Tensor] = {}
            losses_scalar_unw: dict[str, float] = {}

            # 1) Edit loss graph ONLY (freed immediately after backward to keep peak RAM < 1.2 GB)
            z_a = bundle.encoder(ids_a).float()
            with torch.no_grad():
                z_b = bundle.encoder(ids_b).float()
            pred = bundle.predictor(z_a, ed["edit"])
            l_edit, edit_stats = edit_loss(pred, z_b.detach(), z_a, w_disp)
            losses_scalar_unw["edit"] = float(l_edit.item())
            gs_edit = torch.autograd.grad(l_edit, enc_params, retain_graph=False, allow_unused=True)
            g_unw["edit"] = _flatten_grads(gs_edit, enc_params)
            g_w["edit"] = g_unw["edit"] * weights["edit"]
            del z_a, z_b, pred, l_edit, gs_edit

            # 2) Program encoder graph ONLY for slot_mse, fam_ce, vic (freed before decoder)
            z = bundle.encoder(ids_p).float()
            z_noisy = z + eps * float(bundle.sigma_lat)
            z_noisy_det = z_noisy.detach()

            ce_c, mse_c = _probe_split_losses(bundle.probes, z, prog["fid"], prog["slots"], prog["mask"])
            ce_n, mse_n = _probe_split_losses(bundle.probes, z_noisy, prog["fid"], prog["slots"], prog["mask"])
            l_fam = 0.5 * (ce_c + ce_n)
            l_slot = 0.5 * (mse_c + mse_n)
            l_vic, _ = vic_loss(z, AE)
            losses_scalar_unw["slot_mse"] = float(l_slot.item())
            losses_scalar_unw["fam_ce"] = float(l_fam.item())
            losses_scalar_unw["vic"] = float(l_vic.item())

            for idx_k, (name, l_term) in enumerate((("slot_mse", l_slot), ("fam_ce", l_fam), ("vic", l_vic))):
                gs = torch.autograd.grad(l_term, enc_params, retain_graph=(idx_k < 2), allow_unused=True)
                vec = _flatten_grads(gs, enc_params)
                g_unw[name] = vec
                g_w[name] = vec * weights[name]
                del gs
            del z, z_noisy, ce_c, mse_c, ce_n, mse_n, l_fam, l_slot, l_vic

            # 3) Decoder graph ONLY on detached z_noisy (exact train_ae.py formula)
            logits = bundle.decoder(z_noisy_det, ids_p)
            l_rec = reconstruction_loss(logits.float(), ids_p, prog["len"], AE)
            losses_scalar_unw["rec"] = float(l_rec.item())
            dec_grads = torch.autograd.grad(l_rec, list(bundle.decoder.parameters()), retain_graph=True, allow_unused=True)
            dec_grad_norm = float(np.sqrt(sum(float(torch.dot(g.reshape(-1), g.reshape(-1))) for g in dec_grads if g is not None)))
            rec_enc_grads = torch.autograd.grad(l_rec, enc_params, retain_graph=False, allow_unused=True)
            rec_nonzero_tensors = sum(1 for g in rec_enc_grads if g is not None)
            assert rec_nonzero_tensors == 0, f"Expected 0 encoder grads from l_rec, got {rec_nonzero_tensors}"
            g_unw["rec"] = torch.zeros(total_enc_params, dtype=torch.float64)
            g_w["rec"] = torch.zeros(total_enc_params, dtype=torch.float64)
            del logits, l_rec, dec_grads, rec_enc_grads, z_noisy_det

            g_total = g_w["slot_mse"] + g_w["fam_ce"] + g_w["edit"] + g_w["vic"] + g_w["rec"]
            tot_norm = float(torch.linalg.norm(g_total).item())
            tot_sq = float(torch.dot(g_total, g_total).item())

            # Pairwise cosine matrix (among weighted grads; sign/direction identical for positive weights)
            cos_mat = {}
            for n1 in LOSS_NAMES:
                cos_mat[n1] = {}
                v1 = g_w[n1]
                nv1 = float(torch.linalg.norm(v1).item())
                for n2 in LOSS_NAMES:
                    v2 = g_w[n2]
                    nv2 = float(torch.linalg.norm(v2).item())
                    if nv1 > 0.0 and nv2 > 0.0:
                        cos_mat[n1][n2] = float(torch.dot(v1, v2).item() / (nv1 * nv2))
                    else:
                        cos_mat[n1][n2] = None

            sum_w_norms = sum(float(torch.linalg.norm(g_w[n]).item()) for n in LOSS_NAMES)
            entry = {
                "batch_idx": bi,
                "rec_enc_nonzero_tensors": rec_nonzero_tensors,
                "rec_dec_grad_norm": dec_grad_norm,
                "total_weighted_grad_norm": tot_norm,
                "scalar_loss_unweighted": {n: losses_scalar_unw[n] for n in LOSS_NAMES},
                "scalar_loss_weighted": {n: losses_scalar_unw[n] * weights[n] for n in LOSS_NAMES},
                "grad_norm_unweighted": {n: float(torch.linalg.norm(g_unw[n]).item()) for n in LOSS_NAMES},
                "grad_norm_weighted": {n: float(torch.linalg.norm(g_w[n]).item()) for n in LOSS_NAMES},
                "rel_norm_share": {
                    n: float(torch.linalg.norm(g_w[n]).item() / max(sum_w_norms, 1e-12)) for n in LOSS_NAMES
                },
                "ratio_to_total_norm": {
                    n: float(torch.linalg.norm(g_w[n]).item() / max(tot_norm, 1e-12)) for n in LOSS_NAMES
                },
                "dot_share_of_total_sq": {
                    n: float(torch.dot(g_w[n], g_total).item() / max(tot_sq, 1e-12)) for n in LOSS_NAMES
                },
                "cos_with_total": {
                    n: (
                        float(torch.dot(g_w[n], g_total).item() / (float(torch.linalg.norm(g_w[n]).item()) * tot_norm))
                        if float(torch.linalg.norm(g_w[n]).item()) > 0.0 and tot_norm > 0.0
                        else None
                    )
                    for n in LOSS_NAMES
                },
                "pairwise_cos": cos_mat,
                "submodule_weighted_norms": {
                    n: {sg: _group_norm(g_w[n], spans) for sg, spans in sub_slices.items()} for n in LOSS_NAMES
                },
                "edit_stats": edit_stats,
            }
            per_batch.append(entry)
            del g_unw, g_w, g_total
            gc.collect()
            if bi == 0 or bi == len(batches) - 1:
                log(
                    f"    [{tag}/{mode}] batch {bi+1}/{len(batches)} ({time.time()-t_b:.1f}s): "
                    f"||g_slot||={entry['grad_norm_weighted']['slot_mse']:.4f}, "
                    f"||g_fam||={entry['grad_norm_weighted']['fam_ce']:.4f}, "
                    f"||g_edit||={entry['grad_norm_weighted']['edit']:.4f}, "
                    f"||g_vic||={entry['grad_norm_weighted']['vic']:.4f}, "
                    f"||g_rec||={entry['grad_norm_weighted']['rec']:.4f}"
                )

        # Aggregate mean/std/median across batches
        def _agg(vals):
            arr = np.array([v for v in vals if v is not None], dtype=float)
            if len(arr) == 0:
                return {"mean": None, "std": None, "median": None}
            return {"mean": float(arr.mean()), "std": float(arr.std()), "median": float(np.median(arr))}

        summary = {
            "n_batches": len(per_batch),
            "batch_size": int(batches[0]["eps"].shape[0]),
            "weights": weights,
            "rec_verified_zero_all_batches": all(x["rec_enc_nonzero_tensors"] == 0 for x in per_batch),
            "rec_dec_grad_norm": _agg([x["rec_dec_grad_norm"] for x in per_batch]),
            "total_weighted_grad_norm": _agg([x["total_weighted_grad_norm"] for x in per_batch]),
            "scalar_loss_unweighted": {n: _agg([x["scalar_loss_unweighted"][n] for x in per_batch]) for n in LOSS_NAMES},
            "scalar_loss_weighted": {n: _agg([x["scalar_loss_weighted"][n] for x in per_batch]) for n in LOSS_NAMES},
            "grad_norm_unweighted": {n: _agg([x["grad_norm_unweighted"][n] for x in per_batch]) for n in LOSS_NAMES},
            "grad_norm_weighted": {n: _agg([x["grad_norm_weighted"][n] for x in per_batch]) for n in LOSS_NAMES},
            "rel_norm_share": {n: _agg([x["rel_norm_share"][n] for x in per_batch]) for n in LOSS_NAMES},
            "dot_share_of_total_sq": {n: _agg([x["dot_share_of_total_sq"][n] for x in per_batch]) for n in LOSS_NAMES},
            "cos_with_total": {n: _agg([x["cos_with_total"][n] for x in per_batch]) for n in LOSS_NAMES},
            "pairwise_cos": {
                n1: {n2: _agg([x["pairwise_cos"][n1][n2] for x in per_batch]) for n2 in LOSS_NAMES} for n1 in LOSS_NAMES
            },
            "submodule_weighted_norms": {
                n: {sg: _agg([x["submodule_weighted_norms"][n][sg] for x in per_batch]) for sg in sub_slices}
                for n in LOSS_NAMES
            },
            "ratio_non_slot_to_slot_norm": _agg(
                [
                    (x["grad_norm_weighted"]["edit"] + x["grad_norm_weighted"]["vic"] + x["grad_norm_weighted"]["fam_ce"])
                    / max(x["grad_norm_weighted"]["slot_mse"], 1e-12)
                    for x in per_batch
                ]
            ),
            "ratio_edit_to_slot_norm": _agg(
                [x["grad_norm_weighted"]["edit"] / max(x["grad_norm_weighted"]["slot_mse"], 1e-12) for x in per_batch]
            ),
            "ratio_vic_to_slot_norm": _agg(
                [x["grad_norm_weighted"]["vic"] / max(x["grad_norm_weighted"]["slot_mse"], 1e-12) for x in per_batch]
            ),
            "ratio_total_to_slot_norm": _agg(
                [x["total_weighted_grad_norm"] / max(x["grad_norm_weighted"]["slot_mse"], 1e-12) for x in per_batch]
            ),
            "per_batch": per_batch,
        }
        mode_results[mode] = summary

        log(f"  [{tag} / {mode}] (n={len(per_batch)}, B={summary['batch_size']})")
        for n in LOSS_NAMES:
            log(
                f"    {n:8s}: loss_w={summary['scalar_loss_weighted'][n]['mean']:.5f} | "
                f"||g_unw||={summary['grad_norm_unweighted'][n]['mean']:.4f} | "
                f"||g_w||={summary['grad_norm_weighted'][n]['mean']:.4f} "
                f"(share={100*summary['rel_norm_share'][n]['mean']:5.1f}%, "
                f"dot_sq={100*summary['dot_share_of_total_sq'][n]['mean']:+6.1f}%, "
                f"cos_tot={summary['cos_with_total'][n]['mean'] if summary['cos_with_total'][n]['mean'] is not None else 0.0:+.3f})"
            )
        def _fmt(v):
            return 0.0 if v is None else float(v)
        log(
            f"    Ratios vs slot_mse: edit/slot={_fmt(summary['ratio_edit_to_slot_norm']['mean']):.2f}x, "
            f"vic/slot={_fmt(summary['ratio_vic_to_slot_norm']['mean']):.2f}x, "
            f"total/slot={_fmt(summary['ratio_total_to_slot_norm']['mean']):.2f}x, "
            f"cos(slot,edit)={_fmt(summary['pairwise_cos']['slot_mse']['edit']['mean']):+.3f}, "
            f"cos(slot,vic)={_fmt(summary['pairwise_cos']['slot_mse']['vic']['mean']):+.3f}, "
            f"cos(slot,fam)={_fmt(summary['pairwise_cos']['slot_mse']['fam_ce']['mean']):+.3f}"
        )

    del bundle
    gc.collect()
    return {
        "tag": tag,
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "sha256_12": sha12,
        "total_encoder_params": total_enc_params,
        "w_disp": w_disp,
        "lambda_edit": lambda_edit,
        "lambda_vic": lambda_vic,
        "modes": mode_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Part A: Measure per-loss encoder gradients")
    ap.add_argument("--n-batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Starting Part A gradient audit (n_batches={args.n_batches}, B={args.batch_size}, seed={args.seed})")

    corpus = load_corpus(REPO_ROOT / "runs" / "corpus")
    pools = build_safe_band_mask_pools(corpus)
    log(
        f"Safe continuation pools verified: bm_prog={len(pools['safe_bm_prog'])} (excluded {pools['n_forb_bm_prog']} val+guard), "
        f"other_prog={len(pools['other_prog'])}, bm_edits={len(pools['bm_edit_idx'])}, "
        f"other_edits={len(pools['other_edit_idx'])} (excluded {pools['n_forb_edits']} edits touching val+guard)"
    )

    batches_by_mode = {
        "ordinary": make_batches(corpus, pools, "ordinary", args.n_batches, args.batch_size, args.seed),
        "bm_enriched_50_50": make_batches(corpus, pools, "bm_enriched_50_50", max(4, args.n_batches // 2), args.batch_size, args.seed + 100),
    }

    out = {
        "run_id": "sigprocgrad-enc-supervision-2026-12-31",
        "part": "A_gradient_audit",
        "n_batches_ordinary": args.n_batches,
        "n_batches_bm_enriched": max(4, args.n_batches // 2),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "note": "Saved checkpoints do not include separate EMA weights; EMA target equals current encoder weights under torch.no_grad().",
        "checkpoints": {},
    }
    for tag, ckpt_path, w_disp, l_edit, l_vic in CHECKPOINTS:
        out["checkpoints"][tag] = measure_gradients_for_checkpoint(
            tag, ckpt_path, w_disp, l_edit, l_vic, batches_by_mode
        )
    out["wall_seconds"] = time.time() - t0
    save_json(OUT_DIR / "part_a_gradients.json", out)
    save_json(DATA_DIR / "encoder_supervision_part_a.json", out)
    log(f"Part A finished in {out['wall_seconds']:.1f}s -> reports/data/encoder_supervision_part_a.json")


if __name__ == "__main__":
    main()
