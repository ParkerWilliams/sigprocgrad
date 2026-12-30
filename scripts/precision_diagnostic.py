#!/usr/bin/env python3
"""CPU-only numerical precision diagnostic for fixed CARRIER encoder latents.

Answers one question without modifying any existing model weights or touching
the frozen test set:

    Does the unchanged encoder representation z = E(program) preserve the
    continuous numerical precision (~0.003 normalized f0 error) needed to
    reconstruct functioning band_mask code, or is that information absent?

Evaluates:
  1. Grouped parameter-neighborhood regression (linear OLS, grouped-CV Ridge,
     small 1-hidden-layer MLP matching ProbeHeads width, small 2-hidden-layer
     MLP) trained strictly on ordinary training-corpus band_mask programs with
     a strict L_inf guard band (>= 0.015 norm) between train and val cells,
     plus a strict 1D f0-band holdout sensitivity check.
  2. Exact paired comparison on identical held-out latent vectors z against the
     existing ProbeHeads and literal TextDecoder (all 3 continuous slots: f0,
     bw, edge; normalized & Hz errors, tails, R^2, precision target hit rates).
  3. Static functional reconstruction on walk-dev episodes 0..19: encode
     already-optimal B3 (band_mask, band_mask) programs with zero walk steps,
     predict parameters, render executable code, and score literal SI-SNR gap
     vs the frozen oracle (target: median <= 3.0 dB).
  4. Separate off-distribution readout comparison along existing on-family
     walks driven ONLY by the unchanged original ProbeHeads (never using the
     new regressors to steer or choose walk states).

Usage:
    .venv/bin/python scripts/precision_diagnostic.py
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
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carrier.baselines import best_cascade
from carrier.config import AE, SIGNAL, WALK, Episode
from carrier.corpus import load_corpus
from carrier.episode_loop import load_episodes_and_oracle
from carrier.exec_diff import apply_response, denorm_torch, response_diff, rfftfreq
from carrier.exec_literal import LiteralExecError, run_cascade
from carrier.grammar import FAMILIES, FAMILY_BY_NAME, Program, denormalize_slots
from carrier.metrics import si_snr, si_snr_torch
from carrier.render import ParseError, parse, render
from carrier.tokenizer import decode as tok_decode
from carrier.tokenizer import encode, ids_from_bytes
from carrier.train_ae import load_bundle
from carrier.walk import WalkProtocol, _lr_at

OUT_DIR = REPO_ROOT / "runs" / "precision_diag"
DATA_DIR = REPO_ROOT / "reports" / "data"
LOG_PATH = OUT_DIR / "run.log"

BM_FID = FAMILY_BY_NAME["band_mask"].fid
BM_FAMILY = FAMILIES[BM_FID]
BM_SLOTS = tuple(s.name for s in BM_FAMILY.slots)  # ("f0", "bw", "edge")

CHECKPOINTS = (
    ("ae_main_10k", REPO_ROOT / "runs" / "ae" / "best.pt", 0.01),
    ("ae_traj_noDisp_1.5k", REPO_ROOT / "runs" / "ae_traj" / "final.pt", 0.03),
)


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


def norm_to_phys_bm(u: np.ndarray) -> np.ndarray:
    """Vectorized normalized [N, 3] -> physical Hz [N, 3] for band_mask."""
    u_c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    out = np.empty_like(u_c)
    for j, sl in enumerate(BM_FAMILY.slots):
        if sl.log2:
            lo, hi = np.log2(sl.lo), np.log2(sl.hi)
            out[:, j] = 2.0 ** (lo + u_c[:, j] * (hi - lo))
        else:
            out[:, j] = sl.lo + u_c[:, j] * (sl.hi - sl.lo)
    return out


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
            "p95": None,
            "p99": None,
            "min": None,
            "max": None,
            "iqr": None,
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
        "p95": float(np.percentile(fin, 95)),
        "p99": float(np.percentile(fin, 99)),
        "min": float(fin.min()),
        "max": float(fin.max()),
        "iqr": p75 - p25,
    }


def gap_stats(vals: np.ndarray | list[float]) -> dict:
    st = dist_stats(vals)
    arr = np.asarray(vals, dtype=float)
    fin = arr[np.isfinite(arr)]
    st["frac_le_3db"] = float(np.mean(fin <= 3.0)) if len(fin) else 0.0
    st["frac_le_6db"] = float(np.mean(fin <= 6.0)) if len(fin) else 0.0
    return st


# --------------------------------------------------------------------------
# 1. Parameter-neighborhood grouped split (zero near-identical leakage)
# --------------------------------------------------------------------------


def build_grouped_band_mask_split(
    corpus,
    n_train: int = 1800,
    n_val: int = 600,
    grid_shape: tuple[int, int, int] = (10, 4, 4),
    val_cells_per_f0_bin: int = 3,
    guard_margin: float = 0.015,
    seed: int = 20261230,
) -> dict:
    """Create a parameter-neighborhood grouped split of ordinary train-corpus band_mask programs.

    Partitions [0, 1]^3 into 10x4x4 = 160 coarse 3D cells. Holds out 3 cells
    per f0 decile (30/160 = 18.75% of cells, covering the full f0 range) as
    validation neighborhoods. Drops any training candidate within L_inf
    distance ``guard_margin`` (0.015 = 5x the 0.003 target) of any held-out
    cell box so near-identical programs cannot straddle the train/val boundary.
    """
    rng = np.random.default_rng(seed)
    train_pool_all = np.asarray(corpus.train_idx)
    fids = np.asarray(corpus.prog_fid[train_pool_all])
    bm_indices = train_pool_all[fids == BM_FID]
    bm_slots = np.asarray(corpus.prog_slots_norm[bm_indices, :3], dtype=np.float64)

    n0, n1, n2 = grid_shape
    b0 = np.clip((bm_slots[:, 0] * n0).astype(int), 0, n0 - 1)
    b1 = np.clip((bm_slots[:, 1] * n1).astype(int), 0, n1 - 1)
    b2 = np.clip((bm_slots[:, 2] * n2).astype(int), 0, n2 - 1)
    cell_ids = b0 * (n1 * n2) + b1 * n2 + b2

    # Stratified holdout: 3 of 16 (bw, edge) cells per f0 decile -> 30 val cells
    val_cells = []
    for i0 in range(n0):
        sub_cells = [i0 * (n1 * n2) + i1 * n2 + i2 for i1 in range(n1) for i2 in range(n2)]
        chosen = rng.choice(sub_cells, size=val_cells_per_f0_bin, replace=False)
        val_cells.extend(int(c) for c in chosen)
    val_cell_set = set(val_cells)

    # Box bounds [lo, hi] for each val cell
    val_boxes = []
    for cid in val_cells:
        i0 = cid // (n1 * n2)
        rem = cid % (n1 * n2)
        i1, i2 = rem // n2, rem % n2
        lo = np.array([i0 / n0, i1 / n1, i2 / n2], dtype=np.float64)
        hi = np.array([(i0 + 1) / n0, (i1 + 1) / n1, (i2 + 1) / n2], dtype=np.float64)
        val_boxes.append((lo, hi))

    in_val = np.isin(cell_ids, list(val_cell_set))
    # Compute exact L_inf distance of each non-val point to the union of val cell boxes
    in_guard = np.zeros(len(bm_indices), dtype=bool)
    non_val_pos = np.nonzero(~in_val)[0]
    pts = bm_slots[non_val_pos]  # [M, 3]
    for lo, hi in val_boxes:
        # L_inf distance from point x to axis-aligned box [lo, hi]
        d_box = np.maximum(0.0, np.maximum(lo[None, :] - pts, pts - hi[None, :])).max(axis=1)
        in_guard[non_val_pos] |= d_box < guard_margin

    cand_train_pos = np.nonzero((~in_val) & (~in_guard))[0]
    cand_val_pos = np.nonzero(in_val)[0]

    pick_train_pos = np.sort(rng.choice(cand_train_pos, size=min(n_train, len(cand_train_pos)), replace=False))
    pick_val_pos = np.sort(rng.choice(cand_val_pos, size=min(n_val, len(cand_val_pos)), replace=False))

    train_idx = bm_indices[pick_train_pos]
    val_idx = bm_indices[pick_val_pos]
    train_slots = bm_slots[pick_train_pos]
    val_slots = bm_slots[pick_val_pos]
    train_cells = cell_ids[pick_train_pos]
    val_cells_arr = cell_ids[pick_val_pos]

    # Exact verification of minimum train-to-val parameter distances
    diff = np.abs(val_slots[:, None, :] - train_slots[None, :, :])  # [Nv, Nt, 3]
    d_linf = diff.max(axis=2).min(axis=1)
    d_l2 = np.sqrt((diff**2).sum(axis=2)).min(axis=1)

    assert float(d_linf.min()) >= guard_margin - 1e-12, f"Guard band violated: {d_linf.min()}"
    assert set(train_cells.tolist()).isdisjoint(set(val_cells_arr.tolist()))

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "train_slots": train_slots,
        "val_slots": val_slots,
        "train_cells": train_cells,
        "val_cells": val_cells_arr,
        "meta": {
            "source_pool": "runs/corpus train_idx filtered to band_mask only",
            "total_band_mask_in_corpus_train": int(len(bm_indices)),
            "grid_shape": list(grid_shape),
            "n_total_cells": int(n0 * n1 * n2),
            "n_val_cells": int(len(val_cells)),
            "n_train_cells": int(n0 * n1 * n2 - len(val_cells)),
            "val_cells_per_f0_bin": val_cells_per_f0_bin,
            "guard_margin_linf": guard_margin,
            "n_candidates_val": int(len(cand_val_pos)),
            "n_candidates_train_after_guard": int(len(cand_train_pos)),
            "n_dropped_by_guard": int(in_guard.sum()),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "seed": seed,
            "val_to_nearest_train_linf_min": float(d_linf.min()),
            "val_to_nearest_train_linf_median": float(np.median(d_linf)),
            "val_to_nearest_train_l2_min": float(d_l2.min()),
            "val_to_nearest_train_l2_median": float(np.median(d_l2)),
            "val_cell_ids": sorted(val_cells),
        },
    }


def grouped_kfold_splits(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic grouped K-fold by unique cell IDs."""
    uniq = np.array(sorted(set(int(g) for g in groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, n_splits)
    out = []
    for k in range(n_splits):
        va_mask = np.isin(groups, folds[k])
        tr_mask = ~va_mask
        out.append((np.nonzero(tr_mask)[0], np.nonzero(va_mask)[0]))
    return out


# --------------------------------------------------------------------------
# 2. Regression models (Linear OLS, Grouped-CV Ridge, Small MLPs)
# --------------------------------------------------------------------------


class LinearRegressor:
    def __init__(self, alpha: float = 0.0):
        self.alpha = float(alpha)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.W_: np.ndarray | None = None  # [D, 3]
        self.b_: np.ndarray | None = None  # [3]

    def fit(self, Z: np.ndarray, Y: np.ndarray) -> "LinearRegressor":
        Z64 = np.asarray(Z, dtype=np.float64)
        Y64 = np.asarray(Y, dtype=np.float64)
        self.mean_ = Z64.mean(axis=0)
        self.std_ = np.maximum(Z64.std(axis=0), 1e-8)
        Xs = (Z64 - self.mean_) / self.std_
        yc = Y64 - Y64.mean(axis=0, keepdims=True)
        self.b_ = Y64.mean(axis=0)
        if self.alpha <= 0.0:
            self.W_, _, _, _ = np.linalg.lstsq(Xs, yc, rcond=None)
        else:
            d = Xs.shape[1]
            A = Xs.T @ Xs + self.alpha * np.eye(d, dtype=np.float64)
            self.W_ = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z64 = np.asarray(Z, dtype=np.float64)
        Xs = (Z64 - self.mean_) / self.std_
        return Xs @ self.W_ + self.b_


def fit_ridge_grouped_cv(Z: np.ndarray, Y: np.ndarray, groups: np.ndarray) -> tuple[LinearRegressor, dict]:
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    folds = grouped_kfold_splits(groups, n_splits=5, seed=101)
    scores = {}
    for a in alphas:
        mses = []
        for tr, va in folds:
            m = LinearRegressor(alpha=a).fit(Z[tr], Y[tr])
            pred = m.predict(Z[va])
            mses.append(float(np.mean((pred - Y[va]) ** 2)))
        scores[str(a)] = float(np.mean(mses))
    best_a = min(alphas, key=lambda a: scores[str(a)])
    model = LinearRegressor(alpha=best_a).fit(Z, Y)
    return model, {"best_alpha": best_a, "cv_mse_by_alpha": scores}


class SmallMLP(nn.Module):
    def __init__(self, d_in: int = 64, hidden: tuple[int, ...] = (128,), d_out: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        prev = d_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.GELU())
            prev = h
        layers.append(nn.Linear(prev, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPRegressor:
    def __init__(self, hidden: tuple[int, ...] = (128,), weight_decay: float = 1e-3, epochs: int = 500, lr: float = 3e-3, seed: int = 0):
        self.hidden = hidden
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.net_: SmallMLP | None = None
        self.n_params_: int = 0

    def fit(self, Z: np.ndarray, Y: np.ndarray, Z_es: np.ndarray | None = None, Y_es: np.ndarray | None = None) -> "MLPRegressor":
        torch.manual_seed(self.seed)
        Z64 = np.asarray(Z, dtype=np.float64)
        Y64 = np.asarray(Y, dtype=np.float64)
        self.mean_ = Z64.mean(axis=0)
        self.std_ = np.maximum(Z64.std(axis=0), 1e-8)
        X_tr = torch.as_tensor((Z64 - self.mean_) / self.std_, dtype=torch.float32)
        y_tr = torch.as_tensor(Y64, dtype=torch.float32)

        net = SmallMLP(Z64.shape[1], self.hidden, Y64.shape[1])
        self.n_params_ = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        X_v = y_v = None
        best_state = None
        best_loss = float("inf")
        if Z_es is not None and Y_es is not None:
            X_v = torch.as_tensor((np.asarray(Z_es, dtype=np.float64) - self.mean_) / self.std_, dtype=torch.float32)
            y_v = torch.as_tensor(np.asarray(Y_es, dtype=np.float64), dtype=torch.float32)

        bs = 128
        n = X_tr.shape[0]
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 7)
        for ep in range(self.epochs):
            lr_cur = 1e-4 + 0.5 * (self.lr - 1e-4) * (1.0 + math.cos(math.pi * ep / max(1, self.epochs)))
            for g in opt.param_groups:
                g["lr"] = lr_cur
            perm = torch.randperm(n, generator=gen)
            net.train()
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(net(X_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
            if X_v is not None:
                net.eval()
                with torch.no_grad():
                    vl = float(F.mse_loss(net(X_v), y_v))
                if vl < best_loss:
                    best_loss = vl
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        assert self.net_ is not None
        Z64 = np.asarray(Z, dtype=np.float64)
        Xs = torch.as_tensor((Z64 - self.mean_) / self.std_, dtype=torch.float32)
        with torch.no_grad():
            return self.net_(Xs).numpy().astype(np.float64)


def fit_mlp_grouped_cv(
    Z: np.ndarray, Y: np.ndarray, groups: np.ndarray, hidden: tuple[int, ...], epochs: int = 450
) -> tuple[MLPRegressor, dict]:
    wds = [1e-4, 1e-3, 1e-2]
    folds = grouped_kfold_splits(groups, n_splits=5, seed=202)
    cv_mse = {}
    for wd in wds:
        mses = []
        # 3 inner folds for fast CPU selection
        for k, (tr, va) in enumerate(folds[:3]):
            m = MLPRegressor(hidden=hidden, weight_decay=wd, epochs=300, lr=3e-3, seed=k).fit(
                Z[tr], Y[tr], Z_es=Z[va], Y_es=Y[va]
            )
            pred = m.predict(Z[va])
            mses.append(float(np.mean((pred - Y[va]) ** 2)))
        cv_mse[str(wd)] = float(np.mean(mses))
    best_wd = min(wds, key=lambda w: cv_mse[str(w)])
    # Refit on full training neighborhoods (using an internal 10% cell holdout? No: full train with tuned wd and fixed epochs so no val data lost!)
    model = MLPRegressor(hidden=hidden, weight_decay=best_wd, epochs=epochs, lr=3e-3, seed=0).fit(Z, Y)
    return model, {"hidden": list(hidden), "n_params": model.n_params_, "best_weight_decay": best_wd, "cv_mse_by_wd": cv_mse}


# --------------------------------------------------------------------------
# 3. Evaluation metrics for band_mask slots (all 3 continuous parameters)
# --------------------------------------------------------------------------


def score_slot_predictions(y_true_norm: np.ndarray, y_pred_raw: np.ndarray, valid_mask: np.ndarray | None = None) -> dict:
    """Comprehensive metrics for all 3 band_mask continuous slots (normalized & Hz)."""
    y_true = np.asarray(y_true_norm, dtype=np.float64)
    y_pred = np.asarray(y_pred_raw, dtype=np.float64)
    if valid_mask is None:
        valid_mask = np.all(np.isfinite(y_pred), axis=1)
    n_total = int(len(y_true))
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return {"n_total": n_total, "n_valid": 0}

    yt = y_true[valid_mask]
    yp_raw = y_pred[valid_mask]
    oob_frac = float(np.mean((yp_raw < 0.0) | (yp_raw > 1.0)))
    yp = np.clip(yp_raw, 0.0, 1.0)

    yt_hz = norm_to_phys_bm(yt)
    yp_hz = norm_to_phys_bm(yp)

    per_slot = {}
    abs_err_norm = np.abs(yp - yt)
    abs_err_hz = np.abs(yp_hz - yt_hz)
    for j, name in enumerate(BM_SLOTS):
        var = float(np.var(yt[:, j]))
        mse = float(np.mean((yp[:, j] - yt[:, j]) ** 2))
        r2 = 1.0 - mse / var if var > 0 else float("nan")
        en = abs_err_norm[:, j]
        eh = abs_err_hz[:, j]
        entry = {
            "r2": r2,
            "rmse_norm": float(np.sqrt(mse)),
            "abs_err_norm": dist_stats(en),
            "abs_err_hz": dist_stats(eh),
            "frac_le_0.002_norm": float(np.mean(en <= 0.002)),
            "frac_le_0.003_norm": float(np.mean(en <= 0.003)),
            "frac_le_0.010_norm": float(np.mean(en <= 0.010)),
        }
        if name == "f0":
            rel_pct = 100.0 * eh / np.maximum(yt_hz[:, j], 1e-9)
            entry["rel_err_pct"] = dist_stats(rel_pct)
            entry["frac_le_1hz"] = float(np.mean(eh <= 1.0))
            entry["frac_le_2hz"] = float(np.mean(eh <= 2.0))
        per_slot[name] = entry

    max_err_all = abs_err_norm.max(axis=1)
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "valid_rate": n_valid / max(1, n_total),
        "raw_oob_frac": oob_frac,
        "all_3_slots_le_0.003": float(np.mean(max_err_all <= 0.003)),
        "all_3_slots_le_0.010": float(np.mean(max_err_all <= 0.010)),
        "max_slot_err_norm": dist_stats(max_err_all),
        "per_slot": per_slot,
    }


def score_functional_cascade(
    episodes: list[Episode], oracle: np.ndarray, pred_norm_flat: np.ndarray, valid_flat: np.ndarray | None = None
) -> dict:
    """Render predicted (band_mask, band_mask) parameters and score literal execution."""
    b = len(episodes)
    assert len(pred_norm_flat) == 2 * b
    gaps = []
    n_valid = 0
    for i, ep in enumerate(episodes):
        if valid_flat is not None and (not valid_flat[2 * i] or not valid_flat[2 * i + 1]):
            gaps.append(float("nan"))
            continue
        srcs = []
        for node in range(2):
            u = np.clip(pred_norm_flat[2 * i + node], 0.0, 1.0)
            prog = Program(BM_FID, denormalize_slots(BM_FID, u))
            srcs.append(render(prog))
        try:
            sc = float(si_snr(run_cascade(srcs, ep.x), ep.s))
            gaps.append(float(oracle[i] - sc))
            n_valid += 1
        except LiteralExecError:
            gaps.append(float("nan"))
    out = gap_stats(gaps)
    out["valid_rate"] = n_valid / b
    out["per_episode_gaps"] = [float(g) if np.isfinite(g) else None for g in gaps]
    return out


# --------------------------------------------------------------------------
# 4. Encoding & caching helpers
# --------------------------------------------------------------------------


@torch.no_grad()
def encode_chunked(bundle, ids: torch.Tensor, chunk: int = 32) -> np.ndarray:
    zs = []
    for start in range(0, ids.shape[0], chunk):
        zs.append(bundle.encoder(ids[start : start + chunk]).float().cpu().numpy())
    return np.concatenate(zs, axis=0)


@torch.no_grad()
def decode_and_parse_bm(bundle, z_np: np.ndarray, chunk: int = 32) -> dict:
    """Run literal TextDecoder.greedy on z_np and parse back (fid, slots_norm, src)."""
    z_t = torch.as_tensor(z_np, dtype=torch.float32, device=bundle.device)
    n = len(z_np)
    srcs = []
    parsed_fids = np.full(n, -1, dtype=int)
    parsed_slots = np.full((n, 3), np.nan, dtype=np.float64)
    parse_ok = np.zeros(n, dtype=bool)
    bm_ok = np.zeros(n, dtype=bool)

    for start in range(0, n, chunk):
        ids_dec = bundle.decoder.greedy(z_t[start : start + chunk], use_cache=True).cpu().numpy()
        for k, row in enumerate(ids_dec):
            idx = start + k
            try:
                src = tok_decode(row)
                prog = parse(src)
                srcs.append(src)
                parse_ok[idx] = True
                parsed_fids[idx] = prog.fid
                if prog.fid == BM_FID:
                    bm_ok[idx] = True
                    parsed_slots[idx] = prog.norm()
            except Exception:
                srcs.append("")
    return {
        "sources": srcs,
        "parse_ok": parse_ok,
        "bm_ok": bm_ok,
        "parsed_fids": parsed_fids,
        "parsed_slots": parsed_slots,
    }


def load_or_build_b3_optimal_bm(episodes: list[Episode], oracle: np.ndarray, force: bool = False) -> dict:
    cache_p = OUT_DIR / "b3_opt_bm20.json"
    if not force and cache_p.exists():
        log("RESUME: loaded cached B3 optimal (band_mask, band_mask) solutions for walk-dev 0..19")
        return json.loads(cache_p.read_text(encoding="utf-8"))
    t0 = time.time()
    log("Computing optimal B3 (band_mask, band_mask) cascades on walk-dev 0..19...")
    res = best_cascade(episodes, (BM_FID, BM_FID), device="cpu")
    gaps = oracle - res.si_snr_literal_db
    sources_flat = [s for pair in res.sources for s in pair]
    slots_norm_flat = [list(p.norm()) for pair in res.programs for p in pair]
    slots_phys_flat = [list(p.slots) for pair in res.programs for p in pair]
    payload = {
        "n_episodes": len(episodes),
        "oracle_db": [float(v) for v in oracle],
        "literal_gap_db": gap_stats(gaps),
        "sources_flat": sources_flat,
        "slots_norm_flat": slots_norm_flat,
        "slots_phys_flat": slots_phys_flat,
        "wall_seconds": time.time() - t0,
    }
    save_json(cache_p, payload)
    log(f"B3 optimal bm+bm ready ({payload['wall_seconds']:.1f}s): median gap = {payload['literal_gap_db']['median']:.2f} dB")
    return payload


# --------------------------------------------------------------------------
# 5. Step 6: Separate evaluation along optimized on-family walks (UNCHANGED probe)
# --------------------------------------------------------------------------


def _on_family_broad_z(bundle, b: int, seed: int = 0) -> torch.Tensor:
    """Exact same wide-soft on-family init used in Part C Arm 3."""
    rng = np.random.default_rng([850, seed])
    srcs = []
    for _ in range(b):
        for _node in range(2):
            norm = np.array([0.89, 0.98, 0.95], dtype=np.float64)
            norm = np.clip(norm + rng.normal(0.0, 0.02, 3), 0.02, 0.98)
            srcs.append(render(Program(BM_FID, denormalize_slots(BM_FID, norm))))
    ids = torch.as_tensor(np.stack([encode(s) for s in srcs]), device=bundle.device)
    with torch.no_grad():
        z = bundle.encoder(ids).float().view(b, 2, -1)
    return z.contiguous()


def evaluate_along_on_family_walks(
    bundle,
    tag: str,
    lr: float,
    episodes: list[Episode],
    oracle: np.ndarray,
    Z_train: np.ndarray,
    regressors: dict,
    steps: int = 400,
    snapshot_steps: tuple[int, ...] = (0, 20, 60, 120, 200, 300, 399),
    seed: int = 0,
) -> dict:
    """Run unchanged probe-driven on-family walks and compare readouts at identical states.

    IMPORTANT: The new regressors NEVER participate in optimization, early stopping,
    or state selection. They are evaluated passively at the exact same z(t) states
    visited by the unchanged original probe walk.
    """
    t0 = time.time()
    b = len(episodes)
    x = torch.as_tensor(np.stack([e.x for e in episodes]), dtype=torch.float64)
    s = torch.as_tensor(np.stack([e.s for e in episodes]), dtype=torch.float64)
    f = rfftfreq(x.shape[-1], SIGNAL.fs, dtype=torch.float64)
    proto = WalkProtocol(lr=lr, steps=steps, cosine_decay_from=steps // 2, warmup_steps=0, fixed_families=(BM_FID, BM_FID))

    z_init = _on_family_broad_z(bundle, b, seed=seed)
    z = z_init.detach().clone().requires_grad_(True)
    z_init_np = z_init.detach().numpy()
    opt = torch.optim.Adam([z], lr=lr)

    # Precompute median NN distance within Z_train for OOD scaling
    zt_t = torch.as_tensor(Z_train, dtype=torch.float32)
    d_tr = torch.cdist(zt_t[:512], zt_t)
    d_tr.fill_diagonal_(float("inf"))
    train_bm_nn_med = float(d_tr.min(dim=1).values.median())

    snap_set = set(snapshot_steps)
    snapshots: dict[int, np.ndarray] = {}
    if 0 in snap_set:
        snapshots[0] = z.detach().numpy().copy()

    best_diff_snr = np.full(b, -np.inf)
    best_z_probe = z.detach().numpy().copy()
    best_step_probe = np.zeros(b, dtype=int)

    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = _lr_at(step, proto)
        opt.zero_grad(set_to_none=True)
        y = x
        for node in range(2):
            _, slots_norm = bundle.probes(z[:, node, :])
            phys = denorm_torch(BM_FID, slots_norm[:, BM_FID, :3].double())
            g = response_diff(BM_FID, phys, f, soft=True)
            y = apply_response(y, g, y.shape[-1])
        snr_d = si_snr_torch(y, s)
        (-snr_d.sum()).backward()
        sd_np = snr_d.detach().numpy()
        for i in range(b):
            if sd_np[i] > best_diff_snr[i]:
                best_diff_snr[i] = sd_np[i]
                best_z_probe[i] = z.detach().numpy()[i].copy()
                best_step_probe[i] = step
        opt.step()
        if step > 0 and step in snap_set:
            snapshots[step] = z.detach().numpy().copy()

    # Evaluate every readout passively at each snapshot + at probe's best-diff step
    eval_points = [(f"step_{st}", snapshots[st]) for st in snapshot_steps if st in snapshots]
    eval_points.append(("probe_best_diff_step", best_z_probe))

    trajectory_table = {}
    for label, z_snap in eval_points:
        z_flat = z_snap.reshape(2 * b, -1)
        drift_nodes = np.linalg.norm(z_snap - z_init_np, axis=-1).reshape(-1)
        # Distance to nearest ordinary band_mask training embedding
        d_ood = torch.cdist(torch.as_tensor(z_flat, dtype=torch.float32), zt_t).min(dim=1).values.numpy()

        # Original probe readout
        with torch.no_grad():
            p_logits, p_slots = bundle.probes(torch.as_tensor(z_flat, dtype=torch.float32))
            p_fids = p_logits.argmax(dim=-1).numpy()
            probe_bm = p_slots[:, BM_FID, :3].numpy().astype(np.float64)

        # Literal text decoder readout
        dec = decode_and_parse_bm(bundle, z_flat, chunk=32)
        dec_gaps = []
        dec_valid_ep = 0
        for i, ep in enumerate(episodes):
            s1, s2 = dec["sources"][2 * i], dec["sources"][2 * i + 1]
            if dec["parse_ok"][2 * i] and dec["parse_ok"][2 * i + 1]:
                try:
                    sc = float(si_snr(run_cascade([s1, s2], ep.x), ep.s))
                    dec_gaps.append(float(oracle[i] - sc))
                    dec_valid_ep += 1
                except LiteralExecError:
                    dec_gaps.append(float("nan"))
            else:
                dec_gaps.append(float("nan"))

        readout_evals = {
            "orig_probe": {
                "functional_gap_db": score_functional_cascade(episodes, oracle, probe_bm),
                "probe_family_is_bm_rate": float(np.mean(p_fids == BM_FID)),
            },
            "text_decoder": {
                "functional_gap_db": {**gap_stats(dec_gaps), "valid_rate": dec_valid_ep / b},
                "parse_valid_node_rate": float(np.mean(dec["parse_ok"])),
                "decoded_family_is_bm_rate": float(np.mean(dec["bm_ok"])),
                "mae_vs_orig_probe_on_bm": {
                    sl: float(np.mean(np.abs(dec["parsed_slots"][dec["bm_ok"], j] - probe_bm[dec["bm_ok"], j])))
                    if dec["bm_ok"].any()
                    else None
                    for j, sl in enumerate(BM_SLOTS)
                },
            },
        }
        for rname, reg in regressors.items():
            pred_raw = reg.predict(z_flat)
            oob = float(np.mean((pred_raw < 0.0) | (pred_raw > 1.0)))
            pred_clip = np.clip(pred_raw, 0.0, 1.0)
            readout_evals[rname] = {
                "functional_gap_db": score_functional_cascade(episodes, oracle, pred_clip),
                "raw_oob_frac": oob,
                "mae_vs_orig_probe": {
                    sl: float(np.mean(np.abs(pred_clip[:, j] - probe_bm[:, j]))) for j, sl in enumerate(BM_SLOTS)
                },
                "mae_vs_text_decoder_on_bm": {
                    sl: float(np.mean(np.abs(pred_clip[dec["bm_ok"], j] - dec["parsed_slots"][dec["bm_ok"], j])))
                    if dec["bm_ok"].any()
                    else None
                    for j, sl in enumerate(BM_SLOTS)
                },
            }

        trajectory_table[label] = {
            "z_drift_median": float(np.median(drift_nodes)),
            "z_drift_p90": float(np.percentile(drift_nodes, 90)),
            "ood_nn_dist_median": float(np.median(d_ood)),
            "ood_nn_ratio_vs_train_nn": float(np.median(d_ood) / max(train_bm_nn_med, 1e-8)),
            "readouts": readout_evals,
        }

    return {
        "note": "Walks were driven strictly by the UNCHANGED original ProbeHeads; new regressors were evaluated passively on identical z(t) snapshots and never used for optimization or state selection.",
        "lr": lr,
        "steps": steps,
        "seed": seed,
        "n_episodes": b,
        "train_band_mask_median_nn": train_bm_nn_med,
        "probe_best_diff_step_median": float(np.median(best_step_probe)),
        "snapshots": trajectory_table,
        "wall_seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------
# 6. Full checkpoint pipeline
# --------------------------------------------------------------------------


def run_checkpoint_diagnostic(
    tag: str,
    ckpt_path: Path,
    walk_lr: float,
    corpus,
    split: dict,
    episodes: list[Episode],
    oracle: np.ndarray,
    b3_opt: dict,
    n_val_decode: int = 256,
    force: bool = False,
) -> dict:
    t0 = time.time()
    result_p = OUT_DIR / f"result_{tag}.json"
    if not force and result_p.exists():
        log(f"RESUME: loaded completed diagnostic for {tag}")
        return json.loads(result_p.read_text(encoding="utf-8"))

    sha12 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:12]
    log(f"=== Checkpoint [{tag}] ({ckpt_path.name}, sha={sha12}) ===")
    bundle = load_bundle(ckpt_path, device="cpu")

    # Stage 1: Encode & cache Z_train, Z_val, Z_opt, and orig probe / decoder on val & opt
    cache_npz = OUT_DIR / f"latents_{tag}.npz"
    if not force and cache_npz.exists():
        log(f"  [{tag}] RESUME: loaded cached latents from {cache_npz.name}")
        d = np.load(cache_npz)
        Z_train = d["Z_train"]
        Z_val = d["Z_val"]
        Z_opt = d["Z_opt"]
        probe_val = d["probe_val"]
        probe_val_fids = d["probe_val_fids"]
        probe_opt = d["probe_opt"]
        probe_opt_fids = d["probe_opt_fids"]
    else:
        t_enc = time.time()
        log(f"  [{tag}] Encoding {len(split['train_idx'])} train + {len(split['val_idx'])} val + 40 opt band_mask programs...")
        tr_ids = torch.as_tensor(
            ids_from_bytes(np.asarray(corpus.prog_bytes[split["train_idx"]]), np.asarray(corpus.prog_len[split["train_idx"]]))
        )
        va_ids = torch.as_tensor(
            ids_from_bytes(np.asarray(corpus.prog_bytes[split["val_idx"]]), np.asarray(corpus.prog_len[split["val_idx"]]))
        )
        opt_ids = torch.as_tensor(np.stack([encode(s) for s in b3_opt["sources_flat"]]))

        Z_train = encode_chunked(bundle, tr_ids, chunk=32)
        Z_val = encode_chunked(bundle, va_ids, chunk=32)
        Z_opt = encode_chunked(bundle, opt_ids, chunk=32)

        with torch.no_grad():
            lv, sv = bundle.probes(torch.as_tensor(Z_val, dtype=torch.float32))
            probe_val = sv[:, BM_FID, :3].numpy().astype(np.float64)
            probe_val_fids = lv.argmax(dim=-1).numpy()
            lo, so = bundle.probes(torch.as_tensor(Z_opt, dtype=torch.float32))
            probe_opt = so[:, BM_FID, :3].numpy().astype(np.float64)
            probe_opt_fids = lo.argmax(dim=-1).numpy()

        np.savez(
            cache_npz,
            Z_train=Z_train,
            Z_val=Z_val,
            Z_opt=Z_opt,
            probe_val=probe_val,
            probe_val_fids=probe_val_fids,
            probe_opt=probe_opt,
            probe_opt_fids=probe_opt_fids,
        )
        log(f"  [{tag}] Encoded {len(Z_train)+len(Z_val)+len(Z_opt)} programs in {time.time()-t_enc:.1f}s")

    Y_train = split["train_slots"]
    Y_val = split["val_slots"]
    Y_opt = np.asarray(b3_opt["slots_norm_flat"], dtype=np.float64)
    train_cells = split["train_cells"]

    # Stage 2: Decode deterministic paired val subset (n_val_decode) and 40 opt programs with literal TextDecoder
    dec_cache_p = OUT_DIR / f"decodes_{tag}.json"
    val_dec_idx = np.linspace(0, len(Z_val) - 1, min(n_val_decode, len(Z_val)), dtype=int)
    if not force and dec_cache_p.exists():
        log(f"  [{tag}] RESUME: loaded cached literal decodes from {dec_cache_p.name}")
        dec_blob = json.loads(dec_cache_p.read_text(encoding="utf-8"))
        dec_val = {
            "sources": dec_blob["val_sources"],
            "parse_ok": np.asarray(dec_blob["val_parse_ok"], dtype=bool),
            "bm_ok": np.asarray(dec_blob["val_bm_ok"], dtype=bool),
            "parsed_slots": np.asarray(dec_blob["val_parsed_slots"], dtype=np.float64),
        }
        dec_opt = {
            "sources": dec_blob["opt_sources"],
            "parse_ok": np.asarray(dec_blob["opt_parse_ok"], dtype=bool),
            "bm_ok": np.asarray(dec_blob["opt_bm_ok"], dtype=bool),
            "parsed_slots": np.asarray(dec_blob["opt_parsed_slots"], dtype=np.float64),
        }
    else:
        t_dec = time.time()
        log(f"  [{tag}] Greedy-decoding {len(val_dec_idx)} paired val + 40 opt latents with TextDecoder...")
        dec_val = decode_and_parse_bm(bundle, Z_val[val_dec_idx], chunk=32)
        dec_opt = decode_and_parse_bm(bundle, Z_opt, chunk=32)
        save_json(
            dec_cache_p,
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
        log(f"  [{tag}] Decoded {len(val_dec_idx)+40} programs in {time.time()-t_dec:.1f}s")

    # Stage 3: Fit regression models strictly on grouped_train (ordinary corpus band_mask programs)
    log(f"  [{tag}] Fitting Linear OLS, Grouped-CV Ridge, MLP-1h(128), and MLP-2h(128,128)...")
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
        f"(ridge alpha={ridge_cv['best_alpha']}, mlp1 wd={mlp1_cv['best_weight_decay']}, mlp2 wd={mlp2_cv['best_weight_decay']})"
    )

    # Stage 4: Paired validation accuracy on ALL val (N=600) AND exact paired decoded subset (N=256)
    val_all_metrics = {
        "orig_probe": score_slot_predictions(Y_val, probe_val),
    }
    val_paired256_metrics = {
        "orig_probe": score_slot_predictions(Y_val[val_dec_idx], probe_val[val_dec_idx]),
        "text_decoder": {
            **score_slot_predictions(Y_val[val_dec_idx], dec_val["parsed_slots"], valid_mask=dec_val["bm_ok"]),
            "parse_valid_rate": float(np.mean(dec_val["parse_ok"])),
            "family_is_bm_rate": float(np.mean(dec_val["bm_ok"])),
        },
    }
    train_fit_metrics = {}
    for rname, reg in regressors.items():
        train_fit_metrics[rname] = score_slot_predictions(Y_train, reg.predict(Z_train))
        pv = reg.predict(Z_val)
        val_all_metrics[rname] = score_slot_predictions(Y_val, pv)
        val_paired256_metrics[rname] = score_slot_predictions(Y_val[val_dec_idx], pv[val_dec_idx])

    for rname in ("orig_probe", "text_decoder", "linear_ols", "linear_ridge", "mlp_1h_128", "mlp_2h_128"):
        m = val_paired256_metrics[rname]
        f0 = m["per_slot"]["f0"]
        bw = m["per_slot"]["bw"]
        ed = m["per_slot"]["edge"]
        log(
            f"  [{tag}] VAL(256) {rname:14s}: f0_med={f0['abs_err_norm']['median']:.4f} ({f0['abs_err_hz']['median']:5.2f} Hz, "
            f"<=0.003:{f0['frac_le_0.003_norm']:.3f}, R2={f0['r2']:.4f}) | "
            f"bw_med={bw['abs_err_norm']['median']:.4f} (R2={bw['r2']:.4f}) | "
            f"edge_med={ed['abs_err_norm']['median']:.4f} (R2={ed['r2']:.4f})"
        )

    # Sensitivity check: Strict 1D f0-band holdout ([0.68, 0.84] ≈ [60, 160] Hz signal band!)
    # Uses the exact same already-encoded 2,400 programs (no extra encoding cost).
    Z_all2400 = np.concatenate([Z_train, Z_val], axis=0)
    Y_all2400 = np.concatenate([Y_train, Y_val], axis=0)
    f0_lo, f0_hi, f0_guard = 0.68, 0.84, 0.015
    f0_val_mask = (Y_all2400[:, 0] >= f0_lo) & (Y_all2400[:, 0] <= f0_hi)
    f0_tr_mask = (Y_all2400[:, 0] <= f0_lo - f0_guard) | (Y_all2400[:, 0] >= f0_hi + f0_guard)
    f0_holdout = {
        "band_norm": [f0_lo, f0_hi],
        "band_hz": [float(norm_to_phys_bm(np.array([[f0_lo, 0.5, 0.5]]))[0, 0]), float(norm_to_phys_bm(np.array([[f0_hi, 0.5, 0.5]]))[0, 0])],
        "guard_norm": f0_guard,
        "n_train": int(f0_tr_mask.sum()),
        "n_val": int(f0_val_mask.sum()),
        "models": {},
    }
    m_f0_ols = LinearRegressor(alpha=0.0).fit(Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask])
    m_f0_ridge = LinearRegressor(alpha=ridge_cv["best_alpha"]).fit(Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask])
    m_f0_mlp1 = MLPRegressor(hidden=(128,), weight_decay=mlp1_cv["best_weight_decay"], epochs=450, lr=3e-3, seed=0).fit(
        Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask]
    )
    m_f0_mlp2 = MLPRegressor(hidden=(128, 128), weight_decay=mlp2_cv["best_weight_decay"], epochs=450, lr=3e-3, seed=0).fit(
        Z_all2400[f0_tr_mask], Y_all2400[f0_tr_mask]
    )
    for rname, reg in [("linear_ols", m_f0_ols), ("linear_ridge", m_f0_ridge), ("mlp_1h_128", m_f0_mlp1), ("mlp_2h_128", m_f0_mlp2)]:
        f0_holdout["models"][rname] = score_slot_predictions(Y_all2400[f0_val_mask], reg.predict(Z_all2400[f0_val_mask]))
    log(
        f"  [{tag}] 1D f0-band holdout [60-160Hz] (n_val={f0_holdout['n_val']}): "
        f"OLS f0_med={f0_holdout['models']['linear_ols']['per_slot']['f0']['abs_err_norm']['median']:.4f}, "
        f"MLP1 f0_med={f0_holdout['models']['mlp_1h_128']['per_slot']['f0']['abs_err_norm']['median']:.4f}, "
        f"MLP2 f0_med={f0_holdout['models']['mlp_2h_128']['per_slot']['f0']['abs_err_norm']['median']:.4f}"
    )

    # Stage 5: Static functional reconstruction on the 20 optimal B3 (band_mask, band_mask) cascades
    # Nearest-neighbor parameter distance from the 40 opt programs to grouped_train
    d_opt_tr = np.abs(Y_opt[:, None, :] - Y_train[None, :, :])
    opt_nn_linf = d_opt_tr.max(axis=2).min(axis=1)

    dec_opt_gaps = []
    dec_opt_valid_ep = 0
    for i, ep in enumerate(episodes):
        if dec_opt["parse_ok"][2 * i] and dec_opt["parse_ok"][2 * i + 1]:
            try:
                sc = float(si_snr(run_cascade([dec_opt["sources"][2 * i], dec_opt["sources"][2 * i + 1]], ep.x), ep.s))
                dec_opt_gaps.append(float(oracle[i] - sc))
                dec_opt_valid_ep += 1
            except LiteralExecError:
                dec_opt_gaps.append(float("nan"))
        else:
            dec_opt_gaps.append(float("nan"))

    static_func = {
        "true_optimal_b3": b3_opt["literal_gap_db"],
        "opt_to_nearest_train_param_linf": dist_stats(opt_nn_linf),
        "opt_edge_at_boundary_frac": float(np.mean(Y_opt[:, 2] <= 0.01)),
        "models": {
            "text_decoder": {
                "functional_gap_db": {**gap_stats(dec_opt_gaps), "valid_rate": dec_opt_valid_ep / len(episodes)},
                "slot_metrics_on_40_opt": {
                    **score_slot_predictions(Y_opt, dec_opt["parsed_slots"], valid_mask=dec_opt["bm_ok"]),
                    "parse_valid_rate": float(np.mean(dec_opt["parse_ok"])),
                    "family_is_bm_rate": float(np.mean(dec_opt["bm_ok"])),
                },
            },
            "orig_probe": {
                "functional_gap_db": score_functional_cascade(episodes, oracle, probe_opt),
                "slot_metrics_on_40_opt": score_slot_predictions(Y_opt, probe_opt),
                "probe_family_is_bm_rate": float(np.mean(probe_opt_fids == BM_FID)),
            },
        },
    }
    for rname, reg in regressors.items():
        po = reg.predict(Z_opt)
        static_func["models"][rname] = {
            "functional_gap_db": score_functional_cascade(episodes, oracle, po),
            "slot_metrics_on_40_opt": score_slot_predictions(Y_opt, po),
        }

    for rname in ("text_decoder", "orig_probe", "linear_ols", "linear_ridge", "mlp_1h_128", "mlp_2h_128"):
        fm = static_func["models"][rname]
        fg = fm["functional_gap_db"]
        f0 = fm["slot_metrics_on_40_opt"]["per_slot"]["f0"]
        log(
            f"  [{tag}] STATIC B3 {rname:14s}: gap_med={fg['median']:+6.2f} dB "
            f"[p10={fg['p10']:+5.2f}, p90={fg['p90']:+5.2f}] (<=3dB:{fg['frac_le_3db']:.2f}) | "
            f"f0_err={f0['abs_err_norm']['median']:.4f} ({f0['abs_err_hz']['median']:.2f} Hz)"
        )

    # Stage 6: Separate evaluation along unchanged probe-driven on-family walks
    log(f"  [{tag}] Evaluating readouts passively along unchanged on-family walks (20 eps, lr={walk_lr}, 400 steps)...")
    walk_eval = evaluate_along_on_family_walks(
        bundle, tag, walk_lr, episodes, oracle, Z_train, regressors, steps=400, seed=0
    )
    snap_end = walk_eval["snapshots"]["probe_best_diff_step"]
    log(
        f"  [{tag}] WALK (probe_best_diff_step, ood_ratio={snap_end['ood_nn_ratio_vs_train_nn']:.2f}x): "
        f"probe={snap_end['readouts']['orig_probe']['functional_gap_db']['median']:+.2f} dB, "
        f"dec={snap_end['readouts']['text_decoder']['functional_gap_db']['median']:+.2f} dB, "
        f"ridge={snap_end['readouts']['linear_ridge']['functional_gap_db']['median']:+.2f} dB, "
        f"mlp1={snap_end['readouts']['mlp_1h_128']['functional_gap_db']['median']:+.2f} dB, "
        f"mlp2={snap_end['readouts']['mlp_2h_128']['functional_gap_db']['median']:+.2f} dB"
    )

    result = {
        "tag": tag,
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "sha256_12": sha12,
        "checkpoint_meta": bundle.meta,
        "sigma_lat": float(bundle.sigma_lat),
        "median_nn": float(bundle.median_nn),
        "median_inter": float(bundle.median_inter),
        "cv_selection": {
            "linear_ridge": ridge_cv,
            "mlp_1h_128": mlp1_cv,
            "mlp_2h_128": mlp2_cv,
        },
        "train_fit_metrics": train_fit_metrics,
        "val_all_600_metrics": val_all_metrics,
        "val_paired_256_metrics": val_paired256_metrics,
        "f0_band_holdout_60_160hz": f0_holdout,
        "static_b3_functional_reconstruction": static_func,
        "on_family_walk_trajectory_readout": walk_eval,
        "wall_seconds": time.time() - t0,
    }
    save_json(result_p, result)
    del bundle
    gc.collect()
    log(f"=== Checkpoint [{tag}] completed in {result['wall_seconds']:.1f}s ===")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only numerical precision diagnostic")
    ap.add_argument("--n-train", type=int, default=1800)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--n-val-decode", type=int, default=256)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    log("Starting CPU-only numerical precision diagnostic (band_mask, frozen checkpoints, walk-dev 0..19)")
    corpus = load_corpus(REPO_ROOT / "runs" / "corpus")
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=20)
    b3_opt = load_or_build_b3_optimal_bm(episodes, oracle, force=args.force)

    split = build_grouped_band_mask_split(
        corpus,
        n_train=args.n_train,
        n_val=args.n_val,
        grid_shape=(10, 4, 4),
        val_cells_per_f0_bin=3,
        guard_margin=0.015,
        seed=20261230,
    )
    save_json(OUT_DIR / "grouped_split_meta.json", split["meta"])
    log(
        f"Grouped split built: n_train={split['meta']['n_train']} ({split['meta']['n_train_cells']} cells), "
        f"n_val={split['meta']['n_val']} ({split['meta']['n_val_cells']} cells), "
        f"guard_margin={split['meta']['guard_margin_linf']}, "
        f"verified min L_inf={split['meta']['val_to_nearest_train_linf_min']:.4f}"
    )

    all_results = {
        "run_id": "sigprocgrad-precision-diag-2026-12-30",
        "family": "band_mask",
        "grouped_split": split["meta"],
        "b3_optimal_reference": b3_opt["literal_gap_db"],
        "checkpoints": {},
    }
    for tag, ckpt_path, walk_lr in CHECKPOINTS:
        all_results["checkpoints"][tag] = run_checkpoint_diagnostic(
            tag=tag,
            ckpt_path=ckpt_path,
            walk_lr=walk_lr,
            corpus=corpus,
            split=split,
            episodes=episodes,
            oracle=oracle,
            b3_opt=b3_opt,
            n_val_decode=args.n_val_decode,
            force=args.force,
        )

    all_results["total_wall_seconds"] = time.time() - t_all
    save_json(DATA_DIR / "precision_diagnostic_summary.json", all_results)

    # Write provenance manifest
    def _sh(cmd: str) -> str:
        return subprocess.check_output(cmd, shell=True, text=True).strip()

    manifest = {
        "run_id": "sigprocgrad-precision-diag-2026-12-30",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compute_budget": "CPU-only ($0 API / $0 GPU)",
        "wall_seconds": all_results["total_wall_seconds"],
        "herdr": {"host": platform.node(), "terminal": "t17", "space": "sigprocgrad / recovery-sprint"},
        "env": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "numpy": np.__version__,
        },
        "git_base_commit": "cbc6393",
        "git_branch": _sh("git rev-parse --abbrev-ref HEAD"),
        "checkpoints": {
            tag: {
                "path": str(ckpt.relative_to(REPO_ROOT)),
                "sha256_12": all_results["checkpoints"][tag]["sha256_12"],
                "step": all_results["checkpoints"][tag]["checkpoint_meta"].get("step"),
            }
            for tag, ckpt, _ in CHECKPOINTS
        },
        "frozen_test_set_status": "UNTOUCHED (runs/episodes/test.npz never opened or evaluated)",
        "command": ".venv/bin/python scripts/precision_diagnostic.py",
        "artifacts": {
            "script": "scripts/precision_diagnostic.py",
            "summary_json": "reports/data/precision_diagnostic_summary.json",
            "report": "reports/precision_diagnostic.md",
            "durable_log_gitignored": "runs/precision_diag/run.log",
        },
    }
    save_json(REPO_ROOT / "reports" / "precision_diagnostic_manifest.json", manifest)
    log(f"ALL DONE in {all_results['total_wall_seconds']/60:.1f} min -> reports/data/precision_diagnostic_summary.json")


if __name__ == "__main__":
    main()
