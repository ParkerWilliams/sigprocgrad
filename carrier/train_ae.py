"""Train the code+edit autoencoder (spec 5.4).

    L = L_rec + L_probe + lambda_edit * L_edit + lambda_vic * L_vic

    L_rec    denoising reconstruction: decoder CE on D(sg[z] + eps) -> source
    L_probe  family CE + masked slot MSE, on clean z *and* on z + eps
    L_edit   1 - cos(P(z_A, e), sg[E_ema(src_B)])          <- the JEPA-over-edits term
    L_vic    VICReg variance hinge + covariance, anti-collapse

``--pointwise`` sets ``lambda_edit = 0`` for the B5 twin (spec 7.2): same budget,
same everything else, no edit objective. Expect M2-G5/G6/G10 to degrade -- that
asymmetry is itself evidence.

``sigma_lat`` is calibrated rather than guessed (spec 5.4): after a 2k-step warmup
it is set to half the median nearest-neighbour distance among train embeddings and
recomputed every 5k steps. It is the width of the tube the decoder learns to
project from, so it has to track the geometry as the geometry moves.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import AE, SALT_TRAIN, AECfg
from .corpus import Corpus, load_corpus
from .grammar import N_FAMILIES
from .models import (
    EditPredictor,
    EMATarget,
    Encoder,
    ProbeHeads,
    TextDecoder,
    edit_loss,
    ema_tau,
    reconstruction_loss,
)
from .models.probes import SLOT_MASK_TABLE
from .tokenizer import ids_from_bytes

__all__ = ["train", "Bundle", "load_bundle"]


# --------------------------------------------------------------------------
# bundle: everything a walk needs, saved and loaded together
# --------------------------------------------------------------------------


def _atomic_torch_save(obj: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _atomic_write_text(text: str, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _capture_rng_state(batcher: "Batcher") -> dict:
    state: dict = {
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "batcher_bitgen": batcher.rng.bit_generator.state,
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(rng_state: dict, batcher: "Batcher") -> None:
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy_global"])
    batcher.rng.bit_generator.state = rng_state["batcher_bitgen"]
    torch.set_rng_state(rng_state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in rng_state:
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])


class Bundle:
    """Trained modules plus the geometry constants the walk needs."""

    def __init__(self, cfg: AECfg = AE, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.encoder = Encoder(cfg).to(device)
        self.probes = ProbeHeads(cfg).to(device)
        self.predictor = EditPredictor(cfg).to(device)
        self.decoder = TextDecoder(cfg).to(device)
        self.sigma_lat = 0.0
        self.median_nn = 0.0
        self.median_inter = 0.0  # median inter-program distance (walk guard rail)
        self.meta: dict = {}

    def modules(self):
        return {
            "encoder": self.encoder,
            "probes": self.probes,
            "predictor": self.predictor,
            "decoder": self.decoder,
        }

    def eval(self):
        for m in self.modules().values():
            m.eval()
        return self

    def save(self, path: Path) -> Path:
        return _atomic_torch_save(
            {
                "state": {k: m.state_dict() for k, m in self.modules().items()},
                "sigma_lat": self.sigma_lat,
                "median_nn": self.median_nn,
                "median_inter": self.median_inter,
                "cfg": asdict(self.cfg),
                "meta": self.meta,
            },
            path,
        )


def load_bundle(path: Path, device: str = "cpu", cfg: AECfg = AE) -> Bundle:
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    bundle = Bundle(cfg, device)
    for name, module in bundle.modules().items():
        module.load_state_dict(blob["state"][name])
    bundle.sigma_lat = blob["sigma_lat"]
    bundle.median_nn = blob["median_nn"]
    bundle.median_inter = blob.get("median_inter", 0.0)
    bundle.meta = blob.get("meta", {})
    return bundle.eval()


# --------------------------------------------------------------------------
# batching
# --------------------------------------------------------------------------


class Batcher:
    """Random-access batches from the memory-mapped corpus."""

    def __init__(self, corpus: Corpus, device: str, cfg: AECfg = AE, seed: int = 0):
        self.c = corpus
        self.device = device
        self.cfg = cfg
        self.rng = np.random.default_rng([SALT_TRAIN, seed])
        self.slot_mask = SLOT_MASK_TABLE.to(device)

    def _ids(self, byts, lens) -> torch.Tensor:
        return torch.as_tensor(
            ids_from_bytes(np.asarray(byts), np.asarray(lens), self.cfg), device=self.device
        )

    def programs(self, idx: np.ndarray) -> dict:
        c = self.c
        lens = np.asarray(c.prog_len[idx])
        fid = torch.as_tensor(np.asarray(c.prog_fid[idx]).astype(np.int64), device=self.device)
        return {
            "ids": self._ids(c.prog_bytes[idx], lens),
            "len": torch.as_tensor(lens.astype(np.int64), device=self.device),
            "fid": fid,
            "slots": torch.as_tensor(
                np.asarray(c.prog_slots_norm[idx]).astype(np.float32), device=self.device
            ),
            "mask": self.slot_mask[fid],
        }

    def sample_programs(self, n: int, pool: np.ndarray) -> dict:
        return self.programs(np.sort(pool[self.rng.integers(0, len(pool), n)]))

    def sample_edits(self, n: int) -> dict:
        c = self.c
        j = np.sort(self.rng.integers(0, c.n_edits, n))
        a_idx = np.asarray(c.edit_a_idx[j])
        order = np.argsort(a_idx)
        j, a_idx = j[order], a_idx[order]
        return {
            "ids_a": self._ids(c.prog_bytes[a_idx], np.asarray(c.prog_len[a_idx])),
            "ids_b": self._ids(c.edit_b_bytes[j], np.asarray(c.edit_b_len[j])),
            "edit": torch.as_tensor(
                np.asarray(c.edit_vec[j]).astype(np.float32), device=self.device
            ),
        }


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------


def probe_loss(
    probes: ProbeHeads,
    z: torch.Tensor,
    fid: torch.Tensor,
    slots: torch.Tensor,
    mask: torch.Tensor,
    *,
    slot_weight: float = 1.0,
    slot_loss: str = "mse",
    slot_huber_beta: float = 0.005,
) -> tuple[torch.Tensor, dict]:
    """Family CE + weighted masked slot loss on the true family's row (spec 5.4).

    Only the true family's slot row is supervised: for a program of family f there
    is no ground truth for what its slots "would be" in family g. The other rows
    are the head's extrapolation, which is what the soft-family warmup reads, and
    near a family decision boundary both rows are trained by construction because
    z is near programs of both families there (see notes/decisions.md D12).
    """
    logits, all_slots = probes(z)
    ce = F.cross_entropy(logits, fid)
    picked = torch.gather(
        all_slots, 1, fid.view(-1, 1, 1).expand(-1, 1, all_slots.shape[-1])
    ).squeeze(1)
    denom = mask.sum().clamp_min(1)
    se = ((picked - slots) ** 2) * mask
    mse = se.sum() / denom
    if slot_loss == "mse":
        s_loss = mse
    elif slot_loss == "smooth_l1":
        sl1 = F.smooth_l1_loss(picked, slots, beta=slot_huber_beta, reduction="none") * mask
        s_loss = sl1.sum() / denom
    else:
        raise ValueError(f"unknown slot_loss {slot_loss!r} (expected 'mse' or 'smooth_l1')")
    acc = (logits.argmax(dim=-1) == fid).float().mean()
    return ce + float(slot_weight) * s_loss, {
        "probe_ce": ce.item(),
        "probe_mse": mse.item(),
        "probe_slot_loss": s_loss.item(),
        "probe_acc": acc.item(),
    }


def vic_loss(z: torch.Tensor, cfg: AECfg = AE) -> tuple[torch.Tensor, dict]:
    """VICReg variance hinge + covariance (spec 5.4).

    Required because the edit objective alone admits collapse-flavoured shortcuts:
    a predictor that ignores ``e`` and an encoder that maps everything to one point
    would score perfectly on cosine similarity.
    """
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_term = F.relu(cfg.vic_std_target - std).mean()
    n, d = zc.shape
    cov = (zc.T @ zc) / max(1, n - 1)
    off_diag = cov - torch.diag_embed(torch.diagonal(cov))
    cov_term = off_diag.pow(2).sum() / d
    return var_term + cov_term, {
        "vic_var": var_term.item(),
        "vic_cov": cov_term.item(),
        "z_std_mean": std.mean().item(),
    }


# --------------------------------------------------------------------------
# sigma_lat calibration
# --------------------------------------------------------------------------


@torch.no_grad()
def calibrate_sigma(
    encoder: Encoder, batcher: Batcher, pool: np.ndarray, cfg: AECfg = AE
) -> tuple[float, float, float]:
    """Return (sigma_lat, median nearest-neighbour distance, median pairwise distance).

    The median pairwise distance is the walk's divergence yardstick (spec 6.3), so
    it is measured here, on the same embeddings, rather than guessed later.
    """
    was_training = encoder.training
    encoder.eval()
    n = min(cfg.sigma_lat_sample, len(pool))
    rng = np.random.default_rng([SALT_TRAIN, 999])
    idx = np.sort(pool[rng.choice(len(pool), n, replace=False)])
    zs = []
    for start in range(0, n, 512):
        batch = batcher.programs(idx[start : start + 512])
        zs.append(encoder(batch["ids"]).float())
    z = torch.cat(zs)
    dist = torch.cdist(z, z)
    dist.fill_diagonal_(float("inf"))
    median_nn = float(dist.min(dim=1).values.median())
    finite = dist[torch.isfinite(dist)]
    median_inter = float(finite.median())
    if was_training:
        encoder.train()
    return cfg.sigma_lat_scale * median_nn, median_nn, median_inter


# --------------------------------------------------------------------------
# quick validation used for checkpoint selection
# --------------------------------------------------------------------------


@torch.no_grad()
def quick_eval(bundle: Bundle, batcher: Batcher, n: int = 1024, n_cand: int = 1024) -> dict:
    """Val probe accuracy and edit-retrieval top-1 (a cheap stand-in for M2-G5)."""
    bundle.eval()
    pool = batcher.c.val_idx
    batch = batcher.sample_programs(min(n, len(pool)), pool)
    z = bundle.encoder(batch["ids"]).float()
    logits, all_slots = bundle.probes(z)
    acc = (logits.argmax(dim=-1) == batch["fid"]).float().mean().item()
    picked = torch.gather(
        all_slots, 1, batch["fid"].view(-1, 1, 1).expand(-1, 1, all_slots.shape[-1])
    ).squeeze(1)
    mask = batch["mask"]
    slot_mse = (((picked - batch["slots"]) ** 2) * mask).sum() / mask.sum()

    edits = batcher.sample_edits(min(n_cand, batcher.c.n_edits))
    z_a = bundle.encoder(edits["ids_a"]).float()
    z_b = bundle.encoder(edits["ids_b"]).float()
    pred = bundle.predictor(z_a, edits["edit"])
    sim = F.normalize(pred, dim=-1) @ F.normalize(z_b, dim=-1).T
    top1 = (sim.argmax(dim=-1) == torch.arange(len(sim), device=sim.device)).float().mean().item()
    direction = F.cosine_similarity(pred - z_a, z_b - z_a, dim=-1).mean().item()
    centred = z - z.mean(dim=0, keepdim=True)
    ev = torch.linalg.svdvals(centred.double()) ** 2
    eff_rank = float(ev.sum() ** 2 / (ev**2).sum())
    for m in bundle.modules().values():
        m.train()
    return {
        "val_probe_acc": acc,
        "val_slot_mse": slot_mse.item(),
        "val_edit_top1": top1,
        "val_edit_direction": direction,
        "val_effective_rank": eff_rank,
        "val_z_std": float(z.std(0).mean()),
    }


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------


def train(
    corpus_dir: Path = Path("runs/corpus"),
    out_dir: Path = Path("runs/ae"),
    cfg: AECfg = AE,
    steps: int | None = None,
    batch_programs: int | None = None,
    batch_edits: int | None = None,
    pointwise: bool = False,
    device: str | None = None,
    seed: int = 0,
    log_every: int = 100,
    eval_every: int = 2000,
    amp: bool = True,
    lambda_vic: float | None = None,
    w_displacement: float = 0.5,
    slot_weight: float = 1.0,
    slot_loss: str = "mse",
    slot_huber_beta: float = 0.005,
    resume_path: Path | None = None,
    save_every: int | None = None,
    save_milestones: tuple[int, ...] = (),
    stop_after_step: int | None = None,
) -> Bundle:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    steps = steps or cfg.steps
    n_prog = batch_programs or cfg.batch_programs
    n_edit = batch_edits or cfg.batch_edits
    lambda_edit = 0.0 if pointwise else cfg.lambda_edit
    lam_vic = cfg.lambda_vic if lambda_vic is None else lambda_vic
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_every = save_every or eval_every

    torch.manual_seed(seed)
    corpus = load_corpus(corpus_dir)
    batcher = Batcher(corpus, device, cfg, seed)
    bundle = Bundle(cfg, device)
    ema = EMATarget(bundle.encoder).to(device)

    params = [p for m in bundle.modules().values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = amp and device.startswith("cuda")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp)

    # a short run must still exercise the denoising path, so the sigma schedule
    # scales down with the step budget rather than never firing
    warmup_steps = min(cfg.sigma_lat_warmup_steps, max(10, steps // 4))
    recalib_every = min(cfg.sigma_lat_recalib_every, max(10, steps // 4))

    train_pool = corpus.train_idx
    history: list[dict] = []
    best_top1, best_path = -1.0, out_dir / "best.pt"
    resume_out = out_dir / "resume.pt"
    start_step = 0
    prior_wall = 0.0

    train_cfg_record = {
        "cfg": asdict(cfg),
        "steps": steps,
        "batch_programs": n_prog,
        "batch_edits": n_edit,
        "pointwise": pointwise,
        "lambda_edit": lambda_edit,
        "lambda_vic": lam_vic,
        "w_displacement": w_displacement,
        "slot_weight": float(slot_weight),
        "slot_loss": str(slot_loss),
        "slot_huber_beta": float(slot_huber_beta),
        "seed": seed,
        "amp": use_amp,
        "warmup_steps": warmup_steps,
        "recalib_every": recalib_every,
        "corpus_dir": str(corpus_dir),
    }

    if resume_path is not None:
        ckpt = torch.load(Path(resume_path), map_location=device, weights_only=False)
        saved_cfg = ckpt.get("train_cfg", {})
        for key in (
            "steps",
            "batch_programs",
            "batch_edits",
            "pointwise",
            "lambda_edit",
            "lambda_vic",
            "w_displacement",
            "slot_weight",
            "slot_loss",
            "slot_huber_beta",
        ):
            if key in saved_cfg and saved_cfg[key] != train_cfg_record[key]:
                raise ValueError(
                    f"resume config mismatch on {key!r}: checkpoint has {saved_cfg[key]!r}, "
                    f"requested {train_cfg_record[key]!r}"
                )
        for name, module in bundle.modules().items():
            module.load_state_dict(ckpt["state"][name])
        ema.load_state_dict(ckpt["ema_state"])
        opt.load_state_dict(ckpt["optimizer_state"])
        bundle.sigma_lat = float(ckpt["sigma_lat"])
        bundle.median_nn = float(ckpt["median_nn"])
        bundle.median_inter = float(ckpt["median_inter"])
        best_top1 = float(ckpt["best_top1"])
        history = list(ckpt["history"])
        start_step = int(ckpt["next_step"])
        prior_wall = float(ckpt.get("elapsed_wall_s", 0.0))
        _restore_rng_state(ckpt["rng_state"], batcher)
        print(f"resumed from {resume_path} at step {start_step}/{steps}", flush=True)

    t0 = time.time()

    def _save_resume(next_step: int) -> None:
        _atomic_torch_save(
            {
                "format_version": 1,
                "next_step": next_step,
                "state": {k: m.state_dict() for k, m in bundle.modules().items()},
                "ema_state": ema.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": {
                    "type": "cosine_analytic",
                    "lr": cfg.lr,
                    "lr_final": cfg.lr_final,
                    "total_steps": steps,
                    "next_step": next_step,
                },
                "rng_state": _capture_rng_state(batcher),
                "sigma_lat": bundle.sigma_lat,
                "median_nn": bundle.median_nn,
                "median_inter": bundle.median_inter,
                "best_top1": best_top1,
                "history": history,
                "elapsed_wall_s": prior_wall + (time.time() - t0),
                "train_cfg": train_cfg_record,
                "cfg": asdict(cfg),
            },
            resume_out,
        )
        _atomic_write_text(json.dumps(history, indent=1), out_dir / "history.json")

    for m in bundle.modules().values():
        m.train()

    interrupted = False
    for step in range(start_step, steps):
        lr = cfg.lr_final + 0.5 * (cfg.lr - cfg.lr_final) * (
            1.0 + math.cos(math.pi * step / max(1, steps))
        )
        for group in opt.param_groups:
            group["lr"] = lr

        if step == warmup_steps or (step > warmup_steps and step % recalib_every == 0):
            bundle.sigma_lat, bundle.median_nn, bundle.median_inter = calibrate_sigma(
                bundle.encoder, batcher, train_pool, cfg
            )

        prog = batcher.sample_programs(n_prog, train_pool)
        edits = batcher.sample_edits(n_edit) if lambda_edit > 0 else None

        opt.zero_grad(set_to_none=True)
        with autocast:
            z = bundle.encoder(prog["ids"]).float()
        noise = torch.randn_like(z) * bundle.sigma_lat
        z_noisy = z + noise

        # probes on clean and noisy z: the walk queries them off-manifold, so they
        # are trained in the tube (spec 5.4)
        l_probe_clean, stats_clean = probe_loss(
            bundle.probes,
            z,
            prog["fid"],
            prog["slots"],
            prog["mask"],
            slot_weight=slot_weight,
            slot_loss=slot_loss,
            slot_huber_beta=slot_huber_beta,
        )
        l_probe_noisy, stats_noisy = probe_loss(
            bundle.probes,
            z_noisy,
            prog["fid"],
            prog["slots"],
            prog["mask"],
            slot_weight=slot_weight,
            slot_loss=slot_loss,
            slot_huber_beta=slot_huber_beta,
        )
        l_probe = 0.5 * (l_probe_clean + l_probe_noisy)

        # decoder trains on detached z: it never shapes the encoder (spec 5.4)
        with autocast:
            logits = bundle.decoder(z_noisy.detach(), prog["ids"])
        l_rec = reconstruction_loss(logits.float(), prog["ids"], prog["len"], cfg)

        l_vic, stats_vic = vic_loss(z, cfg)

        if edits is not None:
            with autocast:
                z_a = bundle.encoder(edits["ids_a"]).float()
                with torch.no_grad():
                    z_b = ema(edits["ids_b"]).float()
            pred = bundle.predictor(z_a, edits["edit"])
            l_edit, stats_edit = edit_loss(pred, z_b.detach(), z_a, w_displacement)
        else:
            l_edit = torch.zeros((), device=device)
            stats_edit = {"edit_abs": float("nan"), "edit_disp": float("nan")}

        loss = l_rec + l_probe + lambda_edit * l_edit + lam_vic * l_vic
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        ema.update(bundle.encoder, ema_tau(step, steps, cfg))

        if step % log_every == 0 or step == steps - 1:
            row = {
                "step": step,
                "lr": lr,
                "loss": loss.item(),
                "l_rec": l_rec.item(),
                "l_probe": l_probe.item(),
                "l_edit": l_edit.item(),
                "l_vic": l_vic.item(),
                "sigma_lat": bundle.sigma_lat,
                "probe_acc_clean": stats_clean["probe_acc"],
                "probe_mse_clean": stats_clean["probe_mse"],
                "probe_mse_noisy": stats_noisy["probe_mse"],
                "z_std_mean": stats_vic["z_std_mean"],
                "edit_abs": stats_edit["edit_abs"],
                "edit_disp": stats_edit["edit_disp"],
                "elapsed_s": prior_wall + (time.time() - t0),
            }
            history.append(row)
            print(
                f"step {step:6d}  loss {row['loss']:7.4f}  rec {row['l_rec']:6.4f}  "
                f"probe {row['l_probe']:6.4f}  edit {row['l_edit']:6.4f}  "
                f"vic {row['l_vic']:6.4f}  acc {row['probe_acc_clean']:.4f}  "
                f"sig {row['sigma_lat']:.4f}  {row['elapsed_s']:6.0f}s",
                flush=True,
            )

        ev_step = None
        if (step + 1) % eval_every == 0 or step == steps - 1:
            ev = quick_eval(bundle, batcher)
            ev["step"] = step
            ev_step = ev
            history.append(ev)
            print(f"  eval  {json.dumps({k: round(v, 5) for k, v in ev.items()})}", flush=True)
            if ev["val_edit_top1"] >= best_top1:
                best_top1 = ev["val_edit_top1"]
                bundle.meta = {"step": step, **ev, "pointwise": pointwise}
                bundle.save(best_path)

        if (step + 1) % save_every == 0 or (stop_after_step is not None and (step + 1) >= stop_after_step):
            _save_resume(step + 1)

        if (step + 1) in save_milestones:
            ev_m = ev_step if ev_step is not None else quick_eval(bundle, batcher)
            bundle.meta = {
                "step": step,
                "pointwise": pointwise,
                "lambda_edit": lambda_edit,
                "lambda_vic": lam_vic,
                "w_displacement": w_displacement,
                "slot_weight": float(slot_weight),
                "slot_loss": str(slot_loss),
                "slot_huber_beta": float(slot_huber_beta),
                "wall_seconds": prior_wall + (time.time() - t0),
                **ev_m,
            }
            bundle.save(out_dir / f"step_{step + 1:05d}.pt")

        if stop_after_step is not None and (step + 1) >= stop_after_step:
            interrupted = True
            print(f"stopped at step {step + 1}/{steps} -> {resume_out}", flush=True)
            break

    if interrupted:
        return bundle

    if bundle.sigma_lat == 0.0:
        bundle.sigma_lat, bundle.median_nn, bundle.median_inter = calibrate_sigma(
            bundle.encoder, batcher, train_pool, cfg
        )
    bundle.meta = {
        "step": steps - 1,
        "pointwise": pointwise,
        "lambda_edit": lambda_edit,
        "lambda_vic": lam_vic,
        "w_displacement": w_displacement,
        "slot_weight": float(slot_weight),
        "slot_loss": str(slot_loss),
        "slot_huber_beta": float(slot_huber_beta),
        "wall_seconds": prior_wall + (time.time() - t0),
        "device": device,
        "amp": use_amp,
        "seed": seed,
        **quick_eval(bundle, batcher),
    }
    bundle.save(out_dir / "final.pt")
    _save_resume(steps)
    print(f"done in {(prior_wall + time.time() - t0) / 60:.1f} min -> {out_dir}")
    return bundle


def plot_history(history_path: Path, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = json.loads(Path(history_path).read_text())
    train_rows = [h for h in hist if "loss" in h]
    eval_rows = [h for h in hist if "val_edit_top1" in h]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    steps = [h["step"] for h in train_rows]
    for ax, key, title in zip(
        axes.flat,
        ["l_rec", "l_probe", "l_edit", "l_vic", "probe_mse_clean", "sigma_lat"],
        ["reconstruction", "probe", "edit (JEPA)", "VICReg", "probe slot MSE", "sigma_lat"],
    ):
        ax.plot(steps, [h[key] for h in train_rows], lw=1)
        ax.set_title(title)
        ax.set_xlabel("step")
        if key in ("l_rec", "l_probe", "probe_mse_clean"):
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    if eval_rows:
        ax = axes.flat[2]
        ax2 = ax.twinx()
        ax2.plot([h["step"] for h in eval_rows], [h["val_edit_top1"] for h in eval_rows],
                 color="tab:red", marker="o", ms=3, lw=1, label="val edit top-1")
        ax2.set_ylabel("val edit top-1", color="tab:red")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="train the code+edit autoencoder")
    ap.add_argument("--smoke", action="store_true", help="tiny run on CPU-sized batches")
    ap.add_argument("--pointwise", action="store_true", help="lambda_edit = 0 (the B5 twin)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--corpus", type=Path, default=Path("runs/corpus"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--lambda-vic", type=float, default=None)
    ap.add_argument("--w-disp", type=float, default=0.5)
    ap.add_argument("--slot-weight", type=float, default=1.0, help="multiplier on probe slot loss only")
    ap.add_argument("--slot-loss", choices=("mse", "smooth_l1"), default="mse", help="slot regression loss type")
    ap.add_argument("--slot-huber-beta", type=float, default=0.005, help="beta for smooth_l1 slot loss")
    ap.add_argument("--save-milestones", type=int, nargs="*", default=[], help="save step_NNNNN.pt at these 1-indexed steps")
    ap.add_argument("--resume", type=Path, default=None, help="resume training from an atomic resume.pt checkpoint")
    ap.add_argument("--save-every", type=int, default=None, help="checkpoint resume.pt every N steps (default: eval_every)")
    args = ap.parse_args()

    if args.smoke:
        out = args.out or Path("runs/ae_smoke" + ("_pointwise" if args.pointwise else ""))
        bundle = train(
            corpus_dir=Path("runs/corpus_smoke"),
            out_dir=out,
            steps=args.steps or 60,
            batch_programs=args.batch or 32,
            batch_edits=args.batch or 32,
            pointwise=args.pointwise,
            device=args.device,
            seed=args.seed,
            log_every=10,
            eval_every=30,
            amp=not args.no_amp,
            lambda_vic=args.lambda_vic,
            w_displacement=args.w_disp,
            slot_weight=args.slot_weight,
            slot_loss=args.slot_loss,
            slot_huber_beta=args.slot_huber_beta,
            resume_path=args.resume,
            save_every=args.save_every,
            save_milestones=tuple(args.save_milestones),
        )
    else:
        out = args.out or Path("runs/ae" + ("_pointwise" if args.pointwise else ""))
        bundle = train(
            corpus_dir=args.corpus,
            out_dir=out,
            steps=args.steps,
            batch_programs=args.batch,
            batch_edits=args.batch,
            pointwise=args.pointwise,
            device=args.device,
            seed=args.seed,
            amp=not args.no_amp,
            lambda_vic=args.lambda_vic,
            w_displacement=args.w_disp,
            slot_weight=args.slot_weight,
            slot_loss=args.slot_loss,
            slot_huber_beta=args.slot_huber_beta,
            resume_path=args.resume,
            save_every=args.save_every,
            save_milestones=tuple(args.save_milestones),
        )
    plot_history(out / "history.json", Path("runs/figures") / f"{out.name}_curves.png")
    print(json.dumps(bundle.meta, indent=2))


if __name__ == "__main__":
    main()
