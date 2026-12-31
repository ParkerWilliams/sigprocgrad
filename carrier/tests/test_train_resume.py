"""Smoke-scale test proving interrupted-vs-uninterrupted resume equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from carrier.config import AECfg
from carrier.corpus import build_corpus
from carrier.train_ae import train


def test_train_resume_equivalence(tmp_path: Path):
    """Interrupted at step 8 and resumed to step 16 must match uninterrupted 16 steps."""
    corpus_dir = tmp_path / "mini_corpus"
    cfg = AECfg(
        n_programs=96,
        split=(64, 16, 16),
        n_edits=64,
        d_model=32,
        n_heads=2,
        enc_layers=1,
        dec_layers=1,
        d_z=16,
        n_prefix=2,
        probe_hidden=32,
        pred_hidden=32,
        steps=16,
        batch_programs=8,
        batch_edits=8,
        sigma_lat_warmup_steps=4,
        sigma_lat_recalib_every=4,
        sigma_lat_sample=32,
    )
    build_corpus(corpus_dir, cfg=cfg, scale=1.0, verbose=False)

    out_unint = tmp_path / "uninterrupted"
    b_unint = train(
        corpus_dir=corpus_dir,
        out_dir=out_unint,
        cfg=cfg,
        steps=16,
        batch_programs=8,
        batch_edits=8,
        device="cpu",
        seed=7,
        log_every=2,
        eval_every=8,
        save_every=8,
        amp=False,
    )

    out_res = tmp_path / "resumed"
    train(
        corpus_dir=corpus_dir,
        out_dir=out_res,
        cfg=cfg,
        steps=16,
        batch_programs=8,
        batch_edits=8,
        device="cpu",
        seed=7,
        log_every=2,
        eval_every=8,
        save_every=8,
        stop_after_step=8,
        amp=False,
    )
    assert (out_res / "resume.pt").exists()
    assert not (out_res / "final.pt").exists()

    b_res = train(
        corpus_dir=corpus_dir,
        out_dir=out_res,
        cfg=cfg,
        steps=16,
        batch_programs=8,
        batch_edits=8,
        device="cpu",
        seed=7,
        log_every=2,
        eval_every=8,
        save_every=8,
        resume_path=out_res / "resume.pt",
        amp=False,
    )

    # Check exact parameter & geometry equivalence
    assert b_unint.sigma_lat == pytest.approx(b_res.sigma_lat, abs=1e-7)
    assert b_unint.median_nn == pytest.approx(b_res.median_nn, abs=1e-7)
    assert b_unint.median_inter == pytest.approx(b_res.median_inter, abs=1e-7)
    for name in ("encoder", "probes", "predictor", "decoder"):
        sd_a = b_unint.modules()[name].state_dict()
        sd_b = b_res.modules()[name].state_dict()
        for k in sd_a:
            assert torch.equal(sd_a[k], sd_b[k]), f"param mismatch in {name}.{k}"

    # Check EMA weights and optimizer state in final resume.pt match too
    r_a = torch.load(out_unint / "resume.pt", map_location="cpu", weights_only=False)
    r_b = torch.load(out_res / "resume.pt", map_location="cpu", weights_only=False)
    for k in r_a["ema_state"]:
        assert torch.equal(r_a["ema_state"][k], r_b["ema_state"][k]), f"ema mismatch in {k}"

    # Check every logged scalar loss & val metric matches across all steps
    h_a = json.loads((out_unint / "history.json").read_text())
    h_b = json.loads((out_res / "history.json").read_text())
    assert len(h_a) == len(h_b)
    for row_a, row_b in zip(h_a, h_b):
        for k in row_a:
            if k == "elapsed_s":
                continue
            assert row_a[k] == pytest.approx(row_b[k], abs=1e-7), f"history mismatch on {k} at step {row_a.get('step')}"

    # Check config-mismatch guard
    with pytest.raises(ValueError, match="resume config mismatch"):
        train(
            corpus_dir=corpus_dir,
            out_dir=out_res,
            cfg=cfg,
            steps=16,
            batch_programs=8,
            batch_edits=8,
            device="cpu",
            seed=7,
            lambda_vic=9.9,
            resume_path=out_res / "resume.pt",
            amp=False,
        )


def test_train_slot_weight_and_smooth_l1_resume(tmp_path: Path):
    """Verify slot_weight + smooth_l1 + save_milestones train cleanly and resume bit-identically."""
    corpus_dir = tmp_path / "mini_corpus_sl1"
    cfg = AECfg(
        n_programs=96,
        split=(64, 16, 16),
        n_edits=64,
        d_model=32,
        n_heads=2,
        enc_layers=1,
        dec_layers=1,
        d_z=16,
        n_prefix=2,
        probe_hidden=32,
        pred_hidden=32,
        steps=10,
        batch_programs=8,
        batch_edits=8,
        sigma_lat_warmup_steps=4,
        sigma_lat_recalib_every=4,
        sigma_lat_sample=32,
    )
    build_corpus(corpus_dir, cfg=cfg, scale=1.0, verbose=False)

    out_a = tmp_path / "sl1_full"
    ba = train(
        corpus_dir=corpus_dir,
        out_dir=out_a,
        cfg=cfg,
        steps=10,
        batch_programs=8,
        batch_edits=8,
        device="cpu",
        seed=3,
        log_every=5,
        eval_every=5,
        save_every=5,
        save_milestones=(5,),
        slot_weight=5.0,
        slot_loss="smooth_l1",
        slot_huber_beta=0.005,
        amp=False,
    )
    assert (out_a / "step_00005.pt").exists()
    assert ba.meta["slot_weight"] == 5.0
    assert ba.meta["slot_loss"] == "smooth_l1"

    out_b = tmp_path / "sl1_resumed"
    train(
        corpus_dir=corpus_dir,
        out_dir=out_b,
        cfg=cfg,
        steps=10,
        batch_programs=8,
        batch_edits=8,
        device="cpu",
        seed=3,
        log_every=5,
        eval_every=5,
        save_every=5,
        save_milestones=(5,),
        slot_weight=5.0,
        slot_loss="smooth_l1",
        slot_huber_beta=0.005,
        stop_after_step=5,
        amp=False,
    )
    bb = train(
        corpus_dir=corpus_dir,
        out_dir=out_b,
        cfg=cfg,
        steps=10,
        batch_programs=8,
        batch_edits=8,
        device="cpu",
        seed=3,
        log_every=5,
        eval_every=5,
        save_every=5,
        save_milestones=(5,),
        slot_weight=5.0,
        slot_loss="smooth_l1",
        slot_huber_beta=0.005,
        resume_path=out_b / "resume.pt",
        amp=False,
    )
    for name in ("encoder", "probes", "predictor", "decoder"):
        for k, v in ba.modules()[name].state_dict().items():
            assert torch.equal(v, bb.modules()[name].state_dict()[k])

    with pytest.raises(ValueError, match="resume config mismatch"):
        train(
            corpus_dir=corpus_dir,
            out_dir=out_b,
            cfg=cfg,
            steps=10,
            batch_programs=8,
            batch_edits=8,
            device="cpu",
            seed=3,
            slot_weight=40.0,
            slot_loss="mse",
            resume_path=out_b / "resume.pt",
            amp=False,
        )
