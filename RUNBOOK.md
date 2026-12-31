# SIGPROCGRAD / CARRIER — Recovery Runbook (`RUNBOOK.md`)

Reproducible commands for CPU-only diagnostics on `herdr-do` (without breaking CUDA GPU compatibility in `pyproject.toml` / `uv.lock`) and for resume-safe AE training once a GPU run is approved.

---

## 1. Environment Setup (CPU-only on `herdr-do`, GPU-compatible repo)

`pyproject.toml` pins `torch` to the `pytorch-cu128` index for GPU hosts. Do **not** modify `pyproject.toml` or `uv.lock` for CPU diagnostics; instead install CPU PyTorch directly into an isolated `.venv`:

```bash
cd /home/parker/repos/sigprocgrad
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cpu "torch>=2.7.0"
uv pip install --python .venv/bin/python \
    "numpy>=2.5.1" "scipy>=1.18.0" "matplotlib>=3.11.1" "pytest>=9.1.1" "tqdm>=4.70.0"

# Verify environment
.venv/bin/python -c "import torch, numpy, scipy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__)"
```

On a GPU host (CUDA 12.8), standard `uv sync` continues to install the CUDA wheel untouched.

---

## 2. Unit & Regression Tests (CPU, ~15s)

Includes all 118 original M0/M1/walk tests plus KV-cache bit-exactness (`test_decoder_cache.py`) and interrupted-vs-uninterrupted atomic `--resume` equivalence including `--slot-weight` / `--slot-loss` / `--save-milestones` (`test_train_resume.py`, `121` total):

```bash
.venv/bin/pytest -q
```

---

## 3. Reproducing the Recovery Diagnostic Suite (Resume-Safe, CPU-only)

All diagnostic stages operate strictly on `runs/episodes/walk-dev.npz` (seeds `0–199`) and `runs/corpus/` (`heldout_idx`). The frozen test split (`runs/episodes/test.npz`) is never opened.

Each sub-stage atomically caches its JSON output under `runs/recovery_sprint/` and appends timestamped progress to `runs/recovery_sprint/run.log`. Re-running skips completed caches unless `--force` is passed.

```bash
# Part A: Direct execution controls (M1 parity, node-1/node-2 seam FD, fixed-family Adam, B3 64-pair enum)
# Runtime on 2 vCPUs: ~39 min (Part A.3 full 64-pair B3 enumeration is ~28 min)
.venv/bin/python scripts/recovery_diagnostics.py --stage part_a --n-episodes 20

# Part B: Latent geometry audit across 6 existing checkpoints (rank, slot R^2 clean/noisy,
#         per-family Jacobian J, edit->J vs matched-norm random, step pred vs literal, M2 gates)
# Runtime on 2 vCPUs: ~44 min (~6-9 min per checkpoint, each cached separately)
.venv/bin/python scripts/recovery_diagnostics.py --stage part_b

# Part C: Two-node credit assignment isolation across Arms 1-5 (20 walk-dev episodes x 3 seeds, 400 steps)
# Runtime on 2 vCPUs: ~2h40m (each arm/checkpoint cached separately)
.venv/bin/python scripts/recovery_diagnostics.py --stage part_c --n-episodes 20

# Or run all stages end-to-end (resumes from any completed cache):
.venv/bin/python scripts/recovery_diagnostics.py --stage all --n-episodes 20
```

Compact committed summary tables live in:
- `reports/data/part_a_summary.json`
- `reports/data/part_b_summary.json`
- `reports/data/part_c_summary.json`
- `reports/data/micro_diagnostics.json`
- `reports/recovery_manifest.json`

---

## 3b. Reproducing the Numerical Precision Diagnostic (Resume-Safe, CPU-only)

Tests whether unchanged encoder latents (`runs/ae/best.pt` and `runs/ae_traj/final.pt`) preserve `~0.003` normalized `band_mask` parameter precision via grouped-neighborhood regression (`10×4×4` cells, `L∞ ≥ 0.015` guard), static B3 functional reconstruction (`walk-dev` 0–19), and separate passive OOD walk-trajectory readout comparison. Runtime on 2 vCPUs: ~`25 min` (caches latents, greedy decodes, and per-checkpoint JSON under `runs/precision_diag/`).

```bash
.venv/bin/python scripts/precision_diagnostic.py
```

Outputs:
- `reports/precision_diagnostic.md`
- `reports/data/precision_diagnostic_summary.json`
- `reports/precision_diagnostic_manifest.json`
- `runs/precision_diag/run.log` (gitignored durable log)

---

## 3c. Reproducing the Encoder Numerical Supervision Isolation Study (Resume-Safe, CPU-only)

Part A measures per-loss shared-encoder gradients (`slot_mse`, `fam_ce`, `edit`, `vic`, `rec`) across ordinary and `band_mask`-enriched batches on `runs/ae/best.pt` and `runs/ae_traj/final.pt` (~`9.4 min` CPU). Part B & C run matched 225-step continuations (`w_slot = 1.0` control vs. `w_slot = 40.0` intervention, strictly excluding `band_mask` val cells + `L∞ = 0.015` guard band from both programs and edits; ~`32.5 min` CPU) and evaluate held-out precision, static B3 functional reconstruction, edit geometry, and all-8-family coverage across `orig`, `control`, and `intervention` (~`25.2 min` CPU):

```bash
# Part A: Shared-encoder gradient audit
.venv/bin/python scripts/encoder_supervision_part_a.py --n-batches 8 --batch-size 16

# Part B & C: Matched continuation (w_slot=40 chosen from Part A) + full representation eval
.venv/bin/python scripts/encoder_supervision_part_bc.py \
    --slot-weight 40.0 --steps 225 --batch-size 12 --lr 1.5e-4
```

Outputs:
- `reports/encoder_supervision_diagnostic.md`
- `reports/data/encoder_supervision_part_a.json`
- `reports/data/encoder_supervision_part_bc.json`
- `reports/encoder_supervision_manifest.json`
- `runs/enc_sup_diag/{ckpt_control.pt,ckpt_intervention.pt,run.log}` (gitignored)

---

## 3d. Reproducing the Capped GPU Option A Study (`herdr-gpu`, RunPod `1× NVIDIA L40S`)

Trains both gradient-balanced arms from scratch (`10,000` steps, `B = 256`, `bf16`, `seed = 0`, milestones at `5k` & `10k`) and runs the full Part A / Part C evaluation suite on GPU (`~189 min`, `~$3.43` at `$1.09/hr`). Always estimate cost first and require explicit approval before launching:

```bash
# 1. Free preflight estimate
herdr-gpu estimate --run-id sigprocgrad-gpu-encsup-v1 \
    --gpu "NVIDIA L40S" --max-minutes 210 --budget-usd 4.50

# 2. Launch only after explicit budget approval
herdr-gpu launch \
    --run-id sigprocgrad-gpu-encsup-v1 \
    --project sigprocgrad \
    --gpu "NVIDIA L40S" \
    --image "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04" \
    --max-minutes 210 \
    --budget-usd 4.50 \
    --approved-budget-usd 4.50 \
    --approved-max-minutes 210 \
    --approve \
    --remote-artifact-dir /workspace/outputs \
    --required-artifact summary.json \
    --run-command 'set -euo pipefail; mkdir -p /workspace/outputs; cd /workspace; rm -rf repo; git clone --depth 1 https://github.com/ParkerWilliams/sigprocgrad.git repo; cd repo; python3 -c "import scipy" 2>/dev/null || pip install -q scipy; python3 -c "import matplotlib" 2>/dev/null || pip install -q matplotlib; python3 -c "import tqdm" 2>/dev/null || pip install -q tqdm; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; python3 scripts/gpu_encoder_supervision_study.py --mode full --steps 10000 --batch 256 --seed 0 --out-dir /workspace/outputs'
```

Outputs:
- `reports/gpu_encoder_supervision_study.md`
- `reports/data/gpu_encoder_supervision_summary.json`
- `reports/gpu_encoder_supervision_manifest.json`
- `runs/gpu_encsup_v1/{checkpoints/*.pt,history_*.json,gpu_run.log,ARTIFACT_MANIFEST.json}` (gitignored; SHA-256 verified mirror in `/var/lib/herdr-gpu/artifacts/sigprocgrad-gpu-encsup-v1/`)

---

## 3e. Reproducing the Closed-Loop Latent Optimization Diagnostic (Resume-Safe, CPU-only)

Evaluates `runs/ae/best.pt`, `runs/gpu_encsup_v1/checkpoints/arm1_mse_w40_final.pt`, and `runs/gpu_encsup_v1/checkpoints/arm2_sl1_w5_final.pt` across 4,000-program training 1-NN banks, static B3 factorial oracle substitutions, paired `±0.001/±0.003/±0.01` local perturbations (source round-trip & latent Jacobian steps), and matched Arm 3/4/5 closed-loop two-node walks (`20` `walk-dev` episodes × `3` seeds, `400` steps) with full trajectory + OOD tracking (~`142 min` total on 2 vCPUs; every stage and walk arm cached atomically under `runs/closed_loop_diag/`):

```bash
.venv/bin/python scripts/closed_loop_diagnostic.py --stage all
```

Outputs:
- `reports/closed_loop_diagnostic.md`
- `reports/closed_loop_diagnostic_manifest.json`
- `reports/data/closed_loop_diagnostic_summary.json`
- `reports/figures/{closed_loop_trajectories.png,closed_loop_per_episode_and_ood.png,local_perturbation_and_oracle_subs.png}`
- `runs/closed_loop_diag/{run.log,train_bank_*.npz,stage2_oracle_subs.json,stage3_local_perturbations.json,walk_*.json}` (gitignored)

---

## 4. Resume-Safe Autoencoder Training (`carrier/train_ae.py`)

`carrier/train_ae.py` now writes atomic checkpoints (`*.tmp` + `fsync` + `os.replace`) and supports exact `--resume` (restoring `encoder`, `probes`, `predictor`, `decoder`, `ema`, `AdamW` state, cosine LR step, `sigma_lat`/`median_nn`/`median_inter`, `best_top1`, `history`, and Python/NumPy/Batcher/Torch CPU+CUDA RNG states, with config-mismatch validation):

```bash
# Smoke test on CPU (~1 min)
.venv/bin/python -m carrier.train_ae --smoke --device cpu --steps 20 --save-every 10 --out runs/ae_resume_smoke

# Full GPU run (only after Decision Brief approval; export allocator guard on <=32 GB cards)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m carrier.train_ae \
    --out runs/<run_name> \
    --steps <STEPS> \
    --save-every 2000 \
    --save-milestones 5000 \
    --lambda-vic <LVIC> \
    --w-disp <WDISP> \
    --slot-loss <mse|smooth_l1> \
    --slot-weight <WSLOT> \
    --slot-huber-beta 0.005

# Exact resume after interruption / preemption:
python -m carrier.train_ae \
    --out runs/<run_name> \
    --steps <STEPS> \
    --save-every 2000 \
    --lambda-vic <LVIC> \
    --w-disp <WDISP> \
    --resume runs/<run_name>/resume.pt
```

---

## 5. Operational Guardrails on `herdr-do`

- **RAM (3.8 GB + 4 GB swap):** Run only one PyTorch diagnostic job at a time; batch encoder/decoder inference in chunks of `<= 32` sequences.
- **No checkpoint overwrites:** Never point `--out` at an existing directory under `runs/ae`, `runs/ab_*`, `runs/_killed_*`, or `runs/ae_traj*`.
- **Frozen test set hygiene:** Never pass `--set test` or open `runs/episodes/test.npz` during development or protocol selection.
