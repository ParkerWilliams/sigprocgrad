# SIGPROCGRAD / CARRIER — Recovery State (`STATE.md`)

**Date:** 2026-12-31  
**Base commit (prior to recovery):** `af43972` (`main`) · **Latest GPU study code commit:** `9488f6c` (`main`)  
**Coordinator host:** `herdr-do` (2 vCPU, 3.8 GB RAM + 4 GB swap) · **Ephemeral GPU via `herdr-gpu`:** `1× NVIDIA L40S` (`$3.51` cumulative GPU spend across `smoke-v1/v2/v3` + `sigprocgrad-gpu-encsup-v1`, all pods `TERMINATED`)  
**Frozen test set (`runs/episodes/test.npz`):** **UNTOUCHED** (`5d421499961e`, `25,072,005` bytes; existence/hash verified only; zero episodes opened or evaluated).

---

## 1. Verified Artifact & Checkpoint Inventory (`runs/`, gitignored)

All migrated artifacts from the August 2026 Windows checkout were preserved intact (zero checkpoints overwritten).

### Data splits
- **Corpus (`runs/corpus/`):** `149,929` unique rendered programs (`139,933` train / `4,997` val / `4,999` held-out), `450,000` edit triples (`60.1%` nudge / `20.0%` set / `19.9%` switch), `max_source_bytes = 433 <= 447`.
- **Episodes (`runs/episodes/`):**
  - `walk-dev.npz`: `200` episodes (seeds `0–199`), matches Linux regeneration to `max|Δx| = 1.64e-13` (Windows MSVC vs glibc `sin()` ULP) and `max|Δoracle| = 3.91e-14 dB`.
  - `test.npz` (`25,072,005` bytes) and `test_oracle.json` (`6,338` bytes): present, untouched.

### Checkpoints (20 `.pt` files total; **0** `--pointwise` B5 checkpoints exist)
Every `.pt` file in `runs/` was inspected via `torch.load(..., map_location="cpu")`:

| Checkpoint | SHA256 (12) | Step | `pointwise` | `l_vic` | `w_disp` | `sigma_lat` | `med_inter` | `val_rank` | `val_slot_mse` | `val_edit_dir` | `val_top1` |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `runs/ae/best.pt` | `6083470fa713` | **9,999** | False | 0.1* | 0.5* | 0.0131 | 4.014 | 9.42 | 0.0157 | 0.635 | 0.326 |
| `runs/_killed_ae_step10500/best.pt` | `8117a9c563be` | **9,999** | False | 0.1* | 0.5* | 0.0132 | 4.039 | 9.31 | **0.0085** | 0.624 | 0.310 |
| `runs/ab_noDisp_vic0.1/final.pt` | `b597af79c0fe` | 1,199 | False | 0.1 | 0.0 | 0.4483 | 9.428 | **49.29** | **0.0043** | 0.016 | 0.058 |
| `runs/ae_traj/final.pt` | `2fea16149417` | 1,499 | False | 0.1* | 0.0* | 0.5756 | 10.387 | 53.08† | **0.0043** | 0.014 | 0.155 |
| `runs/ab_disp0.25_vic1.0/final.pt` | `0535244d0c23` | 1,199 | False | 1.0 | 0.25 | 0.0120 | 4.671 | 19.51 | 0.0403 | 0.172 | 0.032 |
| `runs/ab_disp_vic0.1/final.pt` | `c573f9fec3bd` | 1,199 | False | 0.1 | 0.5 | 0.0150 | 4.527 | 7.11 | 0.0242 | 0.212 | 0.026 |
| `runs/ab_disp_vic1.0/final.pt` | `048b003f3b8c` | 1,199 | False | 1.0 | 0.5 | 0.0083 | 4.046 | 10.81 | 0.0381 | 0.185 | 0.031 |
| `runs/ab_disp_vic4.0/final.pt` | `b2f17a2ae6d3` | 1,199 | False | 4.0 | 0.5 | 0.0028 | 3.728 | 7.87 | 0.0825 | 0.188 | 0.007 |

*\*Inferred from `runs/train_main.log` / `notes/decisions.md` D13 (not recorded in `best.pt` meta dict). †Measured in Part B.*  
*Additional smoke/timing checkpoints present: `ae_smoke/{best,final}.pt` (step 59), `ae_timing/{best,final}.pt` (step 119), `ae_traj2/{best,final}.pt` (step 1199, `w_disp=0.5`), plus matching `best.pt` siblings.*

### New GPU Study Checkpoints (`runs/gpu_encsup_v1/checkpoints/`, gitignored; SHA-256 verified from RunPod `hy97ordd73load`)

| Checkpoint | SHA256 (12) | Step | `slot_loss` (`w_slot`) | `sigma_lat` | `med_inter` | `val_rank` | `val_slot_mse` | `val_edit_dir` | `val_top1` | Static B3 `probe` | `all-18 min R²` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_mse_w40_step5000.pt` | `223eca582d38` | 4,999 | `mse` (`40.0`) | 0.1438 | 5.390 | 15.16 | 0.00056 | 0.742 | 0.443 | `+30.56 dB` | `0.9877` |
| `arm1_mse_w40_final.pt` | `09684013de37` | **9,999** | `mse` (`40.0`) | **0.1295** | **5.156** | **16.04** | **0.00052** | **0.739** | **0.471** | `+24.82 dB` | **`0.9943`** |
| `arm2_sl1_w5_step5000.pt` | `198b66a244ad` | 4,999 | `smooth_l1(5e-3)` (`5.0`) | 0.0794 | 5.080 | 11.04 | 0.00589* | 0.705 | 0.385 | `+9.77 dB` | `-0.0270` (`n_harm`) |
| `arm2_sl1_w5_final.pt` | `adc8be49a16b` | **9,999** | `smooth_l1(5e-3)` (`5.0`) | **0.0905** | **4.865** | **11.90** | 0.00544* | **0.709** | **0.401** | **`+5.01 dB`** | `0.0004` (`n_harm`) |

*\*Dominated by single collapsed slot `comb_notch.n_harm`; all other 17 slots on `arm2_sl1_w5_final` sit at `R² = 0.927–0.999`.*

### Reconciliation vs August Handoff (`notes/handoff.md`)
1. **No newer local training runs exist** beyond `runs/train_main.log` (stopped at step 12,800 on 2026-08-03) and a 100-step aborted start in `runs/train_main_disp0.25.log`.
2. **Important correction to handoff:** `runs/ae/best.pt` is actually from **step 9,999** (not step 12,000), because `val_edit_top1` peaked at `0.326` at step 9,999 and dipped to `0.295` at step 11,999; the run was stopped at step 12,800 before saving `final.pt`.
3. **Hidden comparison checkpoint:** `runs/_killed_ae_step10500/best.pt` (also step 9,999) had nearly **2× lower `val_slot_mse` (`0.0085` vs `0.0157`)** because it did not collapse `lowpass.roll` and `comb_notch.n_harm`.
4. **No true B5 (`--pointwise`, `lambda_edit=0`) checkpoint exists locally.** `runs/ab_noDisp_vic0.1/final.pt` and `runs/ae_traj/final.pt` have `w_disp = 0` (absolute cosine edit loss only, `edit_dir ≈ 0.015`) and serve as high-rank, zero-edit-direction controls.

---

## 2. Current Milestone & Code Health Status

| Milestone / Subsystem | Status | Key Evidence |
|---|---|---|
| **M0** (Signals, SI-SNR, Oracle) | **PASS** (verified) | `121/121` pytest passing; oracle matches frozen cache to `3.9e-14 dB`. |
| **M1** (Grammar, Render, Executors, Attenuation Budget) | **PASS** (verified) | Parity `9.53e-15` rel; seam FD p95 `6.44e-6` (node 1) & `3.17e-5` (node 2); B3 1-node `23.84 dB` vs 2-node `-1.38 dB` (20/20 solved); commutativity `7.11e-15 dB`. |
| **M2** (Autoencoder) | **INTERMEDIATE GREEN — ENCODER CAPACITY CONFIRMED; COMBINE LOSSES + DIGIT-WEIGHT DECODER NEXT** | Capped `1× L40S` study ([`reports/gpu_encoder_supervision_study.md`](reports/gpu_encoder_supervision_study.md), `$3.51` total) beat both pre-committed stop-and-pivot cutoffs (`f0 ≤ 0.008`, static B3 `≤ 6.0 dB`): **`arm2_sl1_w5 @ 10k`** reached **`+5.01 dB`** static B3 `probe_head` (`-48.2 dB` vs. `ae_main_10k`, `35% ≤ 3 dB`, `55% ≤ 6 dB`), `f0 = 0.0051` (`val600`) / `0.00424` (`heldout_idx`) / `0.00500` (`mlp_2h_128`), and **`arm1_mse_w40 @ 10k`** eliminated all 3 slot collapses (**all 18 slots `R² ≥ 0.9943` clean / `≥ 0.9849` noisy**). Both arms improved *all* edit geometry (`G6_all 0.641 → 0.744 / 0.716`, `G10 0.529 → 0.889 / 0.821`, `sigma_lat 0.0131 → 0.1295 / 0.0905`). Remaining gaps: (1) combine `40×MSE + 15×Smooth-L1(β=0.002)` for `20k` steps to unite zero-collapse with `f0 ≤ 0.003` / static B3 `≤ 3.0 dB`, and (2) add `10×` digit weighting to detached `L_rec` to close the `+21.8 dB` unweighted `TextDecoder` gap (`+26.79` vs. `+5.01 dB`). |
| **M3** (Two-node Walk) | **ISOLATED — 3 SEPARATE MECHANISMS** | (1) **Direct/semantic controls PASS** (`-0.83 dB` direct, `+1.68 dB` R⁶⁴ switching with warmup) once `band_mask` avoids `tanh` saturation. (2) **Learned-`z` fixed-family probe gradient path PASSES** (`+0.67` to `+2.22 dB` in `probe_hard` when started on-family), **but `TextDecoder` adds a `+10–15 dB` decoder gap** (`12.6–17.0 dB` literal). (3) **Learned-`z` family switching FAILS** (`20.5–52.6 dB` in `ae_main`/`ae_killed`; `10.1 dB` in `ab_noDisp` probe) due to unsupervised off-family probe rows (D12), tiny `sigma_lat` jitter (`0.013`) causing `comb_notch+comb_notch` symmetry collapse, and `tanh` plateaus. |
| **M4** (Test-set evaluation) | **NOT RUN (HELD)** | Frozen `test` set remains untouched pending fix & Decision Brief sign-off. |

---

## 3. Code Improvements Landed on Recovery Branch

1. **`carrier/signals.py`:** Fixed `load_episode_set` O(N²) ZIP re-decompression bug (`0.18s` vs `30s+`/2 GB OOM).
2. **`carrier/models/decoder.py` + `carrier/tests/test_decoder_cache.py`:** Added bit-exact per-layer KV-cache to `TextDecoder.greedy` (`17.3×` CPU speedup, verified bit-identical to uncached loop).
3. **`carrier/train_ae.py` + `carrier/tests/test_train_resume.py`:** Implemented atomic checkpointing (`tmp` + `fsync` + `os.replace`) and full `--resume` support (model, EMA, optimizer, analytic scheduler, Python/NumPy/Batcher/Torch RNG, step, config mismatch guard) + capped `quick_eval` edit candidates to `min(n_cand, n_edits)`. Verified bit-exact interrupted-vs-uninterrupted equivalence at smoke scale.
4. **`scripts/recovery_diagnostics.py`:** Reproducible, resume-safe Part A / B / C diagnostic suite.
5. **`scripts/precision_diagnostic.py`:** Reproducible, resume-safe CPU-only grouped-neighborhood regression, static B3 functional reconstruction, and separate passive OOD walk readout diagnostic (`reports/precision_diagnostic.md`).
6. **`scripts/encoder_supervision_part_a.py` + `scripts/encoder_supervision_part_bc.py`:** Reproducible, resume-safe shared-encoder gradient audit (Part A) and matched `w_slot = 40` vs. `1.0` CPU continuation + held-out precision / static B3 / edit-geometry evaluation (Parts B & C; `reports/encoder_supervision_diagnostic.md`).
7. **`carrier/train_ae.py` + `scripts/gpu_encoder_supervision_study.py`:** Added opt-in `--slot-weight`, `--slot-loss {mse,smooth_l1}`, `--slot-huber-beta`, and `--save-milestones` with bit-exact `--resume` test coverage (`121/121` pytest passing), plus the self-contained RunPod GPU study runner (`reports/gpu_encoder_supervision_study.md`).

See [reports/gpu_encoder_supervision_study.md](reports/gpu_encoder_supervision_study.md) for the capped `1× L40S` Option A study, [reports/encoder_supervision_diagnostic.md](reports/encoder_supervision_diagnostic.md) for the CPU gradient-isolation study, [reports/precision_diagnostic.md](reports/precision_diagnostic.md) for the frozen-latent precision baseline, [reports/recovery.md](reports/recovery.md) for full Parts A–C recovery evidence, and [RUNBOOK.md](RUNBOOK.md) for exact reproduction commands.
