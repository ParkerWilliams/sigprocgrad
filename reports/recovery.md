# SIGPROCGRAD / CARRIER — Research Recovery Report

**Run ID:** `sigprocgrad-recovery-2026-12-30`  
**Compute spent:** CPU-only (`$0 API / $0 GPU`) on `herdr-do` (2 vCPU, 3.8 GB RAM)  
**Evaluation data:** `runs/episodes/walk-dev.npz` (seeds `0–19`) and `runs/corpus/` (`heldout_idx`) only. **Frozen `test` split (`runs/episodes/test.npz`) was NEVER opened or evaluated.**  
**Provenance:** [`reports/recovery_manifest.json`](recovery_manifest.json) · [`STATE.md`](../STATE.md) · [`RUNBOOK.md`](../RUNBOOK.md) · [`scripts/recovery_diagnostics.py`](../scripts/recovery_diagnostics.py)  
**Summary data tables:** [`part_a_summary.json`](data/part_a_summary.json) · [`part_b_summary.json`](data/part_b_summary.json) · [`part_c_summary.json`](data/part_c_summary.json) · [`micro_diagnostics.json`](data/micro_diagnostics.json)

---

## 1. Executive Summary: Which Links Work vs. Which Are Broken

This sprint isolated every link in the two-node differentiable-execution chain on identical `walk-dev` episodes (`0–19`, 3 walk seeds, 400 steps) without spending paid GPU compute or launching the old 40k sweep.

**Headline verdict:** **Do NOT launch the old 40k-step sweep (`scripts/full_run.sh`).** The differentiable seam and latent-to-probe gradient path **already work**, while **three specific, orthogonal bottlenecks** explain why end-to-end literal walks fail — none of which is solved by simply running 40k steps of the old recipe (and the August handoff's "rank ≥ 24" concern was pointing at the wrong target).

| Link in the Chain | Verdict | Exact Discriminating Measurement (`walk-dev` 0–19) |
|---|---|---|
| **1. Executor & two-node seam gradients (`diffexec`)** | **WORKS (EXACT)** | Hard-clamp parity `9.53e-15` rel. Explicit FD check: **Node 1 (across seam)** p95 `6.44e-6`, **Node 2 (direct)** p95 `3.17e-5`. 2-node B3 solves 20/20 (`-1.38 dB` med) while 1-node solves 0/20 (`+23.84 dB`). Exact commutativity (`7.11e-15 dB`). |
| **2. Direct & semantic-space walk optimization (Arms 1–2)** | **WORKS *IF* `tanh` non-saturated + warmup** | Pure 400-step Adam on `(band_mask, band_mask)` reaches **`-0.83 dB`** from blind wide-soft init (`f0≈215, bw≈360, edge≈9`), vs **`+67.23 dB`** from midpoint (`f_lo<0, edge≈1.2` → `sech²` plateau). Explicit R⁶⁴ semantic control reaches **`+0.96 dB`** fixed and **`+1.68 dB`** (`65% ≤ 3 dB`) with soft warmup (`T_w=60`), vs **`+54.91 dB` (`0%`)** hard-only (`T_w=0`). |
| **3. Learned `z` → probe → 2-node credit assignment (Arm 3, on-family)** | **PROBE PATH WORKS** | Starting on-family (`band_mask+band_mask`), gradient descent on `(z1, z2)` solves the 2-node task through the frozen probes on **every checkpoint tested**: `probe_hard` median **`+2.22 dB`** (`ae_main_10k` lr=0.01, `55% ≤ 3 dB`), **`+0.67 dB`** (`ae_traj_noDisp_1.5k`, `78% ≤ 3 dB`), **`+2.00 dB`** (`ab_noDisp_vic0.1`, `60% ≤ 3 dB`). |
| **4. Encoder/Decoder numerical precision (`D(z)` gap)** | **BROKEN (PRIMARY BLOCKER)** | Even on **ground-truth optimal B3 programs (`-1.34 dB`) with zero walk steps**, `D(E(opt))` degrades to **`+43.1` to `+57.2 dB`** (`f0` error `0.028–0.061` norm ≈ `±15–40 Hz` on a `±2 Hz` passband). During Arm 3 walks, `TextDecoder.greedy` drops `probe_hard` (`0.67–2.22 dB`) by **+10.4 to +15.0 dB** (`lit_med = 12.6–17.0 dB`, `0–2% ≤ 3 dB`). Cause: `L_rec` weights ~345 boilerplate syntax bytes equally with ~15 parameter digits on detached `z`, and `L_probe` MSE stops improving around `0.03–0.05` normalized error. |
| **5. Learned-`z` structural routing / family switching (Arm 4)** | **BROKEN (SECONDARY BLOCKER)** | Even in `probe_hard`, `ae_main_10k` stalls at **`+20.47 dB`** (`0% ≤ 3 dB`, 58/60 collapse to `comb_notch+comb_notch`), and `ae_killed_10k` stalls at **`+52.62 dB`**. Three concrete causes: (a) **D12 unsupervised off-family probe rows** extrapolate `band_mask` at `z_neutral` to `edge=0.53 Hz` (`tanh`-saturated, `κ=18.6`) in `ae_main_10k` and a `7 Hz` sliver at `256 Hz` in `ae_killed_10k`, whereas `ab_noDisp` happens to extrapolate `edge=3.43 Hz` (`κ=1.7`) and solves **`50% ≤ 3 dB`** (`probe_hard` med `10.07 dB`) via emergent `band_mask+comb_notch`; (b) tiny `sigma_lat=0.013` fails to break carrier-first symmetry; (c) hard-only (`T_w=0`) fails universally (`41.8–57.1 dB`). |
| **6. Historical global rank gate (M2-G7 ≥ 24)** | **MISCALIBRATED DIAGNOSTIC** | High-rank `noDisp` checkpoints (`rank 48–53`) have 75–77% of code-edit variance outside the probe Jacobian rowspace; probe gradient steps yield **`0.00 dB` / `r = -0.16`** literal change. Low-rank edit-trained `ae_main_10k` (`rank 9.26`, per-family rank matching intrinsic slots) has `60%` rowspace overlap and yields **`r = +0.59–0.74` / `81%` sign agreement** on literal single steps. |

---

## 2. Repository Inventory & Reconciliation vs. August Handoff

Full inventory is in [`STATE.md`](../STATE.md) and [`reports/recovery_manifest.json`](recovery_manifest.json). Key corrections to `notes/handoff.md`:

1. **`runs/ae/best.pt` is step 9,999, not 12,000:** `train_main.log` ran to step 12,800 before stopping without writing `final.pt`; `best.pt` was last saved at step 9,999 (`val_edit_top1 = 0.326`, `val_rank = 9.42`, `val_slot_mse = 0.0157`).
2. **`runs/_killed_ae_step10500/best.pt` (also step 9,999) has nearly half the `val_slot_mse` (`0.0085` vs `0.0157`):** It did not collapse `lowpass.roll` (`R²=0.809`) or `comb_notch.n_harm` (`R²=0.852`), whereas `runs/ae/best.pt` collapsed both (`R² ≈ 0`).
3. **No `--pointwise` (B5, `lambda_edit=0`) checkpoint exists locally:** All 20 `.pt` files have `pointwise=False`. `ab_noDisp_vic0.1/final.pt` (`1.2k`, `w_disp=0`) and `ae_traj/final.pt` (`1.5k`, `w_disp=0`) have near-zero edit direction (`0.014–0.016`) and serve as high-rank, no-displacement controls.
4. **Two CPU engineering bugs fixed (verified bit-exact, `120/120` pytest passing):**
   - `carrier/signals.py:load_episode_set`: fixed O(N²) ZIP re-decompression inside loop (`0.18s` vs `30s+` / OOM).
   - `carrier/models/decoder.py`: added bit-exact per-layer KV cache to `TextDecoder.greedy` (`17.3×` CPU speedup, pinned by `test_decoder_cache.py`).

---

## 3. Part A — Direct Execution Controls (`walk-dev` 0–19)

Artifact: [`reports/data/part_a_summary.json`](data/part_a_summary.json).

### A.1 Executor Parity & Explicit Two-Node Seam Gradient Verification
- **M1-G1 render/parse round-trip (`n=2000`):** `1.0000` exact, `1.0000` canonical, `1.0000` tokenizer round-trip.
- **M1-G2a literal vs. diff hard-clamp parity (`n=200`):** max relative error **`9.53e-15`** (threshold `1e-6`).
- **Explicit two-node seam finite differences (`120` interior pairs, `ε = 1e-5`, `n_harm` away from half-integers):**
  - **Node 1 (across seam through Node 2):** 120/120 scored, median **`4.71e-8`**, p95 **`6.44e-6`**, max **`3.60e-5`** (continuous-only p95 `3.12e-6`).
  - **Node 2 (direct):** 120/120 scored, median **`7.32e-8`**, p95 **`3.17e-5`** (continuous-only p95 `1.01e-5`).

### A.2 Two-Sided Attenuation Budget (B3 Enumeration) & Commutativity
On all `20` `walk-dev` episodes (seeds `0–19`, `FLOOR = 0.0316` = `-30.0 dB`):
- **Best single program (8 families enumerated):** median gap **`23.84 dB`** (`p10 = 17.29`, `min = 14.80`, `0/20 ≤ 3 dB`), winner `band_mask` on 20/20.
- **Best two-program cascade (64 pairs enumerated):** median gap **`-1.38 dB`** (`p90 = 0.92`, `max = 1.82`, `20/20 ≤ 3 dB`), winners `band_mask+band_mask` (18/20), `band_mask+comb_notch` (1/20), `band_mask+bandpass` (1/20).
- **Paired per-episode composition margin (`gap_1 - gap_2`):** median **`24.83 dB`**, range **`[17.55, 26.95] dB`** — **20/20 episodes are solved by 2 nodes and unsolvable by 1 node.**
- **Commutativity check:** swapping `(node 1, node 2)` on all 20 B3 winners gives max `|SI-SNR(1→2) - SI-SNR(2→1)| = 7.11e-15 dB`.

### A.3 Fixed-Family Direct Optimization Controls & the `tanh` Saturation Discovery
| Fixed Families | Grid+Coord+Descent (B3) Med [p90] | Pure Adam 400 (`broad_blind`, `edge≈1.2`) Med | Pure Adam 400 (`wide_soft_blind`, `edge≈9`) Med [Best/3] | Pure Adam 400 (`random`) Med [Best/3] |
|---|---:|---:|---:|---:|
| `band_mask + band_mask` | **-1.34 dB** [0.92] | +67.23 dB (`|g|≈1e-3`) | **-0.83 dB** [-0.86] (`95% ≤ 3 dB`) | +53.74 dB [24.03] |
| `highpass + band_mask` | **+1.72 dB** [4.80] | +24.50 dB | **+4.16 dB** (`lr=0.03`) / **+0.23 dB** (`lr=0.10`, [-0.84]) | +25.43 dB [23.15] |
| `comb_notch + band_mask` | **-0.26 dB** [1.41] | +24.69 dB | — | +37.37 dB [25.16] |
| `bandstop + bandpass` (spec B4) | +6.94 dB [8.84] | **+7.64 dB** (`|g|≈0.14`) | — | +25.75 dB [9.43] |
| `band_mask` (1-node) | +23.84 dB [27.25] | +54.76 dB | +24.09 dB [23.99] | +53.71 dB [51.68] |

**Key landscape insight:** `band_mask` uses `tanh((f - f_lo)/(2*edge))`. When initialized at midpoint (`f0=20.6, bw=163 → f_lo=-61 Hz, edge=1.2 Hz`), `sech²(Δf/(2*edge))` vanishes to `<1e-20`, trapping pure Adam at `+67.23 dB`. Polynomial-tail `bandstop+bandpass` has no dead plateau and converges directly to its own global ceiling (`7.64` vs `6.94 dB`, confirming D14 that its ceiling cannot pass `3 dB`). Starting `band_mask` blind but wide & soft (`f0≈215, bw≈360, edge≈9`, `f_lo≈35 Hz`) removes the plateau and solves `(band_mask, band_mask)` to **`-0.83 dB`** (`95% ≤ 3 dB`, `95%` broad-narrow functional split) without any grid search.

---

## 4. Part B — Latent Geometry Audit Across 6 Existing Checkpoints

Artifacts: [`reports/data/part_b_summary.json`](data/part_b_summary.json) and [`reports/data/micro_diagnostics.json`](data/micro_diagnostics.json).  
Evaluated on balanced held-out corpus programs (`64/family = 512` embedded; `16/family = 128` greedy-decoded; `25×9 = 225` chord interior points; `48/family` exact probe Jacobians; `30/family` single-slot nudges vs 8 matched-norm random directions each).

### B.1 M2 Gates & Geometry Overview
| Checkpoint | Step | `l_vic` / `w_disp` | `σ_lat` / `inter` | G1 Valid | **G2 1% (Med Err)** | G3 Acc | **G4 R² Mean / Worst** | G5 Top-1 | G6 Dir | G7 Rank | G8 Sens | G9 Chord | G10 Align |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Spec threshold* | *40k* | *0.1 / 0.5* | — | *≥0.98* | *≥0.95* | *≥0.995* | *≥0.99* | *≥0.90* | *≥0.80* | *≥24* | *[0.05,0.8]* | *≥0.90* | *≥0.50* |
| `ae_main_10k` | 9,999 | 0.1 / 0.50 | 0.013 / 4.01 | **1.000** | 0.016 (0.078) | **1.000** | 0.802 / -0.022 | 0.381† | 0.630 | 9.26 | 0.022 | **0.956** | 0.461 |
| `ae_killed_10k` | 9,999 | 0.1 / 0.50 | 0.013 / 4.04 | **1.000** | 0.039 (0.068) | **1.000** | 0.892 / -0.001 | 0.377† | 0.633 | 9.24 | 0.024 | **0.933** | **0.535** |
| `ab_disp_vic0.1_1.2k` | 1,199 | 0.1 / 0.50 | 0.015 / 4.53 | **0.992** | 0.016 (0.275) | **1.000** | 0.718 / -0.004 | 0.105‡ | 0.206 | 7.09 | 0.034 | **0.987** | **0.513** |
| `ab_disp0.25_vic1.0_1.2k` | 1,199 | 1.0 / 0.25 | 0.012 / 4.67 | **0.992** | 0.008 (0.380) | **1.000** | 0.531 / -0.028 | 0.072† | 0.165 | 19.29 | 0.019 | **0.996** | 0.139 |
| `ab_noDisp_vic0.1_1.2k` | 1,199 | 0.1 / 0.00 | 0.448 / 9.43 | **0.984** | 0.094 (0.089) | **1.000** | **0.950 / 0.796** | 0.125† | 0.015 | **48.32** | **0.203** | **1.000** | 0.223 |
| `ae_traj_noDisp_1.5k` | 1,499 | 0.1 / 0.00 | 0.576 / 10.39 | **1.000** | 0.094 (0.071) | **1.000** | **0.955 / 0.832** | 0.340‡ | 0.027 | **53.08** | **0.188** | **0.996** | 0.222 |

*†`n_cand=512`; ‡`n_cand=256`. All checkpoints have `0.0%` decoded programs within `0.002` normalized slot error.*

### B.2 Per-Family Rank, Probe Jacobian Conditioning, and Edit-Through-`J` vs. Random
On `ae_main_10k` (and `ae_killed_10k`), **per-family effective rank tracks intrinsic slot count** (`gauss_smooth` 1.06, `band_mask` 2.99, `bandpass` 2.09, `bandstop` 2.16, `highpass` 1.58), EXCEPT where `w_disp=0.5` collapsed specific low-leverage slots (`ae_main_10k`: `lowpass.roll` R²=0.007, `resonator.q` R²=-0.001, `comb_notch.n_harm` R²=-0.022; `ae_killed_10k`: only `resonator.q` R²=-0.001). Under `1×` and `3× σ_lat` noise, family accuracy stays `1.000` and R² barely shifts; under geometry-normalized `0.05 × median_inter` noise (`0.201`), mean continuous R² drops `0.848 → 0.745`.

| Checkpoint | `band_mask` `κ(J_cont)` Med [p90] | Cont. `cos(Δz, ±J_j)` vs Rand | `cos(J Δz, Δs)` Med vs Rand | Cross-Slot Leakage Med | Edit SNR vs Rand | `‖P_J Δz‖/‖Δz‖` Rowspace Frac | Discrete `n_harm` `G10` | Step `0.05×inter` Pred→Lit `ΔSNR` (`r`, sign) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ae_main_10k` | 2.61 [10.15] | 0.468 vs 0.099 | **0.995** vs 0.581 | **0.099** | **5.12×** | **0.604** | 0.181 | **+1.22 → +0.22 dB** (`r=0.59`, `69%`; at `0.10×`: **`r=0.74`, `81%`**) |
| `ae_killed_10k` | 2.42 [3.29] | **0.530** vs 0.098 | **0.991** vs 0.543 | 0.128 | **5.81×** | **0.632** | **0.727** | +0.55 → -0.06 dB (`r=0.35`, `50%`, `fam_ok=0.75`) |
| `ab_disp_vic0.1_1.2k` | 1.52 [1.75] | 0.520 vs 0.101 | 0.976 vs 0.562 | 0.201 | **6.76×** | **0.782** | 0.264 | +0.07 → -0.01 dB (`r=-0.64`) |
| `ab_disp0.25_vic1.0_1.2k` | 1.60 [2.85] | 0.139 vs 0.102 | 0.531 vs 0.564 | 0.899 | 2.54× | 0.394 | 0.145 | +0.29 → +0.00 dB (`probe_dec_mae=0.213`) |
| `ab_noDisp_vic0.1_1.2k` | 2.19 [3.12] | 0.219 vs 0.101 | 0.975 vs 0.560 | 0.229 | 2.12× | 0.248 | 0.320 | **+0.51 → +0.00 dB** (`r=0.01`, `50%`) |
| `ae_traj_noDisp_1.5k` | 2.17 [3.71] | 0.212 vs 0.101 | 0.986 vs 0.556 | 0.166 | 2.02× | 0.232 | 0.427 | **+0.87 → +0.00 dB** (`r=-0.16`, `44%`) |

**Key geometric finding:** High global rank (`48–53` in `noDisp`) puts **75–77% of code-edit displacements orthogonal to the probe Jacobian**, so stepping along the probe gradient improves the probe (`+0.87 dB`) while `D(z')` produces **0.00 dB** literal improvement (`r = -0.16`). Conversely, low-rank edit-trained `ae_main_10k` (`rank 9.26`) aligns `60.4%` of code edits with the 1–3D probe rowspace (`5.1×` above random), turning probe gradients into real literal-execution improvements (`r = +0.74`, `81%` sign agreement at `0.10×inter`).

### B.3 The Smoking Gun: Static Round-Trip Ceiling on Ground-Truth Optimal Programs (`micro_diagnostics.json`)
Taking the 20 optimal B3 `(band_mask, band_mask)` solutions (median gap **`-1.34 dB`**) and simply encoding then reading out **with zero walk steps**:

| Checkpoint | True Optimal Gap | `Probe(E(opt))` Literal Gap | `Probe` `f0` Err (norm) | **`D(E(opt))` Literal Gap** | **`D` `f0` Err (norm)** |
|---|---:|---:|---:|---:|---:|
| `ae_main_10k` | -1.34 dB | +53.24 dB | 0.0444 | **+54.53 dB** | 0.0613 |
| `ae_killed_10k` | -1.34 dB | +54.46 dB | 0.0471 | **+43.11 dB** | 0.0485 |
| `ab_noDisp_vic0.1_1.2k` | -1.34 dB | +24.22 dB | 0.0374 | **+47.29 dB** | 0.0307 |
| `ae_traj_noDisp_1.5k` | -1.34 dB | +24.56 dB | 0.0317 | **+57.18 dB** | 0.0276 |

Because `f0` spans `8.73` octaves (`[1, 425] Hz`), a `0.03–0.06` normalized error shifts `f0` by `±15–40 Hz` — completely missing a narrow `±2 Hz` passband. **No walk can beat the decoder's static representation floor until numerical slot precision improves by ~10–20×.**

---

## 5. Part C — Two-Node Credit Assignment Isolation (`walk-dev` 0–19 × 3 seeds)

Artifact: [`reports/data/part_c_summary.json`](data/part_c_summary.json). All arms run on identical episodes `0–19`, seeds `(0, 1, 2)` (`60` walks/arm; `20` for deterministic `neutral_exact`), `400` steps (`24,000` episode-step objective evals per 60-walk arm), cosine LR decay from step 200.

### C.1 Complete Comparison Across Arms 1–5
| Arm / Condition | Checkpoint | Init / Warmup (`T_w`) | **Literal Gap Med [p10, p90]** | **Literal ≤3 dB** | **Probe-Hard Gap Med [≤3 dB]** | Valid Rate | Probe–Dec MAE | Grad `‖g1‖ / ‖g2‖` | Flips (W / H) | Functional Division (Broad-Narrow / Identical / Top Unordered Pair) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1a. Direct slots (`bm+bm`)** | — | `wide_soft` / — | **-0.83** [-2.19, 1.41] | **95%** | — | 1.00 | 0 | 1.72 / 1.46 | — | **95%** bn · 0% id · `bm+bm` (60) |
| **1b. Direct slots (`hp+bm`, lr=0.1)** | — | `wide_soft` / — | **+0.23** [-2.19, 4.23] | **82%** | — | 1.00 | 0 | 0.015 / 1.48 | — | **97%** bn · 0% id · `bm+hp` (60) |
| **1c. Direct slots (`bm+bm`)** | — | `broad_blind` / — | +67.23 [51.8, 98.7] | 0% | — | 1.00 | 0 | 1e-3 / 5e-4 | — | 0% bn · 33% id · `bm+bm` (60) |
| **1d. Direct 1-node (`bm`)** | — | `wide_soft` / — | +24.09 [17.3, 27.2] | 0% | — | 1.00 | 0 | 0.20 / — | — | (1-node full; easy 1-node: **-1.10 dB**) |
| **2a. Semantic R⁶⁴ fixed (`bm+bm`)** | — | `on_family` / 0 | **+0.96** [-0.77, 4.35] | **83%** | — | 1.00 | 0 | — | 0 / 0 | **87%** bn · 0% id · `bm+bm` (60) |
| **2b. Semantic R⁶⁴ fixed (`hp+bm`)** | — | `on_family` / 0 | **+1.40** [-0.55, 3.97] | **83%** | — | 1.00 | 0 | — | 0 / 0 | **98%** bn · 0% id · `bm+hp` (60) |
| **2c. Semantic R⁶⁴ switch (warmup)** | — | `neut_jit` / 60 | **+1.68** [-0.16, 6.07] | **65%** | — | 1.00 | 0 | — | 2.8 / 0.2 | **82%** bn · 2% id · `bm+bm`(37), `bm+bp`(10), `bm+bs`(8) |
| **2d. Semantic R⁶⁴ switch (hard)** | — | `neut_jit` / 0 | +54.91 [48.2, 58.8] | 0% | — | 1.00 | 0 | — | 0 / 0 | 0% bn · 100% id · `gs+gs` (60) |
| **2e. Semantic R⁶⁴ switch (hard)** | — | `random` / 0 | +28.53 [13.3, 58.7] | 3% | — | 1.00 | 0 | — | 0 / 1.9 | 7% bn · 0% id · mixed |
| **3a. Learned `z` B4 (`bm+bm`)** | `ae_main_10k` | `neut_jit` / 0 | +53.03 [23.8, 57.4] | 0% | +35.10 [0%] | 0.94 | 0.075 | — | 0 / 0 | 0% bn · 22% id · `gs+gs`(23), `cn+gs`(16) *(off-family init bug)* |
| **3b. Learned `z` B4 (`bm+bm`, lr=0.03)** | `ae_main_10k` | `on_family` / 0 | +12.82 [9.31, 16.1] | 0% | +5.55 [17%] | 0.98 | 0.107 | — | 0 / 0 | 12% bn · 23% id · `bm+bm`(51), `bm+cn`(9) |
| **3c. Learned `z` B4 (`bm+bm`, lr=0.01)** | `ae_main_10k` | `on_family` / 0 | +12.59 [9.44, 16.5] | 2% | **+2.22 [55%]** | 0.86 | 0.100 | — | 0 / 0 | 20% bn · 12% id · `bm+bm`(48), `bm+cn`(12) |
| **3d. Learned `z` B4 (`hp+bm`)** | `ae_main_10k` | `on_family` / 0 | +13.40 [8.93, 15.8] | 0% | +12.66 [15%] | 0.85 | 0.113 | — | 0 / 0 | **82%** bn · 0% id · `bm+hp`(60) |
| **4a. Learned `z` switch (warmup)** | `ae_main_10k` | `neut_exact` / 60 | +20.60 [18.1, 21.8] | 0% | +20.52 [0%] | 0.97 | 0.194 | — | 3.8 / 0.0 | 0% bn · **100%** id (`rms=0.000`) · `cn+cn`(20) *(D15 confirmed)* |
| **4b. Learned `z` switch (warmup)** | `ae_main_10k` | `neut_jit` / 60 | +20.96 [18.1, 22.1] | 0% | +20.47 [0%] | 0.94 | 0.199 | — | 3.5 / 0.0 | 0% bn · **90%** id (`rms=0.028`) · `cn+cn`(58) |
| **4c. Learned `z` switch (hard)** | `ae_main_10k` | `neut_jit` / 0 | +57.07 [53.4, 61.3] | 0% | +53.71 [0%] | 0.20 | 0.076 | — | 0 / 36.5 | 0% bn · 100% id · `gs+gs`(60) |
| **4d. Learned `z` switch (warmup)** | `ae_main_10k` | `random` / 60 | +26.31 [21.7, 54.5] | 0% | +20.83 [2%] | 0.81 | 0.132 | — | 1.1 / 0.2 | 0% bn · 2% id · `cn+hp`(7), `bs+hp`(6) |
| **4e. Learned `z` switch (hard)** | `ae_main_10k` | `random` / 0 | +46.88 [22.9, 79.9] | 0% | +25.81 [0%] | 0.65 | 0.111 | — | 0 / 0.7 | 0% bn · 5% id · mixed |
| **5a. `ae_killed_10k` B4 (`bm+bm`)** | `ae_killed_10k` | `on_family` / 0 | +21.77 | 0% | +16.50 [10%] | 0.77 | 0.071 | — | 0 / 0 | `bm+bm`(56), `bm+hp`(4) |
| **5b. `ab_noDisp` B4 (`bm+bm`)** | `ab_noDisp_1.2k` | `on_family` / 0 | +17.00 | 0% | **+2.00 [60%]** | 0.99 | 0.117 | — | 0 / 0 | `bm+bm`(60) |
| **5c. `ab_noDisp` switch (warmup)** | `ab_noDisp_1.2k` | `neut_jit` / 60 | +24.58 | 0% | **+10.07 [50%]** | 1.00 | 0.165 | — | 2.2 / 0.0 | `cn+cn`(30), **`bm+cn`(18)** |
| **5d. `ae_traj` B4 (`bm+bm`)** | `ae_traj_1.5k` | `on_family` / 0 | +14.79 | 0% | **+0.67 [78%]** | 0.99 | 0.093 | — | 0 / 0 | `bm+bm`(60) |
| **5e. `ae_traj` switch (warmup)** | `ae_traj_1.5k` | `neut_jit` / 60 | +26.03 | 0% | +18.05 [42%] | 1.00 | 0.094 | — | 2.1 / 0.0 | **`bm+cn`(23)**, `cn+cn`(23) |
| **5f. `ab_disp0.25` B4 (`bm+bm`)** | `ab_disp0.25_1.2k` | `on_family` / 0 | +14.70 | 0% | **+2.37 [57%]** | 0.94 | 0.165 | — | 0 / 0 | `bm+bm`(60) |
| **5g. `ab_disp_vic0.1` B4 (`bm+bm`)** | `ab_disp_1.2k` | `on_family` / 0 | +14.18 | 2% | **+2.55 [58%]** | 0.95 | 0.134 | — | 0 / 0 | `bm+bm`(60) |

*Note: Zero walks hit the divergence radius (`6 × median_inter`) across all arms. Single-node easy control on `ae_main_10k`: `easy_1node_neutral_warmup` stalls at `17.63 dB` (`gauss_smooth`, 0 flips); `easy_1node_on_family_bm` stalls at `14.11 dB` (`probe_hard 15.59 dB`, `z_drift = 4.58`).*

### C.2 Why Warmup Routing Worked in `ab_noDisp` (50% ≤ 3 dB in Probe) but Failed in `ae_main_10k` (0%)
Inspecting each checkpoint's unsupervised `band_mask` probe row (D12) evaluated at `z_neutral = E(gauss_smooth(150))`:
- `ab_noDisp_vic0.1_1.2k`: `f0 = 44.8 Hz, bw = 133.5 Hz, edge = 3.43 Hz`, `κ(J) = 1.66` → soft edges allow gradient capture; **50%** of walks emerge into `band_mask+comb_notch` and reach `≤ 3 dB` in `probe_hard`!
- `ae_traj_noDisp_1.5k`: `f0 = 56.4 Hz, bw = 196.5 Hz, edge = 4.18 Hz`, `κ(J) = 2.20` → **42%** reach `≤ 3 dB` in `probe_hard`!
- `ae_main_10k`: `f0 = 38.0 Hz, bw = 146.9 Hz, edge = 0.53 Hz`, `κ(J) = 18.55` → razor-sharp `tanh` wall pins `band_mask` dead during warmup; even sweeping `jitter ∈ {0.013, 0.25, 0.50, 1.00}` breaks `comb_notch+comb_notch` symmetry (`20/20 → 3/20`) yet leaves `diff_gap_med` stuck at `20.3–21.4 dB` (`0–5% ≤ 3 dB`).
- `ae_killed_10k`: `f0 = 255.6 Hz, bw = 7.1 Hz, edge = 0.63 Hz` → blind 7 Hz sliver misses both carrier and signal (`52.62 dB`).

### C.3 Representative Failure Cases
- **Decoder blur on solved probe walks (`ae_main_10k`, Arm 3d ep 0):** `probe_hard` reached `4.65 dB`, yet `TextDecoder.greedy` emitted `highpass(fc=33.1, roll=2.636) + band_mask(f0=116.6, bw=110.3, edge=9.014)` (`lit = 13.02 dB` — 110 Hz passband instead of ~4 Hz).
- **Off-family init mismatch in spec B4 (`ae_main_10k`, Arm 3a ep 0):** forcing `band_mask` probe rows while starting at `z_neutral` yields `probe_hard = 16.04 dB`, while `D(z)` decodes `gauss_smooth(sigma_f=261.6) + gauss_smooth(sigma_f=261.6)` (`lit = 55.38 dB`).
- **Carrier-first symmetry collapse (`ae_main_10k`, Arm 4b ep 0):** `jitter = 0.013` leaves both nodes collapsing to `comb_notch(f0=1.034, n_harm=5, bw=3.33) + comb_notch(f0=1.034, n_harm=5, bw=2.433)` (`lit = 17.25 dB`, carrier killed, zero noise rejection).

---

## 6. Answers to the 5 Decision Points (`RECOVERY_BRIEF.md` §5)

1. **Direct/semantic controls:** **SUCCEED once `band_mask` avoids `tanh` saturation** (`-0.83 dB` direct, `+1.68 dB` explicit R⁶⁴ switching with warmup). **Task/executor caveat:** `band_mask`'s sharp `tanh` formula has an exponentially flat plateau whenever `f_lo < 0` or `edge` is small, and hard-only family switching (`T_w=0`) fails even in a perfect semantic space (`54.91 dB`).
2. **Fixed-family learned latents (Arm 3 B4):** **Probe path SUCCEEDS (`0.67–2.22 dB`), literal decode FAILS (`12.6–17.0 dB`).** Failure is cleanly isolated to **(a) static encoder/decoder numerical imprecision** (`D(E(opt))` = `+43–57 dB`, `G2 @ 1% = 1.6–9.4%`) and **(b) off-manifold walk drift (`1.9–8.2` units)** causing `probe_vs_decoder_slot_mae ≈ 0.09–0.16`. It is *not* a broken seam or broken probe Jacobian conditioning (`κ ≈ 1.4–3.1`).
3. **Family switching on learned latents (Arm 4):** **FAILS in `ae_main_10k` (`20.5 dB`) / `ae_killed_10k` (`52.6 dB`), PARTIALLY WORKS in `ab_noDisp` (`50% ≤ 3 dB` in `probe_hard`).** Isolated to structural routing mechanics: D12 leaves off-family probe rows unsupervised (randomly extrapolating saturated `band_mask` edges at `z_neutral`), and `sigma_lat=0.013` is too small to break carrier-first symmetry.
4. **Edit-trained (`w_disp=0.5`) vs. no-displacement (`w_disp=0`):** **Nuanced split — edit supervision HAS earned local single-step alignment (`r = 0.74` vs `-0.16`, `60%` vs `24%` rowspace), but HURT static slot fidelity (`mean R² 0.80` with 3 collapsed slots vs `0.955` with 0 collapse) and HURT multi-step walk performance in `probe_hard` (`2.22` vs `0.67 dB` fixed; `20.5` vs `10.1 dB` switching).** A true `--pointwise` (`lambda_edit=0`) checkpoint does not exist yet and remains required for B5.
5. **Proposal for a functionally justified representation gate (without silently modifying historical M2-G7):**
   Keep historical `M2-G7 (global effective rank ≥ 24)` logged transparently as **historical / unrelaxed**, and propose a functionally justified diagnostic gate **`M2-G7b (Intrinsic Semantic Geometry)`** requiring all four of:
   - Per-family continuous effective rank `≥ 0.75 × n_cont_slots` for every family (catches slot collapse like `lowpass.roll`/`resonator.q` without rewarding 40 surplus off-manifold dimensions);
   - Worst continuous per-slot Jacobian condition number `median κ(J_cont) ≤ 10`;
   - Edit-to-Jacobian rowspace capture `median ‖P_J Δz‖ / ‖Δz‖ ≥ 0.45` AND `median |J_j Δz| / E[|J_j r|] ≥ 3.0×`;
   - **Static task round-trip fidelity (new `M2-G2b`):** encoding and decoding optimal `walk-dev` programs `D(E(opt))` achieves median gap `≤ 3 dB` (requiring `f0` MAE `≤ 0.003` normalized — directly pinning the exact bottleneck uncovered here!).

---

## 7. Atomic Resume Readiness (`carrier/train_ae.py`)

Before any new GPU training is launched, atomic `--resume` was implemented and verified on CPU smoke scale:
- Saves model (`encoder`, `probes`, `predictor`, `decoder`), `ema`, `AdamW` optimizer state, analytic cosine LR step, Python/NumPy/Batcher/Torch CPU+CUDA RNG states, `sigma_lat`/`median_nn`/`median_inter`, `best_top1`, `history`, and `train_cfg` (with mismatch guard) via `*.tmp` + `fsync` + `os.replace`.
- Verified bit-exact interrupted (step 8) vs. uninterrupted (step 16) parameter, EMA, and loss-trajectory equivalence in `carrier/tests/test_train_resume.py` (`120/120` pytest passing).

---

## 8. Decision Brief (Pause Gate Before Any Paid GPU Run)

- **Completed:**
  - Verified M0/M1/executor parity (`9.53e-15`), exact node-1/node-2 seam gradients (p95 `6.4e-6` / `3.2e-5`), B3 1-vs-2 node budget (`23.84` vs `-1.38 dB`), and fixed-family/R⁶⁴ semantic positive controls (`-0.83 dB` direct, `+1.68 dB` switching with warmup) on `walk-dev` 0–19 (`3cbc9ca`, `$0`).
  - Audited 6 existing checkpoints (Part B, `e279985`) and ran 5-arm credit-assignment isolation (Part C): proved the **probe gradient path already solves 2-node fixed-family walks (`0.67–2.22 dB`)**, while **static encoder/decoder slot precision (`D(E(opt)) = +43–57 dB`, `G2 @ 1% = 1.6–9.4%`)** and **unsupervised off-family `band_mask` probe extrapolation (D12)** are the broken links.
  - Fixed O(N²) episode loader, added bit-exact KV-cached greedy decoding (`17.3×` CPU speedup, `55f5a19`), and implemented + verified bit-exact atomic `--resume` in `carrier/train_ae.py` (`120/120` pytest passing).
- **Question:** Which targeted intervention should we approve next to close the `+10–15 dB` decoder precision gap and test whether true literal-decoded two-node credit assignment works (before touching the frozen `test` set)?
- **Options:**
  - **Option A — Fix precision loss & run a focused 10k-step GPU diagnostic pair (edit-trained vs. pointwise B5) *(Recommended)***
    - *Scope:* On a single `≥40 GB` GPU (e.g., A100/L40S), first add two minimal, principled training fixes: (1) upweight parameter-digit tokens (`~10×`) in `L_rec` + increase `L_probe` slot-MSE weight (`10×` or Huber/L1) so `f0` reaches `<0.003` normalized (`G2 @ 1% ≥ 0.90`, `D(E(opt)) ≤ 3 dB`), and (2) add carry-over auxiliary slot supervision (using `grammar.carryover_norm`, fixing D12's blind `band_mask` extrapolation at `z_neutral`) + a mild `w_disp=0.2` / `lambda_vic=0.1` balance to prevent slot collapse. Run **10k steps** each of edit-trained + pointwise B5 (`--pointwise`, using atomic `--resume`), then re-run Part B + Part C on `walk-dev` 0–19.
    - *Estimated time & cost:* ~`1.5–2.0 GPU-hrs` total (~`$1.50–$3.50` on ephemeral L40S/A100).
    - *Justification & stop criterion:* Justified because `probe_hard` already reaches `0.67–2.22 dB`; if `D(E(opt)) ≤ 3 dB` is achieved at 10k steps and Arm 3 literal B4 reaches `≤ 3 dB`, proceed to full budget + M4; **STOP** if `D(E(opt))` stays `> 6 dB` or Arm 3 literal B4 stays `> 6 dB` at 10k steps (indicates byte-level denoising decoder cannot hold sub-percent continuous precision without architectural change).
  - **Option B — CPU-only decoder-only / walk-projection experiment first (`$0 GPU`, ~20 min CPU)**
    - *Scope:* Before touching GPU training, test on `ae_main_10k` / `ae_traj_noDisp_1.5k` whether (1) a lightweight latent-to-slot re-projection (`z ← E(render(Probe(z)))` periodic projection) or (2) a tiny CPU-trained precision-weighted decoder head on frozen `z` closes the `10–15 dB` gap. Note: `Probe(E(opt))` already has `0.03–0.04` `f0` error, proving frozen `E(x)` itself lacks `<0.003` frequency resolution — so Option B can only bound the decoder-only half, not fix the encoder.
    - *Estimated time & cost:* ~`20–30 min` CPU (`$0`).
    - *Stop criterion:* Useful only as a sanity check; cannot achieve `D(E(opt)) ≤ 3 dB` without retraining `E`.
  - **Option C — Pause / accept current clean negative result on existing checkpoints (`$0`)**
    - *Scope:* Stop here with zero additional GPU spend. Document that the current code+edit AE architecture/loss achieves working differentiable probe credit assignment (`0.67–2.22 dB` on-family) and local edit alignment (`r=0.74`), but fails literal-code recovery (`12.6–21.0 dB`) because byte-level CE on boilerplate-heavy code snippets fails to preserve `<0.3%` continuous numerical precision.
    - *Estimated time & cost:* `0 min` / `$0`.
- **Recommended default:** **Option A** (focused 10k-step edit vs. pointwise B5 GPU pair with parameter-digit weighting + higher probe slot weight + carry-over off-family slot regularization, ~$2–$3.50, hard stop at `D(E(opt)) > 6 dB`). It directly targets the single measured bottleneck (`f0` precision `0.04 → <0.003`) AND supplies the missing B5 pointwise baseline needed to evaluate whether edit supervision helps once the decoder can actually express the solution.
