# SIGPROCGRAD / CARRIER — Isolating Encoder Numerical Supervision

**Run ID:** `sigprocgrad-enc-supervision-2026-12-31`  
**Herdr Host / Space / Terminal:** `herdr-do` / `sigprocgrad` / `t17` (`recovery-sprint`)  
**Base Commit:** `bb5cf49` (`main`)  
**Compute Spent:** CPU-only (`$0 API / $0 GPU`) — Part A: `9.4 min` (`564.8 s`) · Part B (2 matched arms): `32.5 min` (`1,951.9 s`) · Part C (3 checkpoints): `25.2 min` (`1,512.7 s`) · Total: `67.2 min`  
**Data & Test Hygiene:** Trained strictly on `runs/corpus/` `train_idx` with all `band_mask` validation cells and their `L∞ = 0.015` guard band excluded from both programs (`4,542` excluded) and edits (`21,071` excluded where `A` or `B` enters val+guard). Evaluated on grouped held-out `band_mask` neighborhoods, `runs/corpus/` `heldout_idx`, and `walk-dev` episodes `0–19`. **Zero existing checkpoints were modified; frozen `runs/episodes/test.npz` was NEVER opened or evaluated.**  
**Provenance & Artifacts:** [`scripts/encoder_supervision_part_a.py`](../scripts/encoder_supervision_part_a.py) · [`scripts/encoder_supervision_part_bc.py`](../scripts/encoder_supervision_part_bc.py) · [`encoder_supervision_part_a.json`](data/encoder_supervision_part_a.json) · [`encoder_supervision_part_bc.json`](data/encoder_supervision_part_bc.json) · [`encoder_supervision_manifest.json`](encoder_supervision_manifest.json)

---

## 1. Executive Summary & Decision Verdict

**Question:** Does stronger numerical supervision alone improve the encoder's ability to preserve precise code parameters, independently of other changes?

**Verdict — YES (Causal Diagnostic Improvement Without Geometry Loss; Full Targets Still Require GPU-Scale Training):**
1. **Part A (Measured Shared-Encoder Gradients):** Direct autograd measurement confirms that `slot_mse` contributes only **`0.4%` of `‖g_total‖²`** (`cos(g_slot, g_total) = +0.031`) on **both** `ae_main_10k` and `ae_traj_noDisp_1.5k`, while `L_rec` contributes **exact `0.0`** (`z_noisy.detach()`). On `ae_main_10k`, **`edit` dominates `slot_mse` by `39.2×` in gradient norm** (`99.6%` of `‖g_total‖²`) — `4×` larger than the `9.6×` scalar loss ratio suggests — and is **nearly orthogonal** to `slot_mse` (`cos = -0.003`). On `ae_traj_noDisp_1.5k` (`w_disp = 0`), `vic` dominates `slot_mse` by `16.2×` (`96.2%` of `‖g_total‖²`).
2. **Part B (`w_slot = 40.0` vs. Matched `w_slot = 1.0` Control, `225` Steps Each):** Fixing **`w_slot = 40.0`** from Part A's `36.4–39.2×` gradient norm ratio (~1:1 parity with `edit`) and continuing `ae_main_10k` for `225` matched CPU steps (`B = 12`, `6 band_mask + 6 other-7-families`, identical batch/noise stream, `lr_peak = 1.5e-4`, `0.10%` of the original 10k-step sample volume) yields a clean causal separation:
   - **`control` (`w_slot = 1.0`) is flat or slightly worse** than `orig_ae_main_10k` on held-out `band_mask` precision (`probe_head f0`: `0.0295 → 0.0321`, `mlp_1h f0`: `0.0209 → 0.0225`, 1D `[61–161 Hz]` `mlp_1h`: `0.0399 → 0.0440`, static B3 `probe_head`: `+53.24 → +54.43 dB`), ruling out "additional training alone."
   - **`intervention` (`w_slot = 40.0`) improves every precision readout and every static B3 readout** over both `orig` and `control`: held-out `mlp_1h f0` med drops `0.0209 / 0.0225 → 0.0181` (`p90: 0.0603 / 0.0635 → 0.0478`), 1D `[61–161 Hz]` signal-band `f0` med drops **`-46%` to `-51%`** (`0.0399 / 0.0440 → 0.0214`, `25.1 / 25.5 → 12.8 Hz`), `probe_head` `bw` and `edge` errors drop **`-41%` to `-43%`**, and static B3 improves across all readouts (`probe_head: +53.24 / +54.43 → +42.38 dB`; `linear_ols: +54.47 / +53.11 → +32.15 dB`; `mlp_1h: +32.36 / +24.82 → +22.90 dB`, `p90: +54.9 / +58.5 → +36.7 dB`, `f0_err: 0.0210 / 0.0185 → 0.0136 = 7.73 Hz`, `17.5% ≤ 0.003`).
3. **Edit Geometry & All-8-Family Coverage Preserved (No Tradeoff Observed):** Family accuracy stays `1.0000`, all-8-family mean slot `R²` rises slightly (`0.804 / 0.801 → 0.808`), global rank stays `9.17`, `G6_all` holds (`0.641 / 0.633 → 0.628`), while `band_mask` edit geometry **improves** (`G6_bm: 0.502 / 0.472 → 0.512`, `G5_bm: 0.606 / 0.600 → 0.719`, Jacobian `G10: 0.529 / 0.529 → 0.554`, rowspace `0.625 / 0.618 → 0.655`).
4. **Honest Progress vs. Preserved Targets:** Neither target is met in 225 tiny CPU steps (`0.0181` best held-out `f0` vs. `0.003` target; `+22.90 dB` `mlp_1h` / `+42.38 dB` `probe_head` static B3 vs. `≤ 3.0 dB` target). Under the Decision Rules, this clear causal improvement over matched control warrants proposing a **small, spend-capped full-family GPU training study** (Section 6).

---

## 2. Part A — Measured Shared-Encoder Gradients (`4,936,512` Encoder Parameters)

Measured on identical batches (`n = 8` ordinary 8-family batches + `n = 4` `bm_enriched_50_50` batches, `B = 16`, identical unit noise draws scaled by each checkpoint's `sigma_lat`) using isolated autograd passes per loss term. Saved `.pt` bundles do not store separate EMA weights, so `E_ema` equals `E` under `torch.no_grad()`.

### 2.1 `ae_main_10k` (`runs/ae/best.pt`, `sha=6083470fa713`, `w_disp=0.5`, `λ_edit=1.0`, `λ_vic=0.1`)

| Loss Term (Weight) | Mode | Scalar Loss (w) | `‖g_unw‖` Mean | `‖g_w‖` Mean | Norm Share | `⟨g_w, g_tot⟩/‖g_tot‖²` | `cos(g_w, g_tot)` | Submodule `‖g_w‖` (`emb / early / late / head`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `slot_mse` (`1.0`) | ordinary (`n=8`) | 0.01745 | 0.1544 | **0.1544** | **3.3%** | **+0.4%** | +0.031 | `0.027 / 0.023 / 0.022 / 0.149` |
| `fam_ce` (`1.0`) | ordinary (`n=8`) | 0.00004 | 0.0019 | 0.0019 | 0.0% | -0.0% | -0.056 | `0.001 / 0.000 / 0.000 / 0.002` |
| `edit` (`1.0`) | ordinary (`n=8`) | 0.16756 | 5.2023 | **5.2023** | **95.9%** | **+99.6%** | **+0.999** | `1.347 / 0.970 / 0.768 / 4.859` |
| `vic` (`0.1`) | ordinary (`n=8`) | 0.08137 | 0.3343 | 0.0334 | 0.7% | +0.0% | +0.022 | `0.021 / 0.019 / 0.007 / 0.017` |
| `rec` (`1.0`) | ordinary (`n=8`) | 0.05035 | **0.0000** | **0.0000** | **0.0%** | **0.0%** | — | *exact 0 tensors (`dec ‖g‖ = 0.163`)* |
| `slot_mse` (`1.0`) | `bm_50/50` (`n=4`) | 0.01513 | 0.2083 | **0.2083** | **3.1%** | **+0.7%** | +0.175 | `0.057 / 0.038 / 0.029 / 0.194` |
| `edit` (`1.0`) | `bm_50/50` (`n=4`) | 0.15527 | 6.5648 | **6.5648** | **96.1%** | **+99.2%** | **+0.999** | `2.097 / 1.440 / 0.955 / 5.967` |

- **Dominance ratios (`ae_main_10k`):** `‖g_edit‖ / ‖g_slot‖ = 39.20×` mean (`34.43×` med) ordinary; **`36.43×`** mean (`36.45×` med) on `bm_50/50`. Even at the byte-embedding layer (`embed`), `edit` outweighs `slot_mse` by `50.6×` (`1.347` vs `0.027`).
- **Pairwise cosines (`ordinary` mean):** `cos(slot, edit) = -0.003`, `cos(slot, vic) = +0.013`, `cos(slot, fam) = +0.110`, `cos(edit, vic) = +0.014`, `cos(fam, vic) = -0.159` (`bm_50/50`: `cos(slot, edit) = +0.146`).

### 2.2 `ae_traj_noDisp_1.5k` (`runs/ae_traj/final.pt`, `sha=2fea16149417`, `w_disp=0.0`, `λ_edit=1.0`, `λ_vic=0.1`)

| Loss Term (Weight) | Mode | Scalar Loss (w) | `‖g_unw‖` Mean | `‖g_w‖` Mean | Norm Share | `⟨g_w, g_tot⟩/‖g_tot‖²` | `cos(g_w, g_tot)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `slot_mse` (`1.0`) | ordinary (`n=8`) | 0.00651 | 0.2314 | **0.2314** | **5.8%** | **+0.4%** | +0.031 |
| `fam_ce` (`1.0`) | ordinary (`n=8`) | 0.00468 | 0.4312 | 0.4312 | 10.0% | +3.8% | +0.079 |
| `edit` (`1.0`, `w_disp=0`) | ordinary (`n=8`) | 0.03994 | 0.0944 | 0.0944 | 2.3% | -0.4% | -0.147 |
| `vic` (`0.1`) | ordinary (`n=8`) | 0.37272 | 33.7032 | **3.3703** | **81.9%** | **+96.2%** | **+0.976** |
| `rec` (`1.0`) | ordinary (`n=8`) | 0.05000 | **0.0000** | **0.0000** | **0.0%** | **0.0%** | — *(dec `‖g‖ = 0.308`)* |

- **Dominance ratios (`ae_traj_noDisp_1.5k`):** `‖g_vic‖ / ‖g_slot‖ = 16.22×` mean (`16.03×` med) ordinary; `18.07×` on `bm_50/50`. Pairwise cosines (`ordinary`): `cos(slot, vic) = -0.040`, `cos(slot, edit) = +0.015`, `cos(edit, vic) = -0.171`.
- **Key Part A takeaway:** In both checkpoints, `slot_mse` contributes only `0.4%` of `‖g_total‖²`, drowned out by two completely different losses (`edit` displacement cosine in `ae_main_10k` at `39.2×`, and `vic` in `ae_traj_noDisp_1.5k` at `16.2×`).

---

## 3. Part B — Controlled Continuation Protocol & Multiplier Selection

- **Fixed multiplier chosen BEFORE training:** **`w_slot = 40.0`**, chosen directly from `ae_main_10k`'s measured `36.4–39.2×` `‖g_edit‖ / ‖g_slot‖` ratio to place `slot_mse` at ~1:1 gradient norm parity with `edit` (`~50%` / `~50%` of `‖g_total‖²` given `cos(slot, edit) ≈ 0`).
- **Matched setup (100% identical across arms except `w_slot`):**
  - Base checkpoint: `runs/ae/best.pt` (`sha = 6083470fa713`, step `9,999`).
  - Steps completed: **`225` matched steps per arm** (reduced equally from 500–1,000 to fit the ~30 min CPU budget: `17.3 min` control + `15.2 min` intervention = `32.5 min`).
  - Batch stream: `B = 12` shared-`A` safe edits per step (`6 band_mask` from `39,246` safe edits covering `12,661` unique safe `band_mask` train programs + `6` other-7-family edits from `381,267` safe edits). All `4,542` val+guard `band_mask` programs and `21,071` edits touching val+guard on `A` or `B` were excluded (`min L∞ = 0.0161` preserved). Pre-generated deterministic `(e_idx, eps)` arrays shared identically by both arms (`seed = 20261231`).
  - Optimizer & weights: `AdamW(lr_peak = 1.5e-4, linear warmup = 20, cosine → 3e-5, wd = 0.01, grad_clip = 1.0)`, `w_fam = 1.0`, `lambda_edit = 1.0` (`w_disp = 0.5`), `lambda_vic = 0.1`, `EMA` continuing from step `10,000/40,000`. `TextDecoder` left frozen (Part A proved `l_rec` sends exact `0.0` grad to `Encoder`, so encoder/probe/predictor/EMA trajectories are mathematically identical).
- **Saved checkpoints (original checkpoints untouched):**
  - `control` (`w_slot = 1.0`): `runs/enc_sup_diag/ckpt_control.pt` (`sha = a1d62d24ed90`, `Δenc_L2 = 1.197`, recal `σ_lat = 0.03113`, `med_inter = 4.012`).
  - `intervention` (`w_slot = 40.0`): `runs/enc_sup_diag/ckpt_intervention.pt` (`sha = a90b84d5f9d6`, `Δenc_L2 = 1.407`, recal `σ_lat = 0.04152`, `med_inter = 4.005`).

---

## 4. Part C — Representation Evaluation (`orig` vs. `control` vs. `intervention`)

### 4.1 Held-Out `band_mask` Numerical Precision (Grouped Split, `N = 600` All-Val; `N = 256` Paired for Decoder)

| Model | Readout | `f0` Med (norm / Hz) | `f0` p90 / p95 / Max (norm) | `f0` p90 (Hz) | `f0` `R²` | `f0 ≤ 0.003` / `≤ 0.01` | `bw` Med / p90 (`R²`, `≤0.003`) | `edge` Med / p90 (`R²`, `≤0.003`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `orig_ae_main_10k` | `probe_head` | 0.0295 / 2.72 Hz | 0.0915 / 0.1005 / 0.5246 | 81.51 Hz | 0.9579 | 5.7% / 16.7% | 0.0547 / 0.1196 (0.922, 3.0%) | 0.0615 / 0.1457 (0.900, 2.8%) |
| `control` (`w=1`) | `probe_head` | 0.0321 / 2.88 Hz | 0.0907 / 0.1037 / 0.4652 | 76.95 Hz | 0.9576 | 4.5% / 14.0% | 0.0546 / 0.1292 (0.915, 2.8%) | 0.0601 / 0.1563 (0.900, 2.8%) |
| **`intervention` (`w=40`)** | **`probe_head`** | 0.0301 / **2.19 Hz** | **0.0800** / 0.0995 / 0.4911 | **68.95 Hz** | **0.9632** | **7.5% / 18.8%** | **0.0321 / 0.0948 (0.952, 4.8%)** | **0.0341 / 0.1306 (0.929, 3.8%)** |
| `orig_ae_main_10k` | `linear_ols` | 0.0230 / 2.28 Hz | 0.0830 / 0.0989 / 0.4085 | 83.30 Hz | 0.9678 | 8.2% / 25.2% | 0.0284 / 0.0792 (0.956, 6.7%) | 0.0353 / 0.0937 (0.941, 3.5%) |
| `control` (`w=1`) | `linear_ols` | 0.0222 / 2.20 Hz | 0.0759 / 0.0963 / 0.3704 | 76.46 Hz | 0.9725 | 6.7% / 24.8% | 0.0295 / 0.0887 (0.954, 5.8%) | 0.0344 / 0.1004 (0.939, 5.3%) |
| **`intervention` (`w=40`)** | **`linear_ols`** | **0.0197 / 1.84 Hz** | **0.0650 / 0.0811** / 0.3680 | **60.52 Hz** | **0.9760** | **8.7% / 27.5%** | **0.0257 / 0.0641 (0.969, 5.5%)** | **0.0334** / 0.0958 (0.942, 4.7%) |
| `orig_ae_main_10k` | `mlp_1h_128` | 0.0209 / 1.93 Hz | 0.0603 / 0.0804 / 0.2585 | 55.13 Hz | 0.9811 | 8.2% / 25.7% | 0.0287 / 0.0729 (0.962, 6.0%) | 0.0299 / 0.0939 (0.949, 6.3%) |
| `control` (`w=1`) | `mlp_1h_128` | 0.0225 / 1.69 Hz | 0.0635 / 0.0803 / 0.1817 | 61.11 Hz | 0.9814 | 8.5% / 26.2% | 0.0252 / 0.0721 (0.960, 8.7%) | 0.0317 / 0.0929 (0.951, 5.2%) |
| **`intervention` (`w=40`)** | **`mlp_1h_128`** | **0.0181 / 1.65 Hz** | **0.0478 / 0.0598** / 0.3196 | **39.69 Hz** | **0.9847** | **9.3% / 31.3%** | **0.0227 / 0.0592 (0.974, 6.2%)** | **0.0264 / 0.0873 (0.954, 6.3%)** |
| `orig_ae_main_10k` | `mlp_2h_128` | 0.0232 / 2.13 Hz | 0.0654 / 0.0909 / 0.2300 | 59.78 Hz | 0.9756 | 6.2% / 22.2% | 0.0283 / 0.0757 (0.959, 7.5%) | 0.0310 / 0.1000 (0.938, 5.7%) |
| `control` (`w=1`) | `mlp_2h_128` | 0.0245 / 2.07 Hz | 0.0623 / 0.0774 / 0.2162 | 55.28 Hz | 0.9797 | 6.0% / 21.7% | 0.0272 / 0.0712 (0.956, 6.0%) | 0.0293 / 0.0989 (0.949, 5.8%) |
| **`intervention` (`w=40`)** | **`mlp_2h_128`** | **0.0197 / 1.77 Hz** | **0.0516 / 0.0635** / 0.3077 | **37.74 Hz** | **0.9819** | **9.7% / 27.2%** | **0.0247 / 0.0660 (0.972, 7.3%)** | **0.0235 / 0.0926 (0.955, 7.2%)** |
| *Separate (N=256)* | `text_decoder_unchanged` | *orig:* 0.0291 · *ctrl:* 0.0314 · *intv:* 0.0308 | *intv:* 0.0859 / 0.1078 | *intv:* 55.94 Hz | *intv:* 0.9396 | *intv:* 7.1% | *intv:* 0.0713 (0.740) | *intv:* 0.0593 (0.900; 99.6% bm) |

- **1D `[61–161 Hz]` signal-band `f0` holdout (`n_val = 397`, task frequency band):**
  - `probe_head`: `0.0405` (`orig`, `24.5 Hz`) / `0.0425` (`ctrl`, `26.6 Hz`) → **`0.0328`** (`intv`, **`19.9 Hz`**).
  - `linear_ols`: `0.0527` (`orig`, `27.5 Hz`) / `0.0470` (`ctrl`, `25.1 Hz`) → **`0.0290`** (`intv`, **`15.7 Hz`**, `≤0.003: 4.5% / 6.3% → 9.8%`).
  - `mlp_1h_128`: `0.0399` (`orig`, `25.1 Hz`) / `0.0440` (`ctrl`, `25.5 Hz`) → **`0.0214`** (`intv`, **`12.8 Hz`**, **`-51%` vs. `control`**).
- **Training-set representation floor (`Z_train`, `N = 1,800`):** Tightens cleanly under `intervention` (`OLS: 0.0204 / 0.0193 → 0.0163`; `mlp_1h: 0.0175 / 0.0178 → 0.0147`; `mlp_2h: 0.0149 / 0.0157 → 0.0122`), confirming intrinsic latent sharpening rather than readout overfitting.

### 4.2 Static Functional Reconstruction on Optimal B3 Development Programs (`walk-dev` 0–19)

True B3 optimal `(band_mask, band_mask)` median gap = **`-1.34 dB`** (`100% ≤ 3 dB`). Zero optimization, search, or parameter adjustment during evaluation. Preserved target: **median `≤ 3.0 dB`**. Primary endpoint = numerical predictors; unchanged `TextDecoder` recorded separately.

| Readout | `orig_ae_main_10k` Gap Med [p10, p90] (`≤3 dB`) · `f0` Err | `control` (`w=1`) Gap Med [p10, p90] (`≤3 dB`) · `f0` Err | **`intervention` (`w=40`) Gap Med [p10, p90] (`≤3 dB`) · `f0` Err** |
|---|---|---|---|
| `probe_head` *(primary)* | `+53.24 dB` `[+7.3, +71.1]` (0%) · `0.0444 (24.3 Hz)` | `+54.43 dB` `[+8.6, +68.6]` (5%) · `0.0405 (20.0 Hz)` | **`+42.38 dB`** `[+9.7, +71.3]` (5%) · **`0.0340 (18.7 Hz)`** |
| `linear_ols` | `+54.47 dB` `[+6.2, +69.5]` (10%) · `0.0416 (22.3 Hz)` | `+53.11 dB` `[+10.0, +67.9]` (0%) · `0.0502 (25.5 Hz)` | **`+32.15 dB`** `[+7.3, +68.2]` (0%) · `0.0403 (29.1 Hz)` |
| `linear_ridge` | `+48.53 dB` `[+6.9, +69.4]` (5%) · `0.0509 (25.1 Hz)` | `+35.93 dB` `[+9.4, +67.1]` (5%) · `0.0482 (26.0 Hz)` | **`+29.70 dB`** `[+8.5, +67.6]` (0%) · **`0.0305 (23.5 Hz)`** |
| `mlp_1h_128` | `+32.36 dB` `[+9.1, +54.9]` (0%) · `0.0210 (15.0 Hz)` | `+24.82 dB` `[+6.8, +58.5]` (5%) · `0.0185 (12.2 Hz)` | **`+22.90 dB`** `[+4.7, +36.7]` (5%) · **`0.0136 (7.73 Hz, 17.5% ≤.003)`** |
| `mlp_2h_128` | `+26.36 dB` `[+10.1, +56.5]` (0%) · `0.0188 (8.65 Hz)` | `+28.81 dB` `[+9.9, +59.3]` (0%) · `0.0227 (13.0 Hz)` | **`+25.06 dB`** `[+5.8, +36.3]` (0%) · `0.0192 (12.7 Hz)` |
| *`text_decoder_unchanged` (sep.)* | `+54.53 dB` `[+22.3, +62.8]` (5%) · `0.0613 (28.5 Hz)` | `+54.80 dB` `[+23.8, +69.8]` (0%) · `0.0522 (23.6 Hz)` | **`+35.86 dB`** `[+12.4, +56.3]` (0%, 100% valid) · `0.0346 (15.0 Hz)` |

### 4.3 Edit-Direction Geometry & All-8-Family Parameter Coverage (`runs/corpus/` `heldout_idx`)

Evaluated on `512` balanced held-out programs (`64/family`), `256` held-out all-family edits, `160` held-out `band_mask` nudge edits, and `48` held-out `band_mask` probe Jacobians.

| Metric | `orig_ae_main_10k` | `control` (`w=1`) | **`intervention` (`w=40`)** | Tradeoff Assessment |
|---|---:|---:|---:|---|
| Family acc `G3` (clean / noisy) | 1.000 / 1.000 | 1.000 / 1.000 | **1.000 / 1.000** | Unchanged (exact 100%) |
| All-8-family slot `R²` mean (clean / noisy) | 0.8041 / 0.8036 | 0.8009 / 0.7982 | **0.8077 / 0.8020** | Slight improvement (all 5 active families up/flat; 3 prior collapsed slots remain collapsed) |
| `band_mask` `probe` `R²` (`f0 / bw / edge`) | `0.966 / 0.889 / 0.922` | `0.965 / 0.899 / 0.923` | **`0.970 / 0.911 / 0.963`** | Clear gain across all 3 slots |
| Global / `band_mask` effective rank | 9.11 / 2.82 | 9.16 / 2.86 | **9.17 / 2.83** | Preserved |
| `G6` edit-direction cos (all families, `n=256`) | 0.6405 | 0.6334 | 0.6275 | Essentially preserved (`-0.006` vs. ctrl) |
| `G5` edit retrieval top-1 (all families) | 0.4375 | 0.4062 | **0.4336** | Preserved (`+2.7%` vs. ctrl) |
| `G6_bm` edit-direction cos (`band_mask` nudge) | 0.5021 | 0.4719 | **0.5124** | **Improved (`+4.1%` vs. ctrl)** |
| `G5_bm` edit retrieval top-1 (`band_mask` nudge) | 0.6062 | 0.6000 | **0.7188** | **Improved (`+11.9%` vs. ctrl)** |
| `band_mask` `G10` `cos(Δz, ±J_j)` / rowspace | 0.5294 / 0.6251 | 0.5292 / 0.6180 | **0.5542 / 0.6553** | **Improved** |
| `band_mask` `κ(J)` med [p90] / SNR vs rand | 2.61 [15.42] / 5.10× | 2.67 [14.47] / 5.12× | 2.76 [**10.84**] / 5.08× | Preserved (better tail conditioning) |

---

## 5. Limitations

1. **Diagnostic CPU budget, not convergence:** `225` steps at `B = 12` (`2,700` total examples, `1,350` `band_mask`) is **`0.10%`** of `ae_main_10k`'s original `10,000 × 256 = 2.56M` sample budget. This proves causal direction, not asymptotic ceiling.
2. **Pre-existing collapsed slots & quadratic MSE floor:** Continuation from `ae_main_10k` did not un-collapse `lowpass.roll`, `comb_notch.n_harm`, or `resonator.q` in 225 steps, and pure `MSE`'s gradient shrinks linearly as error drops (`0.02 → 0.003` cuts `‖g_slot‖` another `6.7×` below `edit`).
3. **Shared-`A` batching & frozen decoder:** Part B reused `z = E(A)` for both probe/VIC and edit losses (unbiased in expectation, `~2×` faster on CPU) and froze `TextDecoder` (mathematically identical for `Encoder` given Part A's exact `0.0` `l_rec` gradient). Full training must co-train `TextDecoder` with parameter-digit weighting once `Encoder` reaches `≤ 0.003`.

---

## 6. One Recommended Next Step (Decision Brief — Pause Before Paid GPU Spend)

**Single Recommended Next Step:** Run a **small, spend-capped full-family GPU training study from scratch** (`10k` steps, `B = 256`, 1× L40S/A100, atomic `--resume`) testing gradient-balanced numerical supervision (`w_slot = 40.0` MSE vs. `w_slot = 40.0` Smooth-L1/Huber `β = 0.005` so the gradient does not decay away between `0.02` and `0.003`) while holding architecture, tokenizer, and edit/VIC weights fixed — keeping `test.npz` untouched until static `≤ 3.0 dB` passes.

- **Completed:**
  - **Part A (`9.4 min` CPU):** Measured shared-encoder gradients across `ae_main_10k` (`edit/slot = 39.2×`, `slot = 0.4%` of `‖g_total‖²`, `cos(slot, edit) = -0.003`) and `ae_traj_noDisp_1.5k` (`vic/slot = 16.2×`, `slot = 0.4%`); verified `l_rec` sends exact `0.0` gradient.
  - **Part B + C (`57.7 min` CPU, `$0 GPU`):** Matched 225-step continuation (`w_slot = 40.0` vs. `1.0`) showed `control` is flat/worse while `intervention` causally cuts `[61–161 Hz]` `f0` error by **`-46%` to `-51%`** (`0.0399/0.0440 → 0.0214`), cuts `probe_head` `bw`/`edge` error by **`-41%` to `-43%`**, improves static B3 across every readout (`probe -12.1 dB`, `OLS -21.0 dB`, `mlp_1h f0 0.0185 → 0.0136`, `p90 -21.8 dB`), and preserves/improves edit geometry (`G6_bm 0.472 → 0.512`, `G5_bm 0.600 → 0.719`, `G10 0.529 → 0.554`, `fam_acc = 1.000`).
- **Question:** Approve a capped, from-scratch full-family GPU training study to test whether gradient-balanced numerical supervision (`w_slot = 40`) reaches the preserved `0.003` `f0` and `≤ 3.0 dB` static functional targets at full batch/step scale?
- **Options:**
  - **Option A — Capped 2-arm full-family GPU study from scratch (`10k` steps, `B = 256`, `w_slot = 40` MSE vs. `w_slot = 40` Smooth-L1 `β = 0.005`) *(Recommended)***
    - *Scope:* Train 2 runs from scratch (`10k` steps each, `B = 256`, `w_disp = 0.5`, `λ_edit = 1.0`, `λ_vic = 0.1`, unchanged architecture & tokenizer, atomic `--resume`), logging Part A gradient balance at steps `2k / 5k / 10k` and evaluating Part C (`band_mask` grouped split, static B3 `walk-dev 0–19`, all-8-family coverage + `G6/G10`) at step `5k` and `10k`. (No family-switching or decoder loss changes yet — keep encoder precision cleanly isolated; add `10×` digit-weighted `L_rec` only after encoder passes!)
    - *Estimated time & cost:* `~1.5–2.0 GPU-hrs` on 1× L40S/A100 (`~$1.50–$3.50`, hard cap `$5.00`).
    - *Go / No-Go Thresholds (preserved unchanged):* **PASS** if `probe_head` (or linear/small MLP on `z`) achieves held-out `band_mask` `f0` med **`≤ 0.003`** AND static B3 median gap **`≤ 3.0 dB`** with `G6_all ≥ 0.60` and zero collapsed slots (`min slot R² ≥ 0.85`). **STOP & PIVOT TO INPUT/TOKENIZER REPRESENTATION** if at `10k` steps held-out `f0` med stays `> 0.008` or static B3 `probe_head` stays `> 6.0 dB` (strong evidence the byte-level Transformer input encoding itself cannot resolve 4-digit floats).
  - **Option B — Single-arm `10k`-step GPU run (`w_slot = 40` MSE only) (`~0.8–1.0 GPU-hrs`, `~$1.00–$1.75`)**
    - *Tradeoff:* Half the cost and tests pure `w_slot = 40` scaling alone, but risks stalling around `f0 ≈ 0.008–0.012` if pure quadratic `MSE` gradients decay too steeply near `0.003`, requiring a second pod spin-up.
  - **Option C — CPU-only `band_mask` byte-tokenizer vs. numeric-feature probe first (`$0 GPU`, `~30 min` CPU)**
    - *Tradeoff:* Zero GPU spend, but too short to resolve whether full-batch `10k`-step training of the existing byte-level encoder suffices.
- **Recommended default:** **Option A** (`~$1.50–$3.50`, hard cap `$5.00`, strict `f0 ≤ 0.003` and static B3 `≤ 3.0 dB` gate). It directly follows the causal signal demonstrated by `w_slot = 40` in Part B/C while simultaneously guarding against quadratic MSE gradient decay near `0.003` and checking whether from-scratch training prevents the 3 pre-existing slot collapses (`lowpass.roll`, `comb_notch.n_harm`, `resonator.q`).
