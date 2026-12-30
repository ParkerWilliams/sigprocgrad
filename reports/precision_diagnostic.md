# SIGPROCGRAD / CARRIER — CPU-Only Numerical Precision Diagnostic

**Run ID:** `sigprocgrad-precision-diag-2026-12-30`  
**Herdr Host / Space / Terminal:** `herdr-do` / `sigprocgrad` / `t17` (`recovery-sprint`)  
**Base Commit:** `cbc6393` (`main`)  
**Compute Spent:** `25.0 min` (`1,499.5 s`) CPU-only (`$0 API / $0 GPU`)  
**Evaluation Data:** `runs/corpus/` (`train_idx`, `band_mask` only) and `runs/episodes/walk-dev.npz` (seeds `0–19`). **Frozen `runs/episodes/test.npz` was NEVER opened or evaluated. Zero existing model weights were modified.**  
**Provenance & Artifacts:** [`scripts/precision_diagnostic.py`](../scripts/precision_diagnostic.py) · [`reports/data/precision_diagnostic_summary.json`](data/precision_diagnostic_summary.json) · [`reports/precision_diagnostic_manifest.json`](precision_diagnostic_manifest.json)

---

## 1. Executive Summary & Stopping-Rule Verdict

**Question:** Does the unchanged encoder representation `z = E(program)` preserve the continuous numerical precision (`~0.003` normalized `f0` error) needed to reconstruct functioning `band_mask` DSP code, or is that precision missing from `z` (rather than merely inaccessible to the existing `ProbeHeads` / `TextDecoder`)?

**Verdict — Negative Diagnostic (Stopping Rule 2 Triggered):**  
Neither linear regression (`OLS`, grouped-CV `Ridge`) nor small nonlinear regression (`1-hidden-layer MLP` matching `ProbeHeads` width, `2-hidden-layer MLP`) recovers adequate precision on held-out `band_mask` parameter neighborhoods or closes the static functional reconstruction gap on either checkpoint:

| Metric / Gate (Preserved Unchanged) | Target | `ae_main_10k` (`runs/ae/best.pt`) Best New Reg. vs. Orig. Probe / Decoder | `ae_traj_noDisp_1.5k` (`runs/ae_traj/final.pt`) Best New Reg. vs. Orig. Probe / Decoder |
|---|---|---|---|
| Held-out `f0` abs err (norm, med) | `~0.003` | **`0.0210`** (`mlp_1h`) vs. `0.0283` / `0.0291` (**7.0× off**) | **`0.0185`** (`mlp_1h`) vs. `0.0266` / `0.0317` (**6.2× off**) |
| Held-out `f0` meeting `≤ 0.003` norm | high (`≥90%`) | **`9.4%`** (`ridge`) vs. `6.2%` / `9.4%` | **`8.6%`** (`ols`/`mlp_2h`) vs. `7.0%` / `9.4%` |
| Held-out all-3 slots `≤ 0.003` norm | high | **`0.0%`** (all models) | **`0.4%`** (`mlp_2h`; `0.0%` others) |
| Held-out 1D `[61–161 Hz]` `f0` med err | `~0.003` | **`0.0399`** (`25.1 Hz`, `mlp_1h`) | **`0.0286`** (`16.9 Hz`, `ridge`) |
| **Static B3 optimal round-trip gap** | **`≤ 3.0 dB`** | **`+26.36 dB`** (`0% ≤ 3 dB`, `mlp_2h`) vs. `+53.24` / `+54.53 dB` | **`+25.25 dB`** (`0% ≤ 3 dB`, `mlp_1h`) vs. `+24.56` / `+57.18 dB` |

**Interpretation (with explicit caveat):** This negative result is **strong evidence supporting an encoder-side intervention** (not a mathematical proof that the information is completely absent from `z`). Why does the encoder lack `<0.003` resolution in `carrier/train_ae.py`? Inspecting lines 494–512 of `carrier/train_ae.py` reveals the exact mechanism:
1. `L_rec` trains on **`z_noisy.detach()`** (spec 5.4), so text reconstruction sends **zero gradient** into `Encoder`.
2. The only numerical parameter gradient reaching `Encoder` is `probe_mse` inside `l_probe = ce + mse` (weight `1.0`). At `0.02` error, `mse ≈ 4e-4` (and at `0.003`, `9e-6`), which is dwarfed by `l_edit` and `l_vic` (`O(0.1–1.0)`).

Two secondary findings also emerge clearly:
- **Partial decoder-side loss exists for `bw`/`edge`:** New regressors cut held-out `bw` and `edge` error by `1.5–2.8×` relative to `TextDecoder` (`bw R²` jumps from `0.76–0.77` to `0.95–0.96`), confirming that `TextDecoder` *also* loses precision on top of the encoder's `~0.02` `f0` floor.
- **Separate OOD walk drift:** Unconstrained probe-driven walks drift `42.5×` (`ae_main_10k`) and `4.8×` (`ae_traj_noDisp_1.5k`) beyond typical training nearest-neighbor distance; as `orig_probe` optimizes from `+8 dB` to `+1.1–2.4 dB`, *both* `TextDecoder` and independently fit regressors degrade sharply (`+20` to `+74 dB`).

---

## 2. Experimental Setup, Checkpoints, and Grouped Split

### Checkpoints Tested (Strictly Read-Only)
- **`ae_main_10k`:** `runs/ae/best.pt` · `sha256_12 = 6083470fa713` · step `9,999` · `w_disp = 0.5`, `lambda_vic = 0.1`, global effective rank `9.26`, `sigma_lat = 0.01310`, `median_nn = 0.02620`, `median_inter = 4.0139`.
- **`ae_traj_noDisp_1.5k`:** `runs/ae_traj/final.pt` · `sha256_12 = 2fea16149417` · step `1,499` · `w_disp = 0.0`, `lambda_vic = 0.1`, global effective rank `53.08`, `sigma_lat = 0.57560`, `median_nn = 1.15120`, `median_inter = 10.3866`.

### Parameter-Neighborhood Grouped Split (Zero Near-Identical Leakage)
- **Pool:** `runs/corpus/` `train_idx` filtered to `band_mask` only (`17,871` unique ordinary programs). B3 optimal solutions, walk states, task targets, and `test.npz` were strictly excluded from fitting and CV.
- **3D cell partition:** `[0, 1]^3` over normalized `(f0, bw, edge)` partitioned into `10 × 4 × 4 = 160` cells. Held out `30` validation cells (`3` per `f0` decile, spanning the full `[1, 425] Hz` range) and kept `130` training cells (`seed = 20261230`).
- **Strict guard band:** Dropped `1,229` training candidates within `L∞ < 0.015` (`5×` the `0.003` target) of any held-out validation cell box. Sampled **`n_train = 1,800`** and **`n_val = 600`** (`n_val_decode = 256` evenly indexed for exact paired `TextDecoder.greedy` evaluation).
- **Verified separation:** Minimum exact `L∞` distance between any val point and any train point = **`0.0161`** (`median = 0.0643`); minimum `L2` = `0.0179` (`median = 0.0783`).
- **Sensitivity split (1D signal-band `f0` holdout):** Held out the entire `f0_norm ∈ [0.68, 0.84]` band (`[61.28, 161.38] Hz`, guard `0.015`, `n_train = 1,933`, `n_val = 397`) from the same `2,400` encoded programs.

### Regression Models (Fit Strictly on `n_train = 1,800` Grouped Cells)
All models standardize `z` on `Z_train` only, predict `[f0_norm, bw_norm, edge_norm]`, and clip to `[0, 1]` at evaluation (logging raw out-of-bounds rate `oob`). Hyperparameters were selected by 5-fold grouped-cell inner CV on `Z_train` only:
- `linear_ols`: exact least squares.
- `linear_ridge`: grid `α ∈ [1e-6, 1e2]` (`ae_main_10k` selected `α = 0.1`; `ae_traj_noDisp_1.5k` selected `α = 10.0`).
- `mlp_1h_128`: `64 → 128 (GELU) → 3` (`8,707` params, matching `ProbeHeads` hidden width; `wd = 1e-4` on `ae_main_10k`, `1e-2` on `ae_traj_noDisp_1.5k`).
- `mlp_2h_128`: `64 → 128 → 128 → 3` (`25,219` params; `wd = 1e-4` on `ae_main_10k`, `1e-2` on `ae_traj_noDisp_1.5k`).

---

## 3. Paired Numerical Results on Held-Out `band_mask` Neighborhoods

All rows within each table are scored on the **exact same `N = 256` latent vectors `z = E(program)`** (results on the full `N = 600` validation set are nearly identical and recorded in [`precision_diagnostic_summary.json`](data/precision_diagnostic_summary.json)).

### 3.1 `ae_main_10k` (`runs/ae/best.pt`, `sha=6083470fa713`, paired `N = 256`)

| Predictor | `f0` Med (norm / Hz) | `f0` p90 / p95 / Max (norm) | `f0` p90 (Hz) | `f0` `R²` | `f0 ≤ 0.003` / `≤ 0.01` | `bw` Med / p90 (`R²`, `≤0.003`) | `edge` Med / p90 (`R²`, `≤0.003`) | All-3 `≤ 0.003` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_probe` | 0.0283 / 2.88 Hz | 0.0944 / 0.1026 / 0.5246 | 82.41 Hz | 0.9406 | 6.2% / 16.0% | 0.0533 / 0.1156 (0.916, 2.0%) | 0.0581 / 0.1448 (0.921, 3.1%) | 0.0% |
| `text_decoder` *(100% bm)* | 0.0291 / 2.89 Hz | 0.0808 / 0.1019 / 0.5082 | 71.65 Hz | 0.9428 | 9.4% / 21.1% | 0.0758 / 0.2277 (0.759, 1.6%) | 0.0534 / 0.1522 (0.918, 3.5%) | 0.0% |
| `linear_ols` | 0.0233 / 2.65 Hz | 0.0783 / 0.0990 / 0.4085 | 81.50 Hz | 0.9594 | 7.0% / 23.4% | 0.0279 / 0.0843 (0.951, 7.8%) | 0.0365 / 0.1030 (0.952, 3.5%) | 0.0% |
| `linear_ridge` (`α=0.1`) | 0.0246 / 2.69 Hz | 0.0813 / 0.0958 / 0.4102 | 80.56 Hz | 0.9588 | 9.4% / 24.6% | 0.0265 / 0.0820 (0.948, 5.1%) | 0.0371 / 0.1040 (0.951, 4.7%) | 0.0% |
| `mlp_1h_128` (`wd=1e-4`) | **0.0210 / 2.03 Hz** | 0.0605 / 0.0819 / 0.2510 | **52.17 Hz** | **0.9779** | 9.0% / 27.7% | 0.0267 / 0.0725 (0.950, 6.6%) | **0.0319** / 0.1021 (0.960, 5.9%) | 0.0% |
| `mlp_2h_128` (`wd=1e-4`) | 0.0237 / 2.33 Hz | 0.0610 / 0.0938 / 0.2300 | 52.96 Hz | 0.9719 | 5.9% / 23.0% | 0.0276 / 0.0761 (0.947, 7.8%) | 0.0344 / 0.1018 (0.953, 4.3%) | 0.0% |

*Full `N = 600` val agrees closely (`mlp_1h_128`: `f0` med `0.0209`, `p90 = 0.0603`, `R² = 0.9811`, `8.2% ≤ 0.003`; `0.0%` all-3 `≤ 0.003`). Even on the **1,800 training points**, `mlp_2h_128` (`25.2k` params) only reaches training `f0` med `0.0149` (`11.8% ≤ 0.003`, `R² = 0.9940`), and non-parametric 1-NN in `Z_train` has median `|Δf0| = 0.0212` — directly confirming a ~`0.015–0.021` representation noise/blur floor inside `z`.*

### 3.2 `ae_traj_noDisp_1.5k` (`runs/ae_traj/final.pt`, `sha=2fea16149417`, paired `N = 256`)

| Predictor | `f0` Med (norm / Hz) | `f0` p90 / p95 / Max (norm) | `f0` p90 (Hz) | `f0` `R²` | `f0 ≤ 0.003` / `≤ 0.01` | `bw` Med / p90 (`R²`, `≤0.003`) | `edge` Med / p90 (`R²`, `≤0.003`) | All-3 `≤ 0.003` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_probe` | 0.0266 / 2.40 Hz | 0.0596 / 0.0688 / 0.1628 | 40.89 Hz | 0.9796 | 7.0% / 20.7% | 0.0282 / 0.0787 (0.954, 5.5%) | 0.0375 / 0.0945 (0.942, 3.5%) | 0.0% |
| `text_decoder` *(99.2% bm)* | 0.0317 / 2.86 Hz | 0.1275 / 0.1515 / 0.3252 | 60.85 Hz | 0.9268 | 9.4% / 22.8% | 0.0657 / 0.1845 (0.771, 2.0%) | 0.0431 / 0.1452 (0.909, 4.3%) | 0.0% |
| `linear_ols` | 0.0239 / 2.66 Hz | 0.0538 / 0.0676 / 0.2644 | 38.14 Hz | 0.9820 | 8.6% / 20.7% | 0.0216 / 0.0695 (0.953, 7.8%) | 0.0256 / 0.0754 (0.959, 7.8%) | 0.0% |
| `linear_ridge` (`α=10.0`) | 0.0238 / 2.67 Hz | 0.0564 / 0.0660 / 0.2446 | 37.40 Hz | **0.9827** | 8.2% / 22.3% | **0.0208** / 0.0684 (0.951, 7.8%) | 0.0253 / 0.0762 (0.958, 9.0%) | 0.0% |
| `mlp_1h_128` (`wd=1e-2`) | **0.0185 / 1.99 Hz** | **0.0530 / 0.0626** / 0.3581 | **36.08 Hz** | 0.9803 | 8.2% / **30.1%** | 0.0242 / 0.0672 (0.961, 8.2%) | **0.0238** / 0.0763 (0.946, 9.4%) | 0.0% |
| `mlp_2h_128` (`wd=1e-2`) | 0.0239 / 2.48 Hz | 0.0661 / 0.0767 / 0.3637 | 45.82 Hz | 0.9729 | 8.6% / 27.3% | 0.0210 / 0.0649 (0.961, 8.6%) | 0.0249 / 0.0819 (0.945, 7.8%) | 0.4% |

*Full `N = 600` val agrees (`mlp_1h_128`: `f0` med `0.0179`, `p90 = 0.0514`, `R² = 0.9847`, `8.7% ≤ 0.003`). Notably, high-rank `ae_traj_noDisp_1.5k` (`rank = 53.08`) lets `mlp_2h_128` memorize the 1,800 training points down to `f0` med `0.0049` (`R² = 0.9989`), yet held-out error rebounds to `0.0239` (worse than `mlp_1h_128` and equal to linear) — showing that its surplus dimensions carry non-generalizing syntax/token variation rather than smooth continuous `f0` coordinates.*

### 3.3 1D Signal-Band `f0` Holdout (`[61.3, 161.4] Hz`, `n_val = 397`, guard `0.015`)
Holding out the entire task-relevant frequency band yields even larger errors:
- **`ae_main_10k`:** `linear_ols` `0.0527` (`27.5 Hz`, `4.5% ≤ 0.003`), `linear_ridge` `0.0498` (`25.3 Hz`), `mlp_1h_128` `0.0399` (`25.1 Hz`, `7.1% ≤ 0.003`), `mlp_2h_128` `0.0502` (`26.5 Hz`).
- **`ae_traj_noDisp_1.5k`:** `linear_ols` `0.0333` (`18.2 Hz`, `3.5% ≤ 0.003`), `linear_ridge` `0.0286` (`16.9 Hz`, `5.5% ≤ 0.003`), `mlp_1h_128` `0.0382` (`22.5 Hz`), `mlp_2h_128` `0.0391` (`23.7 Hz`).

---

## 4. Static Functional Reconstruction on Optimal B3 Programs (`walk-dev` 0–19)

For each of the `20` `walk-dev` episodes (`40` optimal `band_mask` nodes; true B3 cascade median gap **`-1.34 dB`**, `100% ≤ 3 dB`), we encode `z_opt = E(program_opt)` with **zero walk steps**, predict parameters on identical `z_opt` vectors, render executable code, and score literal SI-SNR gap vs. the frozen oracle (preserved target: **median `≤ 3.0 dB`**). Nearest training-point parameter distance to the 40 optimal nodes is `min L∞ = 0.0297`, `median = 0.0687`, `max = 0.1271` (inside corpus support, though `72.5%` sit at the lower `edge_norm ≤ 0.01` boundary).

| Checkpoint | Predictor (Identical `z_opt`) | **Literal Gap Med [p10, p90]** | IQR | **`≤ 3 dB`** | Valid | `f0` Err Med (norm / Hz, `≤0.003`) | `bw` Med | `edge` Med |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Reference* | *True B3 Optimal (`bm+bm`)* | **`-1.34 dB`** `[-2.77, +0.92]` | 2.08 | **100%** | 100% | `0.0000 / 0.00 Hz` | 0.0000 | 0.0000 |
| `ae_main_10k` | `text_decoder` | `+54.53 dB` `[+22.26, +62.76]` | 7.78 | 5% | 100% | `0.0613 / 28.48 Hz` (5.0%) | 0.0725 | 0.2317 |
| `ae_main_10k` | `orig_probe` | `+53.24 dB` `[+7.28, +71.14]` | 56.57 | 0% | 100% | `0.0444 / 24.26 Hz` (2.5%) | 0.0244 | 0.2692 |
| `ae_main_10k` | `linear_ols` | `+54.47 dB` `[+6.19, +69.45]` | 45.76 | 10% | 100% | `0.0416 / 22.30 Hz` (2.5%) | 0.0304 | 0.3431 |
| `ae_main_10k` | `linear_ridge` | `+48.53 dB` `[+6.92, +69.44]` | 43.05 | 5% | 100% | `0.0509 / 25.06 Hz` (2.5%) | 0.0413 | 0.3442 |
| `ae_main_10k` | `mlp_1h_128` | `+32.36 dB` `[+9.14, +54.94]` | 23.23 | 0% | 100% | `0.0210 / 15.02 Hz` (5.0%) | 0.0304 | 0.3261 |
| `ae_main_10k` | `mlp_2h_128` | **`+26.36 dB`** `[+10.12, +56.45]` | 30.97 | **0%** | 100% | **`0.0188 / 8.65 Hz`** (10.0%) | 0.0455 | 0.1568 |
| `ae_traj_noDisp_1.5k` | `text_decoder` | `+57.18 dB` `[+26.73, +67.42]` | 21.41 | 0% | 95% | `0.0276 / 11.70 Hz` (2.6%) | 0.1135 | 0.0622 |
| `ae_traj_noDisp_1.5k` | `orig_probe` | **`+24.56 dB`** `[+9.63, +55.01]` | 22.67 | **5%** | 100% | `0.0317 / 15.86 Hz` (2.5%) | 0.0378 | 0.2332 |
| `ae_traj_noDisp_1.5k` | `linear_ols` | `+27.22 dB` `[+7.67, +57.29]` | 39.56 | 0% | 100% | `0.0315 / 16.46 Hz` (7.5%) | 0.0355 | 0.2470 |
| `ae_traj_noDisp_1.5k` | `linear_ridge` | `+29.82 dB` `[+6.46, +57.29]` | 42.44 | 10% | 100% | `0.0334 / 15.89 Hz` (7.5%) | 0.0333 | 0.2507 |
| `ae_traj_noDisp_1.5k` | `mlp_1h_128` | `+25.25 dB` `[+10.59, +55.03]` | 34.89 | 0% | 100% | `0.0356 / 20.78 Hz` (10.0%) | 0.0266 | 0.2148 |
| `ae_traj_noDisp_1.5k` | `mlp_2h_128` | `+26.58 dB` `[+11.17, +55.14]` | 28.47 | 5% | 100% | `0.0434 / 26.99 Hz` (0.0%) | 0.0248 | 0.1784 |

**Takeaway:** Neither checkpoint approaches the `≤ 3.0 dB` target (`+24.6` to `+57.2 dB`, `0–10% ≤ 3 dB`). On `ae_main_10k`, `mlp_2h_128` cuts `f0` error from `28.5 Hz` (`text_decoder`) to `8.65 Hz`, halving the gap (`+54.5 → +26.4 dB`), yet `8.65 Hz` still misses the `±2 Hz` signal passband (`0/20 ≤ 3 dB`). On `ae_traj_noDisp_1.5k`, `orig_probe` (`+24.56 dB`) already saturates what linear or small nonlinear regression can recover from `z_opt`, while `TextDecoder` adds another `+32.6 dB` (`+57.18 dB`) due to poor `bw` reconstruction (`0.1135`). Additionally, the `edge` boundary bias (`0.16–0.34` norm across all predictors when `edge_norm ≤ 0.01`) compounds the `f0` loss.

---

## 5. Separate Evaluation Along Optimized On-Family Walks (OOD Check)

*Kept strictly separate from static reconstruction.* Unchanged `orig_probe`-driven on-family `(band_mask, band_mask)` walks (`walk-dev` 0–19, 400 steps, seed `0`; `lr = 0.01` for `ae_main_10k`, `lr = 0.03` for `ae_traj_noDisp_1.5k`) were run with zero participation from the new regressors. All readouts were evaluated passively on identical `z(t)` snapshots. `OOD ratio` = median distance from `z(t)` to the nearest `Z_train` `band_mask` embedding divided by the median training `band_mask` nearest-neighbor spacing (`0.0347` for `ae_main_10k`, `1.2313` for `ae_traj_noDisp_1.5k`).

| Checkpoint | Walk Snapshot | `z` Drift Med | OOD NN Ratio | `orig_probe` Gap (`≤3 dB`) | `text_decoder` Gap (`bm%`) | `linear_ridge` Gap (`oob%`) | `mlp_1h_128` Gap (`oob%`) | `ridge` vs. `probe` MAE (`f0 / bw / edge`) | `dec` vs. `probe` MAE (`f0 / bw / edge`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `ae_main_10k` | `step_0` | 0.00 | `1.37×` | `+42.04` (0%) | `+13.54` (100%) | `+17.93` (0%) | `+18.35` (0%) | `0.022 / 0.077 / 0.110` | `0.092 / 0.079 / 0.136` |
| `ae_main_10k` | `step_60` | 0.80 | `21.05×` | `+7.90` (0%) | `+12.89` (82%) | `+53.82` (44%) | `+70.60` (42%) | `0.242 / 0.484 / 0.279` | `0.051 / 0.059 / 0.133` |
| `ae_main_10k` | `step_200` | 1.46 | `37.74×` | `+9.30` (10%) | `+13.61` (82%) | `+62.93` (57%) | `+62.45` (57%) | `0.418 / 0.425 / 0.406` | `0.040 / 0.079 / 0.133` |
| `ae_main_10k` | `probe_best_diff` *(399)* | 1.64 | **`42.52×`** | **`+2.36` (55%)** | `+20.06` (82%) | `+66.89` (60%) | `+63.12` (68%) | **`0.471 / 0.339 / 0.412`** | `0.038 / 0.099 / 0.152` |
| `ae_traj_noDisp_1.5k` | `step_0` | 0.00 | `1.18×` | `+17.60` (0%) | `+15.29` (100%) | `+23.09` (0%) | `+27.85` (0%) | `0.015 / 0.015 / 0.035` | `0.030 / 0.078 / 0.033` |
| `ae_traj_noDisp_1.5k` | `step_120` | 4.17 | `3.46×` | `+4.55` (15%) | `+14.42` (100%) | `+18.91` (3%) | `+29.99` (10%) | `0.017 / 0.030 / 0.040` | `0.070 / 0.174 / 0.167` |
| `ae_traj_noDisp_1.5k` | `step_200` | 5.82 | `4.55×` | `+3.16` (50%) | `+33.04` (100%) | `+24.41` (4%) | `+36.17` (27%) | `0.022 / 0.044 / 0.063` | `0.142 / 0.172 / 0.181` |
| `ae_traj_noDisp_1.5k` | `probe_best_diff` *(399)* | 6.07 | **`4.81×`** | **`+1.09` (70%)** | `+35.89` (100%) | `+26.05` (4%) | `+32.07` (32%) | **`0.023 / 0.059 / 0.071`** | **`0.191 / 0.206 / 0.191`** |

*Full 8-snapshot trajectory table (including `step_20`, `step_60`, `step_300`, `step_399`, `linear_ols`, and `mlp_2h_128`) is in [`precision_diagnostic_summary.json`](data/precision_diagnostic_summary.json).*

**Two distinct off-distribution dynamics revealed:**
1. **`ae_main_10k` exhibits severe off-manifold probe exploitation:** Because its `band_mask` manifold is low-rank (`~3D`), stepping freely in `R^64` carries `z(t)` to **`42.5×`** training NN distance into the orthogonal complement. `orig_probe` reaches `+2.36 dB`, while independent manifold-trained regressors saturate out of `[0, 1]` (`60–72%` OOB) at `+63` to `+74 dB`, and `text_decoder` worsens from `+12.9 dB` (step 60) to `+20.1 dB` (step 399).
2. **`ae_traj_noDisp_1.5k` stays relatively closer (`4.8×` NN) yet exposes the extreme passband sensitivity:** `linear_ridge` stays well-calibrated (`4%` OOB) and tracks `orig_probe` to `f0 MAE = 0.023`, yet that `0.023` error still degrades `+1.09 dB` to `+26.05 dB`. Meanwhile `text_decoder` drifts dramatically (`dec-probe f0 MAE: 0.030 → 0.191`, gap `+14.4 → +35.9 dB` after step 120), explaining why best-over-trajectory literal walk gaps (`~14.8 dB` in Part C) peaked early before `orig_probe` finished converging.

---

## 6. Limitations

1. **Evidence, not mathematical impossibility proof:** Failing to recover `≤ 0.003` precision with linear models and small 1–2 layer MLPs (`8.7k–25.2k` params) trained on `N = 1,800` corpus programs is strong evidence that `E(program)` lacks smooth, extractable `<0.003` resolution, not a proof that zero high-frequency information exists under arbitrary capacity or sample size. (However, the `0.0149` training-set floor on `ae_main_10k` and train-vs-val memorization gap on `ae_traj_noDisp_1.5k` strongly indicate that usable local precision is absent.)
2. **Single family scoped first (`band_mask`):** Only `band_mask` was diagnosed here because it is the observed B3 winner (`18/20` cascades) and primary frequency bottleneck; other families (`comb_notch`, `highpass`) were not separately regressed.
3. **Boundary concentration of optimal B3 solutions:** `72.5%` of optimal B3 `band_mask` nodes lie at `edge_norm ≤ 0.01`, so static B3 reconstruction tests both interior `f0` precision and boundary `edge` fidelity simultaneously.

---

## 7. One Recommended Next Step (Decision Brief Before Any Paid GPU Run)

**Single Recommended Next Step:** Run a **targeted, budgeted GPU encoder+decoder precision intervention (10k-step edit-trained vs. pointwise B5 diagnostic pair)** that directly fixes the encoder's numerical supervision bottleneck in `carrier/train_ae.py` — do **not** pursue a decoder-only retrofit on the frozen checkpoints, and do **not** launch the old 40k sweep or touch `test.npz`.

- **Completed:**
  - Confirmed on both `ae_main_10k` (`6083470fa713`) and `ae_traj_noDisp_1.5k` (`2fea16149417`) that neither linear nor small nonlinear regression on grouped held-out `band_mask` neighborhoods (`min L∞ = 0.0161`) recovers `~0.003` `f0` precision (best median **`0.0185–0.0210`**, `≤9.4%` meeting `≤0.003`) or closes the static B3 gap (**`+25.3` to `+54.5 dB`** vs. `≤ 3.0 dB` target; `$0 GPU`, `25.0 min` CPU).
  - Identified the exact training-loss cause in `carrier/train_ae.py`: `L_rec` uses `z_noisy.detach()`, leaving unweighted `probe_mse` (`≈ 4e-4` at `0.02` error) as the sole parameter-precision gradient into `Encoder`.
  - Separately confirmed that unconstrained probe walks drift `4.8×–42.5×` off-manifold and degrade both `TextDecoder` and independent regressors as `orig_probe` converges.
- **Question:** Approve a focused, spend-capped GPU training diagnostic to fix encoder+decoder numerical precision (targeting `f0` err `≤ 0.003` and static `D(E(opt)) ≤ 3.0 dB`) before evaluating walks or touching the frozen `test` set?
- **Options:**
  - **Option A — Targeted 10k-step GPU encoder+decoder precision pair (edit-trained vs. pointwise B5) *(Recommended)***
    - *Changes:* (1) Give `Encoder` strong high-precision continuous supervision via `10×–20×` weighted `L1 + MSE` (or Huber) slot loss (removing the vanishing-MSE floor below `0.02`) + multi-scale/Fourier or fine-bin auxiliary loss if needed; (2) upweight parameter-digit tokens (`10×`) in `L_rec` so `TextDecoder` preserves the precision `Encoder` now encodes; (3) add carry-over off-family slot regularization (`grammar.carryover_norm`, fixing D12) and test light manifold/norm regularization during walks once static round-trip passes. Train `10k` steps each of edit-trained + `--pointwise` B5 using atomic `--resume`, then re-run this exact diagnostic + Part C on `walk-dev` 0–19.
    - *Estimated time & cost:* `~1.5–2.0 GPU-hrs` on 1× L40S/A100 (`~$1.50–$3.50`).
    - *Hard stop criterion:* **PASS** if static `Probe(E(opt))` AND `D(E(opt))` both achieve median `≤ 3.0 dB` (`f0` med `≤ 0.003`); **STOP** if `Probe(E(opt)) > 6.0 dB` at 10k steps (indicates byte-level Transformer encoder architecture itself needs numeric-token/hybrid input encoding).
  - **Option B — CPU-only encoder-input / tokenizer micro-study first (`$0 GPU`, ~20–30 min CPU)**
    - *Scope:* Run a tiny CPU smoke training (`500–1,000` steps on `band_mask`-only subset) comparing plain byte-level `Encoder` with `20×` `L1` slot loss vs. explicit numeric-feature injection to verify before renting a GPU that the current byte-level Transformer `Encoder` can actually learn `<0.003` `f0` precision at all.
    - *Estimated time & cost:* `~20–30 min` CPU (`$0`).
    - *Tradeoff:* De-risks the `~$2–$3.50` GPU run, though small-scale single-family convergence may not capture full 8-family competition.
  - **Option C — Pause / accept current negative diagnostic on existing checkpoints (`$0`)**
    - *Scope:* Stop with zero GPU spend and retain the documented evidence that existing frozen representations lack `<0.003` `f0` precision (`+25–57 dB` static round-trip ceiling).
- **Recommended default:** **Option A** (or run a 15-min **Option B** sanity check directly before launching **Option A**). Option A directly addresses the encoder-side bottleneck proved by this diagnostic while keeping spend capped at `~$1.50–$3.50` with a strict `≤ 3.0 dB` static round-trip gate.
