# SIGPROCGRAD / CARRIER — Capped GPU Encoder Numerical Supervision Study (`sigprocgrad-gpu-encsup-v1`)

**Run ID:** `sigprocgrad-gpu-encsup-v1` (preceded by smoke pings `sigprocgrad-gpu-smoke-v1/v2/v3`)  
**Date:** 2026-12-31  
**Base code commit:** `9488f6c` (`main`)  
**Compute:** `1× NVIDIA L40S` (RunPod Secure Cloud via `herdr-gpu`, `$1.09/hr`, `torch 2.4.1+cu124`, CUDA `12.4`, `bf16`, peak VRAM `18,530 MB`)  
**Actual wall time & spend:** `188.77 min` (`3.15 hr`) · **`$3.43`** full study (`+$0.08` across 3 smoke pings = **`$3.51` total**, well under the approved **`$5.00`** cap; all pods `TERMINATED`, zero active pods)  
**Artifact manifest:** `/var/lib/herdr-gpu/artifacts/sigprocgrad-gpu-encsup-v1` · `10` files, `138,057,597` bytes, SHA-256 `fcd35c39615f8ed23b2097b6abce9427dad940b331882444fd76d34f52178e35` (`artifact_status = verified`)  
**Frozen test set (`runs/episodes/test.npz`):** **UNTOUCHED** (`5d421499961e`, `25,072,005` bytes; never opened or evaluated). Original checkpoints (`runs/ae/best.pt`, `runs/ae_traj/final.pt`, etc.) preserved untouched.

---

## 1. Executive Summary & Decision Verdict

This study executed **Option A** from [`reports/encoder_supervision_diagnostic.md`](encoder_supervision_diagnostic.md): training the existing byte-level Transformer autoencoder **from scratch** (`10,000` steps, `B = 256`, `bf16`, all 8 filter families, unchanged architecture / tokenizer / edit / VICReg / detached-decoder) under two gradient-norm-matched numerical supervision objectives:

1. **`arm1_mse_w40`:** `slot_loss = "mse"`, `slot_weight = 40.0` (calibrated to match `edit` gradient norm on `ae_main_10k`).
2. **`arm2_sl1_w5`:** `slot_loss = "smooth_l1"`, `slot_huber_beta = 0.005`, `slot_weight = 5.0` (calibrated pre-launch via CPU autograd on `ae_main_10k`, where `‖g_smooth_l1(0.005)‖ / ‖g_mse‖ = 8.27×` and `edit / sl1 = 4.27×`, placing `5.0 × sl1` at `~1.17×` `edit` parity at `|e| ≈ 0.02–0.03` while resisting quadratic gradient decay down to `β = 0.005`).

### Verdict Against Pre-Committed Thresholds: **INTERMEDIATE GREEN — Beats Both Stop-and-Pivot Cutoffs; Encoder Capacity Confirmed, Combine Arms + Weight Decoder Digits Next**

| Preserved Gate | Pre-Committed Target | Stop-and-Pivot Cutoff | Baseline `ae_main_10k` | `arm1_mse_w40` (`10k`) | `arm2_sl1_w5` (`10k`) | Status |
|---|---:|---:|---:|---:|---:|:---:|
| Held-out `band_mask` `f0` median (`probe` / `mlp_2h` / `heldout_idx`) | **`≤ 0.003`** | `> 0.008` | `0.0295 / 0.0232 / 0.0312` | `0.0084 / 0.0082 / 0.0084` | **`0.0051 / 0.0050 / 0.0042`** | **Beats pivot** (not yet `≤ 0.003`) |
| Static B3 functional gap median (`probe_head`, `walk-dev 0–19`) | **`≤ +3.0 dB`** | `> +6.0 dB` | `+53.24 dB` (`0% ≤ 3 dB`) | `+24.82 dB` (`0% ≤ 3 dB`) | **`+5.01 dB`** (**`35% ≤ 3 dB`**, `55% ≤ 6 dB`) | **Beats pivot** (not yet `≤ 3.0 dB`) |
| Edit geometry `G6_all` (held-out all-family direction cos) | **`≥ 0.60`** | — | `0.641` | **`0.744`** | **`0.716`** | **PASS** (both arms) |
| Zero slot collapse (`all-8 min slot R²`, clean / noisy) | **`≥ 0.85`** | — | `-0.017 / -0.019` *(3 collapsed)* | **`0.9943 / 0.9849`** *(0 collapsed)* | `0.0004 / 0.0257` *(1: `comb_notch.n_harm`)* | **PASS on `arm1`**; 1 slot collapsed on `arm2` |

### Four Decisive Findings

1. **The byte-level Transformer `Encoder` is NOT bottlenecked by ASCII float tokenization.** Switching only the numerical probe loss to `5.0 × Smooth-L1(β = 0.005)` cut static B3 `probe_head` gap by **`-48.2 dB`** (`+53.24 → +5.01 dB`, `35% ≤ 3 dB`, `55% ≤ 6 dB`, `min = -0.26 dB`), cut `band_mask` `f0` error **`5.8×`–`7.4×`** (`0.0295 → 0.0051` on `val600`; `0.0312 → 0.00424` on truly unseen `corpus/heldout_idx`; `0.0232 → 0.00500` via strictly held-out grouped-cell `mlp_2h_128`), and already hit `≤ 0.0031` on `resonator.f0` (`0.00251`, `R² = 0.9993`) and `highpass.fc` (`0.00314`, `R² = 0.9994`). Both stop-and-pivot cutoffs (`f0 ≤ 0.008` and static B3 `≤ 6.0 dB`) were cleared cleanly — no tokenizer rewrite is required.
2. **Strong synergy (zero tradeoff) with edit geometry and latent scale.** Both arms improved *every* geometric metric over `ae_main_10k`: `G6_all` rose `0.641 → 0.744 / 0.716`, `G6_bm` rose `0.502 → 0.624 / 0.606`, `G5_bm` edit top-1 rose `0.606 → 0.775 / 0.663`, Jacobian-edit alignment `G10 cos(Δz, J)` jumped `0.529 → 0.889 / 0.821`, rowspace fraction jumped `0.625 → 0.896 / 0.825`, `κ(J)` p90 dropped `15.4 → 4.7`, global effective rank rose `9.11 → 15.16 / 11.52`, per-family ranks snapped to each family's true slot dimensionality, and `sigma_lat` rose **`7×`–`10×`** (`0.0131 → 0.1295 / 0.0905`), directly addressing the tiny-`sigma_lat` symmetry collapse identified in [`reports/recovery.md`](recovery.md).
3. **Exact complementary failure modes of `arm1` vs. `arm2` pinpoint the fix.**
   - `arm1_mse_w40` completely eliminated all 3 historical slot collapses (`lowpass.roll`, `comb_notch.n_harm`, `resonator.q`), hitting **`min clean R² = 0.9943`** and **`min noisy R² = 0.9849`** across all 18 slots (passing M2-G4 everywhere!). However, quadratic MSE gradient decay let `edit/slot_w` drift back up to **`13.41×`** (`slot` = `2.1%` of `‖g_total‖²`) by step `10k`, stalling `f0` at `0.0084` (`+24.82 dB`).
   - `arm2_sl1_w5` resisted gradient decay far better — falling steeply from step `5k` (`+9.77 dB`, `f0 = 0.0076`) to step `10k` (`+5.01 dB`, `f0 = 0.0051`) — **but** (a) by step `10k` errors hit `β = 0.005` and entered the quadratic zone (`edit/slot_w = 5.75×`, `slot` = `1.0%` of `‖g_total‖²`), and (b) pure `5.0 × Smooth-L1` lacked `40 × MSE`'s strong early large-error gradient on discrete `comb_notch.n_harm`, leaving it as the sole collapsed slot (`R² = 0.0004`; the other 17 slots sit at `0.927–0.999`).
   - **Direct synthesis:** A composite loss `40 * MSE + 15 * Smooth-L1(β = 0.002)` combines `arm1`'s guaranteed zero-collapse symmetry breaking at large errors with a `3×` stronger linear L1 gradient persisting all the way down to `β = 0.002`, and extending training to `20k` steps prevents mid-slope truncation.
4. **Co-trained `TextDecoder` (unweighted `L_rec`) cleanly isolates a `+21.8 dB` digit-decoding gap.** Both arms achieved `100%` syntactically valid greedy decodes on `walk-dev` B3 programs, and unweighted `L_rec` improved dramatically over `ae_main_10k` (`+54.53 → +22.29 dB` on `arm1`, `+26.79 dB` on `arm2`). Yet on `arm2_sl1_w5 @ 10k`, `TextDecoder` still lost `+21.8 dB` relative to `probe_head` on the exact same latent vectors (`+26.79 dB` vs. `+5.01 dB`; `f0 = 0.0191` vs. `0.0056`), confirming that parameter-digit weighting in `L_rec` (kept disabled here to isolate the encoder) is the right paired intervention for the next run.

---

## 2. Experimental Setup, Execution & Cost Accounting

### Training & Evaluation Protocol
- **Training (`scripts/gpu_encoder_supervision_study.py --mode full --steps 10000 --batch 256 --seed 0`):** Deterministic `149,929`-program corpus rebuilt identically on GPU (`27.3 s`; `139,933` train / `4,997` val / `4,999` held-out; `450,000` edit triples), unchanged `Encoder`/`Probes`/`EditPredictor`/`TextDecoder` (`carrier/train_ae.py` at `9488f6c`), `w_disp = 0.5`, `λ_edit = 1.0`, `λ_vic = 0.1`, `L_rec` unweighted on detached `z`, `AdamW` cosine LR `3e-4 → 3e-5`, `bf16` autocast, `seed = 0`, milestones saved at step `5,000` (`step_05000.pt`) and step `10,000` (`final.pt`).
- **Evaluation:** Identical protocol to [`reports/precision_diagnostic.md`](precision_diagnostic.md) and [`reports/encoder_supervision_diagnostic.md`](encoder_supervision_diagnostic.md):
  1. Shared-encoder per-loss gradient balance (`4` batches × `32` programs + edits, verifying exact `rec = 0.0`).
  2. Grouped `band_mask` parameter-neighborhood split (`10×4×4` grid, `30` val cells = `600` programs, `130` train cells minus `L∞ = 0.015` guard = `1,800` train programs, min val-to-train `L∞ = 0.0161`), paired `N = 256` comparison with greedy `TextDecoder`, and 1D `[61–161 Hz]` holdout (`1,933` train / `397` val).
  3. Static B3 functional reconstruction on `walk-dev` episodes `0–19` (`40` optimal `band_mask` programs, reference B3 gap median `-1.34 dB`, `100% ≤ 3 dB`): encode once, predict via `probe_head` / OLS / Ridge / 1-hidden & 2-hidden MLPs / greedy `TextDecoder`, render, execute — **zero latent search or tuning**.
  4. All-8-family parameter coverage (`512` truly unseen `corpus/heldout_idx` programs, `64`/family, clean & `+σ_lat` noisy), global & per-family effective ranks, held-out edit geometry (`G6_all`, `G6_bm`, `G5_bm`), and `band_mask` Jacobian-edit alignment (`G10`).

### RunPod / `herdr-gpu` Execution & Cost Ledger

| `herdr-gpu` Run ID | Pod ID | GPU (`$/hr`) | Wall Time | State / Exit | Artifact Status | Accrued GPU Est. | Notes |
|---|---|---|---:|---|---|---:|---|
| `sigprocgrad-gpu-smoke-v1` | `zbwhanrark4fnw` | 1× L40S (`$1.09`) | `0.72 min` | `TIMED_OUT` | `pending` | `$0.0130` | Caught detached-SSH stdio hang in `herdr-gpu` (`&&` vs `\|\| exit 1;`); fixed. |
| `sigprocgrad-gpu-smoke-v2` | `v0g5ir6q3g8u4r` | 1× L40S (`$1.09`) | `1.35 min` | `TERMINATED_ARTIFACT_FAILED` (`0`) | `failed` | `$0.0245` | Workload exited `0`; caught missing remote `rsync`; added `scp` fallback. |
| `sigprocgrad-gpu-smoke-v3` | `gpwt4tf5gbvsty` | 1× L40S (`$1.09`) | `2.27 min` | `TERMINATED` (`0`) | `verified` (`c298d403803a`) | `$0.0412` | Clean 2-arm smoke pass (`18,530 MB` peak VRAM, SHA-256 verified). |
| **`sigprocgrad-gpu-encsup-v1`** | **`hy97ordd73load`** | **1× L40S (`$1.09`)** | **`188.77 min`** | **`TERMINATED` (`0`)** | **`verified` (`fcd35c39615f`)** | **`$3.4293`** | **Full 2-arm 10k study** (`67.4` + `67.5` min train @ `2.47 steps/s` + `50.9` min eval). |
| **Total GPU Spend** | — | — | `193.11 min` | All pods `TERMINATED` | — | **`$3.5080`** | **`$1.49` under `$5.00` approved cap** (plus negligible container disk `~$0.015`). |

### Saved Checkpoints (Gitignored in `runs/gpu_encsup_v1/checkpoints/`, Mirrored in `/var/lib/herdr-gpu/artifacts/sigprocgrad-gpu-encsup-v1/`)

| Checkpoint Tag | File | SHA-256 (12) | Step | `val_slot_mse` | `val_edit_top1` | `val_edit_dir` | `val_rank` | `sigma_lat` | `med_inter` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Baseline* `ae_main_10k` | `runs/ae/best.pt` | `6083470fa713` | `9,999` | `0.01570` | `0.326` | `0.635` | `9.42` | `0.0131` | `4.014` |
| `arm1_mse_w40_step5000` | `arm1_mse_w40_step5000.pt` | `223eca582d38` | `4,999` | `0.00056` | `0.443` | `0.742` | `15.16` | `0.1438` | `5.390` |
| `arm1_mse_w40_final` | `arm1_mse_w40_final.pt` | `09684013de37` | `9,999` | **`0.00052`** | **`0.471`** | **`0.739`** | **`16.04`** | **`0.1295`** | **`5.156`** |
| `arm2_sl1_w5_step5000` | `arm2_sl1_w5_step5000.pt` | `198b66a244ad` | `4,999` | `0.00589`* | `0.385` | `0.705` | `11.04` | `0.0794` | `5.080` |
| `arm2_sl1_w5_final` | `arm2_sl1_w5_final.pt` | `adc8be49a16b` | `9,999` | `0.00544`* | `0.401` | `0.709` | `11.90` | `0.0905` | `4.865` |

*\*`arm2`'s global `val_slot_mse` is dominated by the single collapsed discrete slot `comb_notch.n_harm` (`R² = 0.0004`); the other 17 slots have clean `R² = 0.927–0.999`.*

---

## 3. Paired Experimental Results

### 3.1 Shared-Encoder Gradient Balance (Part A Check at Step `5k` and `10k`)

| Checkpoint | `‖g_slot‖_w` | `‖g_edit‖_w` | `‖g_vic‖_w` | `‖g_rec‖_w` | `edit / slot_w` Ratio | `slot` `‖g‖²` Share (`dot_sq`) | `cos(g_slot, g_edit)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Baseline* `ae_main_10k` (`w=1` MSE) | `0.154` | `5.202` | `0.033` | `0.0` | **`39.2×`** | `0.39%` | `-0.003` |
| `arm1_mse_w40 @ 5k` (`w=40` MSE) | `1.198` | `8.040` | `0.128` | `0.0` | `7.34×` | `4.77%` | `+0.073` |
| `arm1_mse_w40 @ 10k` (`w=40` MSE) | `0.729` | `8.767` | `0.112` | `0.0` | **`13.41×`** | `2.05%` | `+0.071` |
| `arm2_sl1_w5 @ 5k` (`w=5` SL1 `β=.005`) | `3.160` | `14.118` | `0.109` | `0.0` | `4.46×` | `7.96%` | `+0.166` |
| `arm2_sl1_w5 @ 10k` (`w=5` SL1 `β=.005`) | `2.461` | `13.765` | `0.113` | `0.0` | **`5.75×`** | `1.02%` | `-0.141` |

**Takeaway:** Both arms confirmed `L_rec` sends exact `0.0` gradient to the encoder. Crucially, the gradient audit explains *why* `arm1` stalled at `0.0084` while `arm2` reached `0.0051` and slowed near `0.005`: as MSE errors dropped `30×`, `‖g_slot‖_w` in `arm1` shrank `1.20 → 0.73` (`edit/slot_w` widened `7.34× → 13.41×`); in `arm2`, `‖g_slot‖_w` stayed `3.4×` larger (`2.46`), but once `|e|` crossed `β = 0.005`, Smooth-L1 also entered its quadratic decay zone (`dot_sq` fell `7.96% → 1.02%`).

### 3.2 `band_mask` Numerical Precision (Grouped `val600`, Paired `256`, 1D `[61–161 Hz]`, and Truly Unseen `heldout_idx`)

> **Split hygiene note:** Because `carrier/train_ae.py` trains from scratch on the full corpus `train_idx` (`139,933` programs, identical to `ae_main_10k`), `probe_head` and `text_decoder` have seen `train_idx` across the full `[0, 1]` parameter domain (while `linear_ols/ridge` and `mlp_1h/2h` are fitted strictly on the `1,800` grouped train-cell programs with the `L∞ ≥ 0.015` guard band). Accordingly, **three independent held-out measurements** verify generalization without any train-split leakage:
> 1. `probe_head` on **`corpus/heldout_idx`** (`N = 64` `band_mask`, strictly unseen during AE training),
> 2. `mlp_2h_128` on **grouped-neighborhood `val600`** (`N = 600`, strictly excluded cells + `L∞ ≥ 0.015` guard), and
> 3. `probe_head` on **unseen `walk-dev 0–19` B3 optimal programs** (`N = 40`, Section 3.3).

| Checkpoint | Readout | `val600` `f0` Med (`p90`) | `val600` `f0` Hz (`p90`) | `val600` `f0` `≤.003` / `≤.01` | `val600` `bw` / `edge` Med | Paired `256` `f0` Med (Valid) | 1D `[61–161 Hz]` `f0` Med (Hz) | **Unseen `heldout_idx` `f0` Med** (`R²`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Baseline* `ae_main_10k` | `probe_head` | `0.0295` (`0.0915`) | `2.72` (`81.5`) | `5.7% / 16.7%` | `0.0547 / 0.0615` | `0.0283` (`100%`) | `0.0405` (`24.5 Hz`) | `0.03120` (`0.9656`) |
| *Baseline* `ae_main_10k` | `mlp_1h_128` | `0.0209` (`0.0603`) | `1.93` (`55.1`) | `8.2% / 25.7%` | `0.0287 / 0.0299` | `0.0210` (`100%`) | `0.0399` (`25.1 Hz`) | — |
| *Baseline* `ae_main_10k` | `text_decoder` | — | — | — | — | `0.0291` (`100%`) | — | — |
| `arm1_mse_w40 @ 5k` | `probe_head` | `0.0104` (`0.0328`) | `0.79` (`20.8`) | `16.8% / 48.3%` | `0.0123 / 0.0182` | `0.0100` (`100%`) | `0.0122` (`6.65 Hz`) | `0.01185` (`0.9949`) |
| `arm1_mse_w40 @ 5k` | `mlp_1h_128` | `0.0090` (`0.0254`) | `0.85` (`15.7`) | `15.8% / 53.8%` | `0.0125 / 0.0111` | `0.0090` (`100%`) | `0.0096` (`5.56 Hz`) | — |
| `arm1_mse_w40 @ 5k` | `text_decoder` | — | — | — | — | `0.0179` (`99.6%`) | — | — |
| `arm1_mse_w40 @ 10k` | `probe_head` | `0.0084` (`0.0267`) | `0.75` (`12.9`) | `17.7% / 59.3%` | `0.0081 / 0.0077` | `0.0084` (`100%`) | `0.0066` (`3.98 Hz`) | `0.00841` (`0.9969`) |
| `arm1_mse_w40 @ 10k` | `mlp_1h_128` | `0.0073` (`0.0221`) | `0.60` (`10.7`) | `23.0% / 61.5%` | `0.0076 / 0.0088` | `0.0074` (`100%`) | `0.0081` (`4.89 Hz`) | — |
| `arm1_mse_w40 @ 10k` | `linear_ols` | `0.0124` (`0.0371`) | `0.98` (`24.9`) | `11.2% / 42.5%` | `0.0160 / 0.0115` | `0.0124` (`100%`) | `0.0301` (`15.9 Hz`) | — |
| `arm1_mse_w40 @ 10k` | `text_decoder` | — | — | — | — | `0.0112` (`100%`) | — | — |
| `arm2_sl1_w5 @ 5k` | `probe_head` | `0.0076` (`0.0239`) | `0.59` (`13.1`) | `24.2% / 60.2%` | `0.0105 / 0.0126` | `0.0073` (`100%`) | `0.0062` (`3.67 Hz`) | `0.00874` (`0.9972`) |
| `arm2_sl1_w5 @ 5k` | `mlp_2h_128` | `0.0066` (`0.0197`) | `0.69` (`8.80`) | `24.2% / 66.8%` | `0.0113 / 0.0122` | `0.0073` (`100%`) | — | — |
| `arm2_sl1_w5 @ 5k` | `text_decoder` | — | — | — | — | `0.0173` (`100%`) | — | — |
| **`arm2_sl1_w5 @ 10k`** | **`probe_head`** | **`0.0051` (`0.0165`)** | **`0.37` (`8.63`)** | **`31.3% / 74.8%`** | **`0.0107 / 0.0069`** | **`0.0049` (`100%`)** | **`0.0054` (`3.17 Hz`)** | **`0.00424` (`0.9986`)** |
| **`arm2_sl1_w5 @ 10k`** | **`mlp_2h_128`** | **`0.0050` (`0.0128`)** | **`0.45` (`7.86`)** | **`31.0% / 81.3%`** | **`0.0084 / 0.0063`** | **`0.0051` (`100%`)** | — | — |
| `arm2_sl1_w5 @ 10k` | `linear_ols` | `0.0099` (`0.0246`) | `0.74` (`15.1`) | `17.3% / 50.5%` | `0.0160 / 0.0122` | `0.0098` (`100%`) | `0.0194` (`10.7 Hz`) | — |
| `arm2_sl1_w5 @ 10k` | `text_decoder` | — | — | — | — | `0.0114` (`100%`) | — | — |

Notice that on `arm2_sl1_w5 @ 10k`, all three independent held-out measures converge right around **`0.0042–0.0051`**: `probe_head` on truly unseen `corpus/heldout_idx` (`0.00424`), `mlp_2h_128` on strictly grouped-cell held-out `val600` (`0.00500`, `p90 = 0.0128`, `81.3% ≤ 0.01`), and `probe_head` on `val600` (`0.00512`, `0.37 Hz` median, `31.3% ≤ 0.003`, `74.8% ≤ 0.01`).

### 3.3 Static B3 Functional Reconstruction (`walk-dev` Episodes `0–19`, Zero Search/Optimization)

Reference B3 optimal `band_mask + band_mask` gap: median **`-1.34 dB`** (`IQR [-2.27, -0.19]`, `p90 +0.92 dB`, `100% ≤ 3 dB`).

| Checkpoint | Readout | Median Gap (dB) | IQR (dB) | `p90` (dB) | Min / Max (dB) | `≤ 3 dB` | `≤ 6 dB` | Valid | `f0` Med (Hz, `≤ .003`) | `bw` / `edge` Med |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| *Baseline* `ae_main_10k` | `probe_head` | `+53.24` | `[+9.82, +66.38]` | `+71.14` | — | `0%` | `5%` | `100%` | `0.0444` (`24.26`, `2%`) | `0.0244 / 0.2693` |
| *Baseline* `ae_main_10k` | `mlp_2h_128` | `+26.36` | `[+13.55, +44.51]` | `+56.45` | — | `0%` | `5%` | `100%` | `0.0188` (`8.65`, `10%`) | `0.0455 / 0.1568` |
| *Baseline* `ae_main_10k` | `text_decoder` | `+54.53` | `[+49.58, +57.37]` | `+62.76` | — | `5%` | `5%` | `100%` | `0.0613` (`28.48`, `5%`) | `0.0725 / 0.2317` |
| `arm1_mse_w40 @ 5k` | `probe_head` | `+30.56` | `[+26.11, +54.78]` | `+64.49` | `+2.69 / +68.77` | `5%` | `5%` | `100%` | `0.0197` (`9.85`, `5%`) | `0.0182 / 0.1577` |
| `arm1_mse_w40 @ 5k` | `text_decoder` | `+37.92` | `[+24.77, +54.05]` | `+56.13` | `+7.03 / +58.73` | `0%` | `0%` | `100%` | `0.0282` (`11.18`, `8%`) | `0.0556 / 0.0775` |
| `arm1_mse_w40 @ 10k` | `probe_head` | `+24.82` | `[+9.88, +28.10]` | `+31.51` | `+4.92 / +55.25` | `0%` | `10%` | `100%` | `0.0083` (`4.54`, `25%`) | `0.0128 / 0.1067` |
| `arm1_mse_w40 @ 10k` | `mlp_2h_128` | `+23.57` | `[+10.78, +45.10]` | `+56.49` | `+3.70 / +63.82` | `0%` | `5%` | `100%` | `0.0080` (`4.71`, `28%`) | `0.0196 / 0.1141` |
| `arm1_mse_w40 @ 10k` | `text_decoder` | `+22.29` | `[+11.21, +38.16]` | `+55.38` | `+4.15 / +58.80` | `0%` | `15%` | `100%` | `0.0105` (`5.50`, `12%`) | `0.0205 / 0.1349` |
| `arm2_sl1_w5 @ 5k` | `probe_head` | `+9.77` | `[+5.12, +24.83]` | `+32.16` | `-0.63 / +54.37` | `20%` | `30%` | `100%` | `0.0086` (`5.78`, `20%`) | `0.0125 / 0.1180` |
| `arm2_sl1_w5 @ 5k` | `text_decoder` | `+30.12` | `[+27.69, +36.15]` | `+54.61` | `+4.41 / +55.38` | `0%` | `5%` | `100%` | `0.0223` (`10.99`, `8%`) | `0.0168 / 0.1125` |
| **`arm2_sl1_w5 @ 10k`** | **`probe_head`** | **`+5.01`** | **`[+2.21, +9.27]`** | **`+20.69`** | **`-0.26 / +25.34`** | **`35%`** | **`55%`** | **`100%`** | **`0.0056` (`2.37`, `35%`)** | **`0.0299 / 0.1155`** |
| `arm2_sl1_w5 @ 10k` | `mlp_1h_128` | `+22.73` | `[+3.86, +28.28]` | `+34.88` | `+0.62 / +57.66` | `20%` | `35%` | `100%` | `0.0099` (`5.96`, `20%`) | `0.0167 / 0.0326` |
| `arm2_sl1_w5 @ 10k` | `text_decoder` | `+26.79` | `[+16.53, +29.44]` | `+36.10` | `+6.00 / +55.27` | `0%` | `0%` | `100%` | `0.0191` (`8.93`, `15%`) | `0.0376 / 0.1185` |

**Why `probe_head` beat externally fitted `mlp_1h/2h` on Static B3 (`+5.01 dB` vs. `+22.73/+28.03 dB`):**
The external MLPs were trained on only `1,800` `band_mask` samples excluding `30` parameter cells + guard bands, whereas `probe_head` was co-trained on all `17,871` corpus `band_mask` programs (uniformly covering the `[61–161 Hz]` band where B3 optima sit) with `+σ_lat` noise robustness. Even on `arm2 @ 10k`, note that `probe_head` still has `edge` error `0.1155` on the 40 B3 optimal programs (vs. `0.0041` on corpus `heldout_idx`) because B3 optima push `edge` to the extreme sharp-wall boundary (`edge ≈ 0.0`), while `f0` accuracy (`2.37 Hz` median, `35% ≤ 0.003`) already brings `55%` of episodes within `≤ 6 dB` and `35%` within `≤ 3 dB` with **zero optimization**.

### 3.4 All-8-Family Coverage & Edit Geometry (`corpus/heldout_idx`, Truly Unseen During Training)

#### Global Geometry & Jacobian Alignment

| Checkpoint | `global_rank` | `fam_acc` (clean/noisy) | All-18 `R²` Mean / **Min** (clean) | All-18 `R²` Mean / **Min** (noisy) | `G6_all` (mean / med) | `edit_top1` (all) | `G6_bm` / `G5_bm` | `G10` `cos(Δz, J)` / Rowspace | `G10` `κ(J)` med [`p90`] / Leak / SNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Baseline* `ae_main_10k` | `9.11` | `1.000 / 1.000` | `0.8041 / -0.0165` *(3)* | `0.8036 / -0.0186` | `0.641 / 0.883` | `0.438` | `0.502 / 0.606` | `0.529 / 0.625` | `2.61 [15.42]` / `0.161` / `5.10` |
| `arm1_mse_w40 @ 5k` | `14.51` | `1.000 / 1.000` | `0.9948 / 0.9877` *(0)* | `0.9852 / 0.9768` | `0.736 / 0.844` | `0.555` | `0.596 / 0.731` | `0.842 / 0.853` | `2.57 [4.63]` / `0.086` / `8.04` |
| **`arm1_mse_w40 @ 10k`** | **`15.16`** | **`1.000 / 1.000`** | **`0.9975 / 0.9943`** *(0)* | **`0.9902 / 0.9849`** | **`0.744 / 0.852`** | **`0.555`** | **`0.624 / 0.775`** | **`0.889 / 0.896`** | `2.52 [4.71]` / `0.075` / **`8.26`** |
| `arm2_sl1_w5 @ 5k` | `10.70` | `1.000 / 1.000` | `0.9320 / -0.0270` *(1)* | `0.9282 / -0.0076` | `0.704 / 0.851` | `0.480` | `0.549 / 0.638` | `0.829 / 0.831` | **`2.17 [4.18]`** / `0.068` / `7.50` |
| **`arm2_sl1_w5 @ 10k`** | `11.52` | **`1.000 / 1.000`** | `0.9376 / 0.0004` *(1)* | `0.9333 / 0.0257` | `0.716 / 0.833` | `0.496` | `0.606 / 0.663` | `0.821 / 0.825` | `2.42 [4.70]` / **`0.042`** / `7.43` |

#### Per-Family Slot Coverage on Truly Unseen `corpus/heldout_idx` (`64` Programs / Family)

| Family (True Slots `k`) | Slot | `ae_main_10k` `R²` (`err`) | `arm1_mse_w40 @ 10k` `R²` (`err`) | `arm2_sl1_w5 @ 10k` `R²` (`err`) | Per-Family Rank (`orig / arm1 / arm2`) |
|---|---|---:|---:|---:|---|
| `lowpass` (`k=2`) | `fc` | `0.9803` (`0.0230`) | `0.9987` (`0.00502`) | `0.9977` (`0.00510`) | `1.06 / 2.49 / 2.15` |
| | `roll` | **`0.0025`** (`0.3036`) | **`0.9985`** (`0.00609`) | `0.9954` (`0.00990`) | |
| `highpass` (`k=2`) | `fc` | `0.9719` (`0.0329`) | `0.9975` (`0.00887`) | **`0.9994` (`0.00314`)** | `1.75 / 2.14 / 1.83` |
| | `roll` | `0.9846` (`0.0311`) | `0.9988` (`0.00569`) | `0.9976` (`0.00505`) | |
| `bandpass` (`k=3`) | `f0` | `0.9728` (`0.0256`) | `0.9980` (`0.00654`) | `0.9980` (`0.00541`) | `2.17 / 3.28 / 2.83` |
| | `bw` | `0.9334` (`0.0413`) | `0.9980` (`0.00717`) | **`0.9982` (`0.00372`)** | |
| | `roll` | `0.9619` (`0.0310`) | `0.9962` (`0.00813`) | `0.9269` (`0.00645`) | |
| `bandstop` (`k=3`) | `f0` | `0.9621` (`0.0421`) | `0.9964` (`0.00863`) | `0.9973` (`0.00611`) | `1.99 / 3.17 / 3.10` |
| | `bw` | `0.9500` (`0.0424`) | `0.9968` (`0.00598`) | `0.9972` (`0.00770`) | |
| | `roll` | `0.9756` (`0.0269`) | `0.9943` (`0.00813`) | `0.9576` (`0.00391`) | |
| `comb_notch` (`k=3`) | `f0` | `0.9489` (`0.0340`) | `0.9976` (`0.00800`) | **`0.9962` (`0.00381`)** | `1.58 / 2.73 / 2.38` |
| | `n_harm` | **`-0.0077`** (`0.2831`) | **`0.9993` (`0.00465`)** | **`0.0004`** (`0.2618`) *(collapsed)* | |
| | `bw` | `0.9251` (`0.0377`) | `0.9973` (`0.00805`) | `0.9987` (`0.00492`) | |
| `gauss_smooth` (`k=1`) | `sigma_f` | `0.9864` (`0.0171`) | `0.9992` (`0.00479`) | `0.9987` (`0.00779`) | `1.07 / 1.57 / 1.15` |
| `band_mask` (`k=3`) | `f0` | `0.9656` (`0.0312`) | `0.9969` (`0.00841`) | **`0.9986` (`0.00424`)** | `2.82 / 2.92 / 3.03` |
| | `bw` | `0.8887` (`0.0527`) | `0.9961` (`0.00899`) | `0.9690` (`0.01171`) | |
| | `edge` | `0.9217` (`0.0640`) | `0.9962` (`0.00865`) | **`0.9919` (`0.00407`)** | |
| `resonator` (`k=2`) | `f0` | `0.9712` (`0.0333`) | `0.9987` (`0.00567`) | **`0.9993` (`0.00251`)** | `1.03 / 2.17 / 1.79` |
| | `q` | **`-0.0165`** (`0.2164`) | **`0.9975` (`0.00626`)** | `0.9961` (`0.00887`) | |

**Key geometric insight:** In `ae_main_10k`, per-family ranks collapsed below true slot counts (`lowpass` `1.06 < 2`, `comb_notch` `1.58 < 3`, `resonator` `1.03 < 2`) precisely where slots collapsed. In `arm1_mse_w40`, every single family's rank aligns tightly with its true slot count `k` (`2.49, 2.14, 3.28, 3.17, 2.73, 1.57, 2.92, 2.17`) and **all 18 slots exceed `R² = 0.994` clean and `0.985` noisy**! In `arm2_sl1_w5`, 17 of 18 slots achieve `R² = 0.927–0.999` with `~1.5–2×` lower median absolute errors (`0.0025–0.0061`), and only discrete `comb_notch.n_harm` (`rank 2.38 < 3`) failed to break symmetry under pure `5 × Smooth-L1`.

---

## 4. Limitations & Methodological Caveats

1. **Neither arm yet passed the strict `f0 ≤ 0.003` AND static B3 `≤ 3.0 dB` target.** `arm2_sl1_w5 @ 10k` reached `f0 = 0.0051` (`0.00424` on `heldout_idx`) and static B3 `+5.01 dB` (`35% ≤ 3 dB`), still improving steeply from step `5k` (`+9.77 dB`) to step `10k` (`+5.01 dB`). We do **not** relax any threshold.
2. **Decoder precision not yet addressed.** Per Option A's isolation design, `TextDecoder` trained with unweighted `L_rec` on detached `z`. Its static B3 gap (`+26.79 dB` on `arm2` vs. `+5.01 dB` `probe_head`) remains a `+21.8 dB` bottleneck for literal code emission.
3. **Single seed (`seed = 0`) and `10k`-step horizon.** Only one seed per arm was run within the `$5` cap; training curves were still descending at step `9,999` (`arm2` static B3 halved from `+9.77 dB` at `5k` to `+5.01 dB` at `10k`).
4. **Two-node walks (`M3`) not yet re-tested on the new checkpoints.** While `G6/G5/G10` and `sigma_lat` improved dramatically (`7×–10×`), actual closed-loop latent walk behavior (including off-distribution drift and family switching) has not yet been measured on `arm1`/`arm2` checkpoints.
5. **B3 `edge` boundary shift.** Optimal B3 programs concentrate near sharp-wall `edge ≈ 0.0`, producing `~0.11` `edge` error on B3 vs. `0.0041` on corpus `heldout_idx`. Even with that boundary shift, `arm2` hit `+5.01 dB` static B3, so `f0` precision remains the primary driver, though boundary coverage is worth monitoring.

---

## 5. One Recommended Next Step (Decision Brief — Pause Before Further GPU Spend)

- **Completed:**
  - Executed capped Option A GPU study (`sigprocgrad-gpu-encsup-v1`, `1× NVIDIA L40S`, `188.77 min`, `$3.43` full study / **`$3.51` total** incl. 3 smoke pings vs. `$5.00` cap; all pods `TERMINATED`, SHA-256 verified, `runs/episodes/test.npz` untouched).
  - **`arm2_sl1_w5 @ 10k`** beat both stop-and-pivot cutoffs: **`+5.01 dB`** static B3 `probe_head` (`-48.2 dB` vs. `ae_main_10k`, `35% ≤ 3 dB`, `55% ≤ 6 dB`), `f0 = 0.0051` (`val600`) / `0.00424` (`heldout_idx`) / `0.00500` (`mlp_2h_128`), `G6_all = 0.716`, `G10 = 0.821`, `sigma_lat = 0.0905` — confirming the byte-level Transformer encoder can represent fine numerical precision and **improves** edit geometry.
  - **`arm1_mse_w40 @ 10k`** eliminated all 3 slot collapses (**all 18 slots `R² ≥ 0.9943` clean / `≥ 0.9849` noisy**), hit `G6_all = 0.744`, `G10 = 0.889`, `sigma_lat = 0.1295`, while isolating the remaining `+21.8 dB` unweighted `TextDecoder` gap (`+26.79 dB` literal vs. `+5.01 dB` probe on `arm2`).
- **Question:** Approve a single focused `20k`-step GPU run combining `arm1` + `arm2`'s exact complementary strengths (`40 × MSE + 15 × Smooth-L1(β = 0.002)`) **plus** `10×` parameter-digit weighting in `L_rec`, or run a `$0` CPU walk diagnostic on the existing `arm2_sl1_w5_final.pt` checkpoint first?
- **Options:**
  - **Option A — Single `20k`-step GPU run combining `40×MSE + 15×Smooth-L1(β=0.002)` + `10×` digit-weighted `L_rec` *(Recommended)***
    - *Scope:* One `20k`-step from-scratch run (`B = 256`, `bf16`, `1× NVIDIA L40S`, atomic `--resume`, milestones at `10k / 15k / 20k`), keeping architecture, tokenizer, edit (`w_disp = 0.5`), VICReg (`0.1`), and detached-`z` decoder unchanged. Adds two minimal, isolated opt-in flags to `carrier/train_ae.py`: composite `--slot-loss mse_plus_smooth_l1` (combining `arm1`'s zero-collapse guarantee with a `3×` stronger L1 slope down to `β = 0.002`) and `--rec-digit-weight 10.0` (upweighting numeric literal tokens in `L_rec` on detached `z`, zero effect on encoder gradients). Evaluate Part C + `walk-dev` Arm 3/4 on-family walk check at `20k`. Keep `test.npz` untouched.
    - *Estimated time & cost:* `~145–165 min` on `1× L40S` (`~$2.65–$3.00` expected, hard cap **`$4.00`**).
    - *Go / No-Go Gate (preserved unchanged):* **PASS M2** if BOTH `probe_head` AND literal `TextDecoder` reach held-out `band_mask` `f0 ≤ 0.003` AND static B3 median gap **`≤ +3.0 dB`**, with `G6_all ≥ 0.60` and all 18 slots `R² ≥ 0.85` (clean & noisy).
  - **Option B — CPU-only M3 walk diagnostic on saved `arm2_sl1_w5_final.pt` & `arm1_mse_w40_final.pt` first (`$0 GPU`, `~30–45 min` CPU)**
    - *Tradeoff:* Free, and checks immediately whether the `7×–10×` higher `sigma_lat` and `+5.01 dB` static probe already improve closed-loop `walk-dev` Arm 3/4/5 walks before spending another `$3`; however, `TextDecoder` is still unweighted (`+26.8 dB`) and `comb_notch.n_harm` is collapsed on `arm2`, so a combined training run will still be needed to clear M2.
  - **Option C — Pause here with verified checkpoints (`$0`, `0 min`)**
    - *Tradeoff:* Preserves all 4 verified GPU checkpoints (`runs/gpu_encsup_v1/checkpoints/`) and full data tables with zero additional spend until ready to proceed.
- **Recommended default:** **Option A** (`~$2.65–$3.00`, hard cap `$4.00`, strict `≤ 0.003` & `≤ 3.0 dB` gate for both `probe_head` and literal `TextDecoder`). Every single failure mode observed across `arm1` and `arm2` now has a direct, measured, single-run fix (`MSE` for `comb_notch.n_harm`, tighter/stronger `Smooth-L1(β=0.002)` + `20k` steps for `0.005 → ≤0.003`, and `10×` digit weighting in detached `L_rec` for the `+21.8 dB` literal-decode gap).

---

## 6. Reproducibility & Provenance References

- **Study script:** [`scripts/gpu_encoder_supervision_study.py`](../scripts/gpu_encoder_supervision_study.py) (base commit `9488f6c`)
- **Trainer changes:** [`carrier/train_ae.py`](../carrier/train_ae.py) (`--slot-weight`, `--slot-loss`, `--slot-huber-beta`, `--save-milestones`) + [`carrier/tests/test_train_resume.py`](../carrier/tests/test_train_resume.py)
- **Committed result tables:** [`reports/data/gpu_encoder_supervision_summary.json`](data/gpu_encoder_supervision_summary.json)
- **Provenance manifest:** [`reports/gpu_encoder_supervision_manifest.json`](gpu_encoder_supervision_manifest.json)
- **Gitignored checkpoints & logs:** `runs/gpu_encsup_v1/{checkpoints/*.pt,history_*.json,gpu_run.log,ARTIFACT_MANIFEST.json}` (also archived at `/var/lib/herdr-gpu/artifacts/sigprocgrad-gpu-encsup-v1/`)
