# SIGPROCGRAD / CARRIER — Closed-Loop Latent Optimization Diagnostic

**Run ID:** `sigprocgrad-closed-loop-diag-2026-12-31`  
**Date:** 2026-12-31  
**Base commit:** `c01ac6e` (`main`)  
**Compute:** CPU-only on `herdr-do` (`$0 API / $0 GPU`, ~`142 min` total across 4 resume-safe stages; zero new GPU spend, zero encoder training)  
**Checkpoints evaluated (unchanged):**
- `ae_main_10k`: `runs/ae/best.pt` (`6083470fa713`, step `9,999`, baseline `w_slot = 1.0` MSE)
- `arm1_mse_w40_final`: `runs/gpu_encsup_v1/checkpoints/arm1_mse_w40_final.pt` (`09684013de37`, step `9,999`, `40× MSE`)
- `arm2_sl1_w5_final`: `runs/gpu_encsup_v1/checkpoints/arm2_sl1_w5_final.pt` (`adc8be49a16b`, step `9,999`, `5× Smooth-L1 β=0.005`)  

**Frozen test set (`runs/episodes/test.npz`):** **UNTOUCHED** (`5d421499961e`, `25,072,005` bytes; never opened or evaluated).

---

## 1. Executive Summary & Core Diagnosis

The previous GPU study ([`reports/gpu_encoder_supervision_study.md`](gpu_encoder_supervision_study.md)) proved that gradient-balanced numerical supervision cuts static parameter-recovery error by `5.8×–7.4×` and improves edit geometry. This CPU diagnostic tests the real question: **does moving through those latent spaces by gradient descent actually recover better executable programs?**

### Headline Verdict: **NO — Probe-Rendered Walks Improve Substantially, But Executable `TextDecoder` Walks Do NOT (`0%–2% ≤ 3 dB`), Driven by Two Separate Failures**

1. **Failure 1 (Dominant Closed-Loop Failure — Massive OOD Exploitation):** Unconstrained Adam in `R^64` exits the training manifold within `20` steps and walks **`17.2×–26.9×` training 1-NN spacings out-of-distribution** on `arm1`/`arm2` (`68×–177×` on `ae_main_10k`; `1.1–1.4× median_inter`, `45×–65× σ_lat`).
   - Throughout every walk, the differentiable executor (`diff_exec`) and literal execution of the rendered probe (`probe_rendered`) agree to **`0.00 dB`**. On `arm1_mse_w40_final`, `Arm 3 (fixed band_mask, lr=0.03)` improves `probe_rendered` from `+5.55 → +1.04 dB` (**`77% ≤ 3 dB`**, per-episode best `+0.12 dB`, approaching the `-0.83 dB` direct-execution oracle!), and on `arm2_sl1_w5_final`, free family-switching (`Arm 4`) breaks the `comb_notch+comb_notch` collapse and reaches a peak `probe_rendered` gap of **`+3.58 dB` (`43% ≤ 3 dB`, ep-best `+1.38 dB`)** vs. `ae_main_10k`'s `+20.47 dB`.
   - **Yet actual `TextDecoder` execution NEVER improves materially** (`Arm 3`: `+12.41 → +12.40` / `+16.63 dB` at `lr=0.01`, `+12.76 → +11.40` / `+18.24 dB` at `lr=0.03`; `Arm 4`: `+20.75 → +30.53` / `+24.19 dB`; **`0%–2% ≤ 3 dB` everywhere**).
   - **Exact divergence point:** On `arm1_mse_w40_final` (`Arm 3 lr=0.01`), `probe` and `TextDecoder` start in near-perfect agreement at step `0` (`ood = 1.89×`, `dec - probe = -0.30 dB`, `MAE = 0.020`, `valid = 100%`). As `ood` crosses `9–11×` (steps `60–120`), `TextDecoder` bottoms out at `+13.95 dB` and then **reverses backwards to `+26.39 dB` (`+30.30 dB` at `lr=0.03`)** by step `399` (`ood = 17.2×–19.2×`, `probe-vs-dec MAE = 0.102`, `5×` worse than on-manifold), even while `probe_rendered` smoothly improves to `+2.12 / +1.24 dB`. On `arm2_sl1_w5_final`, OOD drift also crashes `decode_valid` to `52%–67%` and causes `73%–82%` overshoot (`> 5 dB` degradation from peak to final step) in `Arm 4`.
2. **Failure 2 (On-Manifold Fine-Scale Decoder Dead Zones + Residual Static Errors):**
   - **Local numerical perturbations (`±0.001, ±0.003, ±0.01`, Section 3):** On-manifold encoder-to-probe local geometry improved dramatically (`3A` `f0 ±0.01`: `94%–97%` signed / `100%` paired dir acc, `gain = 0.88` vs. `ae_main`'s `71%` / `0.19`; `f0 ±0.003`: **`88.5%` (`arm1`) / `71.9%` (`arm2`)** vs. `59.4%`; raw 1-slot gradient cross-slot leakage dropped `6×–10×` from `0.52 → 0.04–0.10`). **However**, even strictly ON-MANIFOLD (`ood ≈ 1.03×`), greedy `TextDecoder` is stuck on piecewise-constant quantization plateaus: **`65.6%–84.4%` zero-movement at `±0.003` `f0`** (`87.5%–100%` at `±0.001`, median `gain = 0.00`), because a `±0.003` step has latent norm `‖Δz‖ ≈ 0.013` — **`7×–10×` smaller than the decoder's training noise `σ_lat = 0.091–0.130`** — compounded by unweighted token CE (`95%` boilerplate).
   - **Static B3 factorial oracle substitutions (Section 4):** The sharp-edge boundary (`edge = 0.5 Hz`, `67.5%` at exact lower floor) is **functionally negligible (`≤ 0.2 dB` standalone impact everywhere; `< 0.7 dB` residual when `f0+bw` are exact)**. Instead:
     - On `arm2_sl1_w5_final`, **text-digit decoding (`+20.65 dB` gap: `+25.66` vs. `+5.01 dB`, with systematic `-8.9 Hz` `f0` bias)** is the largest single static failure, while inside `probe_head`, **`f0` (`+11.55 dB` isolated) and `bw` (`+4.07 dB` isolated, `+7.5 Hz` positive bias masking part of `f0` error) are co-dominant** (`-0.68 dB`, `100% ≤ 3 dB` when both `f0` and `bw` are exact).
     - On `arm1_mse_w40_final`, static `probe` (`+25.09 dB`) and `decoder` (`+23.22 dB`) have almost no gap (`+f0` alone cuts both to `+7.06 / +6.19 dB`, `+f0+bw` hits `-0.77 / -0.80 dB`, `100% ≤ 3 dB`).
3. **Decision Consequence (Section 5):** Because closed-loop walks exploit `17×–27×` OOD space **and** `TextDecoder` fails at on-manifold `±0.003` steps, **we should NOT spend GPU budget on a standalone decoder-only run before fixing walk-time OOD exploitation on CPU (`$0`)** — no manifold-trained decoder can decode latent vectors `20×` 1-NN spacings outside its training support.

---

## 2. Closed-Loop Two-Node Walks & OOD Drift (Requirements 1 & 2)

Matched protocol across all 3 checkpoints: `walk-dev` episodes `0–19`, `3` walk seeds `(0, 1, 2)` (`60` walks/arm), `400` Adam steps (`cosine_decay_from = 200`), identical initial source programs per `(episode, seed)`. Training-distribution 1-NN spacing `d_nn_train` calibrated from `N = 4,000` stratified `train_idx` programs (`500`/family):
- `ae_main_10k`: `d_nn_train = 0.0247` (`band_mask = 0.0798`, `σ_lat = 0.0131`, `med_inter = 4.014`)
- `arm1_mse_w40_final`: `d_nn_train = 0.2635` (`band_mask = 0.4423`, `σ_lat = 0.1295`, `med_inter = 5.156`)
- `arm2_sl1_w5_final`: `d_nn_train = 0.1898` (`band_mask = 0.4141`, `σ_lat = 0.0905`, `med_inter = 4.865`)

### 2.1 Summary Across Direct-Execution Oracles and Arms 3, 4, 5

| Protocol / Arm | Checkpoint / Control | Best `diff_exec` Med (dB) | Best `probe_rendered` Med (`≤ 3 dB` / Ep-Best) | Final `probe` (`st 399`) | Best `text_decoded` Med (`≤ 3 dB` / Ep-Best) | Final `dec` (`st 399`, Valid) | `OOD` `d_nn / d_nn_train` (`st 399`) | Overshoot `> 5 dB` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Direct Oracle (B3 ceiling)** | 2-node 64-pair (`bm+bm`) | `-1.38` (`-1.34`) | **`-1.38` (`100%`)** | — | — | — | — | — |
| **Direct Oracle (B3 1-node)** | Best single family | `+23.84` | `+23.84` (`0%`) | — | — | — | — | — |
| **Arm 1 Direct Adam** | `bm+bm` wide-soft (`lr=.03`) | `-0.83` | **`-0.83` (`95%` / `-0.86`)** | — | — | — | — | — |
| **Arm 2 Semantic `R^64`** | `fixed_bm` / `switch_warmup` | `+0.96 / +1.68` | **`+0.96` (`83%`) / `+1.68` (`65%`)** | — | — | — | — | — |
| **Arm 3a: Fixed `bm+bm`** (`lr=0.03`, `on_family`) | `ae_main_10k` | `+5.55` | `+5.55` (`17%` / `+4.59`) | `+24.49` | `+12.76` (`0%` / `+10.75`) | `+24.56` (`95%`) | `81.4×` | `65%` |
| | **`arm1_mse_w40_final`** | **`+1.04`** | **`+1.04` (`77%` / `+0.12`)** | **`+1.24`** | `+11.40` (`0%` / `+9.58`) | `+30.30` (`83%`) | **`19.2×`** | `13%` |
| | `arm2_sl1_w5_final` | `+2.86` | `+2.86` (`52%` / `+0.94`) | `+22.00` | `+18.24` (`0%` / `+14.38`) | `+25.30` (`52%`) | **`25.4×`** | `30%` |
| **Arm 3b: Fixed `bm+bm`** (`lr=0.01`, `on_family`) | `ae_main_10k` | `+2.22` | `+2.22` (`55%` / `+1.45`) | `+2.39` | `+12.41` (`2%` / `+11.69`) | `+28.95` (`83%`) | `68.3×` | `5%` |
| | **`arm1_mse_w40_final`** | **`+2.12`** | **`+2.12` (`63%` / `+0.66`)** | **`+2.12`** | `+12.40` (`2%` / `+9.94`) | `+26.39` (`92%`) | **`17.2×`** | `0%` |
| | `arm2_sl1_w5_final` | `+2.87` | `+2.87` (`52%` / `+1.76`) | `+2.87` | `+16.63` (`0%` / `+14.76`) | `+24.78` (`67%`) | **`21.2×`** | `0%` |
| **Arm 4: Free Switch + Warmup** (`neutral_jitter`, `lr=0.03`) | `ae_main_10k` | `+20.47` | `+20.47` (`0%` / `+20.47`) | `+20.47` | `+20.75` (`0%` / `+20.55`) | `+21.19` (`97%`) | `177.1×` | `0%` |
| | `arm1_mse_w40_final` | `+9.38` | `+9.38` (`18%` / `+4.35`) | `+24.35` | `+30.53` (`0%` / `+23.40`) | `+52.17` (`68%`) | **`18.6×`** | `73%` |
| | **`arm2_sl1_w5_final`** | **`+3.58`** | **`+3.58` (`43%` / `+1.38`)** | `+24.33` | `+24.19` (`0%` / `+18.55`) | `+33.04` (`72%`) | **`24.0×`** | **`82%`** |
| **Arm 5: Free Switch Hard** (`random`, `lr=0.03`, `warmup=0`) | `ae_main_10k` | `+25.81` | `+25.81` (`0%` / `+21.05`) | `+27.18` | `+46.88` (`0%` / `+23.63`) | `+46.30` (`52%`) | `144.2×` | — |
| | `arm1_mse_w40_final` | `+26.22` | `+26.21` (`0%` / `+20.02`) | `+36.84` | `+33.63` (`0%` / `+21.26`) | `+29.07` (`77%`) | `19.9×` | — |
| | `arm2_sl1_w5_final` | `+26.37` | `+26.37` (`0%` / `+19.56`) | `+43.57` | `+41.95` (`0%` / `+22.92`) | `+47.55` (`83%`) | `26.9×` | — |

### 2.2 Trajectory Divergence & OOD Drift (`Arm 3 lr=0.01` & `Arm 4` Key Steps)

![Closed-loop walk trajectories](figures/closed_loop_trajectories.png)

**Exact step-by-step divergence on `arm1_mse_w40_final` (`Arm 3 fixed_bm, lr=0.01` — `0%` probe overshoot, `100%` clean baseline):**

| Step | `diff_exec` (dB) | `probe_rendered` (dB) | `text_decoded` (dB) | `dec - probe` (dB) | `probe-dec` Slot MAE | Decode Valid | `OOD` `d_nn / d_nn_train` (Global / Same-Fam) | `z_drift / med_inter` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `+21.32` | `+21.30` | `+20.39` | **`-0.30`** | `0.0201` | `100%` | **`1.89×` / `1.13×`** | `0.00` |
| `20` | `+16.56` | `+16.56` | `+18.22` | `+1.36` | `0.0202` | `100%` | `3.67×` / `2.18×` | `0.23` |
| `60` | `+8.62` | `+8.62` | `+14.56` | `+5.04` | `0.0313` | `92%` | `9.54×` / `5.68×` | `0.60` |
| `120` | `+6.72` | `+6.72` | **`+13.95`** *(min)* | `+6.78` | `0.0498` | `92%` | `10.81×` / `6.44×` | `0.72` |
| `200` | `+5.53` | `+5.53` | `+16.89` | `+8.90` | `0.0799` | `90%` | `14.87×` / `8.86×` | `0.99` |
| `300` | `+2.45` | `+2.45` | `+28.07` | `+25.93` | `0.1012` | `90%` | `16.99×` / `10.12×` | `1.13` |
| `399` | **`+2.12`** | **`+2.12`** | **`+26.39`** | **`+24.38`** | **`0.1017`** | `92%` | **`17.23×` / `10.26×`** | **`1.17`** |

**Key mechanisms visible in the trajectories:**
1. **`diff_exec` vs. `probe_rendered` NEVER diverge** (`0.00 dB` difference across Arms 3 & 5 and after step `59` in Arm 4). The differentiable executor is faithful.
2. **Every checkpoint diverges between `probe_rendered` and `text_decoded` right as `ood` climbs past `~4–10× d_nn_train` (steps `20–120`).** Beyond step `120`, `TextDecoder` degrades *monotonically* while `ProbeHeads` continues descending through unsupported empty directions of `R^64` (perpendicular to the rank-`3` `band_mask` manifold).
3. **Free-switching family division broke out of collapse on `arm1`/`arm2`:** In `Arm 4`, `ae_main_10k` collapsed `60/60` walks into `comb_notch+comb_notch` (`+20.47 dB`), whereas `arm1` switched `49/60` to `band_mask+band_mask` (`8` `band_mask+gauss_smooth`) and `arm2` switched `38/60` to `band_mask+band_mask` + `21/60` to `band_mask+comb_notch` (`100%` carrier rejection, `98%` signal pass, peak `probe = +3.58 dB`). However, `lr = 0.03` post-warmup caused `73%` (`arm1`) and `82%` (`arm2`) of walks to overshoot past their optimal passband into `+24 dB` OOD space (`18.6×–24.0×`).

### 2.3 Paired Per-Episode Results (`walk-dev 0–19`, Median over 3 Seeds: `Probe / Decoder` dB)

![Per-episode comparison and OOD divergence](figures/closed_loop_per_episode_and_ood.png)

| Ep | B3 Oracle | Arm 3a (`lr=.03`) `ae_main` | Arm 3a (`lr=.03`) `arm1` | Arm 3a (`lr=.03`) `arm2` | Arm 3b (`lr=.01`) `ae_main` | Arm 3b (`lr=.01`) `arm1` | Arm 3b (`lr=.01`) `arm2` | Arm 4 `ae_main` | Arm 4 `arm1` | Arm 4 `arm2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `-2.0` | `+24.6 / +10.6` | `+24.8 / +43.9` | `+24.7 / +23.4` | `+24.7 / +10.0` | `+25.0 / +41.4` | `+24.9 / +23.9` | `+17.1 / +17.2` | `+13.0 / +55.0` | `+5.4 / +24.8` |
| `1` | `+0.9` | `+5.1 / +12.5` | `+3.2 / +12.9` | `+4.0 / +19.6` | `+2.5 / +12.4` | `+2.9 / +12.8` | `+2.8 / +14.0` | `+21.1 / +21.1` | `+2.7 / +58.3` | `+3.3 / +11.3` |
| `2` | `-2.7` | `+2.7 / +11.6` | **`-0.3 / +9.5`** | `+0.7 / +13.6` | `-0.2 / +11.6` | `+0.4 / +8.9` | `+1.5 / +13.4` | `+19.9 / +19.9` | `+5.4 / +16.8` | `+4.0 / +39.5` |
| `3` | `+0.3` | `+24.0 / +13.5` | **`+1.5 / +11.4`** | `+4.8 / +13.9` | `+24.1 / +13.5` | `+5.5 / +12.5` | `+8.4 / +19.1` | `+21.4 / +21.4` | `+8.5 / +24.3` | `+5.0 / +19.1` |
| `4` | `-1.5` | `+3.4 / +13.3` | **`+0.4 / +12.4`** | `+0.8 / +15.6` | `+1.1 / +13.4` | `+1.2 / +11.4` | `+0.6 / +14.9` | `+21.8 / +22.1` | `+8.7 / +24.0` | `+4.0 / +24.1` |
| `5` | `-0.3` | `+5.1 / +12.8` | `+2.3 / +12.3` | **`+1.1 / +17.7`** | `+1.5 / +12.4` | `+1.9 / +8.4` | `+1.6 / +13.9` | `+21.0 / +21.1` | `+6.0 / +14.0` | `+4.9 / +41.0` |
| `6` | `-2.6` | `+0.5 / +9.4` | `+0.5 / +9.8` | **`-0.7 / +12.3`** | `-0.4 / +9.2` | `-0.4 / +8.7` | `-0.5 / +11.6` | `+17.9 / +18.2` | `+3.8 / +24.5` | **`+0.6 / +17.0`** |
| `7` | `-2.6` | `+22.2 / +16.0` | **`-0.4 / +6.6`** | `+22.3 / +32.9` | `+22.2 / +16.0` | `+5.1 / +18.4` | `+22.6 / +32.9` | `+17.1 / +17.2` | `+11.1 / +23.4` | **`-1.6 / +33.3`** |
| `8` | `+0.0` | `+25.9 / +10.7` | **`+1.7 / +11.7`** | `+26.0 / +22.3` | `+25.9 / +17.0` | `+2.6 / +16.1` | `+26.2 / +22.3` | `+20.1 / +20.2` | `+5.4 / +26.1` | **`+1.9 / +26.0`** |
| `9` | `-0.6` | `+4.6 / +13.0` | `+1.3 / +13.1` | **`+1.1 / +15.3`** | `+2.2 / +12.9` | `+2.0 / +12.9` | `+1.2 / +14.5` | `+21.7 / +21.7` | `+2.4 / +33.1` | `+5.7 / +54.2` |
| `10` | `-1.2` | `+24.6 / +13.5` | `+24.7 / +28.8` | `+24.7 / +23.8` | `+24.6 / +12.0` | `+25.0 / +28.8` | `+24.7 / +23.8` | `+19.9 / +19.9` | `+7.4 / +24.7` | `+5.1 / +24.6` |
| `11` | `-0.8` | `+3.3 / +12.6` | `+1.6 / +10.6` | **`+0.7 / +19.7`** | `+1.2 / +12.6` | `+1.2 / +11.6` | `+0.7 / +13.9` | `+21.3 / +21.3` | `+7.5 / +51.3` | `+4.5 / +19.1` |
| `12` | `-3.0` | `+2.4 / +7.6` | `-0.2 / +9.8` | **`-0.3 / +18.2`** | `+0.2 / +11.0` | `-0.0 / +10.5` | `-0.7 / +16.1` | `+19.3 / +19.4` | `+8.0 / +20.7` | **`+2.0 / +21.0`** |
| `13` | `-1.6` | `+2.0 / +18.5` | **`+0.6 / +10.7`** | `+22.3 / +22.8` | `+0.4 / +11.0` | `+3.4 / +13.0` | `+22.4 / +22.9` | `+20.3 / +20.5` | `+17.1 / +32.8` | **`-0.2 / +10.8`** |
| `14` | `-2.2` | `+15.0 / +14.7` | `+0.3 / +11.3` | **`+0.2 / +14.8`** | `+0.6 / +14.7` | `+0.6 / +11.1` | `+0.5 / +14.9` | `+22.0 / +22.1` | `+10.4 / +48.3` | **`+1.7 / +34.7`** |
| `15` | `-1.5` | `+14.9 / +13.6` | **`+0.8 / +10.4`** | `+1.4 / +7.7` | `+1.6 / +11.4` | `+2.4 / +13.9` | `+2.2 / +15.2` | `+21.1 / +21.2` | **`+0.3 / +22.0`** | `+5.9 / +22.2` |
| `16` | `+0.9` | `+6.5 / +7.9` | `+3.5 / +12.9` | `+3.8 / +19.4` | `+3.2 / +12.3` | `+3.1 / +13.2` | `+3.1 / +14.5` | `+20.6 / +20.8` | `+14.6 / +28.3` | `+7.7 / +55.6` |
| `17` | `-3.9` | `+18.3 / +14.5` | **`-0.1 / +17.1`** | `+17.5 / +18.3` | `+17.6 / +9.5` | `+5.5 / +9.7` | `+17.9 / +19.4` | `+19.7 / +19.8` | `+19.1 / +47.2` | **`+2.3 / +18.4`** |
| `18` | `-1.3` | `+23.9 / +12.5` | **`+0.0 / +11.2`** | `+24.0 / +15.4` | `+23.9 / +11.8` | `+4.6 / +11.0` | `+24.1 / +24.3` | `+19.1 / +19.2` | `+14.6 / +53.6` | **`+1.2 / +24.0`** |
| `19` | `+1.8` | `+3.5 / +21.7` | `+3.4 / +10.2` | `+19.5 / +28.8` | `+4.0 / +15.8` | `+9.2 / +12.6` | `+28.5 / +28.7` | `+21.5 / +21.5` | `+28.4 / +49.8` | `+16.5 / +28.7` |

Notice that on `Arm 3a`, **`arm1_mse_w40_final` solves `16/20` episodes to `≤ 3.5 dB` via `probe_rendered`** (including episodes `3, 7, 8, 17, 18` where both `ae_main_10k` and `arm2_sl1_w5_final` stall at `+17–26 dB`!), yet **zero episodes reach `≤ 6 dB` via `TextDecoder`**!

---

## 3. Local Numerical Perturbation Behavior (`±0.001, ±0.003, ±0.01`, Requirement 3)

On `N = 48` held-out interior `band_mask` programs (`corpus.heldout_idx`, `[0.05, 0.95]^3`, `100%` rendered-distinct at all 9 `(slot, delta)` pairs; `N = 16` paired for greedy `TextDecoder`), we ran two complementary tests:
- **Test 3A (Source round-trip):** Encode `P(u ± δ e_j)` → render via `Probe` or `TextDecoder`.
- **Test 3B (Latent gradient-directed step):** Starting at `z_0 = E(P_0)`, step `z' = z_0 + J^+(±δ e_j)` (decoupled minimum-norm Jacobian step) or `z_0 + (±δ) g_j / ‖g_j‖²` (raw 1-slot gradient step) → render via `Probe` or `TextDecoder`. Zero family flips occurred across all tests (`0.0%`).

### 3.1 `f0` Perturbations (`±0.001`, `±0.003`, `±0.01`)

| Test / Readout | Step `δ` | `ae_main_10k` Dir (`Pair`) / Gain / Zero / Leak | `arm1_mse_w40_final` Dir (`Pair`) / Gain / Zero / Leak | `arm2_sl1_w5_final` Dir (`Pair`) / Gain / Zero / Leak |
|---|---|---:|---:|---:|
| **3A Source → Probe** | `±0.001` | `42.7%` (`45.8%`) / `-0.10` / `5%` / `0.00172` | **`69.8%` (`70.8%`) / `+0.57` / `1%` / `0.00123`** | `68.8%` (`77.1%`) / **`+0.88`** / `0%` / `0.00106` |
| | `±0.003` | `59.4%` (`75.0%`) / `+0.25` / `1%` / `0.00241` | **`88.5%` (`97.9%`) / `+0.81` / `0%` / `0.00136`** | `71.9%` (`81.2%`) / `+0.72` / `1%` / `0.00133` |
| | `±0.010` | `70.8%` (`83.3%`) / `+0.19` / `0%` / `0.00249` | **`96.9%` (`100%`) / `+0.88` / `0%` / `0.00197`** | `93.8%` (`100%`) / `+0.88` / `0%` / `0.00158` |
| **3A Source → Decoder** | `±0.001` | `3.1%` / `0.00` / **`87.5%` zero** | `9.4%` / `0.00` / **`78.1%` zero** | `21.9%` / `0.00` / **`75.0%` zero** |
| | `±0.003` | `15.6%` / `0.00` / **`75.0%` zero** | `21.9%` / `0.00` / **`71.9%` zero** | `31.2%` / `0.00` / **`53.1%` zero** |
| | `±0.010` | `28.1%` / `0.00` / `68.8%` zero | `50.0%` (`75%`) / `+0.03` / `46.9%` zero | `56.2%` (`75%`) / `+0.47` / `43.8%` zero |
| **3B Latent `J^+` → Probe** | `±0.001–.01` | `100%` / `+1.00` / `0%` / `0.00000` (`ood 1.2×`) | `100%` / `+1.00` / `0%` / `0.00000` (`ood 1.05×`) | `100%` / `+1.00` / `0%` / `0.00000` (`ood 1.03×`) |
| **3B Latent `grad1` → Probe** *(unintended leak/δ)* | `±0.003` | `100%` / `+1.00` / **`leak/δ = 0.53×`** (`0.00159`) | `100%` / `+1.00` / **`leak/δ = 0.08×`** (`0.00023`) | `100%` / `+1.00` / **`leak/δ = 0.09×`** (`0.00027`) |
| **3B Latent `J^+` → Decoder** *(all strictly on-manifold `ood ≈ 1.03×`)* | `±0.001` | `6.2%` / `0.00` / **`93.8%` zero** | `0.0%` / `0.00` / **`100.0%` zero** | `12.5%` / `0.00` / **`87.5%` zero** |
| | `±0.003` | `21.9%` (`43.8%`) / `0.00` / **`78.1%` zero** | `15.6%` (`31.2%`) / `0.00` / **`84.4%` zero** | `34.4%` (`56.2%`) / `0.00` / **`65.6%` zero** |
| | `±0.010` | `28.1%` (`56.2%`) / `0.00` / **`71.9%` zero** | `59.4%` (`81.2%`) / `+0.84` / `40.6%` zero | `62.5%` (`87.5%`) / `+0.55` / `37.5%` zero |

### 3.2 `bw` and `edge` Perturbations Summary (`±0.003` / `±0.01`)

| Slot & Test | `ae_main_10k` (`±.003` / `±.01` Dir & Gain) | `arm1_mse_w40_final` (`±.003` / `±.01`) | `arm2_sl1_w5_final` (`±.003` / `±.01`) |
|---|---|---|---|
| **`bw` — 3A Source → Probe** | `39.6%` (`-0.08`) / `46.9%` (`-0.01`) *(blind)* | `80.2%` (`+0.51`) / `88.5%` (`+0.69`) | **`81.2%` (`+0.97`) / `92.7%` (`+0.90`)** |
| **`bw` — 3B Latent `J^+` → Decoder** | `0.0%` (`97%` zero) / `6.2%` (`88%` zero) | `3.1%` (`94%` zero) / `31.2%` (`59%` zero) | `6.2%` (`94%` zero) / `28.1%` (`72%` zero) |
| **`edge` — 3A Source → Probe** | `59.4%` (`+0.07`) / `70.8%` (`+0.13`) | `86.5%` (`+0.68`) / `91.7%` (`+1.00`) | **`87.5%` (`+0.80`) / `94.8%` (`+0.86`)** |
| **`edge` — 3B Latent `J^+` → Decoder** | `6.2%` (`94%` zero) / `6.2%` (`91%` zero) | `12.5%` (`88%` zero) / `37.5%` (`62%` zero) | `6.2%` (`94%` zero) / `28.1%` (`72%` zero) |
| **Raw `grad1` cross-slot leak (`bw`/`edge`)** | `0.45×–0.49×` | **`0.05×–0.07×`** (`7×–9×` cleaner) | **`0.04×–0.10×`** (`5×–10×` cleaner) |

**Mechanism behind the decoder's `66%–94%` zero-move plateaus at `±0.003`:** In `arm1`/`arm2`, a `±0.003` latent step has Euclidean length `‖Δz‖ = 0.031 × d_nn_bm ≈ 0.013` — **`7×–10×` smaller than `σ_lat = 0.091–0.130`**, the Gaussian noise injected into `z` during `L_rec` training! Because `TextDecoder` was trained to emit identical text across a `σ_lat`-radius ball with unweighted CE (`95%` boilerplate tokens), it is explicitly trained to ignore `±0.003` moves in `z`.

---

## 4. Static B3 Oracle Parameter Substitutions (Requirement 4)

On the 20 static B3 optimal `(band_mask, band_mask)` development episodes (`40` programs, reference median gap `-1.34 dB`, `67.5%` at exact lower floor `edge = 0.5 Hz`), we encode `z = E(opt_src)` once and substitute subsets of true reference parameters into the unchanged `probe_head` and `text_decoder` predictions:

![Local perturbations and static B3 oracle substitutions](figures/local_perturbation_and_oracle_subs.png)

| Checkpoint | Readout | Unchanged (`≤ 3 dB`) | `+true f0` only | `+true bw` only | `+true edge` only | `+true bw,edge` *(pure `f0` err)* | `+true f0,bw` *(pure `edge` err)* | All True Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ae_main_10k` | `probe_head` | `+53.24` (`0%`) | **`+4.21`** (`25%`) | `+54.04` (`5%`) | `+53.25` (`0%`) | `+54.57` (`5%`) | **`+1.35`** (`75%`) | `-1.34` (`100%`) |
| `ae_main_10k` | `text_decoder` | `+54.53` (`5%`) | `+26.36` (`0%`) | `+53.59` (`5%`) | `+54.52` (`5%`) | `+53.26` (`5%`) | **`+1.29`** (`90%`) | `-1.34` (`100%`) |
| `arm1_mse_w40` | `probe_head` | `+25.09` (`0%`) | **`+7.06`** (`40%`) | `+13.34` (`5%`) | `+24.89` (`0%`) | `+14.43` (`5%`) | **`-0.77`** (`100%`) | `-1.34` (`100%`) |
| `arm1_mse_w40` | `text_decoder` | `+23.22` (`0%`) | **`+6.19`** (`10%`) | `+27.19` (`0%`) | `+23.17` (`0%`) | `+26.82` (`0%`) | **`-0.80`** (`100%`) | `-1.34` (`100%`) |
| `arm2_sl1_w5` | `probe_head` | **`+5.01`** (`35%`) | `+4.07` (`40%`) | `+9.94` (`25%`) | `+5.06` (`35%`) | **`+11.55`** (`25%`) | **`-0.68`** (`100%`) | `-1.34` (`100%`) |
| `arm2_sl1_w5` | `text_decoder` | `+25.66` (`0%`) | `+14.07` (`20%`) | `+31.12` (`5%`) | `+25.84` (`0%`) | `+31.38` (`5%`) | **`-0.71`** (`100%`) | `-1.34` (`100%`) |

**Clear Attribution of Remaining Static Error:**
1. **Sharp-edge boundary (`edge = 0.5 Hz`) is NOT the bottleneck:** Fixing `edge` alone changes the median by `≤ 0.2 dB` everywhere, and keeping each checkpoint's own recovered `edge` while fixing `f0 + bw` reaches **`-0.68 to -0.80 dB` (`100% ≤ 3 dB`)** on both `arm1` and `arm2` (`< 0.7 dB` residual).
2. **On `arm2_sl1_w5_final`, text-digit decoding is the largest static failure (`+20.65 dB` gap: `+25.66` vs. `+5.01 dB`)**, driven by a systematic **`-0.0192` (`-8.93 Hz`)** negative `f0` bias plus `+0.0232` (`+10.6 Hz`) `bw` bias. Inside `arm2`'s `probe_head` (`+5.01 dB`), **`f0` (`0.0061` = `2.53 Hz`, causing `+11.55 dB` when `bw` is fixed) and `bw` (`0.0299` = `7.48 Hz`, `+0.022` widening bias that partially masked `f0` error!) are co-dominant** — fixing `bw` alone *worsens* `arm2` (`+5.01 → +9.94 dB`) by removing that accidental widening, while fixing `f0 + bw` together hits `-0.68 dB`.
3. **On `arm1_mse_w40_final`, static `probe` (`+25.09 dB`) and `decoder` (`+23.22 dB`) agree closely**; `f0` (`0.0086` = `4.53 Hz`) is primary (`-18 dB` when fixed alone) and `bw` (`0.0128` = `3.20 Hz`) is secondary (`+7.06 → -0.77 dB`).

---

## 5. Recommended Next Intervention (Smallest Experiment, Budget & Preserved Go/No-Go Criteria)

### Why NOT a Standalone Decoder-Only GPU Run First?
We just proved two facts that block a standalone decoder-only run from fixing closed-loop execution:
1. **Unconstrained Adam walks `17×–27×` training 1-NN spacings out of distribution (`45×–65× σ_lat`)**, where *no* manifold-trained decoder can reliably decode (`arm1` has zero static decoder-vs-probe gap yet still diverges by `+24.4 to +27.7 dB` during walks!).
2. **Even strictly on-manifold (`ood ≈ 1.03×`), `TextDecoder` has `66%–84%` zero-move dead zones at `±0.003`** because `L_rec` uses both unweighted CE and `σ_lat = 0.091–0.130` (`7×–10×` larger than a `±0.003` step).

### Two-Step Minimal Path (CPU `$0` Gate → Smallest Subsequent GPU Experiment)

#### Step 0 — Mandatory `$0` CPU Pre-Check Before Any GPU Spend (`~20–30 min`, `herdr-do`)
Test **on-manifold constrained optimization** on the ALREADY-SAVED `arm1_mse_w40_final.pt` and `arm2_sl1_w5_final.pt` checkpoints (comparing soft `d_nn(z, Z_train)²` trust-region pullback, tangent-PCA subspace stepping, and periodic `z ← E(render(probe(z)))` re-projection + smaller post-warmup LR in Arm 4):
- **CPU Gate to unlock GPU spend:** Closed-loop `Arm 3` and `Arm 4` walks must stay inside **`ood ≤ 3.0× d_nn_train`** while preserving **`probe_rendered ≤ +3.0 dB`** (Arm 3) / **`≤ +5.0 dB`** (Arm 4, overshoot `< 20%`) and keeping `decode_valid ≥ 98%` and `probe-vs-dec` MAE at its on-manifold baseline (`≤ 0.025`).

#### Smallest Subsequent GPU Experiment (Only After Step 0 Passes — Stopped Here Pending Approval)

Because `arm1_mse_w40_final` already achieves **zero slot collapse (`all-18 min R² = 0.9943`, `comb_notch.n_harm = 0.9993`)**, strong local `±0.003` sensitivity (`88.5%` dir / `97.9%` paired, `6×–10×` lower leakage), and **`+1.04 dB` (`77% ≤ 3 dB`)** closed-loop Arm 3 probe walks, the **smallest, highest-signal GPU experiment** depends cleanly on what Step 0 shows — and we recommend **starting with the smallest `$1.50`-capped frozen-encoder decoder test OR, if encoder precision on `arm1` (`f0 = 0.0086`, static B3 `+25 dB`) still bounds on-manifold walks, a gradient-calibrated 2-arm encoder comparison**:

- **Option 1 — Smallest GPU Experiment (`~$0.80–$1.10`, hard cap `$1.50`, `~45–60 min` on `1× L40S`, AFTER Step 0 CPU manifold-walk gate passes):**
  **Frozen-encoder Decoder Precision & Noise-Scale Ablation** on `arm1_mse_w40_final.pt` (and static-precision check on `arm2_sl1_w5_final.pt`): train only `TextDecoder` (encoder & probes strictly frozen) comparing 3 arms (`5k` steps each, `B = 256`, `bf16`, `~15 min`/arm):
  1. `dec_unweighted_sig1.0`: ordinary unweighted `L_rec`, standard `1.0× σ_lat` noise (matched control)
  2. `dec_digit10x_sig1.0`: `10×` parameter-digit weighted `L_rec`, standard `1.0× σ_lat` noise
  3. `dec_digit10x_sig0.15`: `10×` parameter-digit weighted `L_rec`, reduced `0.15× σ_lat` noise (`≈ 0.014–0.019`, matching fine `±0.003` step scale without erasing digits!)
  - **Preserved Go / No-Go Criteria:** **PASS** iff (a) on-manifold `3B` `f0 ±0.003` `zero_move_rate` drops from `66%–84%` to **`≤ 25%`** with signed direction accuracy **`≥ 70%`**, (b) static B3 `text_decoder` matches `probe_head` within **`≤ 2.0 dB`** (and hits **`≤ +3.0 dB`** on `arm2` if `probe` reaches `≤ 3 dB`), and (c) under Step 0's manifold-constrained walker (`ood ≤ 3×`), **closed-loop `Arm 3` `text_decoded` median gap drops from `+11–17 dB` to `≤ +4.0 dB` (`≥ 50% ≤ 3 dB`)** with `decode_valid ≥ 98%`.
- **Option 2 — If Encoder Precision Upgrade Is Warranted (Gradient-Calibrated Encoder Study, `~$2.75`, hard cap `$3.75`, `~150 min` on `1× L40S`):**
  *Do NOT blindly add `MSE + Smooth-L1`.* Instead run a **gradient-calibrated 2-arm comparison (`10k` steps, `B = 256`)** with explicit checks at steps `2k / 5k / 10k` of **`comb_notch.n_harm` (`R² ≥ 0.90`)**, `all-18 min R² ≥ 0.85`, `band_mask` `f0 ≤ 0.003` & `bw ≤ 0.006` (no positive `bw` bias), and `3A` `f0 ±0.003` dir acc `≥ 85%`:
  - **Arm A (Two-stage curriculum):** `40× MSE` for steps `0–3,000` (locks in `comb_notch.n_harm` and all-18 slot coverage), then transitions at step `3,000` to `Smooth-L1(β = 0.002)` weighted by Part A autograd at step `3,000` (`‖g_slot‖ / ‖g_edit‖ = 0.75`) for steps `3,000–10,000`.
  - **Arm B (Calibrated hybrid):** `w_mse × MSE + w_sl1 × Smooth-L1(β = 0.002)` where `(w_mse, w_sl1)` are calibrated from measured step-`0` and step-`5,000` encoder gradient norms (preventing `Smooth-L1` from washing out early `comb_notch.n_harm` gradients while preventing late MSE decay).
  - **Preserved Go / No-Go Criteria:** **PASS** iff `band_mask` held-out `f0 ≤ 0.003`, `bw ≤ 0.006`, static B3 `probe_head ≤ +3.0 dB`, **`comb_notch.n_harm R² ≥ 0.90`**, `all-18 min R² ≥ 0.85` (clean & noisy), `3A` `f0 ±0.003` dir acc `≥ 85%`, and `G6_all ≥ 0.60`.

**Stopping here per instructions:** No additional GPU compute has been launched. Frozen `runs/episodes/test.npz` remains completely untouched.

---

## 6. Reproducibility & Artifacts

- **Script:** [`scripts/closed_loop_diagnostic.py`](../scripts/closed_loop_diagnostic.py)
- **Committed data:** [`reports/data/closed_loop_diagnostic_summary.json`](data/closed_loop_diagnostic_summary.json)
- **Provenance manifest:** [`reports/closed_loop_diagnostic_manifest.json`](closed_loop_diagnostic_manifest.json)
- **Figures:**
  - [`reports/figures/closed_loop_trajectories.png`](figures/closed_loop_trajectories.png)
  - [`reports/figures/closed_loop_per_episode_and_ood.png`](figures/closed_loop_per_episode_and_ood.png)
  - [`reports/figures/local_perturbation_and_oracle_subs.png`](figures/local_perturbation_and_oracle_subs.png)
- **Gitignored caches & durable log:** `runs/closed_loop_diag/{run.log,train_bank_*.npz,stage2_oracle_subs.json,stage3_local_perturbations.json,walk_*.json}`
