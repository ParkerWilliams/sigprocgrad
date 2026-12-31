# sigprocgrad

Differentiable execution of latent-coded DSP programs (`carrier` two-node composition benchmark).

## Reports

- [**A frequency neither program prints**](reports/copied_widths.md) — On 200 development episodes, the best pair from 1,458 unchanged programs reached the 3 dB goal 63 times. Copying one existing bandwidth into each of two masks reached it 176 times. Includes replayable source and an exhaustive repetition control.
- [**What if both nodes run the same code?**](reports/repeated_source.md) — On 20 development episodes, repeating a single mask met the 3 dB goal every time. The report tests when different programs help and how to use a gradient to rank executable edits.
- [**Closed-Loop Latent Optimization Diagnostic (`reports/closed_loop_diagnostic.md`)**](reports/closed_loop_diagnostic.md) — CPU-only (`$0`) matched Arm 3/4/5 closed-loop walks, OOD drift tracking, `±0.001/±0.003/±0.01` local perturbation tests, and static B3 factorial oracle substitutions across `ae_main_10k`, `arm1_mse_w40_final.pt`, and `arm2_sl1_w5_final.pt`: probe walks reach `+1.04 dB` (Arm 3 `arm1`, `77% ≤ 3 dB`) and `+3.58 dB` (Arm 4 `arm2`, `43% ≤ 3 dB`), but unconstrained Adam walks `17–27×` training 1-NN spacings OOD while `TextDecoder` stays stuck (`0–2% ≤ 3 dB`) with `66–84%` on-manifold zero-move dead zones at `±0.003`; sharp `edge = 0.5 Hz` boundary has `≤ 0.2 dB` standalone impact.
- [**GPU Encoder Numerical Supervision Study (`reports/gpu_encoder_supervision_study.md`)**](reports/gpu_encoder_supervision_study.md) — Capped `1× L40S` RunPod study (`sigprocgrad-gpu-encsup-v1`, `$3.51` total vs. `$5.00` cap, `10k` steps from scratch, `B = 256`): `arm2_sl1_w5` (`5× Smooth-L1 β=0.005`) cuts static B3 `probe_head` gap `-48.2 dB` (`+53.24 → +5.01 dB`, `35% ≤ 3 dB`, `f0 = 0.0051` / `0.0042` unseen), `arm1_mse_w40` (`40× MSE`) eliminates all 3 slot collapses (`all-18 min R² = 0.9943`), and both arms improve edit geometry (`G6_all = 0.744 / 0.716`, `G10 = 0.889 / 0.821`, `sigma_lat 7×–10×`).
- [**Encoder Numerical Supervision Diagnostic (`reports/encoder_supervision_diagnostic.md`)**](reports/encoder_supervision_diagnostic.md) — CPU-only per-loss shared-encoder gradient audit (Part A: `edit/slot = 39.2×`, `slot = 0.4%` of `‖g_total‖²`, `rec = 0`), matched 225-step `w_slot = 40` vs. `1.0` continuation (Part B), and held-out precision / static B3 / edit-geometry evaluation (Part C).
- [**Numerical Precision Diagnostic (`reports/precision_diagnostic.md`)**](reports/precision_diagnostic.md) — CPU-only grouped-neighborhood regression and static B3 round-trip diagnostic on frozen `ae_main_10k` and `ae_traj_noDisp_1.5k` latents (negative diagnostic supporting an encoder-side precision intervention, plus separate OOD walk drift analysis).
- [**Research Recovery Report (`reports/recovery.md`)**](reports/recovery.md) — CPU-only diagnostic sprint isolating direct execution controls (Part A), latent geometry across 6 existing checkpoints (Part B), two-node credit assignment across 5 arms (Part C), atomic `--resume` verification, and next-step Decision Brief.
- [**Recovery State (`STATE.md`)**](STATE.md) — verified artifact/checkpoint inventory, reconciliation vs. the August handoff, and milestone status.
- [**Recovery Runbook (`RUNBOOK.md`)**](RUNBOOK.md) — exact CPU-only setup (preserving GPU `pyproject.toml`), pytest suite, resume-safe diagnostic commands, `herdr-gpu` RunPod study workflow, and atomic `--resume` training CLI.
- [**Provenance Manifests**](reports/closed_loop_diagnostic_manifest.json) — exact environment versions, git provenance, checkpoint SHA256 hashes, RunPod cost accounting, commands, and committed result tables ([`closed_loop_diagnostic_manifest.json`](reports/closed_loop_diagnostic_manifest.json), [`gpu_encoder_supervision_manifest.json`](reports/gpu_encoder_supervision_manifest.json), [`encoder_supervision_manifest.json`](reports/encoder_supervision_manifest.json), [`precision_diagnostic_manifest.json`](reports/precision_diagnostic_manifest.json), [`recovery_manifest.json`](reports/recovery_manifest.json), `reports/data/`).

## Reference Docs

- [`carrier-wave-two-node-spec.md`](carrier-wave-two-node-spec.md) — original clean-sheet specification (v1)
- [`notes/decisions.md`](notes/decisions.md) — logged spec deviations D1–D15
- [`notes/handoff.md`](notes/handoff.md) — August 2026 machine-handoff notes
