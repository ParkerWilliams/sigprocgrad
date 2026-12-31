# sigprocgrad

Differentiable execution of latent-coded DSP programs (`carrier` two-node composition benchmark).

## Reports

- [**GPU Encoder Numerical Supervision Study (`reports/gpu_encoder_supervision_study.md`)**](reports/gpu_encoder_supervision_study.md) — Capped `1× L40S` RunPod study (`sigprocgrad-gpu-encsup-v1`, `$3.51` total vs. `$5.00` cap, `10k` steps from scratch, `B = 256`): `arm2_sl1_w5` (`5× Smooth-L1 β=0.005`) cuts static B3 `probe_head` gap `-48.2 dB` (`+53.24 → +5.01 dB`, `35% ≤ 3 dB`, `f0 = 0.0051` / `0.0042` unseen), `arm1_mse_w40` (`40× MSE`) eliminates all 3 slot collapses (`all-18 min R² = 0.9943`), and both arms improve edit geometry (`G6_all = 0.744 / 0.716`, `G10 = 0.889 / 0.821`, `sigma_lat 7×–10×`).
- [**Encoder Numerical Supervision Diagnostic (`reports/encoder_supervision_diagnostic.md`)**](reports/encoder_supervision_diagnostic.md) — CPU-only per-loss shared-encoder gradient audit (Part A: `edit/slot = 39.2×`, `slot = 0.4%` of `‖g_total‖²`, `rec = 0`), matched 225-step `w_slot = 40` vs. `1.0` continuation (Part B), and held-out precision / static B3 / edit-geometry evaluation (Part C).
- [**Numerical Precision Diagnostic (`reports/precision_diagnostic.md`)**](reports/precision_diagnostic.md) — CPU-only grouped-neighborhood regression and static B3 round-trip diagnostic on frozen `ae_main_10k` and `ae_traj_noDisp_1.5k` latents (negative diagnostic supporting an encoder-side precision intervention, plus separate OOD walk drift analysis).
- [**Research Recovery Report (`reports/recovery.md`)**](reports/recovery.md) — CPU-only diagnostic sprint isolating direct execution controls (Part A), latent geometry across 6 existing checkpoints (Part B), two-node credit assignment across 5 arms (Part C), atomic `--resume` verification, and next-step Decision Brief.
- [**Recovery State (`STATE.md`)**](STATE.md) — verified artifact/checkpoint inventory, reconciliation vs. the August handoff, and milestone status.
- [**Recovery Runbook (`RUNBOOK.md`)**](RUNBOOK.md) — exact CPU-only setup (preserving GPU `pyproject.toml`), pytest suite, resume-safe diagnostic commands, `herdr-gpu` RunPod study workflow, and atomic `--resume` training CLI.
- [**Provenance Manifests**](reports/gpu_encoder_supervision_manifest.json) — exact environment versions, git provenance, checkpoint SHA256 hashes, RunPod cost accounting, commands, and committed result tables ([`gpu_encoder_supervision_manifest.json`](reports/gpu_encoder_supervision_manifest.json), [`encoder_supervision_manifest.json`](reports/encoder_supervision_manifest.json), [`precision_diagnostic_manifest.json`](reports/precision_diagnostic_manifest.json), [`recovery_manifest.json`](reports/recovery_manifest.json), `reports/data/`).

## Reference Docs

- [`carrier-wave-two-node-spec.md`](carrier-wave-two-node-spec.md) — original clean-sheet specification (v1)
- [`notes/decisions.md`](notes/decisions.md) — logged spec deviations D1–D15
- [`notes/handoff.md`](notes/handoff.md) — August 2026 machine-handoff notes
