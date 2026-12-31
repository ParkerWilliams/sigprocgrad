# sigprocgrad

Differentiable execution of latent-coded DSP programs (`carrier` two-node composition benchmark).

## Reports

- [**Encoder Numerical Supervision Diagnostic (`reports/encoder_supervision_diagnostic.md`)**](reports/encoder_supervision_diagnostic.md) — CPU-only per-loss shared-encoder gradient audit (Part A: `edit/slot = 39.2×`, `slot = 0.4%` of `‖g_total‖²`, `rec = 0`), matched 225-step `w_slot = 40` vs. `1.0` continuation (Part B), and held-out precision / static B3 / edit-geometry evaluation (Part C).
- [**Numerical Precision Diagnostic (`reports/precision_diagnostic.md`)**](reports/precision_diagnostic.md) — CPU-only grouped-neighborhood regression and static B3 round-trip diagnostic on frozen `ae_main_10k` and `ae_traj_noDisp_1.5k` latents (negative diagnostic supporting an encoder-side precision intervention, plus separate OOD walk drift analysis).
- [**Research Recovery Report (`reports/recovery.md`)**](reports/recovery.md) — CPU-only diagnostic sprint isolating direct execution controls (Part A), latent geometry across 6 existing checkpoints (Part B), two-node credit assignment across 5 arms (Part C), atomic `--resume` verification, and next-step Decision Brief.
- [**Recovery State (`STATE.md`)**](STATE.md) — verified artifact/checkpoint inventory, reconciliation vs. the August handoff, and milestone status.
- [**Recovery Runbook (`RUNBOOK.md`)**](RUNBOOK.md) — exact CPU-only setup (preserving GPU `pyproject.toml`), pytest suite, resume-safe diagnostic commands, and atomic `--resume` training CLI.
- [**Provenance Manifests**](reports/encoder_supervision_manifest.json) — exact environment versions, git provenance, checkpoint SHA256 hashes, commands, and committed result tables ([`recovery_manifest.json`](reports/recovery_manifest.json), [`precision_diagnostic_manifest.json`](reports/precision_diagnostic_manifest.json), [`encoder_supervision_manifest.json`](reports/encoder_supervision_manifest.json), `reports/data/`).

## Reference Docs

- [`carrier-wave-two-node-spec.md`](carrier-wave-two-node-spec.md) — original clean-sheet specification (v1)
- [`notes/decisions.md`](notes/decisions.md) — logged spec deviations D1–D15
- [`notes/handoff.md`](notes/handoff.md) — August 2026 machine-handoff notes
