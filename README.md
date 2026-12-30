# sigprocgrad

Differentiable execution of latent-coded DSP programs (`carrier` two-node composition benchmark).

## Reports

- [**Numerical Precision Diagnostic (`reports/precision_diagnostic.md`)**](reports/precision_diagnostic.md) — CPU-only grouped-neighborhood regression and static B3 round-trip diagnostic on frozen `ae_main_10k` and `ae_traj_noDisp_1.5k` latents (negative diagnostic supporting an encoder-side precision intervention, plus separate OOD walk drift analysis).
- [**Research Recovery Report (`reports/recovery.md`)**](reports/recovery.md) — CPU-only diagnostic sprint isolating direct execution controls (Part A), latent geometry across 6 existing checkpoints (Part B), two-node credit assignment across 5 arms (Part C), atomic `--resume` verification, and next-step Decision Brief.
- [**Recovery State (`STATE.md`)**](STATE.md) — verified artifact/checkpoint inventory, reconciliation vs. the August handoff, and milestone status.
- [**Recovery Runbook (`RUNBOOK.md`)**](RUNBOOK.md) — exact CPU-only setup (preserving GPU `pyproject.toml`), pytest suite, resume-safe diagnostic commands, and atomic `--resume` training CLI.
- [**Provenance Manifests**](reports/precision_diagnostic_manifest.json) — exact environment versions, git provenance, checkpoint SHA256 hashes, commands, and committed result tables ([`reports/recovery_manifest.json`](reports/recovery_manifest.json), [`reports/precision_diagnostic_manifest.json`](reports/precision_diagnostic_manifest.json), `reports/data/`).

## Reference Docs

- [`carrier-wave-two-node-spec.md`](carrier-wave-two-node-spec.md) — original clean-sheet specification (v1)
- [`notes/decisions.md`](notes/decisions.md) — logged spec deviations D1–D15
- [`notes/handoff.md`](notes/handoff.md) — August 2026 machine-handoff notes
