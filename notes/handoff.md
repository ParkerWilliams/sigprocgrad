# Handoff — 2026-08-02, moving to a larger machine

State: no full-budget run ever completed. Config A reached step 12,000 of 40,000
before being stopped for the move. Everything below is from that partial run plus
the 1,200-step screening sweep. **No M2 or M3 gate has been evaluated on a
full-budget checkpoint** — every gate report in `runs/gates/` is from a smoke
checkpoint and should not be quoted as a result.

---

## 1. Config A's effective rank will not reach M2-G7, and more steps will not fix it

Eval trajectory, `lambda_vic 0.1 / w_disp 0.5`, evals every 2,000 steps:

| step | probe_acc | slot_mse | edit_top1 | edit_direction | effective_rank | z_std |
|---|---|---|---|---|---|---|
| 2,000 | 1.0000 | 0.0186 | 0.0840 | 0.3491 | 7.8251 | 0.3619 |
| 4,000 | 1.0000 | 0.0182 | 0.2051 | 0.5406 | 8.1968 | 0.3556 |
| 6,000 | 1.0000 | 0.0175 | 0.2812 | 0.5967 | 8.5364 | 0.3465 |
| 8,000 | 1.0000 | 0.0172 | 0.2783 | 0.6461 | 8.8289 | 0.3483 |
| 10,000 | 1.0000 | 0.0157 | 0.3262 | 0.6352 | 9.4204 | 0.3506 |
| 12,000 | 1.0000 | 0.0161 | 0.2949 | 0.6647 | 9.6038 | 0.3528 |

Effective rank climbs **+0.356 per 2,000 steps**, and the increments are not
accelerating (+0.37, +0.34, +0.29, +0.59, +0.18). Extending that to step 40,000
lands near **14.6 against a threshold of 24**. Even at double the observed rate it
misses. This is the clearest partial finding: config A is not worth a full 40k run
on the new machine except as a documented negative control.

The screening sweep already said this, and said it cheaply — see §2.

## 2. Screening at 1,200 steps is valid for rank and invalid for the edit metrics

Config A at 1,200 steps versus the same config at 12,000:

| metric | 1.2k | 12k | change |
|---|---|---|---|
| effective_rank | 7.04 | 9.60 | +36% — nearly static |
| edit_direction | 0.226 | 0.665 | **2.9x** |
| edit_top1 | 0.030 | 0.295 | **10x** |
| slot_mse | 0.0233 | 0.0161 | -31% |

Effective rank is set early by `lambda_vic` and barely moves afterward, so a 1,200-step
arm (~5 minutes) is a sound way to screen `lambda_vic`. The edit metrics are the
opposite: they are still in their steep phase at 1,200 steps, so screening `w_disp`
on `edit_direction` at that budget ranks arms on noise.

Practical consequence for the sweep on the new machine: **screen `lambda_vic` on rank at
1.2k steps — cheap and trustworthy. Screen `w_disp` only at >=10k steps.** A judgement
made here on 2026-08-02 that "no arm is close to G6's 0.80" was drawn from 1.2k-step
direction values and was wrong; the same config reached 0.665 by step 12k.

## 3. Where the other M2 gates were heading (all partial, all uncertain)

- **G3 probe family accuracy** — pinned at 1.0000 from step 2,000. Comfortable.
- **G6 edit direction (>=0.80)** — 0.665 at 12k and still rising, but decelerating
  hard (+0.19, +0.056, +0.049, -0.011, +0.030 per 2k). Consistent with a plateau
  anywhere in 0.70–0.85. **Genuinely undetermined** — do not assume either outcome.
- **G5 edit top-1 (>=0.90)** — 0.295 at 12k and flat since step 6,000, oscillating
  0.28–0.33. Unlike G6 this shows no upward trend at all. If it is to be reached,
  something other than budget has to change.
- **G4 slot fidelity** — `slot_mse` improving slowly and monotonically; the gate is
  stated as per-slot R^2, which this run does not log, so no read.

## 4. Hardware: this run needs more than 32 GB of VRAM at batch 256

Measured on the RTX 5090 (32,607 MiB) at step 12,100:

```
Dedicated Usage    28.54 GB      <- the trainer
Shared Usage        3.52 GB      <- spilled to host RAM over PCIe
nvidia-smi         31516MiB / 32607MiB,  244W / 600W,  100% util
```

The spill cost **3.5x wall clock** — step time jumped 0.23 -> 0.81 s/step at around
step 2,000 and never recovered. 100% "util" at 244 W of a 600 W cap is the signature:
the card is stalled on PCIe transfers, not computing. During the healthy phase it drew
545 W.

For the new machine, in order of preference:
1. **>=40 GB VRAM** (A100/H100/L40S) at batch 256 — keeps the science identical.
2. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, now exported by
   `scripts/full_run.sh`. Targets exactly this fragmentation, changes no numerics.
   **Untested** — it was added after the run was stopped, so its benefit is assumed,
   not measured. Verify with a short `STEPS=3000` run before committing 40k.
3. Lowering `--batch` — works, but the gates were calibrated at 256, so results stop
   being comparable to the screening sweep.

Budget roughly **2.6 h per 40k-step config** at a healthy 0.23 s/step, plus gates.

## 5. The screening sweep (complete, 1,200 steps each)

| arm | lambda_vic | w_disp | eff. rank | edit_dir | edit_top1 | slot_mse |
|---|---|---|---|---|---|---|
| `ab_noDisp_vic0.1` | 0.1 | 0 | **49.38** | 0.013 | 0.055 | 0.0047 |
| `ab_disp0.25_vic1.0` | 1.0 | 0.25 | 19.15 | 0.191 | 0.044 | 0.0379 |
| `ab_disp_vic1.0` | 1.0 | 0.5 | 10.74 | 0.184 | 0.028 | 0.0352 |
| `ab_disp_vic4.0` | 4.0 | 0.5 | 7.81 | 0.181 | 0.079 | 0.0794 |
| `ab_disp_vic0.1` (= config A) | 0.1 | 0.5 | 7.04 | 0.226 | 0.030 | 0.0233 |

Read with §2 in mind: the rank column is meaningful, the edit columns are not yet.
On rank alone, `lambda_vic 1.0 / w_disp 0.25` is the arm to take to full budget, and
it is config B in `scripts/full_run.sh`. Note the tension the sweep exposes and that
no arm resolves: dropping the displacement term entirely gives rank 49.4 but kills
edit direction outright (0.013).

---

## Repo state

| path | what |
|---|---|
| `runs/corpus/`, `runs/episodes/` | built and frozen — reusable as-is |
| `runs/ab_*/` | the five screening arms, complete |
| `runs/ae/best.pt` | config A at ~step 12,000, partial |
| `runs/_killed_ae_step10500/` | an earlier partial of the same config, superseded |
| `runs/gates/` | **smoke-checkpoint reports only** — not results |
| `runs/train_main.log` | the 12k-step trajectory in §1 |
| `scripts/full_run.sh` | both configs + gates, sequential, allocator fix exported |
| `scripts/stop_run.ps1` | verified stop (Windows) |

## Known gaps

- **No `--resume` in `carrier/train_ae.py`.** The CLI is `--smoke --pointwise --steps
  --batch --corpus --out --device --seed --no-amp --lambda-vic --w-disp`. Every
  interruption costs the whole run; this cost 2.5 h twice on 2026-08-02. Worth adding
  before running 40k on a machine you pay for by the hour.
- `gates_m3.py` has no `--tag`, only `--out`, so two configs gated into the same
  directory would silently overwrite `m3.json`. `full_run.sh` gives each config its
  own gate directory to avoid this.

## Operational gotchas (Windows, cost real time on 2026-08-02)

- Killing a bash wrapper does **not** kill its Python child, and neither does the
  Claude Code `TaskStop`. Children must be killed by PID; verify with a process
  query afterward, never assume.
- A driver script that reacts to its worker dying will interpret a manual kill as
  "training failed" and **advance to the next job**. Kill the driver first. An early
  version of the stop script got this backwards and started a run nobody wanted.
- Sentinel files are a trap here: a dying script's completion marker is byte-identical
  to a real one. `full_run.sh` uses a single process and no sentinels.
