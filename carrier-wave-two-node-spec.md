# Carrier-Wave Two-Node Test — Clean-Sheet Spec (v1)

**Project codename:** `carrier`
**Status:** Draft for first implementation pass
**Prepared for:** a coding agent implementing from scratch. No code is reused from `code_jepa` v2; v2 is referenced only as evidence for design choices.

---

## 0. Mission and research question

Build, from a clean sheet, a two-node pipeline of *code neurons* and test it on one signal-processing task: a weak, fast signal embedded in a strong, slow carrier plus noise. Each node's payload is a real DSP program drawn from a small grammar; each node is represented in the network as a latent vector `z` produced by an encoder trained on code snippets and code edits. Task-loss gradients flow through **differentiable real execution** of the programs, across the seam between the two nodes, back into both latents.

**The research question, precisely:**

> Can an encoder trained only on code snippets and code edits produce a latent space through which task gradients — arriving via real (differentiable) execution of the decoded programs — correctly coordinate TWO code neurons at once: assigning carrier-removal work to one node and signal-extraction work to the other, and tuning both, well enough to approach the theoretical SNR cap?

This is the first *composition* test. Everything in v2 was single-neuron. The novel, unsupported claim of the broader project is that many latent-coded programs can live inside one differentiable pipeline with working credit assignment. Two nodes is the minimum viable version of that claim.

**Success in one sentence:** on held-out episodes, the two-node walk recovers the fast signal with median SI-SNR within 3 dB of the per-episode oracle cap, while single-node baselines demonstrably cannot, and the division of labor between nodes emerges from the gradient signal rather than being assigned.

---

## 1. Terminology (use these words consistently in code and logs)

- **Episode** — one sampled task instance: a generated waveform (carrier + signal + noise) with known ground truth.
- **Node / code neuron** — one latent `z` plus the machinery to execute the program it currently encodes.
- **Walk** — gradient descent on the latents `(z1, z2)` with all network weights frozen, driven by the task loss on one episode.
- **Seam** — the junction where node 1's output signal becomes node 2's input signal; "gradient passing across the seam" means ∂L/∂z1 is computed through node 2's execution.
- **Literal executor** — plain NumPy code, the actual rendered program source, run for verification. Never differentiated.
- **Differentiable executor** — the same mathematical operation implemented in torch, used during the walk.
- **Oracle cap** — per-episode best achievable SI-SNR by an ideal linear filter given ground-truth knowledge (§3.4).
- **Family** — one of the 8 program types in the grammar (§4.1). **Slots** — its parameters.
- **Probe heads** — small differentiable heads on `z`: family logits and normalized param slots. During the walk these are the bridge from `z` to the executor.
- **Gate** — a numeric acceptance criterion that must pass before the next milestone starts. Gates are hard: a failed gate stops forward progress and triggers diagnosis, not a workaround.

---

## 2. Scope guards (read before writing any code)

**In scope:** synthetic signals; one task family; 8-family LTI grammar; two nodes in series; supervised recovery loss (ground truth available during the walk — we are testing gradient mechanics, not blind estimation); byte-level code autoencoder with an edit-pair objective; execution-verified reporting.

**Explicitly out of scope for this pass** (do not build, even if tempting):

- More than two nodes, branching topologies, or learned topology.
- Open-ended program synthesis, novel program structure, or grammars beyond §4.1.
- Unsupervised/blind source separation objectives (spectral kurtosis etc.) — future work.
- Time-domain IIR implementations (biquads, `lfilter`). All families are defined by parametric frequency responses executed via FFT (§4.2). This is a deliberate first-pass simplification that makes literal/differentiable parity exact by construction.
- The realizability oracle, mid-walk re-projection, trust regions, surrogate-gap `g(t)` machinery from the v2 discussion — not needed here because the walk differentiates real execution, not a behavior surrogate. (The probe heads are the one learned link in the chain; E4 measures their honesty.)
- Any tuning against the test episode set. Test episodes are generated once from a held-out seed range and never used for any decision.

---

## 3. The task: carrier-wave benchmark

### 3.1 Signal model

All signals length `N = 8192` samples at `fs = 1024 Hz` (8.0 s). Unless noted, quantities are sampled per-episode, log-uniform for frequencies and amplitudes, uniform for phases.

```
x(t) = carrier(t) + signal(t) + noise(t)

carrier(t) = A_c · sin(2π f_c t + φ_c)      A_c ∈ [5, 10],   f_c ∈ [1, 4] Hz
signal(t)  = A_s · sin(2π f_s t + φ_s)      A_s ∈ [0.1, 0.3], f_s ∈ [60, 160] Hz
noise(t)   ~ N(0, σ²) iid                   σ ∈ [0.05, 0.25]
```

Ground truth stored per episode: `signal(t)` (the recovery target), plus all sampled parameters.

Derived properties the implementation should assert at generation time:

- Carrier-to-signal power ratio `(A_c/A_s)²` spans ≈ 24–40 dB. The fast signal is far below the carrier.
- Carrier and signal bands never overlap (max f_c = 4 Hz, min f_s = 60 Hz; ≥ 15× separation).
- Input SI-SNR of the raw waveform w.r.t. `signal(t)` is strongly negative (typically −25 to −40 dB). Log it per episode.

**Episode sets:** `train-walk-dev` (200 episodes, seeds 0–199) for developing the walk protocol; `test` (200 episodes, seeds 10000–10199) generated once, used only for final numbers. The autoencoder (§5) never sees signals at all — it trains on code only.

### 3.2 Why this needs two nodes: the attenuation budget

Every family in the grammar has a **stopband floor**: its frequency-response magnitude never goes below `FLOOR = 10^(−25/20) ≈ 0.0562` (25 dB max rejection). This is a property of the *programs* (§4.2), enforced identically in literal and differentiable executors, and stated in the rendered source so it is honest code.

Consequence: a single node can suppress the carrier by at most 25 dB, leaving a residual of ≈ 0–15 dB *above* the signal power (given the 24–40 dB carrier advantage) — so one node's best possible SI-SNR is ≈ 0 dB or worse on most episodes, far under the oracle (typically 10–34 dB, §3.4). Two cascaded nodes can reject up to 50 dB, pushing the carrier residual below the noise floor. Composition is therefore *required by arithmetic*, not by convention. E1's baseline B2 verifies this empirically.

### 3.3 Recovery metric: SI-SNR

Scale-invariant SNR of pipeline output `ŷ` against ground truth `s = signal(t)`:

```
α = ⟨ŷ, s⟩ / ⟨s, s⟩
SI-SNR(ŷ, s) = 10 log10( ‖α·s‖² / ‖ŷ − α·s‖² )     [dB]
```

Discard the first and last 256 samples (filter edge transients) before computing. Implement once, unit-test against hand-computed cases, use everywhere.

### 3.4 Oracle cap

Per episode, the cap is the SI-SNR achieved by an **ideal brick-wall bandpass** of width ±2 Hz centered exactly on the true `f_s` (FFT mask, no stopband floor — the oracle is exempt from the attenuation budget), applied to the raw waveform. This is the best any linear time-invariant filter of that bandwidth can do given perfect knowledge; sanity-expect `10·log10( (A_s²/2) / (σ²·4/512) )`, which spans ≈ 10 dB (A_s=0.1, σ=0.25) to ≈ 34 dB (A_s=0.3, σ=0.05) over the episode ranges, minus edge effects.

Report all results as **gap-to-oracle**: `gap = SI-SNR_oracle − SI-SNR_achieved` (dB, smaller is better). The oracle is computed by its own module (`oracle.py`) with its own tests, and its per-episode values are frozen alongside the episode data.

---

## 4. Program space

### 4.1 Grammar: 8 families

All families are LTI filters **defined by a parametric frequency-response magnitude** `G(f; θ)` applied via FFT (multiply spectrum, inverse FFT, take real part). Phase response: zero-phase (magnitude-only masking). Every response is clamped: `G ← max(G, FLOOR)` with `FLOOR = 0.0562`, and also `G ← min(G, CEIL)` with `CEIL = 4.0` (resonator gain cap).

| # | family | slots (ranges) | response shape |
|---|--------|----------------|----------------|
| 1 | `lowpass` | `fc ∈ [2, 400] Hz`, `roll ∈ [1, 8]` | `1 / (1 + (f/fc)^(2·roll))` (Butterworth-style magnitude) |
| 2 | `highpass` | `fc ∈ [2, 400] Hz`, `roll ∈ [1, 8]` | `1 / (1 + (fc/f)^(2·roll))` |
| 3 | `bandpass` | `f0 ∈ [5, 400] Hz`, `bw ∈ [1, 100] Hz`, `roll ∈ [1, 8]` | product of highpass at `f0−bw/2` and lowpass at `f0+bw/2` |
| 4 | `bandstop` | `f0 ∈ [1, 400] Hz`, `bw ∈ [1, 100] Hz`, `roll ∈ [1, 8]` | `1 − bandpass shape` (then floor-clamped) |
| 5 | `comb_notch` | `f0 ∈ [1, 50] Hz`, `n_harm ∈ {1..6}`, `bw ∈ [0.5, 5] Hz` | product of narrow bandstops at `k·f0`, `k = 1..n_harm` |
| 6 | `gauss_smooth` | `sigma_f ∈ [5, 300] Hz` | `exp(−f² / (2·sigma_f²))` |
| 7 | `band_mask` | `f_lo ∈ [1, 400] Hz`, `f_hi ∈ [f_lo+1, 450] Hz`, `edge ∈ [0.5, 10] Hz` | smooth brick-wall: sigmoid edges of width `edge` |
| 8 | `resonator` | `f0 ∈ [5, 400] Hz`, `q ∈ [1, 60]` | peaked gain `1 + (CEIL−1)·L(f; f0, f0/q)` where `L` is a Lorentzian, normalized to peak 1 |

Notes for the implementer:

- Frequencies are stored and edited in **log2 space** internally (slot normalization §5.4) but rendered in Hz in source code.
- Deliberate near-redundancy (`lowpass` vs `gauss_smooth`; `bandpass` vs `band_mask` vs `resonator`; `highpass` vs low-`f0` `bandstop`) is a feature: it recreates the family-overlap structure that made v2's switching results interesting, and E3 will show which near-equivalent the gradient picks.
- Correct solutions to the task exist in multiple forms, e.g. node1 `highpass(fc≈20–40)` or `bandstop(f0≈f_c)` or `comb_notch(f0=f_c)`, node2 `bandpass(f0≈f_s)` or `band_mask` or `resonator`. The spec deliberately does not privilege any of them.

### 4.2 Rendering: programs are honest code

Each program renders to a short, self-contained NumPy function, e.g.:

```python
def process(x, fs=1024.0):
    # family: bandpass  f0=95.42  bw=18.30  roll=4
    import numpy as np
    FLOOR, CEIL = 0.0562, 4.0
    n = x.shape[-1]
    f = np.fft.rfftfreq(n, d=1.0/fs)
    hp = 1.0 / (1.0 + ((95.42 - 18.30/2) / np.maximum(f, 1e-9))**(2*4))
    lp = 1.0 / (1.0 + (f / (95.42 + 18.30/2))**(2*4))
    G = np.clip(hp * lp, FLOOR, CEIL)
    return np.fft.irfft(np.fft.rfft(x) * G, n=n)
```

- Parameter values are printed with fixed precision (`%.4g`). The **tokenizer sees real source text** — this keeps the "encoder trained on code snippets" claim honest.
- `render(family, θ) -> str` and `parse(src) -> (family, θ)` must round-trip exactly at the printed precision. Unit-test this on 10k random programs.
- The **literal executor** is `exec()` of this source in a scrubbed namespace, called on real arrays. It is the ground truth of what a program does; every reported result is scored on literal execution, never on the differentiable executor.

### 4.3 Differentiable executor

`diffexec(family_id, slots_physical, x_torch) -> y_torch`: identical math to §4.2 in torch (rfft/irfft, same clamps, float64). Because both executors implement the same closed-form response, **parity is exact up to float tolerance** — gate M3-G1 requires max abs output difference < 1e-6 relative on 1k random (program, signal) pairs, and a finite-difference check on ∂L/∂slots (rel. error < 1e-3 away from clamp boundaries).

The clamps create zero-gradient plateaus (min/max). In the differentiable executor only, use soft clamps: `G_d = FLOOR + softplus(G − FLOOR, β=50)`, composed with the analogous soft ceiling at `CEIL`. Keep the *literal* executor hard-clamped. The parity gate tolerance applies away from the clamp region; the near-clamp discrepancy is bounded by the softness scale `1/β` — document it, don't fight it.

---

## 5. The code+edit autoencoder (the heart of this build)

This is where the majority of implementation care goes. The two-node test can only be as good as this latent space. The autoencoder never sees a waveform: it is trained purely on program source text and edit pairs, and the whole experiment then asks whether that code-trained geometry can carry task gradients.

### 5.1 Corpus

- **Programs:** 150k sampled uniformly over families, slots log-uniform (frequencies) / uniform (others), rendered per §4.2. Dedup at printed precision. Split 140k train / 5k val / 5k held-out (held-out used only by gates).
- **Edit pairs:** 450k triples `(A, e, B)` where `B = apply_edit(A, e)`:
  - `param_nudge` (60%): one slot changed by a signed step `δ` sampled log-uniform in ±[1%, 30%] of the slot's normalized range.
  - `param_set` (20%): one slot set to a fresh random value.
  - `family_switch` (20%): family changed to a uniformly random other family; **semantically shared slots carry over** (any center-frequency-like slot maps to the new family's center-frequency-like slot: `fc`/`f0`/`sigma_f`/midpoint of `band_mask`; bandwidth-like maps to bandwidth-like; unmatched slots sampled fresh). The carry-over table is explicit in `grammar.py` — this is what makes cross-family geometry learnable, and it mirrors the v2 finding that center frequency carried across switches at 0.967.
- **Edit encoding `e`:** concat of [edit-type one-hot (3), family-target one-hot (8, zeros unless switch), slot one-hot (max 3, zeros unless param edit), signed normalized magnitude (1)] → 15-dim vector.

### 5.2 Tokenizer

Byte-level, `VOCAB = 259` (256 bytes + PAD + BOS + reserved), `max_len = 320`. Assert no rendered program exceeds `max_len − 1`; fail generation loudly if one does.

### 5.3 Architecture

| module | shape | notes |
|--------|-------|-------|
| Encoder `E` | 6-layer transformer, d=256, 4 heads, mean-pool → LayerNorm → linear → `z ∈ R^64` | the product of this project |
| EMA target encoder `E_ema` | same, weights = EMA(E), τ: 0.996 → 0.9999 cosine | JEPA target; never receives gradients |
| Edit predictor `P` | MLP: `[z (64) ‖ e (15)] → 256 → 256 → 64`, GELU, residual from `z` | predicts `ẑ_B`; residual init biases toward "small edits move z slightly" |
| Probe heads `p` | `z → 128 → (8 family logits ‖ 12 sigmoid slots)` | 12 = 4 slot positions × padding; per-family slot mapping table fixed in `grammar.py`. **These heads are load-bearing at walk time** (§6), not diagnostics — treat their accuracy gates as first-class. |
| Text decoder `D` | 4-layer conditional byte LM, d=256, z as 4 soft-prefix tokens, denoising-trained | same design as v2's `TextDecoder`, reimplemented clean |

Slot normalization: every slot maps to [0,1] via its range from §4.1 (log2 for frequencies, linear otherwise). All probe/edit losses operate in normalized space.

### 5.4 Training objectives

Total: `L = L_rec + L_probe + λ_edit·L_edit + λ_vic·L_vic` with `λ_edit = 1.0`, `λ_vic = 0.1` initially.

- **`L_rec` (denoising reconstruction):** decoder CE (mask: real bytes + first PAD as EOS) on `D(z + ε)` → source, `ε ~ N(0, σ_lat²·I)`. `σ_lat` is calibrated, not guessed: after a 2k-step warmup, set `σ_lat = 0.5 × median nearest-neighbor distance` among train embeddings, recompute every 5k steps. Decoder trains on stop-gradiented `z` (decoder never shapes the encoder — v2's choice, kept).
- **`L_probe`:** family CE + masked MSE on normalized slots, on clean `z` **and** on `z + ε` (the walk will query probes off-manifold; train them in the tube).
- **`L_edit` (the JEPA-over-edits objective):** `1 − cos(P(z_A, e), sg[E_ema(src_B)])`. This is the carrier of directional structure: it supervises how latents *move* under edits, i.e. it is training data for the geometry the walk will traverse.
- **`L_vic` (anti-collapse):** VICReg variance term (hinge at std 1.0 per dim) + covariance term on batch of `z`. Required because `L_edit` alone admits collapse-flavored shortcuts.

Optimizer AdamW, lr 3e-4, cosine to 3e-5, batch 256 programs + 256 edit pairs, 40k steps, grad clip 1.0. Single GPU; must also run on CPU at reduced batch for smoke tests.

### 5.5 Autoencoder gates (M2) — all must pass on held-out programs

| gate | metric | threshold |
|------|--------|-----------|
| M2-G1 decode validity | `D(E(x))` greedy output parses & executes | ≥ 0.98 |
| M2-G2 round-trip semantics | parsed (family, slots) of decoded == original (slots within 1% normalized) | ≥ 0.95 |
| M2-G3 probe family accuracy | argmax family on clean z | ≥ 0.995 |
| M2-G4 probe slot fidelity | per-slot R² on clean z / on z+ε | ≥ 0.99 / ≥ 0.97 |
| M2-G5 edit prediction | `P(z_A, e)` retrieves `E(B)` top-1 from 1024 candidates | ≥ 0.90 |
| M2-G6 edit direction | cos(`P(z_A,e) − z_A`, `E(B) − z_A`) mean | ≥ 0.80 |
| M2-G7 no collapse | effective rank of held-out z (participation ratio) | ≥ 24 (of 64) |
| M2-G8 edit sensitivity | median ‖E(B) − E(A)‖ / median inter-program dist for nudge edits | ∈ [0.05, 0.8] |
| M2-G9 tube / chords | decode validity along 200 cross-family linear chords, 9 interior points each | ≥ 0.90 |
| M2-G10 slot-direction alignment | for single-slot nudges: cos(ΔE, direction that changes that slot per probe Jacobian) mean | ≥ 0.5 |

If M2-G5/G6 pass but G10 fails, the space knows *where* edits land but its local axes are tangled — expect walk trouble; diagnose before proceeding. If G7 or G8 fail, tune `λ_vic` / `λ_edit` before anything else.

---

## 6. The seam: differentiable execution and the walk

### 6.1 The gradient path (the design's center — implement exactly this)

The chosen seam mechanism is **differentiable real execution with probe-head coupling**:

```
loss L = −SI-SNR(ŷ, s_true)                        (torch, on the walk episode)
ŷ   = diffexec(fam2, slots2, m)                     node 2, real math
m   = diffexec(fam1, slots1, x)                     node 1, real math
fam_i   = argmax(family_logits(p(z_i)))             HARD — no gradient
slots_i = denormalize(slot_head(p(z_i))[fam_i])     SOFT — gradient path to z_i
```

Both `∂L/∂z2` and `∂L/∂z1` exist because execution is differentiable w.r.t. its slot parameters *and* its input signal; node 1's gradient arrives *through node 2's execution* — that is the seam crossing under test.

Two facts to be explicit about in code comments and the writeup:

1. **Parameters walk; families flip.** The task gradient reaches `z` only through the slot heads. Family identity changes only when the walking `z` crosses a family-logit decision boundary (checked every step — argmax is free). Whether code-trained geometry entangles slots and family richly enough for slot-gradients to carry `z` across family boundaries is a *finding*, not an assumption — v2's evidence (embedding convergence driving switches at z = 10.2) says it can happen; E1/E5 measure whether it happens here.
2. **The probe heads are the one learned link in the chain.** Everything else in the gradient path is exact DSP math. If the walk misbehaves, the first suspects are M2-G4/G10.

### 6.2 Soft-family warmup (primary protocol includes it; E5 ablates it)

For walk steps `t < T_w = 60`: execute a **mixture** `Σ_k softmax(family_logits/τ_t)_k · diffexec(k, slots_k, ·)` per node, with `τ` annealed 2.0 → 0.1 cosine; slots for every family read from the slot head's per-family mapping. At `t = T_w`, harden to argmax and continue. This gives family logits a gradient during warmup (a deliberately contained DARTS-style phase), then returns to the hard regime where the v2-style "islands" story holds. Cost: 8× executor calls per node during warmup only — cheap (FFT filtering).

### 6.3 Walk protocol

- Init: `z_i = E(render(neutral))` where neutral = `gauss_smooth(sigma_f=150)` for both nodes (a near-transparent program; no information about the answer). E5 also runs random-program inits.
- Optimizer: Adam on `(z1, z2)`, lr 3e-2, 400 steps max, cosine decay after step 200.
- Every step: log per-node family argmax, denormalized slots, ‖∂L/∂z_i‖, loss.
- Every 20 steps and at the end: **verification decode** — `D(z_i)` greedy → source → parse → literal-execute the two-node cascade on the episode → SI-SNR. The *reported* metric is always this literal-execution number at the best verification step (early-stop on it, patience 5 checks).
- Guard rail: if ‖z_i − z_init‖ > 6 × median inter-program distance, stop and mark the walk `diverged` (off-manifold escape; should be rare — report the rate).

### 6.4 Failure taxonomy (log one label per walk)

`converged_ok` (gap ≤ 3 dB) · `converged_partial` (3–10 dB) · `stalled` (>10 dB, no family flip after warmup when one was needed) · `wrong_division` (both nodes same role) · `decode_invalid` (verification decode failed) · `diverged` (§6.3). "Needed a flip" is decidable post-hoc from the final family pair vs the set of role-correct pairs (§4.1 notes).

---

## 7. Harness and baselines

### 7.1 Episode loop

`run_episode(episode, protocol) -> WalkRecord` — pure function of (episode data, frozen models, protocol config, seed). `WalkRecord` is a dataclass serialized to JSONL: episode params, per-step trace (downsampled ×5), verification decodes with literal SI-SNR, final label, wall-time.

### 7.2 Baselines (all scored by literal execution, same episodes)

| id | baseline | question it answers |
|----|----------|---------------------|
| B0 | raw input SI-SNR | how hard is the task |
| B1 | oracle cap (§3.4) | ceiling |
| B2 | **single node**, same walk protocol | is composition really required (expect ≈ 0 dB ceiling per §3.2) |
| B3 | **enumeration + direct param descent**: all 64 family pairs, Adam directly on physical slot params through diffexec (no encoder, no latents), best pair kept | does the latent machinery earn its existence at n=8? (expect B3 to win or tie — B3 ≈ the brute-force skeptic; the honest comparison is quality gap AND compute, and the paper's scaling argument starts here) |
| B4 | fixed correct families (`bandstop` + `bandpass` at true frequencies known), slots-only walk through latents | mechanism ceiling: how good is the latent walk when routing is given |
| B5 | two-node walk with **pointwise-trained autoencoder** (λ_edit = 0, same budget) | does the edit-pair objective matter (this is the JEPA ablation, promoted to a baseline) |

B5 requires training a second autoencoder; budget for it from the start.

---

## 8. Experiments and falsification

All numbers on the 200 held-out test episodes, 3 walk seeds per episode (report per-episode best and per-episode median separately), bootstrap 95% CIs.

- **E1 — Headline:** two-node walk vs B0–B4. Success gates: median gap ≤ 3 dB; ≥ 80% episodes gap ≤ 6 dB; B2 median gap ≥ 10 dB worse than E1 (composition mattered); `diverged` + `decode_invalid` ≤ 5%.
- **E2 — Division of labor:** joint distribution of final (fam1, fam2); fraction with node1 ∈ carrier-removal roles and node2 ∈ band-select roles (role sets defined in §4.1 notes, frozen before running); order-swap test (does the seam learn the reverse assignment if initialized adversarially — init node1 at `bandpass(f0=110)`).
- **E3 — Flip dynamics:** for episodes whose neutral init requires family flips (all of them, by design): when do flips happen (warmup vs hard phase), per-node flip counts, spurious-flip rate after settling. This is the two-node analogue of v2's switch batteries.
- **E4 — Probe honesty under walk conditions:** along real walk trajectories, compare probe-slot readings vs slots parsed from verification decodes (agreement curve vs step), and probe-slot gradient direction vs finite-difference of literal execution (cosine, sampled at 10 points per walk). This bounds the damage the one learned link can do.
- **E5 — Ablations (walk-dev episodes, not test):** soft-warmup on/off × init (neutral/random) × lr {1e-2, 3e-2, 1e-1}; pick the protocol on walk-dev, freeze it, then run E1 on test. B5 (edit-objective ablation) is scored with the same frozen protocol.

**Falsification — write these in the final report, answered plainly:**

1. If E1 fails its gates while B4 passes ≤ 3 dB: routing across the seam is the broken part, not slot tuning — the core claim fails in its distinctive part.
2. If B4 itself fails: the latent→slot gradient path is broken; the claim fails before composition even gets tested.
3. If B5 ≈ E1 (within CI): the edit-pair objective bought nothing here; the "carrier wave needs edit-trained geometry" story is unsupported *at this scale* (still consistent with it mattering at larger grammars — say so, don't overclaim either direction).
4. If B3 beats E1 badly at similar compute: expected at n=8 and not fatal, but quantify the gap — it is the cost the scaling thesis must eventually pay back.
5. If E2 shows division of labor ≤ chance: gradients cross the seam numerically but carry no routing information; the composition claim fails even if headline SNR is rescued by warmup mixtures.


---

## 9. Milestones and gates

Work strictly in order. A milestone is done when its gates pass and its artifacts exist. Do not start the next milestone with a failed gate outstanding.

**M0 — Scaffold, signals, oracle** (~half day)
Build: repo layout (§10), `signals.py`, `metrics.py` (SI-SNR), `oracle.py`, episode generation + freezing.
Gates: M0-G1 SI-SNR unit tests pass (incl. scale invariance and known-answer cases). M0-G2 oracle median SI-SNR on 200 walk-dev episodes ∈ [12, 32] dB and beats a naive `bandpass(f0=f_s, bw=20)` literal program by ≥ 3 dB median. M0-G3 raw-input SI-SNR median ≤ −20 dB.
Artifacts: frozen episode files + oracle values, one plot: spectrum of a sample episode with carrier/signal/noise annotated.

**M1 — Grammar, rendering, executors, corpus** (~1 day)
Build: `grammar.py` (families, slot tables, carry-over map), `render.py`/`parse`, `exec_literal.py`, `exec_diff.py`, corpus + edit-pair generation, `tokenizer.py`.
Gates: M1-G1 render/parse round-trip exact on 10k programs. M1-G2 executor parity < 1e-6 rel. on 1k pairs; finite-diff slot-gradient check rel. err < 1e-3. M1-G3 no rendered program exceeds max_len; corpus family/slot histograms uniform to inspection (save the plot). M1-G4 attenuation-budget arithmetic check: best single literal program found by grid search on 20 episodes has median SI-SNR ≤ 5 dB while best two-program cascade ≥ oracle − 6 dB (this validates §3.2 before any learning exists — if it fails, adjust FLOOR or amplitude ranges and re-freeze episodes BEFORE training anything).
Artifacts: corpus stats page, parity report.

**M2 — Autoencoder** (~2–3 days incl. training)
Build: models (§5.3), training loop, gate evaluation suite `gates_ae.py`, checkpointing (keep best-by-G5 and final).
Gates: M2-G1..G10 (§5.5).
Artifacts: training curves, gate report table, 2D UMAP of held-out z colored by family (diagnostic only, no gate), 10 sample chord decodes printed.
Also train here: the B5 pointwise autoencoder (identical budget, λ_edit=0) and run the same gate suite on it (expect G5/G6/G10 to fail or degrade — that asymmetry is itself evidence).

**M3 — Walk machinery** (~1 day)
Build: `walk.py` (§6), `episode_loop.py`, baselines B2–B4.
Gates: M3-G1 single-node sanity: on 20 synthetic "easy" episodes (carrier removed, signal+noise only), a one-node walk from neutral init reaches gap ≤ 3 dB on ≥ 80% (tests the z→slots→execution path in isolation). M3-G2 B4 (fixed families) on 20 walk-dev episodes: median gap ≤ 3 dB — if this fails, stop; the latent slot-tuning path is broken and composition cannot be tested (falsification #2). M3-G3 walk determinism: same seed → identical WalkRecord.
Artifacts: 5 fully-plotted walk traces (loss, families, slots, gradient norms vs step).

**M4 — Experiments** (~1–2 days)
Run: E5 protocol selection on walk-dev → freeze → E1–E4 + all baselines on test episodes.
Gates: none (this is measurement; the gates are E1's success criteria, which may legitimately fail — that is a result, not a bug).
Artifacts: `report.md` with every table/figure listed in §8, every falsification question answered with numbers, and the failure-taxonomy census.

**M5 (optional, only if M4 done) — Polish**
Text-decoder reporting improvements, additional seeds, writing support. Never touch frozen test episodes or protocol.

Total estimate: ~1 week of agent-days. If any milestone balloons past 2× its estimate, stop and report rather than compressing gates.

---

## 10. Repository layout and interfaces

```
carrier/
  config.py            # ALL constants from this spec, one frozen dataclass per section:
                       #   SignalCfg, GrammarCfg, AECfg, WalkCfg, ExpCfg. No magic numbers elsewhere.
  signals.py           # make_episode(seed) -> Episode
  metrics.py           # si_snr(y, s, trim=256) -> float
  oracle.py            # oracle_cap(episode) -> float  (+ frozen cache)
  grammar.py           # FAMILIES table, slot ranges/normalization, carry-over map, sample_program(),
                       #   apply_edit(prog, edit) -> prog
  render.py            # render(prog) -> str ; parse(src) -> prog   (exact round-trip)
  exec_literal.py      # run_literal(src, x: np.ndarray) -> np.ndarray   (scrubbed exec namespace)
  exec_diff.py         # run_diff(family_id, slots_phys, x: Tensor) -> Tensor  (soft clamps)
  tokenizer.py         # encode(str) -> ids ; decode(ids) -> str
  models/
    encoder.py         # Encoder, EMATarget
    predictor.py       # EditPredictor
    probes.py          # ProbeHeads (family logits + slot head, per-family slot mapping)
    decoder.py         # TextDecoder + denoising loss (v2 design, clean reimplementation)
  train_ae.py          # full objective (§5.4); --pointwise flag for B5 twin
  gates_ae.py          # M2 gate suite -> gate_report.json + .md
  walk.py              # walk(z_inits, episode, protocol) -> WalkRecord
  episode_loop.py      # run over episode sets, baselines B2/B4/B5 variants
  baselines.py         # B3 enumeration+descent (no latents)
  experiments/
    e1_headline.py  e2_division.py  e3_flips.py  e4_probe_honesty.py  e5_protocol.py
  report.py            # assembles report.md from experiment JSONL outputs
  tests/               # unit tests per module; every gate is also a pytest
  runs/                # checkpoints, JSONL, figures (gitignored)
```

Interface rules: `Episode`, `Program`, `Edit`, `WalkRecord` are frozen dataclasses defined once in `config.py`/`grammar.py` and passed around whole — no dict-shaped data crossing module boundaries. Every module runnable as `python -m carrier.<module> --smoke` completing < 60 s on CPU.

---

## 11. Hyperparameter summary (defaults; change only with a logged reason)

| group | values |
|-------|--------|
| Signal | N=8192, fs=1024 Hz; ranges §3.1; trim=256 |
| Grammar | 8 families §4.1; FLOOR=0.0562 (−25 dB); CEIL=4.0 |
| Corpus | 150k programs (140/5/5 split); 450k edits (60/20/20% nudge/set/switch) |
| Tokenizer | byte-level, VOCAB=259, max_len=320 |
| Encoder | 6L, d=256, 4h, d_z=64 |
| Decoder | 4L, d=256, n_prefix=4, denoising σ_lat = 0.5×median-NN-dist (recalibrated /5k steps) |
| Predictor | MLP 256×2, residual; EMA τ 0.996→0.9999 |
| AE training | AdamW 3e-4→3e-5 cosine, batch 256+256, 40k steps, clip 1.0; λ_edit=1.0, λ_vic=0.1 |
| Walk | Adam on z, lr 3e-2 (E5 sweeps), 400 steps, T_w=60 warmup, τ 2.0→0.1; verify every 20; patience 5 |
| Experiments | 200 test episodes × 3 seeds; bootstrap 95% CI (10k resamples) |

---

## 12. Working guidance for the coding agent

**Order of trust when things disagree:** literal execution > differentiable execution > probe heads > text decoder > any plot. Metrics reported to the user always come from literal execution of decoded source.

**Build small first.** Every training/experiment script needs a `--smoke` mode (1% scale, CPU, minutes) and CI-style test invocation. Never debug at full scale.

**Determinism.** Single global seed per run threaded explicitly (no bare `np.random` calls); torch deterministic algorithms on; walk records must be bit-reproducible (M3-G3).

**Gates are stop signs.** A failed gate means diagnose-and-fix or report-and-stop — never widen a threshold to pass. If a threshold seems genuinely miscalibrated, say so in the run log with evidence and propose the change; do not silently apply it.

**Do not tune on test.** Test episodes (seeds 10000–10199) are touched exactly once, by the frozen protocol, in M4. All iteration happens on walk-dev.

**Known traps, pre-answered:**
- rfft length conventions: always pass `n=` to `irfft`; test odd/even lengths.
- SI-SNR without trimming rewards edge artifacts; the trim is part of the metric's definition here.
- The resonator's normalized-Lorentzian peak needs an epsilon guard at `q → 60`, `f0` near range edges.
- `comb_notch` harmonics above Nyquist: clip harmonic count silently in the response math but render the requested `n_harm` (the response formula, not the source text, handles it — keep render/parse honest).
- Probe slot head must output *per-family* slots (12-dim padded), selected by family index — a shared 3-slot head across families tangles gradients and will fail M2-G10.
- During soft-family warmup, denormalize each family's slots with that family's own ranges — a shared denormalization is a silent unit bug.
- Byte decode with `errors="strict"` in all evaluation paths (validity must fail loudly); `errors="replace"` only in debug printing.

**Reporting.** `report.md` is the deliverable of the whole pass. Every claim in it must be traceable to a JSONL artifact by filename. End it with the five falsification questions from §8, answered in one paragraph each, numbers first.

---

## 13. One-paragraph relationship to prior work (for the eventual writeup; not needed to build)

The walk optimizes latents, not weights — the input-space gradient-descent family (adversarial examples, GAN latent walks, molecule latent optimization). The denoising decoder-as-projection and hard-family/soft-slot split extend the v2 single-neuron design. The edit-pair objective is a JEPA-style predictive objective with edits playing the role of time. What is not in the literature, and what this experiment exists to test, is credit assignment across a seam between two latent-coded programs under differentiable real execution: composition. E1/E2 are the first evidence for or against it.
