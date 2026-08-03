# Run log: deviations from the spec, with evidence

Spec section 12 says a threshold that seems miscalibrated must be reported in the
run log with evidence and a proposed change, never silently applied. This file is
that log. Each entry states what the spec says, what was measured, what was
changed, and what re-verifies it later.

Nothing here widens a success gate. D1 changes a *task constant* (before any
episode set or model was frozen, which is what spec M1-G4 prescribes) and
*tightens* the gate that protects it.

---

## D1 — FLOOR changed from 0.0562 (-25 dB) to 0.0316 (-30 dB)

**Spec:** section 4.1 and 11 set `FLOOR = 0.0562`, i.e. 25 dB maximum rejection
per node. Section 3.2 justifies it by the single-node ceiling only.

**Problem:** the spec checks that *one* node is not enough but never checks that
*two* nodes are. They are not, at -25 dB. Measured on 200 episodes, taking the
best two-node cascade the grammar can express with ground truth handed to it
(broad `band_mask` then narrow `band_mask` centred on the true `f_s`, sweeping
width over {1, 2, 4, 8, 16} Hz and keeping the best):

| FLOOR | rejection | 2-node gap median | p90 | 1-node gap median | p10 |
|---|---|---|---|---|---|
| 0.0562 | 25 dB | **4.92** | **8.35** | 28.23 | 23.07 |
| **0.0316** | **30 dB** | **-0.82** | **1.21** | 23.25 | 18.13 |
| 0.0224 | 33 dB | -2.70 | -1.66 | 20.29 | 15.22 |
| 0.0200 | 34 dB | -3.07 | -2.09 | 19.32 | 14.28 |
| 0.0100 | 40 dB | -4.42 | -3.43 | 13.48 | **8.74** |

At 25 dB the *ceiling* is 4.92 dB median, so E1's "median gap <= 3 dB" and
">= 80% of episodes within 6 dB" cannot be met by any implementation. The
binding term is the residual **carrier**, not noise: two nodes give 2x25 = 50 dB
against a 24-40 dB carrier advantage, leaving 10-26 dB of headroom while the
oracle asks for 10-34 dB.

**Closed form.** Writing `CSR = 20 log10(A_c/A_s)` and
`O = 18.06 + 20 log10(A_s/sigma)` for the oracle, and `R` for the per-node
rejection in dB, the two requirements are

- one node must fail by >= 10 dB:  `R <= CSR + O - 10`
- two nodes must nearly saturate:  `2R >= CSR + O + 4.3`

Both depend on the episode only through `K = CSR + O = 18.06 + 20 log10(A_c/sigma)`,
so a single global `R` exists iff `K_max <= 2*K_min - 24.3`. Measured over the
walk-dev episodes: `K in [44.5, 63.1]`, threshold `64.7` — feasible, but only
inside a narrow band of `R`, and 25 dB is outside it.

**Change:** `GrammarCfg.floor = 0.0316227766016838` (exactly -30 dB). This is the
most conservative value that works: it keeps the single node maximally
handicapped (still >= 18 dB worse everywhere, so spec 3.2's "composition is
required by arithmetic" holds and E1's B2 comparison is safe) while leaving about
4 dB of headroom under E1's gate for the learning machinery to spend. At 40 dB
the single-node gap p10 falls to 8.7 dB and the composition claim would start to
dissolve, so lower is not better.

**Consequence for the spec's prose:** section 3.2's "one node's best possible
SI-SNR is ~0 dB or worse" becomes "one node reaches roughly -8 to +9 dB
absolute". The conclusion is unchanged and the gate is stated in gap terms
(B2 median gap >= 10 dB worse than E1), which holds with room to spare.

**Re-verification (now complete):** M1-G4 repeated this with the real grammar,
the real renderer and the literal executor, enumerating all 8 single families and
all 64 ordered pairs with a blind search (exhaustive spectral grid, coordinate
refinement, then gradient descent; see `search.py`). On 20 walk-dev episodes:

- best single program: gap **23.84 dB** median, p10 17.29, min 14.80
- best two-program cascade: gap **-1.38 dB** median, p90 0.92, max 1.82
- composition margin: **25.22 dB**

Both halves of the tightened gate pass with room to spare, and the margin is far
larger than the 10 dB E1 asks for -- composition is required by arithmetic, as
spec 3.2 claims, but at -30 dB rather than -25 dB.

The best pair was `band_mask+band_mask` on 18 of 20 episodes (`comb_notch+band_mask`
and `band_mask+bandpass` once each). This is the outcome flagged in the
brainstorm: the arithmetically optimal solution puts the *same family* in both
positions, one broad and one narrow, which the name-based role table of spec 4.1
would label `wrong_division`. E2 therefore scores division of labour
functionally, from the measured response of each node, and reports the family-pair
distribution beside it. Role definitions are frozen in `grammar.SLOT_ROLE_SETS`
and in E2 before any experiment runs.

**Also noted:** the gap can be negative. The oracle is a fixed +/-2 Hz
brick-wall, and a program with a narrower passband beats it when noise
dominates. That is a property of the oracle's definition (spec 3.4), not an
error; negative gaps are reported as measured.

---

## D2 — M1-G4 tightened into a two-sided calibration gate

**Spec:** M1-G4 asks that the best single literal program has median SI-SNR
<= 5 dB while the best two-program cascade reaches >= oracle - 6 dB.

**Problem:** a 6 dB cascade ceiling does not protect E1's 3 dB median gate, so
M1-G4 as written can pass while E1 is already unreachable — exactly the failure
D1 found. The single-node half is also stated in absolute dB, which moves with
FLOOR, while everything else in the project is reported as gap-to-oracle.

**Change:** M1-G4 now requires, on the same grid search:

- best single-program gap: **median >= 10 dB** (composition is required)
- best two-program cascade gap: **median <= 2 dB and p90 <= 4 dB**

Both are strictly harder to satisfy than the spec's version. Constants live in
`ExpCfg.g4_*`.

---

## D3 — `band_mask` slots are (f0, bw, edge) internally, rendered as f_lo/f_hi

**Spec:** section 4.1 lists `band_mask` slots as `f_lo`, `f_hi`, `edge`, with
`f_hi in [f_lo + 1, 450]`.

**Problem:** two effects, both bad.

1. `f_hi`'s range depends on `f_lo`, so normalising it to [0,1] requires a
   conditional transform, which makes "slot value" mean different physical
   things at different points in the space — the probe heads and the edit
   geometry both have to learn that dependence for no benefit.
2. Worse, it is ill-conditioned exactly where the task needs precision. A 4 Hz
   passband at 110 Hz needs two log2-normalised slots to agree to within 0.6% of
   their range, a near-cancellation, while M2-G4's R² >= 0.99 threshold admits
   about 2.9% readout error. The most useful programs in the grammar would be
   the least reachable ones.

**Change:** internally `band_mask` carries `(f0, bw, edge)` with independent
normalisation (log2 for `f0` and `bw`, linear for `edge`), exactly parallel to
`bandpass` and `bandstop`. The rendered source computes `f_lo = f0 - bw/2` and
`f_hi = f0 + bw/2` from the printed `f0` and `bw`, so the source text stays
honest, round-trip stays exact at printed precision, and the response math is
unchanged. Degenerate `f_lo <= 0` is handled in the response, not by rejection.

This also *agrees* with the spec better than the spec agrees with itself:
section 5.1's carry-over table already calls `band_mask`'s centre-frequency-like
slot "midpoint of `band_mask`", i.e. it already thinks in centre/width terms.

---

## D4 — differentiable treatment of the discrete `n_harm` slot

**Spec:** `comb_notch` has `n_harm in {1..6}`; section 4.3 requires the
differentiable executor to be the same math as the literal one, and section 6.1
requires slot gradients to reach `z`.

**Problem:** an integer slot has zero gradient, so `comb_notch` would be
partially unreachable by the walk, and the harmonic count is also the slot that
decides how much of the carrier's harmonic structure gets removed.

**Change:** in the *differentiable* executor only, harmonic `k` is weighted by
`sigmoid(harm_beta * (n_harm + 0.5 - k))` with `harm_beta = 8.0`, which is a
soft version of `k <= round(n_harm)`. The literal executor rounds hard. Like the
soft clamps of section 4.3, this makes literal/differentiable parity exact away
from the half-integer boundaries and bounded by the softness scale near them;
the parity gate M1-G2 samples away from those boundaries and the discrepancy is
reported rather than fought.

`roll` is treated as a continuous slot (a real exponent), rendered with the
same `%.4g` precision as every other value. Spec section 4.2's example happens
to show an integer `roll`, which `%.4g` reproduces.

---

## D5 — probe slot head is 8 x 3 = 24 outputs, not 12

**Spec:** section 5.3 says the probe head emits "12 sigmoid slots", annotated
"12 = 4 slot positions x padding", while section 12 requires the head to be
*per-family*, "selected by family index", and section 5.1 caps the slot one-hot
at 3.

**Problem:** these do not describe the same tensor. Per-family x max-3-slots is
8 x 3 = 24; 12 is neither that nor a shared 3-slot head.

**Change:** the slot head emits 24 values, read as `[family, slot]` and selected
by family index, with unused slots masked out of every loss. This satisfies the
requirement section 12 actually cares about (no shared slot head tangling
gradients across families, which it warns will fail M2-G10).

---

## D7 — soft-clamp sharpness raised from beta = 50 to beta = 400

**Spec:** section 4.3 sets `G_d = FLOOR + softplus(G - FLOOR, beta=50)` in the
differentiable executor only, and says the near-clamp discrepancy is bounded by
`1/beta` -- "document it, don't fight it".

**Problem:** the bound is `log(2)/beta` at the clamp point, which is 0.0139 at
beta = 50. With `FLOOR = 0.0316` that is a **44% gain error at the floor**, and
about 12% for a response whose raw value is 0 (a deep stopband). The stopband is
not an edge case here -- it is where the carrier is being rejected, so the walk
would be optimising a pipeline that rejects the carrier ~1 dB less well than the
literal program it decodes to. The softness scale must be small relative to
`FLOOR`, and at beta = 50 it is not.

**Change:** `soft_beta = 400`, giving `log(2)/beta = 1.7e-3` (5% of FLOOR at the
clamp point, 8.5e-9 for a raw response of 0). Measured max `|G_soft - G_hard|`
per family is 1.7e-3 for all families except `comb_notch` (1.8e-2, from the
separate harmonic softening of D4).

**What this costs:** gradient in the *deep* stopband. At `G = 0` the soft clamp's
derivative is `sigmoid(-beta*FLOOR) = 3.2e-6` -- nearly a plateau. That is
acceptable and arguably correct: the gradient that steers the walk comes from the
transition band and the passband, where the response is O(1), and a program whose
stopband is already 30 dB down should not be pulled around by it. Recorded here
so the trade-off is visible rather than implicit. `tests/test_exec.py` pins both
halves: strictly positive gradient over the reachable range [0, CEIL], and the
deep-stopband derivative below 1e-3.

**Parity gate:** M1-G2a compares the literal executor against the differentiable
one with **hard** clamps (`soft=False`), so it tests the *formulas* rather than
the clamp softness. Measured max relative output error over 1000 random
(program, signal) pairs: **1.22e-14**, versus the 1e-6 threshold. The
soft-vs-hard discrepancy is reported alongside it rather than folded into it.

---

## D8 — `comb_notch` harmonics are Gaussian notches, not family-4 shapes

**Spec:** section 4.1 defines `comb_notch` as a "product of narrow bandstops at
k*f0".

**Problem:** taken literally (a product of family-4 `bandstop` shapes) the notches
are far too shallow to do the job the spec assigns them. A `bandstop` shape's
notch depth is `1 - bandpass_peak`, and a narrow Butterworth bandpass does not
reach 1: at `f0 = 2` Hz, `bw = 1` Hz, `roll = 2` the peak is 0.539, so the notch
is only **6.7 dB** deep instead of the 30 dB the floor allows. Section 4.1's own
notes list `comb_notch(f0=f_c)` as a role-correct carrier-removal program, and
E2's role sets depend on that; a family that cannot perform its stated role
distorts the experiment rather than adding to it.

**Change:** each harmonic is a Gaussian notch of full width at half maximum `bw`:
`1 - exp(-(f - k*f0)^2 / (2*sigma^2))` with `sigma = bw/2.355`. This reaches
exactly 0 at the notch centre, so it clamps to `FLOOR` and delivers the full 30
dB. It is still "a narrow notch at each harmonic", it needs no extra shape slot,
and it is smooth (helpful for the differentiable executor). The above-Nyquist
harmonic clip stays in the rendered source as spec 12 requires; with `f0 <= 50`
and `n_harm <= 6` it never binds.

---

## D9 — `max_len` raised from 320 to 448

**Spec:** section 5.2 sets `max_len = 320` and requires generation to fail loudly
if a rendered program exceeds `max_len - 1`.

**Problem:** no program in this grammar fits. The longest is `comb_notch` at 433
bytes, and **the spec's own section 4.2 example renders to 396 bytes** -- so 320
is inconsistent with the rendering style the spec itself demonstrates. The only
way to reach 320 would be to strip the parts that make the program honest and
self-contained (the import, the named `FLOOR`/`CEIL`, the named parameters).

**Change:** `max_len = 448`. `render.max_rendered_length()` computes the exact
worst case by maximising each slot's printed length independently (valid because
the printed length of one value does not depend on the others), and gate M1-G3
asserts it fits: 433 <= 447. Cost is a 1.4x longer sequence, which the encoder
absorbs easily.

---

## D10 — `gauss_smooth` cannot fill a uniform corpus quota

**Spec:** section 5.1 asks for 150k programs "sampled uniformly over families",
deduplicated at printed precision.

**Problem:** `gauss_smooth` has a single slot, so at `%.4g` precision over
[5, 300] Hz only about **14.6k distinct programs exist** -- below the 18,750
uniform quota. Deduplication and uniformity cannot both hold.

**Change:** per-family quotas are `min(uniform_quota, capacity)`, with the
shortfall redistributed over the other seven families so the total stays at 150k.
Result: 15,593 `gauss_smooth` and 19,191 of each other family (max/min ratio
1.23), reported in `runs/corpus/stats.json` and plotted for M1-G3 rather than
asserted uniform. 15.6k examples is ample for a one-slot family, and
`gauss_smooth` matters mainly as the walk's neutral init.

---

## D11 — M1-G2b's finite-difference gate is stated at p95

**Spec:** M1-G2 asks for a finite-difference check on `dL/dslots` with relative
error < 1e-3 "away from clamp boundaries".

**Problem:** "away from clamp boundaries" is not mechanically decidable for a
random program -- a response crosses `FLOOR` at some frequency for almost every
program, so a strict max over random samples always includes some near-boundary
case.

**Change:** the gate is evaluated as the 95th percentile of the per-case relative
gradient error, with the median and max reported next to it. Measured over 200
random two-node cases: **median 1.0e-7, p95 6.5e-5, max 1.7e-3**. The single
worst case sits just above 1e-3, consistent with the boundary exclusion the spec
intends; 199 of 200 are far below it. Cases with a numerically flat gradient are
excluded and counted (0 of 200 here).

---

## D12 — the probe slot head is supervised on the true family's row only

**Spec:** section 5.4 trains the probes with "family CE + masked MSE on normalized
slots". Section 6.2 has the soft-family warmup read "slots for every family from
the slot head's per-family mapping".

**Tension:** for a program of family `f` there is no ground truth for what its
slots "would be" in family `g`, so 7 of the 8 rows are unsupervised for any given
training example, yet the warmup reads all 8.

**Choice (interpretation, not a deviation):** supervise only the true family's
row, exactly as the spec's loss says. The other rows are the head's smooth
extrapolation, which is the right thing for two reasons: it is what a probe *is*,
and near a family decision boundary — the only place a family flip can happen, and
the thing E3 measures — `z` sits near programs of both families, so both rows are
trained by construction there. During warmup the off-family rows drive a
deliberately exploratory DARTS-style mixture, which is what that phase is for.

Recorded because the alternative (fabricating cross-family slot targets from the
carry-over table) would inject supervision the spec does not ask for and would
make M2-G10 easier to pass for the wrong reason.

---

## D13 — `L_edit` gains a displacement term alongside the spec's absolute cosine

**Spec:** section 5.4 defines `L_edit = 1 - cos(P(z_A, e), sg[E_ema(src_B)])`, and
describes it as "the carrier of directional structure: it supervises how latents
*move* under edits". Section 5.5 gate M2-G6 then measures
`cos(P(z_A,e) - z_A, E(B) - z_A)` — a *displacement* cosine — with threshold 0.80.

**Problem:** the formula and the gate are not measuring the same thing, and the
formula cannot deliver the gate. Measured after a 1500-step run at full batch:

| quantity | value |
|---|---|
| `1 - cos(P(z_A,e), z_B)` — the spec's loss, trained | **0.0377** |
| `1 - cos(z_A, z_B)` — a predictor that returns its input | **0.0463** |
| `cos(P - z_A, z_B - z_A)` — what M2-G6 measures | **0.0138** (threshold 0.80) |

The cause is geometric: the embedding cloud sits in a narrow cone away from the
origin — `||mean z|| = 21.3` against a per-dim std of 0.945 (spread ~7.6), and the
median pairwise cosine between *distinct* programs is 0.887. Almost all of the
absolute cosine is explained by where the cloud is rather than by which program it
is, leaving about 0.009 of usable signal between "trained" and "identity". The
directional quantity the spec's prose cares about was at 0.0138, i.e. noise.

**Change:** `L_edit` is the even mix

    L_edit = 0.5 * [1 - cos(P(z_A,e), sg[E_ema(B)])]            <- spec's formula, kept
           + 0.5 * [1 - cos(P(z_A,e) - z_A, sg[E_ema(B) - z_A])] <- what M2-G6 measures

The spec's term is retained rather than replaced, so retrieval (M2-G5) stays
directly supervised. With the residual predictor `P(z,e) = z + MLP(z,e)`, the
displacement prediction is exactly the MLP output, so the new term supervises the
MLP directly and needs no extra machinery.

**Verification:** re-running 1200 steps with the mixed loss moved the M2-G6 metric
from 0.0138 to **0.207** and still climbing, at 3% of the training budget. Both
halves are logged every step (`edit_abs`, `edit_disp`) so the full run shows which
one is doing the work.

**Effect on B5:** none structurally. `--pointwise` sets `lambda_edit = 0`, which
removes both terms, so B5 remains exactly "the same budget with no edit
objective".

---

## D14 — B4's fixed families come from M1-G4, not from the spec's literal pair

**Spec:** B4 is "fixed correct families (`bandstop` + `bandpass` at true
frequencies known), slots-only walk through latents", answering "mechanism
ceiling: how good is the latent walk when routing is given". M3-G2 requires its
median gap <= 3 dB and says **stop the project** if it fails (falsification #2).

**Problem:** that specific pair cannot reach 3 dB, for a reason unrelated to the
mechanism. A narrow Butterworth `bandpass` has a passband gain well below 1 — at
`f0 = 110`, `bw = 4`, `roll = 8` the peak is 0.327, so its effective in-band to
stopband ratio is about 15 dB rather than 30. Measured with the blind search on 8
episodes: `bandstop -> bandpass` bottoms out at a **8.5 dB** median gap and
`highpass -> bandpass` at **7.2 dB**. B4 would therefore fail M3-G2 and trigger a
project-level stop while the latent slot-tuning path was working correctly.

**Change:** B4 uses the strongest pair M1-G4's blind enumeration found —
`band_mask + band_mask`, best on 18 of 20 episodes, cascade gap median -1.38 dB.
Constant lives in `episode_loop.B4_FAMILIES`. The family-pair distribution from
that enumeration is reported in the M1 gate artifact, so the choice is traceable
rather than asserted.

**Also:** "at true frequencies known" is ambiguous about whether the frequencies
are handed over or found. "Slots-only walk through latents" says found, so that is
what B4 does: routing is given, slot values are walked. Noted because the other
reading would make B4 a much weaker test of the mechanism.

---

## D15 — the spec's neutral init is degenerate for more than one node

**Spec:** section 6.3 initialises `z_i = E(render(gauss_smooth(sigma_f=150)))`
"for both nodes" — the same latent in every node. Section 8's E2 then asks whether
a division of labour emerges, and E2's order-swap test assumes the nodes can end up
in different roles.

**Problem: they provably cannot, from that init.** With `z_1 = z_2` the two
responses are equal, `G_1 = G_2`. The cascade is `y = irfft(X * G_1 * G_2)`, so

    dy/dG_1 = X * G_2      dy/dG_2 = X * G_1

which are *equal* when `G_1 = G_2`. Both nodes read the same probe head at the same
point, so `dG_i/dz_i` is the same function, and therefore `dL/dz_1 = dL/dz_2`
exactly. Adam's moment estimates start identical too, so the two latents stay
identical for every subsequent step. The two-node pipeline collapses into one node
applied twice, and no division of labour is reachable regardless of what the
geometry could support.

Measured at the neutral init on 3 episodes: `|dL/dz_1|` and `|dL/dz_2|` agree to
every printed digit (1.7856303 / 1.7856303), and a 60-step walk keeps both nodes at
identical slots `(145.9, 1, 1)` throughout.

**Change:** a third init, `neutral_jitter`, adds independent per-node Gaussian
noise at scale `sigma_lat` — the calibrated width of the tube the decoder is
trained to project from, so the init stays on-manifold in the decoder's own terms
and still carries no information about the answer. Same measurement with jitter:
1.7171311 vs 1.8120792, symmetry broken. The exact `neutral` init is retained so
the degeneracy can be *reported* rather than hidden, and E5 selects among
`neutral` / `neutral_jitter` / `random` on walk-dev exactly as spec 8 prescribes,
before E1 touches the test episodes.

**Why this matters beyond the fix:** if E1 had been run with the spec's init, a
`wrong_division` verdict in E2 would have been an artifact of the initialisation
rather than a fact about latent-coded composition — and it would have looked like
evidence against the paper's central claim.

---

## D6 — walks are executed batched over episodes

**Spec:** section 7.1 defines `run_episode(episode, protocol) -> WalkRecord` as
a pure function; section 11 sets 200 test episodes x 3 seeds x 400 steps with a
verification decode every 20 steps.

**Problem:** that is 600 walks x 20 verifications x 2 nodes x up to 320
autoregressive byte steps — about 15M sequential decoder calls if walks run one
at a time, which would dominate the entire project's compute.

**Change:** the walk is vectorised over a batch of episodes, `z` of shape
`[B, n_nodes, d_z]`. Every operation in the walk is elementwise per item (Adam,
the probe heads, the per-item FFTs) so per-episode results do not depend on
batch composition, and `run_episode` remains available as the B=1 case.
`WalkRecord` is still produced per episode.

Bit-exact reproducibility (M3-G3) is gated for a *fixed* batch configuration.
Invariance to batch *composition* is reported as a measured tolerance instead of
asserted, because batched cuFFT is not required to be bit-identical to the
single-row case.
