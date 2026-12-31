# Make a frozen decoder print a requested frequency

On development episode 1, [the earlier program search](copied_widths.md) pointed to **114.875 Hz**. Ask the encoder to represent a narrow mask centered at 114.2 Hz. Its decoder prints **130.2**. How do we move the latent far enough to change those characters without losing the rest of the filter?

**Differentiate the next-byte scores up to the decimal point.** Ask for `114.` and let the model finish. During optimization the decoder sees the desired history. At readout it starts with the usual beginning-of-sequence token and emits every byte itself.

| Episode 1 | Center (Hz) | Width (Hz) | Edge (Hz) | Gap after two calls |
|---|---:|---:|---:|---:|
| Ordinary decode of the starting vector | 130.2 | 3.05 | 0.5008 | +59.806 dB |
| After optimizing the prefix margin | 114.6 | 3.006 | 0.7008 | **+2.738 dB** |
| After optimizing prefix cross-entropy | 114.6 | 3.103 | 1.233 | +6.829 dB |

Both objectives fixed the requested digits. Only the first produced a sufficiently selective filter here. A gap of 3 dB or less passes. Gap is the [fixed brick-wall score](../carrier/oracle.py) minus the printed program’s SI-SNR. A negative gap beats that reference.

Across **200 supervised development episodes**, one request per waveform passed **20 times before steering and 171 times after**. Starting every request at the *same* 64-dimensional latent passed **166 times**. The model weights, greedy decoder and executable grammar stayed fixed. The lookup uses a clean target and the frequency range of this benchmark. This measures whether an existing model can deliver a proposed edit.

![The printed centers cluster before steering and closely follow the requested frequencies after steering. The second panel compares prefix and task success.](figures/mirror_prefix.png)

## Try a request

The [inverse search](../scripts/mirror_prefix.py) accepts a frozen decoder, a starting latent and a string. The [signal example](../scripts/report_mirror_prefix.py) uses the strongest uphill FFT bin of trimmed SI-SNR at the identity, rounded down to an integer Hz. On episode 1 the minimum margin went from −0.2645 to +0.0180 in 51 evaluations.

```python
from carrier.exec_literal import run_cascade
from carrier.signals import make_episode
from scripts.mirror_prefix import load_frozen
from scripts.report_mirror_prefix import steer_one

encoder, decoder = load_frozen()  # existing MSE-40 checkpoint
ep = make_episode(1)
requested_hz, fit, source = steer_one(ep.x, ep.s, encoder, decoder)
if source is not None:
    y = run_cascade([source, source], ep.x)
    print(requested_hz, fit.calls, fit.margin, source)
```

Without a checkpoint, try the [archived latents and bytes](data/mirror_edits/prefix_vectors.npz). This example chooses among the emitted pairs using a gradient, then checks the most promising eight by running their original code.

```python
from carrier.signals import make_episode
from scripts.report_mirror_prefix import choose_decoded_pair

ep = make_episode(1)
score, latents, sources = choose_decoded_pair(ep.x, ep.s)
print(score, latents.shape, sources)
```

## A differentiable condition for a discrete choice

Suppose the desired bytes are `b₁ … bₖ`. Supply the correct earlier bytes at every position in one causal pass through [TextDecoder](../carrier/models/decoder.py). Let `Lᵢ(c, z)` be its logit for byte `c` after the prefix ending just before `bᵢ`.

```text
gapᵢ(c) = Lᵢ(bᵢ, z) − Lᵢ(c, z)
loss(z) = Σᵢ Σ_{c ≠ bᵢ} max(0, 0.04 − gapᵢ(c))² + 0.0001 ‖z − z₀‖²
```

If the smallest gap is positive, ordinary greedy decoding must follow the desired prefix, up to arithmetic precision. The first byte wins from BOS. Now the decoder actually has the desired history at the next step. Induction gives the remaining bytes. A tie requires checking the implementation. The suffix stays unconstrained.

The loss stops pushing a competing byte away once it trails by 0.04 logits. It also penalizes moving far from the starting vector. Use L-BFGS-B with no box constraints on the latent alone. Stop when the minimum gap reaches 0.005, the optimizer terminates or 80 evaluations have been used, including line search. Keep the evaluated point with the largest minimum gap. In the cross-entropy control replace only the sum of squared violations with the sum of next-byte cross-entropies. Keep the same penalty, stopping rule and selection by minimum gap.

![At 65 positions between the original and final latent, the minimum logit margin rises while the greedy center takes three values.](figures/prefix_path.png)

For episode 1 I [decoded 65 equally spaced points](data/mirror_edits/prefix_path.csv) on the line between the original and fitted latents. The printed center stayed at 130.2 Hz for the first 47 points while the minimum margin rose. It then jumped to 116.3. At 53/64 of the way along the line the margin first became positive, the center switched to 114.6 and the gap fell to 1.890 dB. At 60/64 the edge changed from 0.6008 to 0.7008 Hz and the gap grew to 2.738 dB. The interpolation illustrates the two surfaces. The optimizer itself took a different path.

The [previous closed-loop diagnostic](closed_loop_diagnostic.md) found that a probe could improve while the emitted numbers moved away from the target. Here the gradient acts on the logits that decide which bytes print. A fixed desired prefix gives a differentiable objective even in a region where every greedy output is identical. The resulting edit is still discrete and gets an independent execution check.

## Separate what to print from how to print it

The request grid covers every integer from 60 to 160 Hz, inclusive. It is fixed before scoring the grid on waveforms. For integer `m`, start by encoding one canonical band mask. Use `m + 0.14` below 100 Hz and `m + 0.2` at or above 100, keeping four significant digits. Use a width of 3.006 Hz and edge of 0.5433 Hz. Those two literals came together in [greedy decoder row 1027](data/mirror_edits/greedy_programs.csv), counting from zero. These are deliberate choices for this model and grammar.

I tried the first eight development signals while designing the method. A first attempt at steering the entire assignment with the short spellings `4, 0.5` missed all eight after 100 Adam updates. With the longer spellings and a partial request, six passed at step 30 and four at step 60. This motivated stopping on a margin and comparing alternative spellings in the larger run. The pilot changed several things at once.

For the main run I fit each of the 101 requests once per method. The fitting loop has no waveform, episode label, reference score or task reward. Each method then uses the same deterministic frequency request for a given episode. The original greedy byte stream must exactly match the canonical rendering of its parse before execution. An invalid direct result counts as a failure.

“Prefix” counts emitted strings that start with the requested text through the frequency’s decimal point. “Median move” is the Euclidean distance in latent space. The last two columns score the single requested program run twice on each waveform. Invalid outputs rank last.

| Method | Prefix / 101 | Valid / 101 | Distinct valid | Median move | Pass / 200 | Median gap |
|---|---:|---:|---:|---:|---:|---:|
| Before | 3 | 101 | 12 | 0.00 | 20 | +55.916 dB |
| Random | 3 | 100 | 54 | 1.03 | 9 | +56.094 dB |
| Reverse | 3 | 101 | 50 | 1.03 | 15 | +56.639 dB |
| Prefix margin | 97 | 101 | 101 | 1.03 | 171 | −0.394 dB |
| Shared start | 99 | 101 | 101 | 1.26 | 166 | −0.282 dB |
| Cross-entropy | 98 | 99 | 99 | 5.07 | 98 | +3.223 dB |
| Whole line | 91 | 101 | 101 | 1.64 | 165 | −0.459 dB |
| Before, short literals | 0 | 101 | 20 | 0.00 | 0 | +24.367 dB |
| Short literals | 100 | 101 | 101 | 0.65 | 16 | +4.608 dB |

- **Before** encodes the starting source and immediately runs greedy decoding. **Random** moves the latent the same Euclidean distance as the prefix method, in a Gaussian direction seeded by `[909, m]`. **Reverse** negates the actual displacement.
- **Prefix margin** optimizes all bytes through the decimal point of the frequency. **Shared start** does this from the same encoded 110.2 Hz mask for every request. **Cross-entropy** uses the alternative loss above.
- **Whole line** extends the requested prefix through the newline after all three numbers. **Short literals** changes only the encoder input’s width and edge to `4, 0.5`, still requesting just the frequency prefix.

The margin gave 152 new passes and lost one relative to the starting vectors. The change was **+75.5 percentage points** (paired 95% bootstrap interval 69.5 to 81.5). The whole-line run reproduced **82 entire programs byte for byte**, including the function body after the requested assignment. The remaining nine prefix hits in that run matched the requested integer but missed another part of the assignment.

For comparison, directly executing the hand-written starting masks passed 183 episodes. Supplying useful numbers accounts for much of the result. What changed here is the ability to recover useful numbers through ordinary greedy decoding.

## What happened to the remaining numbers?

The short-literal control had the most correct prefixes and passed only **16 of 200** episodes. Its median printed width was 14.88 Hz and its median edge was 3.93 Hz. Prefix loss leaves those values free. The short-literal control changes both the spelling and the numerical values in the starting code, so it cannot isolate the effect of token length.

Cross-entropy moved the latent 5.07 units at the median, versus 1.03 for the margin. Both methods produced a 3.05 Hz median width, but their 90th percentiles were 23.62 and 4.006 Hz. A loss that keeps increasing confidence in already winning tokens can move farther. The comparison uses fixed penalties and budgets. Rescaling the penalty or tuning a different cross-entropy optimizer could change this result.

For a diagnostic, replace either the last two numbers or the center with the corresponding numbers in the standard starting code. Keep everything else in the canonical mask, print it and run it twice. The table counts passes. Unavailable or invalid masks remain failures. Only the unchanged column is ordinary decoder output.

| Direct request | Unchanged output | Restore width and edge | Restore center |
|---|---:|---:|---:|
| Before | 20 | 18 | 184 |
| Prefix margin | 171 | 179 | 172 |
| Shared start | 166 | 182 | 169 |
| Cross-entropy | 98 | 177 | 96 |
| Whole line | 165 | 164 | 181 |
| Short literals | 16 | 184 | 14 |

Restoring the tail took cross-entropy from 98 to 177 passes. Restoring just the center gave 96. The baseline failed differently. Its width and edge were useful, and restoring the center alone took it from 20 to 184.

## Can the emitted programs help each other?

For each method keep all distinct canonical greedy outputs. Compute their real FFT gains by executing each on an impulse. This extra selection step can use a program generated for a different request. All inputs to these selectors are the noisy waveform, the clean target and the library.

| Grid | Repeat by slope | Target | Alternate | Joint 1 | Joint 4 | Joint 8 | Best repeat | Best pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Before | 52 | 52 | 55 | 51 | 54 | 55 | 53 | 55 |
| Random | 77 | 75 | 84 | 76 | 81 | 84 | 82 | 84 |
| Reverse | 54 | 52 | 56 | 51 | 52 | 54 | 56 | 56 |
| Prefix margin | 169 | 168 | 183 | 166 | 182 | 184 | 184 | 184 |
| Shared start | 166 | 165 | 182 | 158 | 180 | 184 | 184 | 184 |
| Cross-entropy | 123 | 123 | 166 | 146 | 160 | 171 | 142 | 175 |
| Whole line | 174 | 174 | 187 | 174 | 186 | 188 | 185 | 188 |
| Short literals | 19 | 18 | 35 | 19 | 26 | 31 | 32 | 38 |

“Repeat by slope” ranks each twice-run candidate by the derivative from the raw input toward its full-waveform normalized output. “Target” substitutes the trimmed target for the score gradient. The [alternating selector](repeated_source.md#differentiate-a-choice-between-programs) checks four pairs. “Joint” ranks complete pairs, including repetitions, in one scan. The [exhaustive check](copied_widths.md#how-much-does-better-search-buy) bounds or evaluates every pair with the trimmed score, then verifies the winning source. The full table also records the best repetition.

For joint selection, let `H` contain one gain curve per program. Let `g` be the derivative of SI-SNR with respect to the identity gain curve, and let `p` be the noisy input’s spectral power with Parseval weights. For candidate programs `i` and `j`, rank by

```text
             Σₖ gₖ Hᵢₖ Hⱼₖ
─────────────────────────────────────
  √(Σₖ pₖ Hᵢₖ² Hⱼₖ²)
```

This is the [joint directional derivative](mirror_edits.md#the-derivative-that-cancels) using normalized candidate output at the identity. The term for subtracting the current output vanishes by scale invariance. The two sums are matrix products. The shortcut relies on linear, commuting filters.

On the prefix-margin grid, verifying eight pairs reached all **184 attainable passes**, 15 more than ranking repetitions once. The best possible repetition also reached 184. On the whole-line grid, eight checks reached **188**, including three passes unavailable by repetition. Cross-entropy left four attainable passes on the table. Its eight checks reached 171 of 175.

Target matching reached 168 versus 169 for the normalized gradient on the prefix-margin grid. The bigger change was which programs the decoder made available. Among the original grid of 101 starting encodings there were only 12 distinct outputs, with a best possible pair passing just 55 episodes.

## What this establishes

Two gradients do different jobs here. The task gradient suggests a frequency or ranks full outputs. The decoder gradient moves a latent to make specified bytes win. The integer request between them is a hard decision. There is no derivative through greedy argmax, and no end-to-end training. The model does not have to learn what the desired operation is. I supply the band-mask family, a useful numerical template and the target frequency rule.

This is a development diagnostic with a supervised target and specially chosen starting code. The benchmark’s original latent-walk initialization and learning criterion remain separate. All weights stayed fixed. The frozen test set stayed closed.

## Replay

The [request table](data/mirror_edits/prefixes.csv) has every arm and integer, including failures. The [episode table](data/mirror_edits/prefix_scores.csv) indexes source by the requested integer, which can differ from the value the decoder printed. The [summary](data/mirror_edits/prefix.json) includes paired percentile intervals over 10,000 resamples of the 200 episodes. They describe these episodes with a fixed grid and omit uncertainty from development choices.

The [frozen checkpoint](gpu_encoder_supervision_manifest.json) is `runs/gpu_encsup_v1/checkpoints/arm1_mse_w40_final.pt`, SHA-256 starting with `09684013de37`. The loader verifies the full digest. The [readout script](../scripts/mirror_readout.py) can re-encode both sets of starting inputs, check margins, and reproduce the 909 complete token sequences. Fitting alone took the following single-thread CPU time on the development machine. It excludes model loading, encoding, greedy readout and task evaluation.

| Method | Total evaluations | Median per request | CPU seconds |
|---|---:|---:|---:|
| Prefix margin | 2,373 | 17 | 168.1 |
| Shared start | 2,439 | 17 | 182.8 |
| Cross-entropy | 2,209 | 18 | 163.4 |
| Whole line | 4,615 | 41 | 365.6 |
| Short literals | 1,992 | 13 | 137.5 |

The results used Python 3.12, NumPy 2.6 and CPU PyTorch 2.16. Other hardware or library versions can move a near tie across a byte boundary. The supplied arrays preserve the exact evaluated latents and token sequences.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Replay the scores from committed greedy bytes and run the focused tests.
.venv/bin/python -m scripts.report_mirror_prefix
.venv/bin/python -m pytest -q carrier/tests/test_mirror_prefix.py
# With the existing checkpoint, verify every stored latent and token.
.venv/bin/python -m scripts.mirror_readout
.venv/bin/python -m scripts.mirror_path
# To refit, use a fresh local checkpoint directory or resume a partial run.
.venv/bin/python -m scripts.mirror_prefix
.venv/bin/python -m scripts.mirror_readout --runs runs/mirror/prefix
.venv/bin/python -m scripts.report_mirror_prefix --write
.venv/bin/python -m scripts.mirror_path --write
.venv/bin/python -m scripts.plot_mirror_prefix
```
