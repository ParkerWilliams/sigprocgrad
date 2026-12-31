# When two losing edits win together

Start with two identical calls to a band mask on episode 17. Both centers are 70.6 Hz. Raise one to 84.66 Hz and SI-SNR falls 0.78 dB. Lower the other to 58.88 Hz and it falls 2.42 dB. Do both in the same edit and **SI-SNR rises 0.42 dB**.

The [longer SHROOMS.md sample](https://github.com/xraymemory/shrooms.md/blob/main/MIXTURE.md#L1600-L1899) suggested a second question after [copying bandwidths](copied_widths.md). If the two halves move in opposite directions, what can the derivative see?

**Differentiate a change to the complete program.** The joint derivative predicted a gain in all nine cases where each change alone hurt and the pair gained more than 0.1 dB. Adding the two individual derivatives missed all nine. On the longer search, adding them kept the copies identical in every episode.

With an initial scan and 100 rounds of joint edits, the printed code reached the 3 dB goal on **196 of 200** development episodes, the [numerical ceiling for the two-call grammar](filter_limits.md). Exact ranking matched it. Random search reached 195 by round 400. The main benefit was how quickly useful programs appeared.

These are supervised searches with access to the clean target. Gap means [fixed brick-wall reference](../carrier/oracle.py) minus achieved SI-SNR. A gap of 3 dB or less passes. A negative gap beats the reference.

[Try the derivative on arbitrary outputs](#try-it-on-your-own-outputs) · [Compare search methods](#does-the-advantage-survive-400-rounds) · [See the CPU cost](#what-did-the-faster-search-cost)

![Episode 17 scores for five changes to the center frequency and the percentage of 200 development episodes reaching 3 dB as search continues.](figures/mirror_edits.png)

## The derivative that cancels

Write `H(u)` for the gain of one filter at one frequency. Ignore printing for a moment. Away from kinks, the derivative of `H(u + d) H(u − d)` at `d = 0` is zero. It cancels at every frequency. Two copies of the same program also get identical ordinary slot gradients. A symmetric update can keep them tied.

For a finite change, actually render both edits and recover their gains from impulses. Call them `H₊` and `H₋`. They include rounding and clipping. Write their midpoint shift as `M` and half their separation as `D`.

```text
H₊ = H + M + D
H₋ = H + M − D

(H₊ − H) H + H (H₋ − H) = 2HM
H₊ H₋ − H²                = 2HM + M² − D²
```

Adding up separate changes misses the last two terms. Instead take **one derivative of the score in the direction of the complete change**. With current output `y`, proposed output `z` and score `S`, the slope is `⟨∇S(y), z − y⟩`. The direction comes from two real programs. It includes their interaction even when slot gradients cancel.

On episode 17, the separate directions sum to **−0.875 dB per unit step**. The joint slope is **+0.317**. The observed full step gains **+0.420 dB**. The width and softness stay at 29.68 and 5.602 Hz in all five comparisons. The two changes are ±0.03 in normalized log frequency, so they have different sizes in Hz.

## Try it on your own outputs

The [PyTorch helper](../scripts/mirror_search.py) accepts one current output, a stack of outputs from complete candidate programs and any differentiable scalar score. Higher scores are better. The programs can include discrete choices.

```python
from scripts.mirror_search import edit_slopes

# Current output has shape (...), alternatives have shape (num_edits, ...).
# All are floating-point tensors with matching dtype and device.
slopes = edit_slopes(current, alternatives, score=lambda y: -loss(y, target))
winner = int(slopes.argmax())
```

This evaluates the score at `y + Σ λᵢ (zᵢ − y)` with all weights zero. One backward pass gives a derivative for each replacement. The quantity being differentiated is the score of the interpolated output. The text decoder itself still makes hard choices. Execute or score the selected program before committing. For a general black box you already paid to generate every alternative's output, so direct scoring can be cheaper.

For this benchmark the fast path caches the frequency response of each printed program. It can rank joint changes without an inverse FFT per candidate. I compared it with PyTorch's derivative through the trimmed SI-SNR of all **14,845** literal alternatives in the scan below. The maximum absolute difference was **9.17 × 10⁻¹³**.

```python
from carrier.exec_literal import run_cascade
from carrier.signals import make_episode
from scripts.mirror_search import search_pair

ep = make_episode(17)
score, sources, trace = search_pair(ep.x, ep.s, seed=17, steps=400)
restored = run_cascade(sources, ep.x)
```

Here the default gradient start picks a different source than the one-step example. The search returns **18.596 dB SI-SNR**, a gap of **−3.988 dB**, with centers of 70.29 and 94.39 Hz. Pass `initial=source` to start from any one canonical program. `trace[0]` is the repeated starting score.

## How common is this?

For each of the 200 walk-dev episodes, start with the [best repeated program](data/mirror_edits/coverage.csv) from 1,458 unchanged decoder outputs. Try every slot at radii 0.001, 0.003, 0.01, 0.03 and 0.1. Skip radii that would cross a slot boundary or collapse to fewer than three distinct printed programs. For each remaining combination, execute the two single edits, the opposite edits together, and both tied directions.

That gives **2,969 comparisons and 14,845 actual pair executions**. The largest gain from two individually losing edits occurred on episode 17. A different tied move there gained 0.996 dB, so the surprising move is useful for understanding the derivative even though a better proposal exists. Opposite edits gained more than 0.1 dB despite two losing single edits in nine cases across seven episodes. Counting any opposite edit that beat both singles, both tied changes and doing nothing by 0.1 dB gives 79 cases on 49 episodes. When each strategy can choose its own slot and radius, the best opposite move beats the best single or tied move by over 0.1 dB on just 15 episodes.

These [one-step comparisons](data/mirror_edits/one_step.csv) also let us check the rankings across the whole menu for each starting pair.

| Ranking | Predicted gains | Of those, actual losses | Top choices that lost | Median gain of top choice |
|---|---:|---:|---:|---:|
| Add separate slopes | 6,090 | 562 | 61 / 200 | +0.392 dB |
| Use the joint slope | 6,134 | 388 | 24 / 200 | +0.757 dB |
| Rank by lower bound | 4,678 | 0 | 0 / 200 | +0.551 dB |

Compared episode by episode, the joint slope's top choice gave a larger gain than the additive choice on **54 episodes**, tied on 146 and lost on none. Five wins came in the first 20 episodes and 49 in the next 180. The median paired difference over all 200 is zero. The difference between the two median gains would overstate a typical paired gain.

Among the 525 cases where both individual edits lost, adding separate slopes flagged two moves as promising. Both lost. The joint slope flagged 30 moves, including all nine gains above 0.1 dB and 11 actual losses. The lower bound flagged ten, including four of the nine, with no losses.

A gain or loss must exceed 10⁻⁶ dB in magnitude for the sign check. A slope predicts the direction of a small step. A full replacement can overshoot.

### A lower bound when a bad choice is costly

The metric discards 256 samples at each end. Let `t` be the unit target after trimming. Write the current trimmed signal as `a t + r` with `r` perpendicular to `t`. Let `δ = z − y`, `b = ⟨t, trim(δ)⟩` and `h = ⟨r, trim(δ)⟩`. The new residual energy is bounded above by

```text
‖r‖² + 2h + ‖δ‖² − b²
```

This uses the full change energy in place of the trimmed change energy. Compute it from frequency gains with Parseval's identity. The new target projection has energy `(a + b)²`. Taking the ratio gives a lower bound on the score. It is the same fixed-edge bound used in the [dictionary search](dictionary_search.md#what-the-bounds-guarantee).

A positive bound on the change in score guarantees a gain up to numerical tolerance. A negative bound is inconclusive. For example it gives −8.18 dB for the useful opposite move on episode 17. The searches below still check the top proposal even if the bound is negative.

## Does the advantage survive 400 rounds?

The long experiment starts from a cheaper, common initial state. One [normalized gradient scan](repeated_source.md#differentiate-a-choice-between-programs) of the 1,458 unchanged programs selects a program. Run it twice. Only the noisy input and clean target are available to the search. The gradient selected just nine different starting programs, all band masks. Repeating the chosen program gave a median gap of +8.32 dB and one success.

Cycle through slots and draw one [normalized edit](../carrier/grammar.py) radius per round, log-uniform from 0.0002 to 0.15. All methods share the schedule for each episode. Render and deduplicate after snapping. The standard menu offers up to eight pairs. Change either node alone in either direction, change both in the same direction, or change them in opposite directions. With these commuting filters, swapped copies count once.

Rank the menu, execute the top pair as actual NumPy source and keep it only on literal improvement greater than 10⁻⁹ dB. Continue for 400 rounds even after a success. The filter family stays fixed throughout each walk. Edits can print new numbers. The original ten methods account for 800,000 proposal rounds. Three more controls rerun the search from different initializations. Together that gives **2,600 walks and 1,040,000 proposal rounds**.

### What work did the initial gradient do?

I compared the common start with the signed target-matching rule. The rules chose the same initial source on **199 of 200** episodes. I also permuted the original 200 starting programs among episodes using NumPy seed 906. No episode drew its own index. Because programs recur, 24 still received identical code. This preserves the popularity of each program while removing the deliberate match to the episode. Every control was run again from the start. For identical starts and ranking rules the verifier checks identical selected programs, checkpoint scores and counts.

Entries under “At” count episodes passing by that round. “Round reaching 100” gives the earliest round with at least half the episodes passing. “Target from the start” uses target matching for both initialization and edits.

| Method | At 25 | At 50 | At 400 | Round reaching 100 | Final median gap |
|---|---:|---:|---:|---:|---:|
| Joint | 141 | 186 | 196 | 17 | −1.652 dB |
| Joint, shuffled start | 78 | 133 | 171 | 33 | −1.312 dB |
| Random | 38 | 79 | 195 | 64 | −1.555 dB |
| Random, shuffled start | 11 | 29 | 123 | 200 | +0.048 dB |
| Target from the start | 152 | 188 | 194 | 14 | −1.395 dB |

Shuffling cost the joint search 25 passes and random search 72 passes by round 400. A good starting point matters even after a long search. The agreement with target matching makes it hard to credit the gradient specifically for finding that starting point.

### Same starting point, different rankings

| Method | At 10 | At 25 | At 50 | At 100 | At 400 | Round reaching 100 | Final median gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 15 | 38 | 79 | 146 | 195 | 64 | −1.555 dB |
| Additive | 13 | 59 | 126 | 180 | 196 | 41 | −1.895 dB |
| Joint | 59 | 141 | 186 | 196 | 196 | 17 | −1.652 dB |
| Target | 77 | 151 | 188 | 192 | 194 | 14 | −1.395 dB |
| Untrimmed | 80 | 153 | 189 | 193 | 193 | 14 | −1.120 dB |
| Bound | 57 | 126 | 183 | 195 | 196 | 19 | −1.647 dB |
| Single | 44 | 119 | 175 | 195 | 196 | 20 | −1.648 dB |
| No opposite | 48 | 120 | 181 | 195 | 196 | 20 | −1.638 dB |
| Tied | 17 | 46 | 113 | 184 | 196 | 47 | −1.884 dB |
| Exact | 79 | 156 | 190 | 196 | 196 | 14 | −1.640 dB |

At round 50, joint ranking passed **107 more episodes than random** and **60 more than additive**, with no losses against either. The gains in pass rate were 53.5 percentage points (paired 95% bootstrap interval 46.5 to 60.5) and 30 points (24 to 36.5). Compared with target matching the difference was −1 point (−3 to +1). Exact ranking reached 190 passes at this budget.

By round 100, joint and exact had both passed every episode except **67, 100, 156 and 185**. Those are precisely the [four numerical exclusions](filter_limits.md). By round 400 the joint advantage over random had shrunk to one episode and 0.016 dB in median paired score. Additive caught up on pass count and finished 0.205 dB ahead in median paired score.

Each episode uses one schedule of radii, seeded with `[904, episode]`, and a separate stream `[905, episode]` for random proposals. The intervals describe variation across these episodes with those schedules. They leave out variation over search seeds and permutations.

### What the controls change

- **Random** draws one remaining pair uniformly. **Additive** adds the contributions from individual node changes. **Joint** ranks by the derivative along the actual combined change.
- **Target** uses the absolute dot product with the trimmed target divided by the full candidate norm. **Untrimmed** uses full-window correlation. Both still check the winner with trimmed SI-SNR.
- **Bound** uses the lower bound above. **Exact** scores every candidate with the trimmed metric using an inverse FFT, then checks the winner with source execution.
- Three more searches use the bound with different menus. **Single** tries one node at a time at half and full radius. **No opposite** drops only the two opposite proposals. **Tied** forces the programs to stay identical and tries both directions at a quarter, half, one and two times the radius.

### What did the faster search cost?

I timed nine settings in [1,800 separate reruns](data/mirror_edits/timing.csv), shuffling the order within each episode. Each run clears its cache of impulse responses. The table gives pass counts and per-episode medians. Each run checked one proposed pair by source execution per round. The ranking work differed.

| Method | Rounds | Passes | Pairs ranked | Impulse runs | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Random | 50 | 79 | 50 | 0 | 0.081 |
| Additive | 50 | 126 | 250 | 101 | 0.182 |
| Joint | 50 | 186 | 379 | 190 | 0.250 |
| Target | 50 | 188 | 388 | 194 | 0.249 |
| Bound | 50 | 183 | 394 | 197 | 0.265 |
| Exact | 50 | 190 | 388 | 195 | 0.284 |
| Joint | 100 | 196 | 713 | 359 | 0.491 |
| Exact | 100 | 196 | 716 | 363 | 0.547 |
| Random | 400 | 195 | 400 | 0 | 0.645 |

In this implementation **100 joint rounds** reached the same 196 passes as 100 exact rounds. The joint calculation took less CPU time on 192 episodes. The median paired saving was 0.054 seconds. Against 400 random rounds the saving was 0.148 seconds and one more pass, on episode 183. The gap between target and joint ranking at 50 rounds was much smaller. Their median CPU times were within 0.002 seconds.

These are single-thread process CPU times on one x86-64 AMD virtual machine using Python 3.12 and NumPy 2.6. They include the initial repeated execution, printing, impulse measurements, ranking, literal checks and bookkeeping inside the walk. They exclude the shared initial bank scan, objective setup, reference and downstream repetition controls. The standalone default call also builds the starting bank. Treat the times as machine-specific observations. A random round was the cheapest. When scoring every candidate is affordable, exact scoring is a strong control.

## Why adding two slopes can keep the programs identical

There is a stronger statement than cancellation at an infinitesimal step. **The additive ranking can keep the two programs identical for the whole walk, even with finite edits.**

Start a round at two copies of `A`. Let `p` and `m` be the two single-edit slopes for one positive or negative nudge. The additive ranker gives the five possible changes these scores.

| Raise one | Lower one | Opposite | Raise both | Lower both |
|---:|---:|---:|---:|---:|
| `p` | `m` | `p + m` | `2p` | `2m` |

If either single slope is positive, the best doubled slope wins. The menu breaks an exact tie with the opposite move in favor of a doubled one. Accept or reject it and the copies remain identical. If all available single slopes are negative, the highest score belongs to one single edit. Can it still improve the score when applied in full?

Let the current and proposed trimmed outputs be `a t + r` and `b t + u`, with `t` the unit target and both residuals perpendicular to it. The derivative along this replacement is

```text
(20 / ln 10) (b/a − ⟨r, u⟩ / ‖r‖²).
```

If the target projection keeps its sign, a strict improvement requires `b/a > ‖u‖/‖r‖`. By Cauchy–Schwarz this implies a **positive** slope. A nonpositive single edit cannot be accepted under that condition. The converse fails. A positive prediction can still overshoot.

I [instrumented the same searches](../scripts/mirror_symmetry.py) and checked all [80,000 additive choices](data/mirror_edits/symmetry.csv). The ranker proposed **27,834 tied edits** with positive slopes and **52,166 singles** with nonpositive slopes. It never selected an opposite move. No selected edit changed the sign of the target projection. Its smallest absolute value exceeded 0.139. No additive walk ever separated the two copies.

By round 50 the joint ranker had separated **199 of 200 pairs**. An opposite edit caused the first split on 161 episodes and a single edit on 38. On episode 184 the pair stayed tied through round 50. Replaying it to the end showed the split at round 53, when one width changed from 6.245 to 5.483 Hz. That episode had already passed at round 23.

The joint ranker can choose a single edit even when its slope is positive. It evaluates the doubled edit with the interaction included. That is a second way identical nodes can diverge.

### Do both programs contribute?

At the end of each walk, run each member twice and keep the better repetition. This asks whether a specific pair depends on combining its two members. A separate tied search can discover a better repetition elsewhere.

| Ranker | Distinct final code | Different sides | Center separation | Overlap | Passes after repeating |
|---|---:|---:|---:|---:|---:|
| Joint | 200 | 198 | 20.89 Hz | 2.54 Hz | 37 |
| Additive | 0 | 0 | 0.00 Hz | 3.27 Hz | 196 |
| Random | 200 | 172 | 21.34 Hz | 2.71 Hz | 51 |
| Tied | 0 | 0 | 0.00 Hz | 3.27 Hz | 196 |
| Single | 200 | 197 | 25.02 Hz | 2.55 Hz | 23 |
| No opposite | 200 | 195 | 21.71 Hz | 2.57 Hz | 44 |
| Exact | 200 | 198 | 24.34 Hz | 2.54 Hz | 21 |

“Different sides” counts overlapping nominal intervals where one mask supplies the higher left edge and the other supplies the lower right edge. Equal edges do not count. Separation and overlap are medians from the printed `f0 ± bw/2` values. The transitions are smooth. These intervals are descriptive.

The joint search ended with two distinct programs on all 200 episodes. In 198, one mask supplied each side of the overlap. Both edges reached the sharpest legal setting of 0.5 Hz on every episode. Repeating the better member passed only 37 times. The combination accounted for **159 passes** that neither member could achieve by repetition, with a median advantage of **7.174 dB** over the better repetition across all 200 episodes.

There is another route to the same pass count. The independent tied search reached 196 by round 400 and beat the joint search by 0.208 dB in median paired score. The two members of a particular solution can depend on each other even when another solution needs only one source string.

### Could one node do it?

Reaching the 3 dB goal requires at least two calls under this grammar on these episodes. Even allowing a single filter to choose a **different gain at every FFT bin** in `[0.0316, 1]`, the [single-call lower bounds on gap](data/mirror_edits/single.csv) have a minimum of 10.930 dB and a median of 20.5495 dB. This covers every legal one-call response after rescaling the resonator by four, which leaves SI-SNR unchanged.

The [calculation](../scripts/mirror_single.py) uses the [same linear exclusion](filter_limits.md#how-to-exclude-a-whole-set-of-programs) with a particularly simple direction. Remove the clean target component from the trimmed raw input and normalize the residual. Find the largest threshold this one direction excludes by bisection, round the gap down to 0.001 dB, and check both signs of the target projection by inverse FFT. The true one-call optimum may be worse.

That establishes a benefit from composition. Two calls also multiply the attenuation floors. A pair of identical masks already reaches the [numerical two-call ceiling](filter_limits.md). The score alone cannot show that two distinct roles emerged.

## Does it survive different noise?

I kept each pair fixed after 400 rounds and [replayed it](../scripts/mirror_noise.py) on 16 fresh Gaussian noise draws per episode. Clean signal, carrier, phases, amplitudes and noise level stayed fixed. All 15 methods saw the same draws from seeds `[907, episode, draw]`. Each draw got a new brick-wall reference. That gives **48,000 fresh evaluations** with no retuning.

The table includes the [best of seven dictionary choices](dictionary_search.md) and the [4 Hz mask centered by the gradient](copied_widths.md) run twice. For each episode, subtract the original gap from the median of its 16 fresh gaps. The last column gives the median of these changes across episodes. A positive value means worse performance.

| Fixed program pair | Original / 200 | Fresh / 3,200 | All 16 / 200 | Median gap change |
|---|---:|---:|---:|---:|
| Joint | 196 | 3,132 | 189 | +0.110 dB |
| Additive | 196 | 3,135 | 190 | +0.107 dB |
| Tied | 196 | 3,135 | 190 | +0.124 dB |
| Random | 195 | 3,122 | 187 | +0.098 dB |
| Target from the start | 194 | 3,104 | 186 | +0.077 dB |
| Bound | 196 | 3,132 | 189 | +0.111 dB |
| Exact | 196 | 3,132 | 189 | +0.109 dB |
| Seven dictionary choices | 192 | 3,053 | 179 | +0.071 dB |
| Direct 4 Hz mask | 196 | 3,135 | 190 | +0.072 dB |

The joint pair passed on **3,132 of 3,200** fresh draws and on every draw for 189 episodes. Its typical gap grew by 0.110 dB (paired 95% bootstrap interval 0.024 to 0.207 dB). A direct 4 Hz mask passed on three more draws. The [full results](data/mirror_edits/redraws.csv) and [summary](data/mirror_edits/redraws.json) measure sensitivity to noise at the same tones. New tones and unseen tasks remain untested.

## What this means for differentiable code

Use the derivative to rank a small menu of *complete, legal changes*. When the text stays fixed under a local perturbation, give the scorer an alternative that actually changes the output. Include proposals that can break a tie between repeated calls. Compare against direct target matching, exact scoring and a separately optimized repetition.

For the current model, a useful next experiment is to ask the decoder for a few **distinct canonical sources** around a latent vector. Compute the replacement slopes on those outputs. Measure how often the pool contains an improvement, then how often ranking finds it. The first number measures the available edits. The second measures the gradient's usefulness given those edits.

Here every initial program was a band mask and the walks kept that family. The family assignments cannot demonstrate the carrier-removal and signal-extraction roles in the [original specification](../carrier-wave-two-node-spec.md). The demonstrated gradient is with respect to changes of execution. Learning to produce the proposals and passing a task gradient through greedy decoding remain open.

The main walks use the same noisy and clean waveforms for search and evaluation within each episode. This measures supervised search on development data. The initial 20 informed the investigation. The remaining 180 extend it. The fixed brick-wall reference is used only for reporting gaps. These experiments keep the original model weights fixed. The frozen test episodes remain closed.

## Replay

The [walk table](data/mirror_edits/walks.csv) records the starting decoder row, slot values for both final programs, checkpoint gaps, first success, costs and final advantage over the better repetition. The [summary](data/mirror_edits/edits.json) includes paired intervals from 10,000 resamples of episodes. The first command checks the starts and final programs, both repetition controls, all one-step comparisons and the summary. The other checks replay PyTorch gradients, fresh noise and one-call bounds, then check the consistency of the timing and symmetry tables. For a full rerun, use fresh checkpoint directories. Existing checkpoints resume from the last completed method. Timing and symmetry replays use independent directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.report_mirror_edits
.venv/bin/python -m scripts.mirror_search
.venv/bin/python -m scripts.mirror_noise
.venv/bin/python -m scripts.mirror_single
.venv/bin/python -m scripts.mirror_timing
.venv/bin/python -m scripts.mirror_symmetry
.venv/bin/python -m pytest -q carrier/tests/test_mirror_edits.py
# Full run. Each episode saves progress after every completed ranking rule.
.venv/bin/python -m scripts.mirror_edits
.venv/bin/python -m scripts.mirror_starts
.venv/bin/python -m scripts.report_mirror_edits --runs runs/mirror
.venv/bin/python -m scripts.mirror_noise --write
.venv/bin/python -m scripts.mirror_timing --runs runs/mirror/timing
.venv/bin/python -m scripts.mirror_symmetry --runs runs/mirror/symmetry
.venv/bin/python -m scripts.plot_mirror_edits
```
