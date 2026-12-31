# Differentiate the choice of a program

**Seven gradient-guided choices reached the 3 dB goal on 192 of 200 walk-dev episodes.** Those are all the episodes that any pair in this 26,064-program library can solve. Four choices got 191. Reaching the last one took a temporary loss on choice five.

The search receives a noisy input and its clean target waveform. It gets no target frequency, desired bandwidth or reference score. The gap is the [brick-wall reference score](../carrier/oracle.py) minus [trimmed SI-SNR](../carrier/metrics.py) in dB. Lower is better. A program can beat that fixed reference.

In [the earlier construction](copied_widths.md) we explicitly aimed two filter edges at a 4 Hz interval. The direct target peak worked as well as the gradient. Here the question is whether a derivative can choose both programs without that construction.

## Try it on a development signal

```python
from carrier.signals import make_episode
from scripts.mirror_choice import choose_pair

ep = make_episode(35)
score, (first, second), trace = choose_pair(ep.x, ep.s, cache="runs/mirror/choices")
print(first, second, sep="\n")
print(score, trace)
```

Run from the repository root. I used Python 3.12.3 and NumPy 2.6.0. This returns the best score, **two executable Python strings** and the scores of the seven trials. The first call writes about 0.86 GB of reusable impulse responses in the cache directory. On episode 35 the best score is 23.6261 dB.

## One derivative per replacement

Build the [dictionary](../scripts/mirror_vocabulary.py) once. Keep each decoded mask's center and softness together. Cross those 181 templates with the 144 bandwidths already printed by the decoder. All 26,064 combinations are canonical. Cache each one's response to a unit impulse. Neither the library nor its cache depends on a task signal.

Pick the first program A by the [previous normalized gradient rule](repeated_source.md). Execute AA. On subsequent choices alternately hold the first and second programs fixed. Let `w` be the output of that partner, `y` the current complete output, `P` a candidate program and `S` the trimmed SI-SNR.

```text
F_P(t) = S((1 − t)y + t P(w))
F′_P(0) = ⟨∇S(y), P(w) − y⟩
```

Compute the gradient once at **the current pair**. Rank all replacements by this slope. Since `S` is scale invariant, the term involving `y` vanishes. For these commuting filters, one weighted dot product with the cached response of each candidate gives the ranking. Execute the winning source in full. Advance to the new pair and keep a separate copy of the best pair seen so far.

![Four literal responses on episode 1 and the cumulative number of development episodes reaching the goal at AA, AB, CB and CD](figures/dictionary_search.png)

Episode 1 starts with two copies of a mask centered at 102.4 Hz. B moves one center to 180.6 Hz, reducing the gap from 9.95 to 4.41 dB. Replacing the original A with C at 63.44 Hz cuts it to 2.27 dB. D at 230.2 Hz takes it to 1.99 dB. The final centers are **166.76 Hz apart**. It is the overlap of the broad masks that passes the tone.

### What would a learned selector differentiate?

For candidate outputs `zᵢ`, let `p = softmax(ℓ)` and `ȳ = Σ pᵢ zᵢ`. Differentiating the mixture gives

```text
∂S(ȳ) / ∂ℓᵢ = pᵢ ⟨∇S(ȳ), zᵢ − ȳ⟩
```

This is the same kind of directional term as above, weighted by the current probability. A candidate with tiny probability can have an excellent direction and a tiny logit gradient. The search here evaluates the directions directly from one committed choice. A learned selector could use the winning programs as labels for a template and bandwidth donor.

The score of a mixture can differ from the expected score of running one program. We check the discrete result every time. The experiment leaves the byte decoder frozen and gives no gradient through its greedy text decisions.

## What earned the gain?

Each cell counts episodes that have reached the 3 dB goal by that stage, keeping earlier successes. The last column gives median best gap in dB. AA is the repeated start, AB replaces the second node, CB the first and CD the second again.

| Ranking rule | AA | AB | CB | CD | Gap |
|---|---:|---:|---:|---:|---:|
| Target matching | 16 | 109 | 171 | 181 | +0.40 |
| Gradient at the fixed partner | 16 | 109 | 182 | 186 | +0.32 |
| **Gradient at the current pair** | **16** | **119** | **187** | **191** | **+0.07** |
| Bound using the current edge samples | 16 | 52 | 110 | 128 | +2.25 |
| Bound allowing edge rescaling | 16 | 76 | 134 | 144 | +1.75 |
| Best possible replacement each round | 16 | 129 | 185 | 192 | −0.03 |

All but target matching have the same A. Target matching uses the dot product with the trimmed target divided by full output norm from its first scan. Its A agreed with the gradient's on 168 episodes. The partner-gradient method normalizes candidates the same way and differentiates at `w`. The current-pair rule in this table also drops that normalization. Below I change one factor at a time.

The current-pair rule gained a median 0.28 dB versus target matching (95% paired bootstrap interval 0.10 to 0.44 dB). It gained ten successes and lost none. The original 20 development episodes gave 20 successes. The additional 180 gave 171. This is supervised development evidence. All methods evaluate the same episode they optimize.

The strongest one-step choice can lead to a different next problem. Exact replacement beat the gradient by ten successes at AB, then trailed it by two at CB. Each method gets its own future partners. The gradient's score fell on 40 of 600 replacements.

## Which part of the derivative helped?

I repeated the comparison with the **same initial A** in all six runs. Each cell gives successes after seven choices and then median best gap. The row sets the vector dotted with the proposed output. The column sets whether to divide that output by its full-window norm. All six use the same cropped metric for verification.

| Direction after the first choice | Divide by output norm | Use output as printed |
|---|---:|---:|
| Trimmed target | 182 · +0.31 dB | 17 · +5.56 dB |
| Gradient at the fixed partner | 186 · +0.24 dB | 84 · +3.27 dB |
| Gradient at the current pair | 191 · −0.03 dB | **192 · −0.09 dB** |

**Use feedback from what the pair is doing now.** It wins in both columns. Removing normalization by itself would have made the older partner rule much worse. A raw target dot product rewards passing more target energy while ignoring the accompanying interference. The current gradient also includes a penalty for energy in the direction of the current residual.

Holding normalization fixed, moving the gradient from the partner to the current pair gained a median **0.164 dB** per episode (95% paired bootstrap interval 0.115 to 0.225). Dropping normalization on the current gradient had a median paired effect of zero. With the same A, the raw current-pair rule gained 0.312 dB over normalized target matching (0.214 to 0.448). It recovered ten episodes and lost none. Starting the target rule with its own A also gave 182 successes.

## When it pays to take a loss

At choice four on episode 35, the first mask has a center of 102.4 Hz. At choice five the search narrows it from 60.94 to 57.94 Hz. The gap rises to 3.152 dB. That worse pair gives the second mask a different gradient. The new second mask gets the gap to 3.020 dB. At choice seven, **putting the original width back** reaches 2.978 dB, the smallest possible gap in this library.

![Episode 35 path through four combinations of two masks. Taking a losing step allows the score to reach 2.978 dB. Rejecting losses stalls at 3.085 dB.](figures/dictionary_detour.png)

I reran all 200 searches with the same ranking and an additional rule to reject any proposal that failed to improve SI-SNR by more than 10⁻⁹ dB. When it rejected choice five on episode 35, the next proposal had a gap of 3.156 dB. Both nodes had now failed to improve from the same state. The search was stuck.

That episode was the **only one to change status** after seven choices. Moving through losses gained more than 0.1 dB on eight episodes and cost that much on one. The median paired change was zero. Keeping the best result is a separate decision. Returning just the seventh pair would have passed 188 episodes.

I then [continued the search](data/mirror_edits/continuation.csv) to 32 choices or until the same ordered pair and next free node recurred. Every episode repeated a state by choice 25, with a median of eight choices. The most common cycle had length four (111 episodes). Going beyond four improved 42 episodes by more than 0.1 dB before repetition. The median best gap went from +0.068 dB after four to −0.085 after seven and −0.132 by the first repeat. If the state recurs, a deterministic rule will keep proposing the same changes. Stop, change the rule or enlarge the space of possible edits.

## What the bounds guarantee

Only the interior samples count toward the score. Write `M` for that crop and `E` for the discarded edges. For a candidate output `z`, the squared target correlation determines SI-SNR. Its numerator is easy to compute. For the denominator use an upper bound on `‖Mz‖²`.

```text
U₁ = ‖Mz‖² + ‖Ez − Ey‖²        = ‖z‖² − 2⟨Ez,Ey⟩ + ‖Ey‖²
U₂ = ‖Mz‖² + min_c ‖Ez − c Ey‖² = ‖z‖² − ⟨Ez,Ey⟩² / ‖Ey‖²
```

When the old edges are zero, use the full norm for the second bound. Both expressions are exact at the current output. The incumbent is an available choice, so maximizing either lower bound on correlation cannot reduce the score. Both avoided all downhill steps. Both also missed many useful changes. They penalize some changes confined to samples that the actual metric ignores.

## How far can this dictionary go?

Each mask can appear in either position. The gains commute. Counting a repeated mask once gives **339,679,080 unordered pairs** per episode. I used bounds to rule out whole sets of pairs and scored the survivors. The [resulting optima](data/mirror_edits/optima.csv) tell us what further search can buy.

| Best result retained | Within 3 dB of reference | Median gap | Matches best pair | Within 0.1 dB of best pair |
|---|---:|---:|---:|---:|
| Four choices | 191 | +0.068 | 95 | 148 |
| Seven choices | 192 | −0.085 | 143 | 182 |
| Continue to first repeat | 192 | −0.132 | 161 | 187 |
| Best pair in the library | 192 | −0.139 | 200 | 200 |

A match means equal scores within 10⁻⁷ dB. Seven choices came within 0.716 dB of the best pair on every episode. Passing the goal can still leave room to improve. On episode 106 the gap was 1.654 dB after four choices. Two more brought it to −0.192 dB, a gain of 1.847 dB.

The audit accounts for 67,935,816,000 possible pairs across the 200 episodes. The individual-mask screen retained a median of 1,644 masks per episode and 304,430,976 pairs in total. After pair screening, 16,005 off-diagonal pairs and 341,851 repeats needed the full trimmed score. I checked every winning pair with the source executor. The largest discrepancy was below 6 × 10⁻¹⁴ dB.

The eight gaps that remain above 3 dB are 4.534 (episode 67), 3.942 (100), 3.077 (115), 3.743 (150), 3.398 (151), 3.805 (156), 3.015 (158) and 4.935 (185). With this library, a longer search alone cannot close them. This limit applies to these combinations of printed numbers. A different source edit can escape it.

### How to rule out all partners of one mask

Let `t` be the unit target after cropping. Let `q` be the normalized part of the cropped input perpendicular to `t`. If a cropped output `z` reaches score `S₀`, then

```text
|⟨q,z⟩| ≤ ‖z − ⟨t,z⟩ t‖ ≤ τ |⟨t,z⟩|    with τ = 10^(−S₀/20).
```

So at least one of `⟨q − τt,z⟩` and `⟨q + τt,z⟩` must be nonpositive. Both are linear functions of the product of frequency gains. For either one, write it as `Σ wₖ Aₖ Bₖ`, where `A` is known. Allow the other filter to choose any gain independently at each frequency between the [mask floor](../carrier/config.py) and one. Since `Aₖ` is nonnegative, a lower bound is `Σ Aₖ min(wₖ × floor, wₖ)`. If both lower bounds are positive even with numerical slack, no partner can rescue A.

The [implementation](../scripts/mirror_optimum.py) uses the best score from the first four choices as its threshold. It then uses the [earlier pair screen](copied_widths.md#verification-and-replay) on remaining off-diagonal pairs and scores every surviving repeat. This is a floating-point search with conservative tolerances. Tests compare with direct enumeration on a small library and both signs of the target. I also redid the individual-mask test in midpoint form at the weaker of the goal and the published optimum. Then I evaluated every remaining pair by inverse FFT without pair pruning. The closest pass (episode 35, 1,051,975 pairs) and miss (episode 158, 1,225,395 pairs) both matched the reported optima within 10⁻⁷ dB.

## Cost and replay

Seven scans mean **182,448 candidate rankings per episode** and seven pair checks, plus partner executions and the offline impulse cache. The exact controls have different costs. The [four-choice table](data/mirror_edits/dictionary.csv) and [seven-choice comparisons](data/mirror_edits/ablation.csv) give zero-based template and donor IDs from the [decoder table](data/mirror_edits/greedy_programs.csv). The seven-choice table lists proposals, including rejected trials in the `reject` arm. [Summary statistics](data/mirror_edits/dictionary.json) include paired comparisons from 10,000 bootstrap resamples of episodes. The verification command checks literal scores and table consistency. Rebuilding also reruns the rankings and search bounds. The frozen test episodes and the latent model are untouched.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Verify published choices and all winners
.venv/bin/python -m scripts.report_mirror_vocabulary
# Rebuild from the decoder table, using about 0.86 GB for the impulse cache
.venv/bin/python -m scripts.mirror_vocabulary
.venv/bin/python -m scripts.mirror_coordinate
.venv/bin/python -m scripts.mirror_ablation
.venv/bin/python -m scripts.mirror_extension
.venv/bin/python -m scripts.mirror_optimum
.venv/bin/python -m scripts.report_mirror_vocabulary --runs runs/mirror
.venv/bin/python -m scripts.plot_mirror_vocabulary
# Optional check bypassing pair pruning on the closest hit and miss
.venv/bin/python -m scripts.report_mirror_vocabulary --dense 35 158
.venv/bin/python -m pytest -q carrier/tests/test_mirror_vocabulary.py
```
