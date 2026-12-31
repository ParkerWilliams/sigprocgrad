# One backward pass over 2,090 executable programs

The same selection rule picked code that passed **0 of 200** development signals in one representation and **196 of 200** in another. In both runs I gave each of two nodes the same library of 2,090 complete decoder outputs covering all eight filter families. I changed only the scale of each program **inside the differentiable mixture**. Every selected program ran with its original source and gain.

With the original gains, both nodes always picked a resonator. Give each filter the same total gain across FFT bins and both nodes picked a band mask every time. Their median gap went from **+32.46 to −1.19 dB**. Gap is the [brick-wall reference](../carrier/oracle.py) minus the selected pair’s SI-SNR. A gap of 3 dB or less passes.

Two simple controls also passed 196. Matching the clean target picked the same code on 198 signals. Choosing a single program by its gradient, then running it twice, agreed on 199. **The choice of scale and the available programs explain much more here than coordination between nodes.**

On a smaller grid the gradient needed only [two numbers per node](#two-numbers-per-node) to reach all 196 passes. The two numbers point to one of 101 complete programs arranged on a circle. Shuffling the same programs around the same circle reduced the median to 12 passes.

![Dividing each response by the sum of its gains gives the worst median starting gap and the most passes after selecting actual programs.](figures/mirror_mixture.png)

## Try the selector

The [PyTorch implementation](../scripts/mirror_mixture.py) uses the noisy signal and clean target. It receives no requested center frequency, source text for a desired solution or oracle score. The library itself includes a [deliberately designed frequency grid](mirror_retarget.md). The first call measures the programs on an impulse and caches the resulting gain curves. No model weights are required.

```python
from carrier.signals import make_episode
from scripts.mirror_mixture import choose_pair

ep = make_episode(1)
score, (first, second) = choose_pair(ep.x, ep.s)
print(score, first, second, sep="\n")
```

On episode 1 this returns **20.613 dB SI-SNR**, a gap of **+0.941 dB**. Both programs print `f0, bw, edge = 115.2, 4.05, 0.5008`. Pass `method="raw"` for the unscaled control. It chooses a resonator with slots `120.8, 3.028` and a gap of +35.763 dB.

For a selector that uses just the noisy input at inference, see the [known-band lookup](mirror_retarget.md#try-the-input-only-lookup). It reaches the same pass count with far less computation.

## Differentiate through both calls

Measure each program’s response to a unit impulse. Let `Hᵢ` be its real FFT gain curve and `dᵢ` a positive scale. Define `Kᵢ = Hᵢ / dᵢ`. Each node gets its own vector of logits over the library. Both start at zero. Compute the following output and score it against the clean waveform with the usual [trimmed SI-SNR](../carrier/metrics.py).

```text
A = Σᵢ softmax(a)ᵢ Kᵢ
B = Σᵢ softmax(b)ᵢ Kᵢ
y = irfft(rfft(x) · A · B)
```

Take one gradient ascent step on both logit vectors, keep the highest logit in each, and run the corresponding two source strings in series. From zero, any positive learning rate gives the same winning indices. All soft choices and their gradients use float64. No search over pairs or best-of-several selection follows the step.

Write `K̄` for the mean of the `M` curves. At this uniform start the derivative for choice `i` at the first node is

```text
∂S/∂aᵢ = ⟨∇S(y), irfft(rfft(x) · (Kᵢ − K̄) · K̄)⟩ / M
```

The final factor is the second node. The gradient passes through it, which the [tests](../carrier/tests/test_mirror_mixture.py) check against finite differences using literal time-domain program outputs. Both nodes have the same derivative because the filters commute and the initial mixtures are identical. That symmetry guarantees a repeated choice here. To test complementary roles, use an experiment that can [break this symmetry](mirror_edits.md#why-adding-two-slopes-can-keep-the-programs-identical).

## Why a scale-invariant score cares about scale

Multiplying the output of a fixed linear program by a positive number leaves its SI-SNR unchanged. So does scaling either member of any fixed pair. But inside a sum, changing one member’s scale changes the direction of the mixture.

In fact, dividing each response by `dᵢ` has a simple interpretation. Let `p = softmax(a)`. Then

```text
Σᵢ pᵢ Hᵢ / dᵢ = (Σᵢ pᵢ / dᵢ) · Σᵢ softmax(a − log d)ᵢ Hᵢ
```

The leading scalar disappears from SI-SNR. **Dividing the curves by their scale is equivalent to shifting the starting logits by `−log d`** inside the scoring function. In this equivalent implementation, rank by the gradient alone when choosing the original code. Adding that offset to the final ranking would change the selector.

With `dᵢ = Σₖ |Hᵢₖ|`, every normalized response sums to one because the gains are nonnegative. Its dot product with a vector of per-bin rewards becomes a weighted average. A large peak or a broad passband can no longer win just by contributing more total gain. This choice favors responses concentrated on useful bins in a task with a single weak tone.

## Vary the library and the divisor

Each cell is a count of literal passes out of 200 after one backward pass. The **atlas** contains [1,458 distinct original greedy programs](copied_widths.md) from all eight families. The **prefix** library contains the 532 distinct valid strings among the [909 prefix-study outputs](mirror_prefix.md). The **grid** contains the [101 exact retargeted masks](mirror_retarget.md). Each union drops duplicate strings, keeping their first occurrence.

| Library | Programs | Raw | Peak | Output norm | Impulse norm | Sum of gains |
|---|---:|---:|---:|---:|---:|---:|
| Atlas | 1,458 | 0 | 0 | 1 | 19 | 18 |
| Prefix | 532 | 6 | 16 | 71 | 182 | 190 |
| Grid | 101 | 196 | 196 | 196 | 196 | 196 |
| Atlas + grid | 1,559 | 0 | 2 | 106 | 196 | 196 |
| Prefix + grid | 632 | 6 | 35 | 107 | 183 | 196 |
| All three | 2,090 | 0 | 2 | 81 | 178 | **196** |

“Raw” divides by one. “Peak” divides by maximum absolute gain. “Output norm” divides by the Euclidean norm of the candidate acting on the original noisy input, using that same number for both nodes. “Impulse norm” uses the norm of the unit impulse response. “Sum of gains” uses all 4,097 absolute real-FFT bin gains with equal weights, including DC, Nyquist and the stopband floor.

With the full library, the sum-of-gains rule took 182 winners from the grid and 18 additional winners from the prefix library. One winning source belongs to both and is counted with the grid. The four misses were the same [numerically excluded episodes](filter_limits.md) 67, 100, 156 and 185. The starting mixture itself failed on every signal. Its median gap was **+65.33 dB**, the worst of the five starting mixtures. The best starting mixture, normalized by output norm, had a +31.93 dB median gap and yielded only 81 hard successes.

The most useful control here is the grid by itself. Every divisor worked on that set. The raw selector failed when given additional options. Removing the variation in total gain gave the gradient a way to compare a narrow mask with a much broader program.

### Does the second node affect the choice?

For the target-matching control I replaced the SI-SNR objective with the dot product between the trimmed mixture output and the trimmed target. For the one-node control I differentiated SI-SNR through just one mixture. In both controls the selected programs still ran **twice** for final scoring. All three selectors used sum-of-gains normalization.

| Full library | Passes | Same program as two-node SI-SNR | Distinct programs used |
|---|---:|---:|---:|
| Two-node SI-SNR | 196 | 200 | 93 |
| Two-node target dot product | 196 | 198 | 95 |
| One-node SI-SNR, then repeat | 196 | 199 | 92 |

The target control disagreed on episodes 23 and 46. Its gap was 0.206 dB worse on the first and 0.254 dB better on the second. The single-node choice cost 0.352 dB on its only disagreement. This problem needs [two executions for attenuation](mirror_edits.md#could-one-node-do-it). The experiment gives little evidence that the *decision* needs two independent selectors.

## What if only 64 numbers control the choices?

Instead of allocating one logit per program, give each node a 64-dimensional query `q` and give each program a key `kᵢ`. Use logits `aᵢ = q · kᵢ`. Start at zero and take one step. For a logit gradient `g` written as a row and key matrix `K`, the resulting logits are proportional to

```text
g K Kᵀ
```

This is ordinary backpropagation through a linear layer. A poorly conditioned key table can concentrate the update on a handful of choices. I kept the **same 101 exact programs** as values and changed only the keys. These queries index complete source strings. They are never fed directly to the byte decoder.

| Keys for the 101 programs | Center columns | Then normalize rows | Instead whiten columns |
|---|---:|---:|---:|
| Original frozen encoder | 3 | 122 | **193** |
| Fitted vectors that print the programs | 101 | 133 | 190 |
| Independent Gaussian vectors | 186 | 185 | 191 |
| Encoder keys assigned to shuffled programs | 20 | 28 | 182 |

All entries count passes after running the two selected programs. One independent logit per program reached 196. Centering subtracts each column mean. Row normalization divides centered keys by their Euclidean norms. For whitening, take the thin SVD of the centered table and use its 64 left singular vectors. Those columns are orthonormal, so `K Kᵀ` becomes the projector onto their span. Multiplying all columns by the same constant leaves the winning index unchanged.

With centered encoder keys, 113 episodes selected request 60, 86 selected request 160 and one selected request 99. Whitening increased the number of different winning programs from **3 to 75**. The random and shuffled controls use one deterministic draw each from NumPy seed 197. The random result came close to the learned keys after whitening. That prompted the repeated comparisons below.

## Two numbers per node

Can a task gradient steer a compact query all the way to an executable edit? For the 101-program grid, give each node just two numbers. Arrange the programs in frequency order around a circle. Give index `i = 0 … 100` the key

```text
kᵢ = (cos(2πi/101), sin(2πi/101))
```

Start both queries at `(0, 0)`. The logits `q · kᵢ` are all zero, so the starting distribution is uniform. Differentiate SI-SNR through both mixtures and the dot products. Take one step and choose the program whose key points closest to the resulting query. The decoder already supplied the source for each index.

```python
from carrier.signals import make_episode
from scripts.mirror_mixture import choose_pair, circle_keys

ep = make_episode(1)
score, pair = choose_pair(ep.x, ep.s, bank="grid", keys=circle_keys(101))
print(score, pair[0])
```

On episode 1, the gradient for each node was approximately **(−4.5500, −1.2154)**. Its direction was 194.96°, nearest to index 55. That program printed 115.2 Hz. Across 200 episodes, the two-number query selected the same program as the 101 independent logits 195 times, used 83 distinct programs, and passed **196** episodes with a median gap of **−1.171 dB**.

![A gradient from the center of a circle points to a program at 115.2 Hz. Assigning keys in frequency order matters most at low dimensions.](figures/mirror_circle.png)

### Why closing the circle matters

The query gradient is the vector sum `Σᵢ gᵢ kᵢ`, where `gᵢ` is the gradient for program logit `i`. Equivalently it keeps the first sine and cosine coefficients of that gradient over the sorted choices. Similar responses for neighboring frequencies can pull in similar directions. A constant contribution to every key cancels on a full circle.

Two controls put limits on that explanation. First, keep exactly the same circle but shuffle the mapping between programs and points. Across 512 permutations the median fell to **12** passes and the maximum was **25**. Second, keep the order but replace the denominator 101 in the angle by a larger period, leaving an empty arc. The [four direct backpropagation runs](data/mirror_edits/mixture_circle.csv) gave the following results.

| Period | 101 | 110 | 128 | 200 |
|---|---:|---:|---:|---:|
| Passes out of 200 | 196 | 135 | 11 | 3 |
| Median gap in dB | −1.171 | +1.288 | +56.633 | +58.141 |

At zero query the derivative of each logit with respect to the query is its key, and the softmax gradient sums to zero. The update thus depends on each key *relative to the mean key*. The full circle has a zero mean and equal key lengths. An empty arc shifts that mean, changing both the relative lengths and the direction of the update. These controls measure sensitivity to the representation. They do not establish that an arbitrary program library has a useful circular order.

### How many directions help?

I also kept the leading `d` whitened directions of each learned representation and compared them with simple ordered and random controls. Each entry counts hard passes. “Ordered cosines” uses the first `d` nonconstant cosine modes on the sorted grid. “Unit rows” normalizes each program’s vector of those cosines to unit length. “Fourier” uses consecutive sine and cosine pairs on the full circle. The two-dimensional case is the example above.

| Dimensions | Encoder | Fitted | Random median | Ordered cosines | Unit rows | Fourier | Shuffled Fourier median |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9 | 16 | 18 | 7 | 85 | 196 | 12 |
| 4 | 36 | 29 | 35 | 46 | 194 | 196 | 18 |
| 8 | 102 | 86 | 74 | 140 | 196 | 196 | 29.5 |
| 16 | 171 | 122 | 135 | 188 | 196 | 196 | 64 |
| 32 | 184 | 161 | 174 | 195 | 196 | 196 | 142 |
| 64 | 193 | 190 | 189 | 196 | 196 | 196 | 191 |

For the [dimension sweep](data/mirror_edits/mixture_dimensions.csv) I drew 512 Gaussian tables, centered their columns and orthonormalized by QR. I also drew 512 independent row permutations, applying each to both the encoder and Fourier tables. The [script](../scripts/mirror_dimensions.py) uses seed 9073 and reuses the same 20,200 literal program scores across trials. Only the evaluation code sees those scores. The choices use the gradient.

At 16 dimensions the encoder passed 171, ahead of all 512 Gaussian draws (best 161) and all 512 shuffled encoder tables (best 124). At 64 dimensions 50 Gaussian draws matched or exceeded the encoder. The number of query coordinates can change the conclusion about whether learned structure helps. This is an exploratory comparison on the same signals. The ordered controls use prior knowledge of the numerical edit. The circle reduces the number of query variables. Computing its gradient still uses all 101 candidate responses.

## What to take forward

1. **Measure coverage before tuning the optimizer.** The grid supplies most of the winning sources. The original atlas alone cannot produce this result.
2. **Check that equivalent programs compete fairly.** Try multiplying each candidate by a different positive scalar. Every hard SI-SNR should stay fixed. If the ranking changes, inspect the scale used inside the relaxation. The appropriate normalization will depend on the task.
3. **Measure what the gradient actually selects.** A bad starting mixture can provide a useful direction. Report hard executions, compare a simple target score and count how many different programs the selector visits.

This is one supervised development step over a fixed library. The gradient flows through weighted executions of actual filters. The final program choice and the byte decoder’s greedy decisions remain discrete. The code uses linearity and real, commuting FFT gains to cache the bank. It makes no claim of end-to-end learning, automatic role assignment or transfer to unfamiliar programs. I tried several normalizations on the same 200 development signals. The frozen test episodes stayed closed.

## Replay

The [library table](data/mirror_edits/mixture.csv) reports zero-based program indices in the order returned by `programs(bank)`, soft gaps and literal scores. The [key comparison](data/mirror_edits/mixture_keys.csv) reports winning program indices and literal gaps. Its grid index zero is request 60. The [report script](../scripts/report_mirror_mixture.py) checks the unscaled literal output of each winning pair against its FFT prediction to absolute and relative tolerances of 10⁻¹⁰.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q carrier/tests/test_mirror_mixture.py
.venv/bin/python -m scripts.report_mirror_mixture
.venv/bin/python -m scripts.mirror_dimensions
.venv/bin/python -m scripts.plot_mirror_mixture
```

These commands recompute all six library comparisons, check the recorded key selections by literal execution, and rerun the circle, cosine and Gaussian controls. To also recompute the learned keys, first complete the [local retargeting fit and encoder control](mirror_retarget.md#replay). Run the two data scripts again with `--local-keys` to verify or `--write` to regenerate their result tables.
