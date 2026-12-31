# A frequency neither program prints

On episode 1 the most promising frequency is **114.875 Hz**. The closest center in 182 decoded band masks is 1.925 Hz away. What if each program only has to get one edge right?

Take two masks from the decoder. Leave both centers and both edge settings alone. Copy a bandwidth into each from another program the same decoder printed. The resulting pair meets the 3 dB goal on **176 of 200 development episodes**. The best possible pairing of the unchanged library meets it on **63**.

This follows [the first 20-episode study](repeated_source.md). For the longer pass I used the 300-line setting of [SHROOMS.md](https://github.com/xraymemory/shrooms.md/blob/main/SKILL.md), starting at [line 1600](https://github.com/xraymemory/shrooms.md/blob/main/MIXTURE.md#L1600-L1899) for the 1,600 decoder outputs. The recurring shapes on either side of a gap suggested measuring what two imperfect programs can leave between them. The evidence comes from executing the programs below.

## Two edits, one passband

These are the actual changes on episode 1. IDs are zero-based rows of the [decoder table](data/mirror_edits/greedy_programs.csv), excluding the header. Each line is the parameter assignment inside a [rendered NumPy function](../carrier/render.py).

```diff
# A, source 1384, bandwidth from 77
-    f0, bw, edge = 130.2, 20.6, 0.9649
+    f0, bw, edge = 130.2, 34.62, 0.9649

# B, source 159, bandwidth from 1358
-    f0, bw, edge = 102.4, 57.94, 0.9169
+    f0, bw, edge = 102.4, 28.92, 0.9169
```

A supplies the lower edge at 130.2 − 34.62/2 = **112.89 Hz**. B supplies the upper edge at 102.4 + 28.92/2 = **116.86 Hz**. Their nominal overlap is 3.97 Hz wide, centered exactly at 114.875 Hz. The actual gain is the product of two soft masks.

Repeating A gives an 11.09 dB gap. Repeating B gives 10.62 dB. Even the best unchanged pair is 7.24 dB away. The edited pair gets to **2.31 dB**.

![Episode 1 measured mask gains and the narrow region where both pass the signal. Across 200 episodes the paired edit clears the goal 176 times and the best repeated edited mask clears it 82 times.](figures/copied_widths.png)

## How much does better search buy?

The frozen MSE-40 decoder produced 1,600 complete programs at exact training-bank anchors. Of those, 1,458 have distinct source text. Each of these filters acts by multiplying real FFT gains, so order is immaterial. Including repeats gives **1,063,611 possible pairs per episode**.

I compared four alternating gradient choices (AA, AB, CB, CD) with the optimum over that entire set. The four choices account for 56 of the 63 attainable successes. On the other 137 episodes even perfect selection among these particular programs falls short. This limits what a better ranking rule alone can achieve **on this bank**. Other latents could decode to useful programs outside it.

Then I gave repetition a larger library. The 182 masks contain 181 distinct (center, edge) combinations and 144 distinct bandwidths. Recombining them gives **26,064** legal masks. I allowed the best possible repeated mask from that whole set on every episode. It reaches the goal 82 times. Choosing two different edges has room to matter even when the two methods can use exactly the same printed numbers.

## Choosing the edges

1. Differentiate trimmed SI-SNR with respect to real FFT gains at the raw input. Use the strongest uphill bin in the legal center range. Call its frequency `k`.
2. For a desired width `W`, look on each side of `k` for mask centers `c` within 25% of it. The nearby centers keep the far edge from sliding toward DC. For each template, find the closest printed bandwidth to `W + 2|c − k|`.
3. For each side, take the template with the smallest error at its inner edge. If the edge misses its intended position by `d` Hz and the printed softness is `e`, the cost is `|d| + 2e log(1 + exp(−|d|/e))`. This is the integrated absolute error of a single logistic transition against an ideal step. It accounts for rounding and softness. It ignores the distant edge and the gain floor.
4. Render the new source and execute both functions in series. The single proposal uses `W = 4` Hz. A second version tries 1, 2, 4 and 8 Hz and retains the best literal score.

The rule compares scalar edge positions before executing a pair. It uses the clean target waveform for supervision and never receives the true tone frequency or the reference score. The 4 Hz choice uses knowledge of this benchmark's reference width.

## Results

The first 20 walk-dev episodes informed the design. The other 180 extend the development check. Every entry below gives the median gap in dB followed by the number within 3 dB. Gap is [fixed brick-wall reference](../carrier/oracle.py) minus [trimmed SI-SNR](../carrier/metrics.py). Smaller is better. Negative values are possible.

| Method | Original 20 | Additional 180 | All 200 |
|---|---:|---:|---:|
| Best unchanged repeat | 6.46 · 2 | 5.80 · 17 | 5.87 · 19 |
| Four alternating gradient choices | 4.06 · 8 | 4.52 · 48 | 4.49 · 56 |
| Best unchanged pair | 4.06 · 9 | 4.16 · 54 | 4.16 · 63 |
| Best repeated mask after a width copy | 3.44 · 8 | 3.43 · 74 | 3.43 · 82 |
| Two width copies, one 4 Hz proposal | **0.56 · 18** | **0.80 · 158** | **0.76 · 176** |
| Two width copies, best of four | 0.51 · 18 | 0.71 · 161 | 0.66 · 179 |
| Write a 4 Hz mask directly and repeat it | −1.44 · 20 | −1.38 · 176 | −1.38 · 196 |

On the additional 180, the single proposal recovered 104 successes and lost none versus the best unchanged pair. The median **paired** improvement was 3.10 dB (95% bootstrap interval 2.37 to 3.59, 10,000 resamples of episodes). Against the best edited repeat it recovered 86 and lost two. These are reachability comparisons. The exhaustive controls have much larger search budgets.

**How much credit goes to the gradient?** It chose the clean target's largest FFT bin on 199 of 200 episodes. Using the target peak directly also gave 176 successes. A simpler task-specific solution still wins if we allow new numbers. Directly writing that 4 Hz mask at the uphill bin with 0.5 Hz edges, then running it twice, succeeds 196 times.

The fixed pair missed on 24 episodes. Its worst gap was 6.27 dB on episode 67. Trying all four widths still left 5.33 dB there. The useful result is that **copying existing literals changes what the system can express**. A learned decoder could select a template, a slot and a donor, then take feedback from execution. These results use a hand-written selection rule and newly composed source. The latent-walk gate remains open.

## Verification and replay

The [pair search](../scripts/mirror_pairs.py) and [width grid](../scripts/mirror_widths.py) use a bound to avoid millions of unnecessary inverse FFTs. For a trimmed output, let `a` be its projection on the unit target. To beat score `S` dB, residual norm must be below `|a| × 10^(−S/20)`. Projection onto any orthonormal set perpendicular to the target gives a lower bound on that norm. The first screening pass for pairs retains 96 frequency terms and bounds the remaining inner product by Cauchy–Schwarz. Borderline candidates stay in. All finalists get the trimmed score. Every winner is checked with the literal executor.

The [per-episode table](data/mirror_edits/coverage.csv) records template and donor IDs, all four attempted gaps, repeats and baseline winners. The [summary](data/mirror_edits/coverage.json) includes paired intervals. The program table preserves the original order of the local `atlas/exact-*.npz` greedy strings from `arm1_mse_w40_final`. Re-rendering all rows must match the archived text digest. Replay needs no model weights. Only walk-dev seeds 0–199 are regenerated. The frozen test set stays closed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Replay published winners and check the summary
.venv/bin/python -m scripts.report_mirror_widths
# Optional full unpruned check for episode 1
.venv/bin/python -m scripts.report_mirror_widths --brute 1

# Rebuild the searches, tables and chart
.venv/bin/python -m scripts.mirror_pairs
.venv/bin/python -m scripts.mirror_widths
.venv/bin/python -m scripts.report_mirror_widths --runs runs/mirror
.venv/bin/python -m scripts.plot_mirror_widths
.venv/bin/python -m pytest -q carrier/tests/test_mirror_{pairs,widths}.py
```
