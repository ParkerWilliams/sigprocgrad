# How many episodes can two filters solve?

**196 of the 200 walk-dev episodes** is both the achieved count and the numerical upper bound for the current two-call grammar. A fixed rule reaches it. Center a 4 Hz band mask on the clean target's largest FFT bin, set its edge to 0.5 Hz, print it and run it twice.

The other four episodes are a useful way to diagnose a stuck optimizer. On **67, 100, 156 and 185**, the calculation below excludes *every* canonical pair at the 3 dB goal. It covers all eight families and the continuous slot ranges around the printed numbers. It uses float64 calculations with explicit slack. This is a numerical result for these four waveforms, without a formal rounding-error proof.

The [dictionary search](dictionary_search.md) reached 192. Four of its eight misses can be rescued by writing new numbers. On the other four, spending more time searching the same language cannot fix the shortfall if these bounds hold. **Report attainable coverage alongside convergence speed.** Keep the four hard inputs in the score, and track their gap separately when diagnosing search failures.

The rule returns actual source for an 8,192-sample clean waveform at 1,024 Hz.

```python
from carrier.exec_literal import run_cascade
from carrier.render import render
from scripts.mirror_depth import program

src = render(program(clean))
output = run_cascade([src, src], noisy)
```

## Change one property of the response

![Two calls stop at about minus 60 dB gain and three reach minus 90. Lowering the minimum gain alone recovers the four misses.](figures/filter_limits.png)

Let `g` be the mask before clipping and `F = 0.0316` the [current floor](../carrier/config.py). Repetition raises both the shape and the floor to a power. The two middle rows separate those effects. Every row uses the same printed center, width and softness. Gap means the fixed ±2 Hz [brick-wall reference](../carrier/oracle.py) minus achieved SI-SNR. Negative values beat the reference.

| Response at each frequency | 3 dB passes | Median gap | Worst gap |
|---|---:|---:|---:|
| Two actual calls, `max(g², F²)` | 196 | −1.381 | +4.126 |
| Lower floor only, `max(g², F³)` | **200** | −3.082 | −1.464 |
| Steeper edge only, `max(g³, F²)` | 196 | −1.675 | +4.232 |
| Three actual calls, `max(g³, F³)` | **200** | −3.713 | −1.826 |

Changing the floor alone recovered all four misses. Changing only the edge missed the same four. The last three rows are diagnostic controls outside the two-call benchmark. The [script](../scripts/mirror_depth.py) checks both diagonal cases against literal source. It leaves the grammar and benchmark unchanged.

The [width sweep](data/mirror_edits/depth.csv) covers 15 widths from 1 to 12 Hz. Even selecting the best width per episode for the twice-run mask gave 196 passes. Three calls passed all 200 at every tested width from 2 to 8 Hz. This uses the clean target for supervision. The [earlier direct baseline](copied_widths.md) used a gradient to pick the bin, agreeing on 199 of 200 centers and yielding the same pass count.

## How close were the misses?

| Episode | Printed center (Hz) | Two calls (dB) | Lower floor only | Three calls |
|---|---:|---:|---:|---:|
| 67 | 85.12 | +3.947 | −3.101 | −3.789 |
| 100 | 91.25 | +3.139 | −1.944 | −2.477 |
| 156 | 157.5 | +3.072 | −3.362 | −4.334 |
| 185 | 106.8 | +4.126 | −2.503 | −3.261 |

These are gaps for one rule. A better legal pair on episode 100 gets to **+3.020734 dB**. Run `band_mask(48.16, 90.03, 0.5)` followed by `band_mask(91.18, 3.984, 0.5)`. Repeating the first gives +14.781 dB. Repeating the second gives +3.120. This example helped tune the calculation and is a [literal regression test](../carrier/tests/test_mirror_limits.py). The bound excludes +3.001 dB and better. It leaves the exact optimum open.

## How to exclude a whole set of programs

The [literal programs](../carrier/render.py) multiply real, nonnegative FFT gains. Let `H` be the product of the two gains. Divide each resonator by four since SI-SNR is invariant to this scaling. Each individual gain now lies in `[F, 1]`. With `X = rfft(x)`, write

```text
y   = trim(irfft(X H))
t   = trim(clean) / ‖trim(clean)‖
a   = ⟨t, y⟩
r   = y − a t
τ   = 10^(-(reference_dB − 3.001) / 20)
```

A pass even at this slightly easier threshold requires `‖r‖ ≤ τ |a|`. For a proposed sign `σ` of `a`, find a vector `q` perpendicular to `t` with norm at most one. If the following minimum is positive, that sign is impossible throughout the set.

```text
min_H ⟨q − σ τ t, y⟩ = min_H Σₖ wₖ Hₖ > 0
```

A passing output would have `⟨q, y⟩ = ⟨q, r⟩ ≤ ‖r‖ ≤ σ τ a`. That's the contradiction. Both signs matter because the metric squares the projection.

The [witness code](../scripts/mirror_witness.py) searches for a direction by fitting the target with a scaled, relaxed response. It tries the normalized residual. For the negative sign it builds a direction that isolates the target bin using a linear solve on the discarded samples. Neither optimizer needs to find the best direction. Only the final inequality counts. The checker zero-pads the vector on the **actual 256 discarded samples at each end** and combines both halves of a complex FFT to obtain the coefficients. This keeps the metric's trim in the calculation.

For a box of gains, the minimizing response takes the lower endpoint wherever `w ≥ 0` and the upper endpoint elsewhere. On a nondecreasing segment with common bounds, the vertices are single steps, including the two constant responses. The minimum is the cheapest suffix. A failed check either subdivides the region or stops the run as inconclusive.

## Which responses are in the calculation?

The following is the coverage argument for the [envelopes](../scripts/mirror_envelopes.py) and [case driver](../scripts/mirror_limits.py). All frequencies are in Hz. Let `c` be the target peak bin, `k` the largest input bin, and `v = H(c)`. On these inputs `c ≥ 85` and `1.125 ≤ k ≤ 1.5`. A **narrow** mask here means its clipped gain at 10 is exactly `F`. A **wide** mask has greater gain there. This classification depends on both the mask's location and its width.

1. Check the negative sign on the whole box `[F², 1]`. For the positive sign first exclude `H(k) ≥ 0.0025`. Each remaining filter has gain below `0.0025 / F < 0.08` at `k`. This removes resonators. A comb with fundamental at least 2.6 has gain above 0.09 there even with six teeth and maximum width. This follows by multiplying the six notch factors at distances `2.6 j − 1.5`, using `σ = 5/2.355`. Surviving combs have every tooth below 15.6. Their effect above 50 is less than `10⁻⁷` even for a pair.
2. Exclude `v ≤ 0.3` with the peak envelope below. From here on each gain at `c` is at least 0.3. This removes lowpass and Gaussian smoothing, which only decrease. A bandpass has its maximum at the geometric mean of its two edges and a mask at its center. Both must be nondecreasing up to `k` to have higher gain at `c`. A narrow mask stays at its floor all the way through 10.
3. For pairs with **no narrow mask**, check both non-masks with the slower peak envelope. For any wide mask use the stronger left-side envelope below. When both filters rise up to `k`, their product there and below is at most 0.0025. For a wide mask with a comb or bandstop, use the weaker upper bound `0.0025 / F` below `k`. A bandstop this low at `k` must have lower edge below `k`, upper edge below 101.5, and valley below 13 by the geometric-mean formula. It rises beyond `c`, giving `H ≥ F v` there. Above 101.5 it also gives `H ≥ F / (1 + (101.5/f)²)`. Allow `10⁻⁷` slack for a comb.
4. The remaining pairs have at least one narrow mask. Their peak windows use the actual logistic equations and a separate interval calculation described below.

### Peak envelopes

For each remaining smooth gain `g` above 50, `|g′| ≤ K g(1−g)` with `K = 2` for a mask and `K = 16/f` for the other non-comb families. A mask is a product of two logistic edges of opposite sign, with rate at most two. For a bandpass with factors `A,B`, the derivative is `(2 roll/f) AB(B−A)` and `|B−A| ≤ 1−AB`. Complementing gives the stop bound. The Gaussian factor in place of `2 roll` is `−2 log(g)/(1−g) ≤ 16` above the floor. The clamp adds flat pieces. Replace low combs by one on this interval, allowing the slack above.

For `u = √H`, the arithmetic-geometric mean inequality gives `|u′| ≤ K u(1−u)`. Integrate the log odds of `u` from the peak. Write

```text
L(v, R) = v / (√v + (1−√v) R)²
```

Use `R = exp(2 |f−c|)` within 6 Hz, or `exp(16 |log(f/c)|)` within 30 Hz for the slower families. For peak gain in `[l,h]` use lower bound `L(l,R)` and upper bound `L(h,1/R)`, with the comb allowance. Elsewhere retain the full box unless another constraint applies.

For a wide mask, the log odds before clipping are concave, the negative log of a sum of exponentials. On `[10,c]` the chord from the floor at 10 to the center gain remains a lower bound after capping the center at `z = logistic(logit(F) + 16(c−10)/c)`. That chord loses at most `16(c−f)/c ≤ 16 log(c/f)` going left. Thus on `[50,c]` the slower lower envelope starting at `z² v` covers up to two wide masks. Capping each factor costs at most a factor `z`.

### Where the peak needs tighter bounds

Split the spectrum into bins below 10, the 10 Hz window centered at `c` (including both endpoints), and the other bins. Independently minimizing the linear form on these pieces can only lower its minimum. The optimizing direction is fixed across all pieces.

Within the peak window write `x = f−c`. A mask is

```text
max(F, 1 / ((1 + exp(a−s x)) (1 + exp(b+s x))))
```

Here `s = 1/edge ∈ [0.1,2]`, `a = s(left_edge−c)` and `b = s(c−right_edge)`. Because each factor at the peak is at least 0.3, both log odds are at most `log(7/3) < 0.85`. Replacing values below −25 by −25 changes each edge by at most `exp(−15)` on the window. The checker subtracts this error times the number of edges and the sum of absolute weights.

- **Two narrow masks** give exactly `F²` below 10. Search all six peak parameters.
- **One narrow and one wide mask** give `F` times the wide mask below 10. Let `t` mark where its left logistic factor alone equals `F`. Since that factor exceeds `F` at 10, `t < 10`. If `t ≤ −10`, even rate 0.1 gives gain above 0.08 at `k` after accounting for the right factor, contradicting the carrier bound. Split `[−10,10]` at 3, and the rate at 0.4 and 1.4. The right factor is bounded below by `1 / (1 + exp(0.85 + s_min(f−c)))` to the left of the window. This bounds the low-frequency cost and the middle-band leakage. The peak check retains all six parameters, using the implied upper bound on the wide mask's left log odds.
- **One narrow mask and a different family** give the other gain times `F` below 10. A comb is within the slack at the peak. Elsewhere bound it from below using six notches no closer than `max(0, f−15.6)`. For the other families split their peak gain `b` at 0.935. In the high range, highpass and stop filters stay at least as high to the right. A stop turning by 2 is nondecreasing on `[2,10]`. A later stop stays at or below its value at `k` until 2. For a bandpass and `c ≥ 91`, the 100 Hz bandwidth cap forces the floor through 4. In fact its lower edge is at least `91 exp(logit(0.935)/p) − 100 ≥ 4 exp(−logit(F)/p)` for `2 ≤ p = 2 roll ≤ 16`. For lower centers use monotonicity through `k`.

For a non-comb partner, put `R = max(f/c,c/f)¹⁶` and `B(b,R) = b / (b + (1−b)R)`. Its gain is at least `B(b,R)` and at most `B(b,1/R)` by the slow log-odds inequality. For positive weights take the lower bound and for negative weights the upper bound. In both cases the **weighted** bound is convex in `b`. A tangent at the high endpoint gives an affine lower bound. Minimizing it at both endpoints, with all three mask parameters free, covers the interval.

The [interval verifier](../scripts/mirror_intervals.py) bounds values and partial derivatives over each box, including zero and the unclipped derivative at a floor crossing. It takes the stronger of a direct bound and a mean-value bound about the midpoint. A derivative with a strict sign restricts a minimum to a face. Otherwise it splits the coordinate contributing the largest uncertainty and checks both halves. A sample can disqualify a bound. Samples alone can never certify it.

## Replay and scope

The [audit](data/mirror_edits/limits.csv) has 18 cases per episode. The smallest checked linear margin was 0.0000220 against a minimum requirement of 0.0000100. The margins measure the linear expression in waveform units. The default command reconstructs the directions, partitions and inequalities before comparing with the saved audit. The tests check 1,296 pairs, including all 64 ordered family combinations and targeted corner cases, against impulse responses of executed code. In a separate sensitivity check I recomputed the linear coefficients with SciPy's extended-precision real FFT and widened the parameter radii, value bounds and derivative bounds inside the interval verifier by 10⁻⁹. All 72 cases still cleared the threshold.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.mirror_depth
.venv/bin/python -m scripts.mirror_limits
.venv/bin/python -m pytest -q carrier/tests/test_mirror_limits.py
.venv/bin/python -m scripts.plot_mirror_limits
```

These checks use the current [slot limits](../carrier/grammar.py), the canonical real, zero-phase filters, two calls in series, and the [trimmed metric](../carrier/metrics.py). They say nothing about arbitrary NumPy functions, other grammars, decoder training or generalization. These are development results. The frozen test set remains closed.
