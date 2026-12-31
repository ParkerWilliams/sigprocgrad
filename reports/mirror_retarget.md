# One frozen decoder, 101 exact programs

A latent vector that prints a useful program can serve as a starting point for its edits. I took **one** vector from the [prefix experiment](mirror_prefix.md). Its ordinary greedy output includes this line.

```python
    f0, bw, edge = 108.2, 4.05, 0.5008
```

I kept the last two values, requested a grid of 101 centers including the original, and differentiated the decoder’s next-byte scores with respect to the latent alone. **All 101 complete programs matched the requested source byte for byte** when the frozen MSE-40 decoder started from BOS. The optimizer saw the desired text through the assignment. The decoder supplied the rest of the body. There was no token forcing at readout, source repair, weight update or training run.

Choosing one of those programs from the **noisy input alone** and running it twice passed **196 of 200** development episodes. That matches the [numerical upper bound for two canonical filters](filter_limits.md). The lookup relies on a strong property of this benchmark. The desired tone lies between 60 and 160 Hz and the much louder carrier lies between 1 and 4 Hz.

This tests whether a known edit can survive the model. The desired assignment has to come from somewhere. Here a previous experiment supplied a useful mask, and I explicitly designed a frequency grid. A hand-written grid with the same numbers gives the same outputs. The new result is that the original greedy decoder can express every member of it.

## Try the input-only lookup

The [lookup](../scripts/mirror_lookup.py) expects 8,192 samples at 1,024 Hz. It reads the input waveform and reconstructs the emitted canonical source from the reported slot values. I checked every reconstructed string against the corresponding greedy output. No checkpoint is required for this example. For the output alone, call `scripts.mirror_lookup.restore(x)`.

```python
from carrier.exec_literal import run_cascade
from carrier.signals import make_episode
from scripts.mirror_lookup import lookup

x = make_episode(1).x
source = lookup(x)
restored = run_cascade([source, source], x)
```

On episode 1 the largest in-band Fourier magnitude lies at 114.875 Hz. The nearest printed center is 115.2 Hz. Running that mask twice gives a gap of **+0.941 dB**. Gap is the fixed [brick-wall score](../carrier/oracle.py) minus achieved SI-SNR. At most 3 dB passes. The clean target is used for evaluation.

With the original [checkpoint](gpu_encoder_supervision_manifest.json) and a [local fit](#replay), re-decode the selected 64-dimensional vector without supplying a single target byte.

```python
import torch
from carrier.tokenizer import decode
from scripts.mirror_lookup import lookup_latent
from scripts.mirror_prefix import load_frozen

z, source = lookup_latent(x)
_, decoder = load_frozen()
tokens = decoder.greedy(torch.from_numpy(z)[None])[0]
assert decode(tokens.numpy()) == source
```

## How to move one latent to a new program

Request the correct next byte at every position through the newline ending the assignment. For each competitor, penalize the square of the shortfall if the requested byte leads by less than 0.04 logits. Add `0.0001 ‖z − z₀‖²`. A positive minimum lead means every requested byte wins given its desired history. That is a [sufficient condition](mirror_prefix.md#a-differentiable-condition-for-a-discrete-choice) for greedy decoding to follow the prefix, up to numerical precision.

```python
from carrier.tokenizer import decode
from scripts.mirror_prefix import fit_prefix, load_frozen
from scripts.mirror_retarget import donor, goal

_, decoder = load_frozen()
initial, original = donor()
wanted, prefix = goal(original, 115)
fit = fit_prefix(decoder, initial, prefix, budget=100)
printed = decode(decoder.greedy(fit.z[None])[0].numpy())
print(fit.margin, printed == wanted)
```

There is one request for each integer `m` from 60 to 160. Centers are `m + 0.14` below 100 and `m + 0.2` otherwise, to keep four significant digits. The first and last centers are 60.14 and 160.2 Hz. These are the same requests as in the earlier study, with the width and edge inherited from the 108 Hz result. Its 4.05 Hz width and 0.5008 Hz edge were close to the [useful 4 Hz setting](filter_limits.md). I chose them during development after seeing earlier performance.

Each fit uses L-BFGS-B without box bounds, with up to 100 evaluations including line search. Take the first vector whose minimum lead reaches 0.005 or keep the best minimum reached. Every restart resets the distance penalty around its new starting vector. No episode information enters the [fitting loop](../scripts/mirror_retarget.py).

| Stage | Requests fit | Evaluations | Exact programs on grid | Direct passes / 200 |
|---|---:|---:|---:|---:|
| Start all requests from the one donor vector | 101 | 4,939 | 84 | 188 |
| Continue the low-margin requests from their best vectors | 24 | 1,059 | 100 | 196 |
| Restart the two remaining low margins from a nearby success | 2 | 169 | **101** | **196** |
| Alternative continuation with a narrower margin | 24 | 961 | 95 | 191 |

For this table, “Direct” uses the supervised score gradient’s strongest uphill FFT bin. It runs the program for the nearest requested center twice. The next section compares this with a rule that uses only the noisy input. Each row uses the best minimum margin so far for each request. Actual emitted programs are scored even if they differ from the request. Invalid programs count as misses. The last row branches off the first row. It has the same starting points and budget as the second row.

Seven of the first 84 exact programs had positive margins below 0.005. That is why 24 requests continued. At the next stage 143 printed `143.3, 4.06, 0.5008` and 144 printed the right values with a lead of just 0.0031. For each, I restarted from the already successful string with fewest differing bytes through the assignment, breaking ties by grid distance then integer. The starts were 142 for 143 and 145 for 144. Both new attempts printed the right code.

In a four-request pilot (94, 100, 124, 141), [multiplying logits by five inside the loss](../scripts/mirror_sharpen.py) corrected all four. This lowers the effective margin target to 0.008, stopping threshold to 0.001 and relative distance penalty by a factor of 25. On the full comparison it produced **18 of 24** exact programs, versus **23 of 24** with ordinary continuation. I used the ordinary continuation and two restarts for the final grid. Its 6,167 evaluations took about 478 single-thread CPU seconds, excluding initial model load, the earlier donor search and greedy verification.

## What the frequency rule contributes

The noisy-input rule chooses the strongest Fourier bin in the known signal band and then the nearest printed center. All variants below use the same 101 final programs. Each runs one program twice. None of the emitted numbers are edited.

| How the program is chosen | Original passes / 200 | Fresh passes / 3,200 | All 16 redraws / 200 |
|---|---:|---:|---:|
| Noisy input, 60–160 Hz | 196 | 3,133 | 190 |
| Noisy input, Hann window in the same band | 196 | 3,133 | 190 |
| Keep the original noisy-input choice for every redraw | 196 | 3,133 | 190 |
| Strongest uphill bin using the clean target | 196 | 3,133 | 190 |
| Clean target’s strongest in-band bin | 196 | 3,133 | 190 |
| Noisy input, strongest bin anywhere | 2 | 32 | 2 |

The noisy-input lookup used 84 of the 101 programs on the original signals. It and the supervised rule selected the same program on 199 episodes. Both passed the remaining episode, 132. The Hann-window rule agreed with the supervised choice on all 200. The unrestricted rule always selected the lowest grid entry. It followed the carrier. The frequency prior does real work.

The [fresh-noise check](data/mirror_edits/retarget_lookup.csv) uses the [same 16 draws per episode](mirror_edits.md#does-it-survive-different-noise) as the joint-edit study, recomputing the reference on each draw. The noisy-input selector changed its choice on just one of 3,200 redraws. These are the same underlying tones, amplitudes and phases. It remains an open question how this would transfer to multiple tones or an unknown signal band.

On the original episodes the median gap was **−1.185 dB**. The four misses were 67 (+3.934), 100 (+3.107), 156 (+3.198) and 185 (+4.437). The earlier [numerical exclusions](filter_limits.md) apply to the specific original waveforms. For example, episode 100 passed on 14 of 16 fresh noise draws.

For comparison the [episode table](data/mirror_edits/retarget_scores.csv) also ranks normalized twice-run outputs by slope at the identity. One such check reached 183, and keeping the better of the top two reached 196. All methods here use only the 200 development episodes. They leave the frozen test set closed. The original end-to-end latent-walk criterion remains separate.

## Are nearby programs neighbors?

I took the exact 101 strings produced by the fitted vectors, ran each string through the original encoder and let the same decoder print from scratch. **None of the 101 strings round-tripped exactly.** All 101 outputs were valid, but only 14 were distinct. The median Euclidean distance between the two vectors representing the same requested string was 2.51.

| Vectors for the same 101 strings | Exact outputs | Distinct valid outputs | Nearest one step away | Nearest shares units digit | Median distance at 1 step | At 10 steps |
|---|---:|---:|---:|---:|---:|---:|
| Frozen encoder | 0 | 14 | 93 | 4 | 0.01272 | 0.07024 |
| Fitted through frozen decoder | 101 | 101 | 12 | 73 | 1.98798 | 1.57921 |

These are Euclidean nearest neighbors among the other 100 vectors in the same row. For example, the closest fitted vector to the 69 request was 89. One grid step changes the requested integer by one. The 99 to 100 transition also changes the fractional part.

![For the fitted vectors, the nearest other latent often shares the units digit. Median latent distance at ten steps is smaller than at one step.](figures/mirror_retarget.png)

### What survives interpolation and storage?

For every interior request `m`, I averaged the two fitted vectors at `m − 1` and `m + 1`, then greedily decoded that midpoint. I repeated the check using `m − 10` and `m + 10`. For storage I rounded just the fitted vector to each type and converted it back to float32 before decoding. All four checks used unchanged float32 weights and started at BOS.

| Input to the decoder | Tested | Canonical masks | Exact programs | Median absolute center error |
|---|---:|---:|---:|---:|
| Midpoint of neighbors one step either way | 99 | 98 | 10 | 1.0 Hz |
| Midpoint of neighbors ten steps either way | 81 | 80 | 10 | 6.4 Hz |
| Fitted vector stored as float16 | 101 | 101 | 101 | 0 Hz |
| Fitted vector stored as bfloat16 | 101 | 100 | 96 | 0 Hz |

Error compares the printed frequency with the requested center among canonical masks. It misses some large changes to the other two numbers. For example, storing request 124 as bfloat16 left the frequency at 124.2 but changed the width from 4.05 to 40.14 Hz. The local fit keeps the original float32 vectors.

The midpoint check describes this fitted grid. It uses already optimized neighbors and tests no new signal distribution. Averaging can change the function even when it gets the first number right. For example, the midpoint for 61 printed `61.14, 4.006, 0.5005`.

### What to measure next

Here the frozen encoder often put adjacent frequencies together, while the fitted vectors reliably printed specific numbers. The contrast concerns this template, this checkpoint and these solutions. Many different vectors could print the same code.

For an editing interface, specify the desired change, optimize the margins of the requested bytes, then check both the literal source and its execution. For a future encoder training run, one testable change is to add the same margin loss on the numerical assignment to the existing numerical supervision. Track exact greedy round trips and physical interpolation separately. A model could improve one while losing the other.

## Replay

The [fit table](data/mirror_edits/retarget.csv) reports the 151 attempts, including one invalid output. The [geometry table](data/mirror_edits/retarget_geometry.csv) reports neighbors and all 382 midpoint and storage readouts. The public replay reconstructs the canonical programs from the slots, verifies the selection and scores, and checks the geometry table for consistency. The intermediate model arrays stay in the local run directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.report_mirror_retarget
.venv/bin/python -m scripts.mirror_lookup
.venv/bin/python -m scripts.mirror_geometry
.venv/bin/python -m pytest -q carrier/tests/test_mirror_retarget.py
```

For the full experiment, supply the MSE-40 checkpoint from the [prefix study](mirror_prefix.md#replay). The following commands refit the vectors from the earlier donor and regenerate the result files. The [geometry script](../scripts/mirror_geometry.py) repeats the encoder control and actual greedy decodes. The last two commands independently verify those local results against the model.

```bash
model=runs/gpu_encsup_v1/checkpoints/arm1_mse_w40_final.pt
.venv/bin/python -m scripts.mirror_retarget
.venv/bin/python -m scripts.mirror_sharpen
.venv/bin/python -m scripts.report_mirror_retarget --runs runs/mirror/retarget
.venv/bin/python -m scripts.mirror_lookup --write
.venv/bin/python -m scripts.mirror_geometry --write
.venv/bin/python -m scripts.plot_mirror_retarget
.venv/bin/python -m scripts.report_mirror_retarget --checkpoint "$model"
.venv/bin/python -m scripts.mirror_geometry --checkpoint "$model"
```

Fitting resumes from local records in `runs/mirror/retarget`. Start in a checkout with that directory absent for a fresh fit. CPU times and small margins can vary with hardware and package versions. The [fit verification](../scripts/report_mirror_retarget.py) uses the saved float32 vectors to separate decoder replay from optimizer reproducibility.
