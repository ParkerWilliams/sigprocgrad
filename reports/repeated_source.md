# What if both nodes run the same code?

Can a gradient choose a useful edit while the decoder keeps printing the same bytes?

For [SHROOMS.md](https://github.com/xraymemory/shrooms.md/blob/main/SKILL.md) I picked [lines 400–474](https://github.com/xraymemory/shrooms.md/blob/main/MIXTURE.md#L400-L474) for the 400 updates per walk. Repeated symbols and overlapping blocks suggested two experiments.

## Repeat one program

On walk-dev 0–19, differentiate trimmed SI-SNR with respect to FFT gains at the identity. Center a `band_mask` at the strongest uphill bin, edge 0.5 Hz, widths 1, 2, 4 and 8 Hz. Execute the NumPy source. Smaller gaps to the [fixed reference](../carrier/oracle.py) are better. A narrower filter can beat it.

| Execution | Median gap | Within 3 dB |
|---|---:|---:|
| Best of four programs, once each | +23.84 dB | 0/20 |
| Same choices, each applied twice | −1.51 dB | 20/20 |
| Just the 4 Hz program twice | −1.44 dB | 20/20 |

The derivative picked the clean target's FFT peak **20/20** times. Running one filter twice squares its gain. A passing score alone cannot establish division of labor.

In the MSE-40 fixed-family free walk (20 episodes × 3 seeds), repeating the narrower mask reduced the median probe-rendered gap from 1.24 to 0.76 dB. Greedy text improved from 12.92 to 11.41 dB. The best of 16 pairings across updates 0, 60, 200 and 400 yielded a 10.76 dB median and zero successes.

## Let two imprecise programs overlap

The largest gain came on episode 4. Two greedy masks centered at 162.4 and 102.4 Hz span 77.99 and 57.94 Hz. Their bands overlap by **7.97 Hz**. Repetition gives gaps of 14.04 and 13.69 dB. Together they reach **2.22 dB**.

![Episode 4 filter responses and the advantage of the selected pair over repeating either member on each episode](figures/repeated_source.png)

## Differentiate a choice between programs

Let `w` be the partner's output, initially the raw input. For each candidate `P`, differentiate SI-SNR at zero along

```
y(t) = (1 − t) w + t P(w) / ‖P(w)‖₂
```

Rank by slope. Execute unchanged code in pairs AA, AB, CB, CD, keeping the best. The target control ranks by the trimmed target dot product with the normalized output.

| Greedy sources available | Rank once, take top four | Alternate by target | Alternate by slope |
|---|---:|---:|---:|
| 100 | 19.67 dB | 11.49 dB | 10.90 dB |
| 400 | 10.23 dB | 8.17 dB | 7.77 dB |
| 1,600 | 6.36 dB | 4.85 dB | 4.06 dB |

At 1,600 sources the slope method reached 3 dB on 8/20 episodes. Against target matching it won 7, tied 5 and lost 8. Median paired gain was zero. Two extra checks per winner showed a **2.78 dB** median gain over the better repeat.

Each method verifies four pairs. Alternation uses three extra single executions and four scans. Scanning 400 programs once beat scanning 100 four times. Each cached greedy program needs one offline impulse execution. This shortcut uses linear, commuting filters. Retrieval leaves the latent-walk gate open.

## Does B depend on A?

At 1,600 sources, six programs played A. For the first AB choice, substitute each other A **only while ranking B**. Always score with the original A. These five extra scans and pair checks per episode changed B in 79/100 comparisons. The actual partner beat the median alternative on **18/20 episodes** (+2.28 dB median paired gain). Target matching also benefited (+1.90 dB). Both smaller libraries showed zero median gain.

## How to try this on code edits

For each legal edit, execute one node to get `m_edit`. Rank by `dot(∂S/∂m, m_edit − m)`, where `m` is its current output and `S` is the task score. Large edits can reverse this local prediction. Verify the top choices in the full pipeline.

Log `S(AB) − max(S(AA), S(BB))`. Also run a control sharing one latent from update zero to separate the value of two passes from choosing different code.

## Reproduce

Run the [diagnostic](../scripts/repeated_source.py) without flags for the first table using the local walk-dev episodes and oracle cache. [Results](data/repeated_source.json) use oracle values only for gaps. The full replay and plot below also require the separate latent1 study's local walk JSON and `atlas/exact-*.npz` files. Those inputs are outside this commit.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.repeated_source \
  --walk runs/latent1/base1-fixed-free.json --atlas runs/latent1/atlas \
  > reports/data/repeated_source.json
.venv/bin/python -m scripts.plot_repeated_source
.venv/bin/python -m pytest -q carrier/tests/test_repeated_source.py
```
