"""Select an actual frozen-decoder program using the noisy waveform alone.

This is a narrow control for the benchmark's known signal band. All program
generation happens offline. The original clean target appears only in the
supervised comparisons and in evaluation, never in lookup or restore.
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from carrier.oracle import oracle_cap
from carrier.render import parse
from carrier.signals import make_episode
from scripts.mirror_noise import DRAWS, redraws
from scripts.mirror_pairs import DATA
from scripts.mirror_prefix import CENTERS
from scripts.mirror_readout import literal_source
from scripts.repeated_source import uphill_bin
from scripts.report_mirror_prefix import verify_table
from scripts.report_mirror_retarget import lineage, load_attempts, published_grid
from scripts.report_mirror_widths import write_csv

TABLE = DATA / "retarget_lookup.csv"
FREQ = np.fft.rfftfreq(SIGNAL.n, 1 / SIGNAL.fs)
BAND = (FREQ >= SIGNAL.f_s[0]) & (FREQ <= SIGNAL.f_s[1])
RULES = ("noisy", "hann", "fixed", "gradient", "target", "full")


@lru_cache(maxsize=1)
def _grid():
    sources = published_grid()
    if any(src is None or parse(src).name != "band_mask" for src in sources):
        raise ValueError("expected a complete canonical mask grid")
    return sources, np.array([parse(src).slots[0] for src in sources])


def peak(x):
    """Largest Fourier magnitude inside the known signal band, in Hz."""
    x = np.asarray(x)
    if x.shape != (SIGNAL.n,) or not np.isrealobj(x) or not np.isfinite(x).all():
        raise ValueError(f"expected {SIGNAL.n} finite real samples")
    magnitude = abs(np.fft.rfft(x))
    k = int(np.argmax(np.where(BAND, magnitude, -np.inf)))
    if magnitude[k] <= 0 or not np.isfinite(magnitude[k]):
        raise ValueError("no finite energy in the signal band")
    return float(FREQ[k])


def closest(hz):
    return int(np.argmin(abs(_grid()[1] - hz)))


def lookup(x):
    """Reconstruct the selected greedy source from its published slot values."""
    return _grid()[0][closest(peak(x))]


def lookup_latent(x):
    """Also return the actual vector from a local fit, checking its source."""
    j = closest(peak(x))
    data = load_attempts()
    _, panels = lineage(data)
    i = panels["neighbor"][CENTERS[j]]
    src = literal_source(data["ids"][i])
    if src != _grid()[0][j]:
        raise ValueError("local decoder result differs from the published choice")
    return data["z"][i].copy(), src


def restore(x):
    """Run the selected unmodified source twice on an 8,192-sample 1,024 Hz input."""
    src = lookup(x)
    return run_cascade([src, src], np.asarray(x))


def evaluate(episode):
    """Recompute both the lookup and the fixed reference on each fresh draw."""
    sources, _ = _grid()
    start = closest(peak(episode.x))
    chosen, gaps = [], []
    for ep in (episode, *redraws(episode)):
        x, s = ep.x, ep.s
        indices = [closest(peak(x)), closest(peak(x * np.hanning(len(x)))), start,
                   closest(FREQ[uphill_bin(x, s)]), closest(peak(s)),
                   closest(FREQ[abs(np.fft.rfft(x)).argmax()])]
        cap = oracle_cap(ep)
        scores = {j: cap - si_snr(run_cascade([sources[j], sources[j]], x), s)
                  for j in set(indices)}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("non-finite literal score")
        chosen.append(indices)
        gaps.append([scores[j] for j in indices])
    chosen, gaps = np.array(chosen), np.array(gaps)
    for i, rule in enumerate(RULES):
        fresh = gaps[1:, i]
        yield dict(episode=episode.seed, rule=rule, request=CENTERS[chosen[0, i]],
                   gap=round(float(gaps[0, i]), 9), hits=int((fresh <= 3).sum()),
                   redraw_med=round(float(np.median(fresh)), 9),
                   same_as_original=int((chosen[1:, i] == chosen[0, i]).sum()),
                   same_as_gradient=int((chosen[1:, i] == chosen[1:, RULES.index("gradient")]).sum()))


def run(write):
    results = [r for i in range(SIGNAL.walk_dev_seeds[1]) for r in evaluate(make_episode(i))]
    if write:
        write_csv(TABLE, results)
    verify_table(TABLE, results)
    control = [r for r in results if r["rule"] == "gradient"]
    for name in RULES:
        arm = [r for r in results if r["rule"] == name]
        print(name, sum(r["gap"] <= 3 for r in arm), np.median([r["gap"] for r in arm]),
              sum(r["request"] == c["request"] for r, c in zip(arm, control, strict=True)),
              sum(r["hits"] for r in arm), sum(r["hits"] == DRAWS for r in arm),
              sum(r["same_as_original"] for r in arm), sum(r["same_as_gradient"] for r in arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rebuild the lookup diagnostics")
    run(parser.parse_args().write)
