"""Draw the measured responses and development coverage from committed results."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from carrier.config import SIGNAL
from carrier.render import render
from scripts.mirror_widths import copy_width, masks
from scripts.repeated_source import impulse_responses
from scripts.report_mirror_widths import TABLE

INK = "#142e3e"
MUTED = "#526d7b"
GRID = "#d4e2e6"
TEAL = "#007c70"
AMBER = "#b76015"
BLUE = "#3269ab"


def main():
    data = np.genfromtxt(TABLE, delimiter=",", names=True, dtype=None)
    episode = data[1]
    bank = masks()
    pair = [copy_width(bank, [episode["fixed_" + name], episode["fixed_" + name + "_donor"]])
            for name in ("a", "b")]
    a, b = impulse_responses([render(p) for p in pair], SIGNAL.n)
    freq = np.fft.rfftfreq(SIGNAL.n, 1 / SIGNAL.fs)
    peak = episode["gradient_bin"] * SIGNAL.fs / SIGNAL.n
    lo = pair[0].slots[0] - pair[0].slots[1] / 2
    hi = pair[1].slots[0] + pair[1].slots[1] / 2

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})
    fig = plt.figure(figsize=(12.8, 5.5), facecolor="white")
    fig.text(0.05, 0.915, "Two copied widths place a narrow passband", weight="bold", fontsize=19)
    fig.text(0.05, 0.845, "The two filters keep their original centers and edge softness. "
             "Only their printed bandwidths change.", color=MUTED, fontsize=11)
    fig.text(0.05, 0.733, "Episode 1   /   Measured gain", fontsize=13, weight="bold")
    ax = fig.add_axes([0.085, 0.23, 0.383, 0.42])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set(xlim=(82, 153), ylim=(0, 1.06), xticks=np.arange(90, 151, 10),
           yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.axvspan(lo, hi, color=TEAL, alpha=0.10)
    ax.axvline(peak, color=TEAL, linewidth=1, linestyle=":")
    ax.plot(freq, b, c=AMBER, lw=2.3)
    ax.plot(freq, a, c=BLUE, lw=2.3)
    ax.plot(freq, a * b, c=TEAL, lw=3.3)
    for p, color in zip(pair, (BLUE, AMBER), strict=True):
        mid, width, _ = p.slots
        ax.text(mid, 0.66, f"{mid:g} Hz", ha="center", weight="bold", color=color)
        ax.text(mid, 0.55, f"{width:g} Hz wide", ha="center", color=color, fontsize=9)
    ax.annotate("Both", xy=(peak + 0.8, 0.71), xytext=(peak + 6, 0.84), color=TEAL,
                weight="bold", arrowprops={"arrowstyle": "-", "color": TEAL})
    ax.set_xlabel("Frequency (Hz)", labelpad=8)
    fig.text(0.05, 0.052, f"Nominal overlap   {lo:.2f}–{hi:.2f} Hz     /     Midpoint   {peak:.3f} Hz",
             color=TEAL, weight="bold", fontsize=10)

    fig.text(0.535, 0.733, f"All {len(data)} episodes   /   Within 3 dB", weight="bold", fontsize=13)
    chart = fig.add_axes([0.535, 0.157, 0.425, 0.503])
    chart.set_axis_off()
    chart.set(xlim=(0, 1), ylim=(-0.4, 4.6))
    methods = [("gradient", "Four gradient choices", MUTED),
               ("best", "Best unchanged pair", MUTED),
               ("grid", "Best repeated edited mask", MUTED),
               ("width4", "Paired edits, one proposal", TEAL),
               ("chosen", "Paired edits, best of four", TEAL)]
    for y, (key, title, color) in enumerate(reversed(methods)):
        successes = int((data[key + "_gap"] <= 3).sum())
        chart.text(0, y + 0.185, title, fontsize=10.8, va="bottom")
        chart.text(1, y + 0.185, f"{successes} / {len(data)}", ha="right", va="bottom",
                   fontsize=10.8, color=color, weight="bold")
        chart.barh(y, 1, height=0.18, color="#e9f0f2")
        chart.barh(y, successes / len(data), height=0.18, color=color)
    fig.text(0.535, 0.052, "Search budgets differ. All scores use the printed NumPy code.",
             color=MUTED, fontsize=10)
    fig.savefig(Path("reports/figures/copied_widths.png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
