"""Show the stopband and transition controls for the fixed 4 Hz mask."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.mirror_depth import TABLE, gains
from scripts.plot_mirror_widths import AMBER, BLUE, GRID, INK, MUTED, TEAL
from carrier.grammar import Program


def main():
    data = np.genfromtxt(TABLE, delimiter=",", names=True)
    data = data[data["width"] == 4]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})
    fig = plt.figure(figsize=(13, 5.65), facecolor="white")
    fig.text(0.05, 0.913, "What does a third call buy?", fontsize=20, weight="bold")
    fig.text(0.05, 0.846, "A 4 Hz mask centered on the clean target’s largest FFT bin. "
             "The middle two rows change one part of the response at a time.",
             color=MUTED, fontsize=11)
    fig.text(0.05, 0.74, "Gain after repeated calls", weight="bold", fontsize=13)
    fig.text(0.465, 0.74, "Gap on all 200 development episodes", weight="bold", fontsize=13)
    fig.text(0.95, 0.74, "Passed", ha="right", weight="bold", fontsize=11)
    ax = fig.add_axes([0.096, 0.235, 0.305, 0.438])
    right = fig.add_axes([0.618, 0.235, 0.272, 0.438])
    for plot in (ax, right):
        plot.spines[:].set_visible(False)
        plot.tick_params(length=0, pad=6)
    ax.set(xlim=(0, 6.5), ylim=(-97, 5), yticks=[0, -30, -60, -90])
    ax.set_xlabel("Distance from the printed center (Hz)", labelpad=8)
    ax.set_ylabel("Gain (dB)")
    ax.grid(axis="y", color=GRID)
    x = np.linspace(0, 6.5, 300)
    g2, _, _, g3 = gains(Program(6, (100, 4, 0.5)), x + 100)
    for value, color, y, label in ((g2, BLUE, -53, "Two calls"), (g3, TEAL, -83, "Three calls")):
        ax.plot(x, 20 * np.log10(value), lw=2.6, color=color)
        ax.text(6.36, y, label, ha="right", weight="bold", color=color)
    right.set(xlim=(-12, 5.5), ylim=(-0.48, 3.5), yticks=[], xticks=[-12, -9, -6, -3, 0, 3])
    right.set_xlabel("Gap to reference (dB)   ·   lower is better", labelpad=8)
    right.grid(axis="x", color=GRID, lw=0.65)
    right.axvline(3, color=AMBER, ls="--", lw=1.6)
    right.text(3, 3.58, "Goal", ha="center", weight="bold", color=AMBER, fontsize=9)
    jitter = np.random.default_rng(424).uniform(-0.20, 0.20, len(data))
    for y, label, name, color in ((3, "Two calls", "two", BLUE),
                                  (2, "Deeper floor only", "deeper_floor", MUTED),
                                  (1, "Steeper edge only", "steeper", MUTED),
                                  (0, "Three calls", "three", TEAL)):
        gaps = data[name]
        if min(gaps) < -12 or max(gaps) > 5.5:
            raise ValueError("gap outside plotting range")
        right.text(-12.9, y, label, ha="right", va="center", weight="bold", color=color)
        right.scatter(gaps, y + jitter, s=9, lw=0, color=color, alpha=0.31, zorder=2)
        bad = gaps > 3
        right.scatter(gaps[bad], y + jitter[bad], s=20, lw=0, color=AMBER, zorder=3)
        right.plot([np.median(gaps)] * 2, [y - 0.26, y + 0.26], color=INK, lw=2.1)
        right.text(9.3, y, str(sum(~bad)), va="center", ha="right", color=color,
                   fontsize=12, weight="bold")
    fig.text(0.05, 0.047, "Only the two-call row follows the benchmark rules.", weight="bold", color=INK)
    fig.text(0.465, 0.047, "Dark ticks mark medians. Orange points miss the 3 dB goal.", color=MUTED)
    fig.savefig(Path("reports/figures/filter_limits.png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
