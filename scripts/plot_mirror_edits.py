"""Plot a literal symmetry counterexample and cumulative walk-dev hit rates."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.plot_mirror_widths import AMBER, BLUE, GRID, INK, MUTED, TEAL
from scripts.report_mirror_edits import BUDGETS, STENCILS, WALKS


def main():
    arms, scan = (np.genfromtxt(p, delimiter=",", names=True, dtype=None) for p in (WALKS, STENCILS))
    example = scan[scan["episode"] == 17][0]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})
    fig = plt.figure(figsize=(13, 5.7), facecolor="white")
    fig.text(0.05, 0.92, "Which edits are worth executing?", weight="bold", fontsize=19)
    fig.text(0.05, 0.857, "Each proposal changes the numbers in real NumPy code. "
             "A walk keeps a change only when the printed pair improves the score.",
             color=MUTED, fontsize=11)
    fig.text(0.05, 0.75, "Episode 17   /   Change in SI-SNR", weight="bold", fontsize=13)
    fig.text(0.52, 0.75, "Walk-dev   /   Reached the 3 dB goal", weight="bold", fontsize=13)
    left = fig.add_axes([0.05, 0.258, 0.41, 0.42])
    left.set(xlim=(-13.1, 2.3), ylim=(-0.6, 4.7))
    left.set_axis_off()
    left.axvline(0, color=INK, lw=1)
    labels = ["Raise one", "Lower one", "Opposite", "Raise both", "Lower both"]
    for y, key in enumerate(["plus", "minus", "opposite", "both_plus", "both_minus"]):
        v = example[key]
        color = TEAL if v > 0 else AMBER
        left.barh(4 - y, v, height=0.42, color=color)
        left.text(-13.1, 4 - y, labels[y], va="center", color=INK, fontsize=10.5)
        left.text(2.3, 4 - y, f"{v:+.2f}", va="center", ha="right", color=color, weight="bold")
    fig.text(0.05, 0.158, "The same two center changes hurt individually.", color=INK, weight="bold")
    fig.text(0.05, 0.107, "Applying both at once gains 0.42 dB.", color=TEAL, weight="bold")
    right = fig.add_axes([0.565, 0.255, 0.39, 0.425])
    right.spines[:].set_visible(False)
    right.set(xlim=(0.85, 450), ylim=(0, 104), xscale="log")
    right.set_xticks(BUDGETS[1:], labels=list(map(str, BUDGETS[1:])))
    right.tick_params(length=0, pad=6)
    right.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    right.grid(axis="y", color=GRID)
    styles = [("random", "Random", MUTED, "--"), ("additive", "Additive", AMBER, "-"),
              ("target", "Target", BLUE, "--"), ("slope", "Joint", TEAL, "-")]
    for name, label, color, ls in styles:
        r = arms[arms["rule"] == name]
        hit = [100 * np.mean(r[f"gap_{step}"] <= 3) for step in BUDGETS[1:]]
        right.plot(BUDGETS[1:], hit, label=label, marker="o", lw=2.2, ms=4, ls=ls, color=color)
    right.set_xlabel("Proposal rounds (log scale)", labelpad=7)
    right.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.29),
                 fontsize=9, columnspacing=1.3, handlelength=1.8)
    fig.savefig(Path("reports/figures/mirror_edits.png"), dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
