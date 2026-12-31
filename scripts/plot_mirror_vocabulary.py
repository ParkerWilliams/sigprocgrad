"""Show the four selected cascades on a single signal and the cumulative hit count."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from carrier.config import SIGNAL
from carrier.render import render
from scripts.mirror_widths import copy_width, masks
from scripts.plot_mirror_widths import AMBER, BLUE, GRID, INK, MUTED, TEAL
from scripts.repeated_source import impulse_responses
from scripts.report_mirror_vocabulary import ABLATION, STATES, TABLE


def detour(bank):
    """A losing program change alters the derivative for the other node."""
    rows = np.genfromtxt(ABLATION, delimiter=",", names=True, dtype=None)
    episode = rows[rows["episode"] == 35]
    slope = episode[episode["rule"] == "slope"][0]
    reject = episode[episode["rule"] == "reject"][0]
    steps = np.arange(4, 8)
    g = np.array([slope[f"gap_{i}"] for i in steps])
    fixed = np.minimum.accumulate([reject[f"gap_{i}"] for i in steps])

    def slots(i):
        key = (slope[f"template_{i}"], slope[f"donor_{i}"])
        return copy_width(bank, key).slots

    fig = plt.figure(figsize=(12.8, 5.1), facecolor="white")
    fig.text(0.05, 0.895, "Episode 35   /   A detour changes the next choice", weight="bold", fontsize=18)
    fig.text(0.05, 0.819, "Four pairs from the same search. Each arrow changes one program. "
             "The first change hurts the score.", fontsize=10.5, color=MUTED)
    ax = fig.add_axes([0.033, 0.13, 0.49, 0.63])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.20, 0.87, "First mask", ha="center", weight="bold")
    for x, i in ((0.5, 4), (0.855, 6)):
        c, width, _ = slots(i)
        ax.text(x, 0.94, "Second mask", ha="center", weight="bold")
        ax.text(x, 0.82, f"{c:g} Hz center\n{width:g} Hz width", ha="center", va="center",
                color=MUTED, fontsize=9.5)
    for y, i in ((0.535, 3), (0.135, 5)):
        c, width, _ = slots(i)
        ax.text(0.2, y, f"{c:g} Hz center\n{width:g} Hz width", ha="center", va="center",
                color=MUTED, fontsize=9.5)
    points = [(0.5, 0.535), (0.5, 0.135), (0.855, 0.135), (0.855, 0.535)]
    for i, (point, value, color) in enumerate(zip(points, g, [MUTED, AMBER, BLUE, TEAL], strict=True)):
        ax.text(*point, f"Choice {i + 4}\n{value:.3f} dB", ha="center", va="center",
                color="white", fontsize=10, weight="bold",
                bbox=dict(boxstyle="round,pad=0.65", facecolor=color, edgecolor="none"))
    for tail, head in [((0.5, 0.41), (0.5, 0.26)), ((0.607, 0.135), (0.748, 0.135)),
                       ((0.855, 0.26), (0.855, 0.41))]:
        ax.annotate("", xy=head, xytext=tail, arrowprops=dict(arrowstyle="->", lw=2, color=INK))
    fig.text(0.05, 0.047, "At choice 7, the first mask returns to its width at choice 4.",
             fontsize=10, color=MUTED)
    right = fig.add_axes([0.618, 0.235, 0.33, 0.45])
    right.spines[:].set_visible(False)
    right.tick_params(length=0, pad=7)
    right.set(xticks=steps, yticks=[2.95, 3, 3.05, 3.10, 3.15], xlim=(3.8, 7.21), ylim=(2.945, 3.175))
    right.set_axisbelow(True)
    right.grid(axis="y", color=GRID)
    right.axhline(3, color=TEAL, lw=1.2, ls="--")
    right.plot(steps, fixed, color=MUTED, linestyle=":", lw=2.5, label="Reject losses")
    right.plot(steps, g, color=BLUE, lw=2.2, marker="o", markersize=7, label="Take each step")
    right.scatter([5, 7], [g[1], g[-1]], c=[AMBER, TEAL], zorder=3, s=75, edgecolor="white")
    right.text(4.1, 2.985, "3 dB goal", color=TEAL, fontsize=9.5, weight="bold", va="top")
    right.set_ylabel("Gap (dB)", labelpad=8)
    right.set_xlabel("Choice", labelpad=5)
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
    fig.text(0.572, 0.047, "Only the pair at choice 7 clears the goal in these four steps.",
             fontsize=10, color=MUTED)
    fig.savefig(Path("reports/figures/dictionary_detour.png"), dpi=165)
    plt.close(fig)


def main():
    table = np.genfromtxt(TABLE, delimiter=",", names=True, dtype=None)
    r = table[table["rule"] == "slope"]
    sample = r[r["episode"] == 1][0]
    bank = masks()
    sources = [render(copy_width(bank, [sample[k], sample[k + "_donor"]])) for k in "abcd"]
    gains = dict(zip("abcd", impulse_responses(sources, SIGNAL.n), strict=True))
    freq = np.fft.rfftfreq(SIGNAL.n, 1 / SIGNAL.fs)
    gaps = np.stack([r[key + "_gap"] for key in STATES])
    counts = (np.minimum.accumulate(gaps, axis=0) <= 3).sum(axis=1)
    colors = [MUTED, AMBER, BLUE, TEAL]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10})
    fig = plt.figure(figsize=(12.8, 5.7), facecolor="white")
    fig.text(0.05, 0.92, "What changes when the first program gets another turn?",
             weight="bold", fontsize=18)
    fig.text(0.05, 0.85, "Each letter is a printed program. After the first choice, "
             "a gradient ranks replacements for one node while the other stays fixed.",
             color=MUTED, fontsize=10.5)
    fig.text(0.05, 0.747, "Episode 1   /   Gain of the pair", weight="bold", fontsize=13)
    fig.text(0.57, 0.747, "Within 3 dB   /   Best pair so far", weight="bold", fontsize=13)

    ax = fig.add_axes([0.09, 0.206, 0.317, 0.462])
    ax.spines[:].set_visible(False)
    ax.set(xlim=(77, 133), ylim=(-0.1, 4.08), xticks=[80, 90, 100, 110, 120, 130], yticks=[])
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("Frequency (Hz)", labelpad=7)
    for i, pair in enumerate(STATES):
        y = 3 - i
        h = gains[pair[0]] * gains[pair[1]]
        ax.axhline(y, color=GRID, linewidth=0.7)
        ax.fill_between(freq, y, y + 0.75 * h, color=colors[i], alpha=0.12)
        ax.plot(freq, y + 0.75 * h, color=colors[i], linewidth=2.1)
        ax.text(75, y + 0.33, pair.upper(), ha="right", va="center", color=colors[i], weight="bold")
        ax.text(135, y + 0.33, f"{sample[pair + '_gap']:.2f} dB", va="center",
                color=colors[i], weight="bold")
    ax.text(135, 3.9, "Gap", fontsize=9, color=MUTED)
    fig.text(0.05, 0.043, "All four responses share a linear gain scale from 0 to 1.",
             color=MUTED, fontsize=10)

    right = fig.add_axes([0.609, 0.206, 0.345, 0.462])
    right.spines[:].set_visible(False)
    right.set(xlim=(-0.6, 3.6), ylim=(0, 225), yticks=range(0, 201, 50))
    right.set_xticks(range(4), labels=[s.upper() for s in STATES], weight="bold")
    right.tick_params(length=0, pad=8)
    right.set_axisbelow(True)
    right.grid(axis="y", color=GRID)
    right.bar(np.arange(4), counts, width=0.58, color=colors)
    for i, n in enumerate(counts):
        right.text(i, n + 5, str(n), ha="center", weight="bold", color=colors[i], fontsize=12,
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    right.set_xlabel("Latest pair checked", labelpad=6)
    fig.text(0.57, 0.043, "200 development episodes. Each choice scans 26,064 programs.",
             color=MUTED, fontsize=10)
    fig.savefig(Path("reports/figures/dictionary_search.png"), dpi=165)
    plt.close(fig)
    detour(bank)


if __name__ == "__main__":
    main()
