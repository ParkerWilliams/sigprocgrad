"""Show the effect of program normalization before one gradient step."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.report_mirror_mixture import TABLE

INK, SOFT, GREEN, BLUE = "#132f40", "#476375", "#00786f", "#345bad"
ORDER = ("raw", "peak", "input", "impulse", "area")
LABELS = ("Original gain", "Unit peak gain", "Unit output norm", "Unit impulse norm", "Unit sum of gains")


def plot():
    with TABLE.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["bank"] == "union"]
    gaps = [np.median([float(r[k + "_soft_gap"]) for r in rows]) for k in ORDER]
    counts = [sum(float(r[k + "_gap"]) <= 3 for r in rows) for k in ORDER]
    plt.rcParams.update({"text.color": INK, "xtick.color": SOFT,
                         "ytick.color": INK, "font.size": 11})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 5.75))
    fig.subplots_adjust(left=.19, right=.948, top=.71, bottom=.21, wspace=.24)
    fig.text(.038, .895, "How should a gradient compare 2,090 programs?", fontsize=21,
             weight="bold")
    fig.text(.038, .815, "One backward pass on each of 200 development signals. Only the scale inside the mixture changes.",
             color=SOFT, fontsize=12)
    for ax, values, color, title, ticks, limit in (
        (left, gaps, BLUE, "Starting mixture", [0, 20, 40, 60], 77),
        (right, counts, GREEN, "Selected code", [0, 50, 100, 150, 200], 225),
    ):
        ax.set_title(title, weight="bold", loc="left", pad=14)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set(xticks=ticks, xlim=(0, limit), yticks=np.arange(len(ORDER)), ylim=(4.6, -.6))
        ax.set_yticklabels(LABELS if ax is left else [""] * len(ORDER))
        ax.grid(axis="x", lw=.85, color="#d8e4e9")
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.barh(i, value, height=.56, color=color, alpha=1 if i == 4 else .65)
            label = f"{value:.1f}" if ax is left else str(value)
            ax.annotate(label, (value, i), xytext=(6, 0), textcoords="offset points",
                        va="center", weight="bold", color=color)
    left.set_xlabel("Median gap in dB   ·   Lower is better", labelpad=11, color=SOFT)
    right.set_xlabel("Passes out of 200   ·   Higher is better", labelpad=11, color=SOFT)
    fig.text(.038, .037, "The selected code runs twice with its original gain. A gap of 3 dB or less passes.",
             fontsize=10.5, color=SOFT)
    fig.savefig("reports/figures/mirror_mixture.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_circle():
    from scripts.mirror_dimensions import ANGLES, TABLE as DIMENSION_TABLE
    from scripts.mirror_mixture import circle_keys, query_step, responses
    from carrier.signals import make_episode
    import torch

    torch.set_num_threads(1)
    with DIMENSION_TABLE.open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if int(row["dimensions"]) >= 2]
    with ANGLES.open(newline="") as f:
        example = next(row for row in csv.DictReader(f) if row["episode"] == "1")
    keys = circle_keys(101)
    ep = make_episode(1)
    q = query_step(torch.from_numpy(ep.x[None]), torch.from_numpy(ep.s[None]),
                   responses("grid"), keys)[0, 0]
    chosen = int((q @ keys.T).argmax())
    assert chosen == int(example["period101_index"]) == 55
    point = (q / q.norm()).numpy()
    xy = keys.numpy()
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.3, 6.15), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=.048, right=.961, top=.728, bottom=.193, wspace=.19)
    fig.text(.038, .905, "Two numbers can choose among 101 programs", fontsize=21, weight="bold")
    fig.text(.038, .833, "Each dot is a complete program. A gradient from the center points toward the selected code.",
             color=SOFT, fontsize=12)
    left.set_title("Episode 1   ·   One key per frequency", pad=15, weight="bold")
    left.set(xlim=(-1.62, 1.62), ylim=(-1.23, 1.23), aspect="equal")
    left.axis("off")
    left.scatter(*xy.T, c=BLUE, s=16, lw=0, alpha=.77)
    left.scatter(*xy[chosen], color=GREEN, s=92, zorder=5)
    left.scatter(0, 0, c=INK, s=28, zorder=4)
    left.text(0, .09, "Start", ha="center", color=SOFT, fontsize=10)
    left.annotate("", xy=point*.965, xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.5, mutation_scale=16))
    left.annotate("115.2 Hz", xy=xy[chosen], xytext=(-1.54, -.54), ha="left",
                  arrowprops=dict(arrowstyle="-", color=GREEN), color=GREEN, weight="bold")
    left.text(.02, 1.11, "85.14", ha="center", color=SOFT)
    left.text(-.02, -1.18, "135.2", ha="center", color=SOFT)
    for i, label, y in ((0, "60.14", .18), (-1, "160.2", -.25)):
        left.annotate(label, xy=xy[i], xytext=(1.18, y), ha="left", va="center",
                      color=SOFT, arrowprops=dict(arrowstyle="-", lw=.85, color=SOFT))
    right.set_title("Passes on 200 development signals", loc="left", pad=15, weight="bold")
    right.spines[:].set_visible(False)
    right.set(xticks=range(6), ylim=(0, 211), yticks=[0, 50, 100, 150, 200], xlim=(-.18, 5.18))
    right.set_xticklabels([row["dimensions"] for row in rows])
    right.tick_params(length=0, pad=7)
    right.set_xlabel("Numbers per query", labelpad=7, color=SOFT)
    right.grid(axis="y", color="#d8e4e9", lw=.85)
    right.set_axisbelow(True)
    for name, label, color, marker in (
        ("fourier", "Ordered Fourier", GREEN, "o"),
        ("encoder", "Whitened encoder", BLUE, "s"),
        ("fourier_shuffled_median", "Shuffled Fourier", "#bf580e", "^"),
    ):
        values = [float(row[name]) for row in rows]
        right.plot(values, label=label, lw=2.25, marker=marker, color=color)
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.205), ncols=3, fontsize=9.5,
                 frameon=False, handletextpad=.4, columnspacing=1.1, handlelength=1.5)
    fig.text(.055, .051, "Frequencies in Hz. Arrow shows direction only.", color=SOFT, fontsize=10)
    fig.savefig("reports/figures/mirror_circle.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
    plot_circle()
