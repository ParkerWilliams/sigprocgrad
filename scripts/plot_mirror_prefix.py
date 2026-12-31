"""Plot greedy center movement and the difference between token and task success."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.mirror_readout import TABLE
from scripts.report_mirror_prefix import SUMMARY

INK, SOFT, GREEN, RED, BLUE = "#132f40", "#476375", "#00786f", "#bf580e", "#345bad"


def plot():
    summary = json.loads(SUMMARY.read_text())
    with TABLE.open(newline="") as f:
        records = list(csv.DictReader(f))
    plt.rcParams.update({"font.size": 11, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": SOFT, "ytick.color": SOFT})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.6, 6),
                                     gridspec_kw=dict(width_ratios=(1, 1.08)))
    fig.subplots_adjust(left=.072, right=.973, top=.72, bottom=.19, wspace=.46)
    fig.text(.035, .91, "Can a frozen decoder print the requested frequency?",
             fontsize=21, weight="bold")
    fig.text(.035, .845, "Each dot on the left is a full greedy decode. The signal test runs the emitted program twice.",
             fontsize=12, color=SOFT)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="x", color="#d8e4e9", lw=.85)
        ax.set_axisbelow(True)

    left.set_title("101 requests from 60 to 160 Hz", loc="left", pad=14, weight="bold")
    left.plot([60, 160], [60, 160], color=SOFT, lw=1.3, linestyle="--")
    for key, label, color, marker in [("initial", "Before", RED, "x"), ("prefix", "After steering", GREEN, "o")]:
        group = [r for r in records if r["arm"] == key and r["family"] == "band_mask"]
        x = [int(r["center"]) for r in group]
        y = [float(r["slots"].split("|")[0]) for r in group]
        left.scatter(x, y, s=22, marker=marker, linewidths=1.25 if marker == "x" else 0,
                     color=color, alpha=.9, zorder=3, label=label)
    left.set(xlabel="Requested integer (Hz)", ylabel="Printed center (Hz)", xlim=(57, 163),
             xticks=[60, 80, 100, 120, 140, 160])
    left.legend(ncols=2, loc="upper center", bbox_to_anchor=(.5, -.23), frameon=False,
                handletextpad=.2, columnspacing=1.5)

    names = {"initial": "Before", "random": "Random move", "prefix": "Prefix margin",
             "shared": "Shared start", "ce": "Cross-entropy", "line": "Whole line",
             "plain": "Short literals"}
    right.set_title("Correct digits and passing programs", loc="left", pad=14, weight="bold")
    for i, key in enumerate(names):
        p = 100 * summary["programs"][key]["prefix"] / summary["programs"][key]["total"]
        q = 100 * summary["results"][key]["direct"]["hits"] / 200
        right.plot([p, q], [i, i], color="#c1d1d9", linewidth=2, zorder=1)
        right.scatter(p, i, marker="s", color=BLUE, s=60, zorder=2)
        right.scatter(q, i, marker="o", color=GREEN, edgecolor="white", lw=.8, s=72, zorder=3)
    right.set(xlim=(-3, 103), ylim=(len(names) - .5, -.5),
              yticks=np.arange(len(names)), yticklabels=list(names.values()))
    right.set_xticks(np.arange(0, 101, 20), labels=[f"{i}%" for i in range(0, 101, 20)])
    handles = [Line2D([], [], marker=marker, linestyle="none", color=c, markersize=8, label=s)
               for marker, c, s in (("s", BLUE, "Prefix / 101 requests"),
                                    ("o", GREEN, "3 dB goal / 200 signals"))]
    right.legend(handles=handles, ncols=2, loc="upper center", bbox_to_anchor=(.46, -.23),
                 frameon=False, handletextpad=.25, columnspacing=1)
    fig.savefig("reports/figures/mirror_prefix.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_path():
    from scripts.mirror_path import TABLE as PATH

    with PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["fraction"]) for r in rows])
    margins = np.array([float(r["margin"]) for r in rows])
    centers = np.array([float(r["slots"].split("|")[0]) for r in rows])
    passing = np.array([float(r["gap"]) <= 3 for r in rows])
    crossing = t[np.flatnonzero(margins > 0)[0]]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.95))
    fig.subplots_adjust(left=.075, right=.965, top=.66, bottom=.20, wspace=.29)
    fig.text(.035, .9, "The score can move while the digits stay put", fontsize=21, weight="bold")
    fig.text(.035, .816, "Episode 1   /   65 full decodes along a straight line between the starting and fitted vectors",
             color=SOFT, fontsize=12)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#d8e4e9", lw=.85)
        ax.set_axisbelow(True)
        ax.set_xlim(-.015, 1.015)
        ax.set_xticks([0, .25, .5, .75, 1], ["Start", "25%", "50%", "75%", "Fit"])
        ax.axvline(crossing, color=SOFT, ls=":", lw=1.2)
    left, right = axes
    left.set_title("Smallest margin for the requested prefix", loc="left", pad=14, weight="bold")
    left.set_ylim(-.285, .045)
    left.axhline(0, lw=1.1, color=SOFT, ls="--")
    left.plot(t, margins, color=BLUE, lw=1.65, marker=".", ms=5)
    left.scatter(t[margins > 0], margins[margins > 0], s=20, color=GREEN, zorder=4)
    left.annotate("First positive margin", (crossing, margins[margins > 0][0]),
                  xytext=(.40, -.043), ha="center", color=GREEN, weight="bold",
                  arrowprops=dict(arrowstyle="->", color=GREEN, shrinkB=6))
    right.set_title("Actual center in the emitted code", loc="left", pad=14, weight="bold")
    right.set_ylim(112, 132)
    right.set_yticks([114.6, 116.3, 120, 125, 130.2])
    right.scatter(t[~passing], centers[~passing], color=RED, s=18)
    right.scatter(t[passing], centers[passing], color=GREEN, s=22)
    right.text(.34, 126.5, "130.2 Hz for 47 samples", ha="center", color=RED, weight="bold")
    right.annotate("114.6 Hz passes", (crossing, 114.6), xytext=(.31, 116.5),
                   ha="center", color=GREEN, weight="bold",
                   arrowprops=dict(arrowstyle="->", color=GREEN, shrinkB=6))
    fig.text(.5, .035, "Distance from start to fit along the line", ha="center", color=SOFT, fontsize=11)
    fig.savefig("reports/figures/prefix_path.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
    plot_path()
