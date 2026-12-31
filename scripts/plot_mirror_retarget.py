"""Show the geometry of 101 latent vectors that print their exact target code."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.mirror_geometry import distances, grid
from scripts.mirror_prefix import CENTERS

INK, SOFT, GREEN, RED, BLUE = "#132f40", "#476375", "#00786f", "#bf580e", "#345bad"


def plot():
    z, _ = grid()
    d = distances(z)
    m = np.array(CENTERS)
    nearest = m[np.argmin(d, axis=1)]
    same = m % 10 == nearest % 10
    lag = np.arange(1, 32)
    quartiles = np.array([np.percentile(d.diagonal(k), [25, 50, 75]) for k in lag])
    count = int(same.sum())
    one = int((abs(nearest - m) == 1).sum())
    plt.rcParams.update({"font.size": 11, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": SOFT, "ytick.color": SOFT})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 6))
    fig.subplots_adjust(left=.076, right=.975, top=.72, bottom=.2, wspace=.29)
    fig.text(.035, .9, "Which programs are neighbors in latent space?", weight="bold", fontsize=21)
    fig.text(.035, .829, f"Of 101 nearest neighbors, {count} share the units digit. Only {one} differ by one grid step.",
             fontsize=12, color=SOFT)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#d8e4e9", lw=.85)
        ax.set_axisbelow(True)
    left.set_title("Nearest of the other 100 vectors", loc="left", weight="bold", pad=14)
    left.plot([60, 160], [60, 160], color=SOFT, ls="--", lw=1)
    left.scatter(m[same], nearest[same], color=GREEN, s=25, label="Same units digit")
    left.scatter(m[~same], nearest[~same], color=RED, s=28, marker="x", label="Different units digit")
    left.set(xlim=(57, 163), ylim=(57, 163), xlabel="Requested integer (Hz)",
             ylabel="Neighbor’s requested integer (Hz)")
    left.legend(ncols=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.225),
                columnspacing=1.1, handletextpad=.25)
    right.set_title("Distance between all pairs at each spacing", loc="left", weight="bold", pad=14)
    right.fill_between(lag, quartiles[:, 0], quartiles[:, 2], color=BLUE, alpha=.1, lw=0)
    right.plot(lag, quartiles[:, 1], color=BLUE, marker=".", ms=5)
    for k in (10, 20, 30):
        val = quartiles[k - 1, 1]
        right.scatter(k, val, color=GREEN, s=45, zorder=4)
        right.annotate(f"{val:.2f}", (k, val), textcoords="offset points", xytext=(0, -18),
                       ha="center", color=GREEN, weight="bold")
    right.set(xticks=[1, 5, 10, 15, 20, 25, 30], xlim=(.2, 32), xlabel="Grid steps apart",
              ylabel="Euclidean distance", ylim=(.65, quartiles[:, 2].max() + .16))
    right.text(.5, -.282, "Line shows the median. Shading covers the middle 50%.",
               color=SOFT, fontsize=10, ha="center", transform=right.transAxes)
    fig.savefig("reports/figures/mirror_retarget.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
