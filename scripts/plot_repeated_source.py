"""Plot the largest observed pair advantage and the distribution across walk-dev."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from carrier.config import SIGNAL
from scripts.repeated_source import impulse_responses, score


def source(index):
    start = index // 256 * 256
    with np.load(f"runs/latent1/atlas/exact-{start}.npz") as chunk:
        return str(chunk["text"][index - start])


def main():
    report = json.loads(Path("reports/data/repeated_source.json").read_text())
    result = report["atlas"]["1600"]["gradient"]
    gains = np.array(result["pair_advantage_db"])
    episode = int(gains.argmax())
    with np.load("runs/episodes/walk-dev.npz") as data:
        x, s = data["x"][episode], data["s"][episode]
    a, b, c, d = map(source, result["picks_by_episode"][episode])
    u, v = max([(a, a), (a, b), (c, b), (c, d)], key=lambda p: score(p, x, s))
    advantage = score([u, v], x, s) - max(score([t, t], x, s) for t in (u, v))
    np.testing.assert_allclose(advantage, gains[episode], atol=1e-8)
    first, second = impulse_responses([u, v], len(x))
    freq = np.fft.rfftfreq(len(x), 1 / SIGNAL.fs)
    ink, green, muted = "#132F42", "#007B69", "#50677A"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#BBCCD4"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.25), width_ratios=(1.2, 1))
    fig.subplots_adjust(left=.07, right=.98, bottom=.19, top=.74, wspace=.23)
    fig.suptitle("Two broad filters can make a narrow passband", x=.07, y=.98,
                 ha="left", fontsize=17, weight="bold")
    left.set_title(f"Largest gain   /   Episode {episode}", loc="left", pad=12, weight="bold")
    left.plot(freq, first**2, color="#4969B3", lw=2, label="A twice")
    left.plot(freq, second**2, color="#CD682C", lw=2, ls="--", label="B twice")
    left.plot(freq, first * second, color=green, lw=2.5, label="A then B")
    left.fill_between(freq, 0, first * second, color=green, alpha=.12)
    left.set(xlim=(40, 235), ylim=(0, 1.08), xlabel="Frequency (Hz)", ylabel="Amplitude gain")
    left.legend(frameon=False, loc="center", bbox_to_anchor=(.66, .52))
    right.set_title("Pair gain over the better repeat", loc="left", pad=12, weight="bold")
    right.bar(range(len(gains)), gains, color=[green if i == episode else "#7494AB"
                                               for i in range(len(gains))])
    median = np.median(gains)
    right.axhline(median, color=ink, lw=1.2, ls="--", label=f"Median gain  {median:.2f} dB")
    right.legend(frameon=False, loc="upper right")
    right.set(xticks=range(len(gains)), xlabel="Development episode", ylabel="SI-SNR gain (dB)",
              xlim=(-.75, len(gains) - .25), ylim=(0, 1.1 * gains.max()))
    right.tick_params(axis="x", labelsize=8)
    for ax in (left, right):
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig("reports/figures/repeated_source.png", dpi=155)


if __name__ == "__main__":
    main()
