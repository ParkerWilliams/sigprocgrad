"""M0 gate suite (spec 9): scaffold, signals, oracle.

    M0-G1  SI-SNR unit tests pass (incl. scale invariance and known answers)
           -> carrier/tests/test_metrics.py, run via pytest
    M0-G2  oracle median SI-SNR on the 200 walk-dev episodes is in [12, 32] dB
           and beats a naive bandpass(f0=f_s, bw=20) literal program by >= 3 dB
    M0-G3  raw-input SI-SNR median <= -20 dB

Writes ``runs/gates/m0.json`` + ``m0.md`` and the annotated spectrum figure.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import EXP, GRAMMAR, SIGNAL, Episode
from .oracle import naive_bandpass_reference, oracle_cap, oracle_theoretical_db
from .signals import make_episode_set

__all__ = ["run_gates", "plot_episode_spectrum"]


def _pct(v: np.ndarray, q: float) -> float:
    return float(np.percentile(v, q))


def run_gates(n_episodes: int | None = None, run_pytest: bool = True) -> dict:
    episodes = make_episode_set("walk-dev")
    if n_episodes is not None:
        episodes = episodes[:n_episodes]

    oracle = np.array([oracle_cap(e) for e in episodes])
    theory = np.array([oracle_theoretical_db(e) for e in episodes])
    raw = np.array([e.raw_si_snr_db for e in episodes])
    naive = np.array([naive_bandpass_reference(e) for e in episodes])

    lo, hi = EXP.g0_oracle_median_range_db
    med_oracle = float(np.median(oracle))
    med_margin = float(np.median(oracle - naive))
    med_raw = float(np.median(raw))

    g1 = {"name": "M0-G1 SI-SNR unit tests", "passed": None, "detail": "not run"}
    if run_pytest:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "carrier/tests/test_metrics.py"],
            capture_output=True,
            text=True,
        )
        g1 = {
            "name": "M0-G1 SI-SNR unit tests",
            "passed": proc.returncode == 0,
            "detail": proc.stdout.strip().splitlines()[-1] if proc.stdout else "",
        }

    g2_range = lo <= med_oracle <= hi
    g2_margin = med_margin >= EXP.g0_oracle_beats_naive_db
    gates = [
        g1,
        {
            "name": "M0-G2a oracle median in range",
            "passed": bool(g2_range),
            "value": med_oracle,
            "threshold": [lo, hi],
            "detail": f"median {med_oracle:.2f} dB, p10 {_pct(oracle, 10):.2f}, p90 {_pct(oracle, 90):.2f}",
        },
        {
            "name": "M0-G2b oracle beats naive bandpass",
            "passed": bool(g2_margin),
            "value": med_margin,
            "threshold": EXP.g0_oracle_beats_naive_db,
            "detail": f"naive bandpass(f0=f_s, bw=20) median {float(np.median(naive)):.2f} dB",
        },
        {
            "name": "M0-G3 raw input median SI-SNR",
            "passed": bool(med_raw <= EXP.g0_raw_median_max_db),
            "value": med_raw,
            "threshold": EXP.g0_raw_median_max_db,
            "detail": f"range [{raw.min():.2f}, {raw.max():.2f}] dB",
        },
    ]

    report = {
        "milestone": "M0",
        "n_episodes": len(episodes),
        "floor": GRAMMAR.floor,
        "floor_db": GRAMMAR.floor_db,
        "gates": gates,
        "all_passed": all(g["passed"] for g in gates if g["passed"] is not None),
        "stats": {
            "oracle_db": {
                "median": med_oracle,
                "p10": _pct(oracle, 10),
                "p90": _pct(oracle, 90),
                "min": float(oracle.min()),
                "max": float(oracle.max()),
            },
            "oracle_theoretical_db": {"median": float(np.median(theory))},
            "leakage_and_edge_cost_db": {"median": float(np.median(theory - oracle))},
            "raw_si_snr_db": {"median": med_raw, "min": float(raw.min()), "max": float(raw.max())},
            "naive_bandpass_db": {"median": float(np.median(naive))},
            "csr_db": {
                "median": float(np.median([e.csr_db for e in episodes])),
                "min": float(min(e.csr_db for e in episodes)),
                "max": float(max(e.csr_db for e in episodes)),
            },
        },
    }
    return report


def _render_md(report: dict) -> str:
    lines = [
        "# M0 gate report",
        "",
        f"episodes: `walk-dev` n={report['n_episodes']} "
        f"(seeds {SIGNAL.walk_dev_seeds[0]}-{SIGNAL.walk_dev_seeds[1] - 1})",
        f"FLOOR = {report['floor']:.6f} ({report['floor_db']:.1f} dB)",
        "",
        "| gate | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for g in report["gates"]:
        val = g.get("value")
        val_s = "-" if val is None else f"{val:.2f}"
        thr = g.get("threshold", "-")
        thr_s = f"[{thr[0]}, {thr[1]}]" if isinstance(thr, list) else str(thr)
        mark = {True: "PASS", False: "**FAIL**", None: "skip"}[g["passed"]]
        lines.append(f"| {g['name']} | {val_s} | {thr_s} | {mark} |")
    lines += ["", "## statistics", "", "```json", json.dumps(report["stats"], indent=2), "```", ""]
    for g in report["gates"]:
        if g.get("detail"):
            lines.append(f"- {g['name']}: {g['detail']}")
    return "\n".join(lines) + "\n"


def plot_episode_spectrum(episode: Episode, path: Path) -> Path:
    """The M0 artifact: spectrum of one episode with the three components annotated."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(SIGNAL.n) / SIGNAL.fs
    carrier = episode.a_c * np.sin(2.0 * np.pi * episode.f_c * t + episode.phi_c)
    noise = episode.x - carrier - episode.s
    f = np.fft.rfftfreq(SIGNAL.n, d=1.0 / SIGNAL.fs)

    def mag(v):
        return 20.0 * np.log10(np.abs(np.fft.rfft(v)) / (SIGNAL.n / 2) + 1e-12)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[2, 1])
    ax = axes[0]
    ax.plot(f, mag(episode.x), lw=0.6, color="0.25", label="x = carrier + signal + noise")
    ax.plot(f, mag(carrier), lw=0.9, color="tab:red", alpha=0.8, label=f"carrier {episode.f_c:.2f} Hz")
    ax.plot(f, mag(episode.s), lw=0.9, color="tab:blue", alpha=0.9, label=f"signal {episode.f_s:.2f} Hz")
    ax.plot(f, mag(noise), lw=0.4, color="tab:green", alpha=0.5, label=f"noise sigma={episode.sigma:.3f}")
    ax.axvspan(
        episode.f_s - SIGNAL.oracle_halfwidth_hz,
        episode.f_s + SIGNAL.oracle_halfwidth_hz,
        color="tab:blue",
        alpha=0.15,
        label=f"oracle band +/-{SIGNAL.oracle_halfwidth_hz:g} Hz",
    )
    ax.set_xscale("log")
    ax.set_xlim(f[1], SIGNAL.nyquist_hz)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("magnitude (dB)")
    ax.set_title(
        f"episode {episode.seed}:  CSR {episode.csr_db:.1f} dB   "
        f"raw SI-SNR {episode.raw_si_snr_db:.1f} dB   oracle {oracle_cap(episode):.1f} dB"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    sl = slice(SIGNAL.trim, SIGNAL.trim + 1024)
    ax.plot(t[sl], episode.x[sl], lw=0.7, color="0.25", label="x")
    ax.plot(t[sl], episode.s[sl] * 20.0, lw=0.9, color="tab:blue", label="signal x20")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="M0 gates")
    p.add_argument("--smoke", action="store_true", help="20 episodes, no pytest subprocess")
    p.add_argument("--out", type=Path, default=Path("runs/gates"))
    p.add_argument("--fig", type=Path, default=Path("runs/figures/m0_spectrum.png"))
    args = p.parse_args()

    report = run_gates(n_episodes=20 if args.smoke else None, run_pytest=not args.smoke)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "m0.json").write_text(json.dumps(report, indent=2))
    (args.out / "m0.md").write_text(_render_md(report))
    print(_render_md(report))

    episodes = make_episode_set("walk-dev")
    fig = plot_episode_spectrum(episodes[0], args.fig)
    print(f"figure -> {fig}")
    if not report["all_passed"]:
        raise SystemExit("M0 gates FAILED -- stop and diagnose (spec 12: gates are stop signs)")


if __name__ == "__main__":
    main()
