"""Per-episode oracle cap (spec 3.4).

The cap is the SI-SNR of an ideal brick-wall bandpass of half-width 2 Hz
centred exactly on the true ``f_s``, applied to the raw waveform. The oracle is
exempt from the attenuation budget: no FLOOR, no CEIL, a literal 0/1 FFT mask.

All results in the project are reported as ``gap = oracle - achieved`` (dB,
smaller is better). Note that the gap can be *negative*: the oracle is a fixed
+/-2 Hz brick-wall, and a program with a narrower passband can beat it on
episodes where the noise dominates. That is a property of this oracle's
definition, not an error, and it is reported as measured.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import GRAMMAR, SIGNAL, Episode, GrammarCfg, SignalCfg
from .metrics import si_snr

__all__ = ["oracle_cap", "oracle_theoretical_db", "apply_mask", "naive_bandpass_reference"]


def apply_mask(x: np.ndarray, g: np.ndarray, n: int | None = None) -> np.ndarray:
    """Zero-phase magnitude masking: multiply spectrum, inverse FFT, take real.

    ``n=`` is always passed to ``irfft`` (spec 12, known traps).
    """
    n = x.shape[-1] if n is None else n
    return np.fft.irfft(np.fft.rfft(x, n=n) * g, n=n)


def _brickwall(f: np.ndarray, centre: float, halfwidth: float) -> np.ndarray:
    return (np.abs(f - centre) <= halfwidth).astype(np.float64)


def oracle_cap(episode: Episode, cfg: SignalCfg = SIGNAL) -> float:
    """Best SI-SNR an ideal LTI bandpass of this width can reach on this episode."""
    f = np.fft.rfftfreq(cfg.n, d=1.0 / cfg.fs)
    mask = _brickwall(f, episode.f_s, cfg.oracle_halfwidth_hz)
    return float(si_snr(apply_mask(episode.x, mask, cfg.n), episode.s, cfg.trim))


def oracle_theoretical_db(episode: Episode, cfg: SignalCfg = SIGNAL) -> float:
    """The sanity-expectation from spec 3.4:  (A_s^2/2) / (sigma^2 * 4/512).

    This ignores spectral leakage of the truncated carrier and edge effects, so
    the measured cap sits slightly below it; the difference is reported by the
    M0 gate rather than assumed away.
    """
    bw = 2.0 * cfg.oracle_halfwidth_hz
    noise_in_band = episode.sigma**2 * bw / cfg.nyquist_hz
    return float(10.0 * np.log10((episode.a_s**2 / 2.0) / noise_in_band))


def naive_bandpass_reference(
    episode: Episode,
    bw: float = 20.0,
    roll: float = 4.0,
    cfg: SignalCfg = SIGNAL,
    gcfg: GrammarCfg = GRAMMAR,
) -> float:
    """SI-SNR of a single ``bandpass(f0=f_s, bw=20)`` literal program (gate M0-G2).

    The response is the closed form of grammar family 3 written out here so that
    M0 does not depend on M1; ``tests/test_oracle.py`` asserts this agrees with
    ``grammar``'s implementation once that exists.
    """
    f = np.fft.rfftfreq(cfg.n, d=1.0 / cfg.fs)
    f_lo, f_hi = episode.f_s - bw / 2.0, episode.f_s + bw / 2.0
    hp = 1.0 / (1.0 + (f_lo / np.maximum(f, gcfg.f_eps)) ** (2.0 * roll))
    lp = 1.0 / (1.0 + (f / f_hi) ** (2.0 * roll))
    g = np.clip(hp * lp, gcfg.floor, gcfg.ceil)
    return float(si_snr(apply_mask(episode.x, g, cfg.n), episode.s, cfg.trim))


# --------------------------------------------------------------------------
# frozen cache
# --------------------------------------------------------------------------


def freeze_oracle_values(episodes: list[Episode], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {str(e.seed): oracle_cap(e) for e in episodes}
    path.write_text(json.dumps(values, indent=2, sort_keys=True))
    return path


def load_oracle_values(path: Path) -> dict[int, float]:
    return {int(k): float(v) for k, v in json.loads(Path(path).read_text()).items()}


def _smoke() -> None:
    from .signals import make_episode

    caps, theo, raws, naive = [], [], [], []
    for seed in range(20):
        ep = make_episode(seed)
        caps.append(oracle_cap(ep))
        theo.append(oracle_theoretical_db(ep))
        raws.append(ep.raw_si_snr_db)
        naive.append(naive_bandpass_reference(ep))
    caps, theo, raws, naive = map(np.array, (caps, theo, raws, naive))
    print(f"20 episodes, FLOOR = {GRAMMAR.floor:.6f} ({GRAMMAR.floor_db:.1f} dB)")
    print(f"  oracle measured   median {np.median(caps):7.2f} dB  [{caps.min():.2f}, {caps.max():.2f}]")
    print(f"  oracle theoretical median {np.median(theo):7.2f} dB  (leakage/edge cost "
          f"{np.median(theo - caps):.2f} dB)")
    print(f"  raw input         median {np.median(raws):7.2f} dB")
    print(f"  naive bandpass    median {np.median(naive):7.2f} dB  "
          f"(oracle beats it by {np.median(caps - naive):.2f} dB)")


def main() -> None:
    p = argparse.ArgumentParser(description="oracle cap")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--episodes", type=Path, default=Path("runs/episodes"))
    args = p.parse_args()
    if args.smoke:
        _smoke()
        return
    if args.freeze:
        from .signals import load_episode_set

        for name in ("walk-dev", "test"):
            eps = load_episode_set(args.episodes / f"{name}.npz")
            path = freeze_oracle_values(eps, args.episodes / f"{name}_oracle.json")
            caps = np.array([oracle_cap(e) for e in eps])
            print(f"froze {name} oracle: median {np.median(caps):.2f} dB -> {path}")
        return
    p.print_help()


if __name__ == "__main__":
    main()
