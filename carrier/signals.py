"""Episode generation (spec 3.1).

    x(t) = carrier(t) + signal(t) + noise(t)

Every draw comes from a generator seeded by ``(SALT_EPISODE, seed)`` so the
episode stream can never collide with the corpus, training or walk streams. The
*order* of draws below is part of the episode definition: changing it changes
every episode, so it is fixed and covered by a regression test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import SALT_EPISODE, SIGNAL, Episode, SignalCfg
from .metrics import si_snr

__all__ = ["make_episode", "make_episode_set", "save_episode_set", "load_episode_set"]


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def make_episode(seed: int, cfg: SignalCfg = SIGNAL) -> Episode:
    """Sample one episode. Pure function of ``seed``."""
    rng = np.random.default_rng([SALT_EPISODE, seed])
    t = np.arange(cfg.n, dtype=np.float64) / cfg.fs

    # draw order is fixed: amplitude then frequency then phase, carrier first.
    a_c = _log_uniform(rng, *cfg.a_c)
    f_c = _log_uniform(rng, *cfg.f_c)
    phi_c = float(rng.uniform(0.0, 2.0 * np.pi))
    a_s = _log_uniform(rng, *cfg.a_s)
    f_s = _log_uniform(rng, *cfg.f_s)
    phi_s = float(rng.uniform(0.0, 2.0 * np.pi))
    sigma = _log_uniform(rng, *cfg.sigma)

    carrier = a_c * np.sin(2.0 * np.pi * f_c * t + phi_c)
    signal = a_s * np.sin(2.0 * np.pi * f_s * t + phi_s)
    noise = rng.normal(0.0, sigma, cfg.n)
    x = carrier + signal + noise

    csr_db = 20.0 * float(np.log10(a_c / a_s))
    raw_db = float(si_snr(x, signal, cfg.trim))

    ep = Episode(
        seed=seed,
        x=x,
        s=signal,
        a_c=a_c,
        f_c=f_c,
        phi_c=phi_c,
        a_s=a_s,
        f_s=f_s,
        phi_s=phi_s,
        sigma=sigma,
        csr_db=csr_db,
        raw_si_snr_db=raw_db,
    )
    _assert_derived_properties(ep, cfg)
    return ep


def _assert_derived_properties(ep: Episode, cfg: SignalCfg) -> None:
    """The properties spec 3.1 says the implementation should assert."""
    lo, hi = cfg.assert_csr_db
    if not lo <= ep.csr_db <= hi:
        raise AssertionError(
            f"episode {ep.seed}: carrier-to-signal ratio {ep.csr_db:.2f} dB "
            f"outside [{lo}, {hi}]"
        )
    # carrier and signal bands must never overlap, with >= 15x separation.
    if not ep.f_s > 15.0 * ep.f_c:
        raise AssertionError(
            f"episode {ep.seed}: f_s={ep.f_s:.3f} not >= 15x f_c={ep.f_c:.3f}"
        )
    if not ep.f_s < cfg.nyquist_hz:
        raise AssertionError(f"episode {ep.seed}: f_s={ep.f_s:.3f} above Nyquist")
    if not ep.raw_si_snr_db < cfg.assert_raw_si_snr_max_db:
        raise AssertionError(
            f"episode {ep.seed}: raw SI-SNR {ep.raw_si_snr_db:.2f} dB is not "
            f"strongly negative (< {cfg.assert_raw_si_snr_max_db})"
        )


def make_episode_set(name: str, cfg: SignalCfg = SIGNAL) -> list[Episode]:
    """``name`` is ``'walk-dev'`` or ``'test'`` (spec 3.1)."""
    lo, hi = {"walk-dev": cfg.walk_dev_seeds, "test": cfg.test_seeds}[name]
    return [make_episode(s, cfg) for s in range(lo, hi)]


# --------------------------------------------------------------------------
# freezing
# --------------------------------------------------------------------------


def save_episode_set(episodes: list[Episode], path: Path) -> Path:
    """Freeze waveforms and parameters. Waveforms are stored, not just the
    seeds, so that a future change to the generator cannot silently move the
    frozen sets; a test asserts regeneration still matches."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scalar_fields = [
        "seed",
        "a_c",
        "f_c",
        "phi_c",
        "a_s",
        "f_s",
        "phi_s",
        "sigma",
        "csr_db",
        "raw_si_snr_db",
    ]
    payload = {f: np.array([getattr(e, f) for e in episodes]) for f in scalar_fields}
    payload["x"] = np.stack([e.x for e in episodes])
    payload["s"] = np.stack([e.s for e in episodes])
    np.savez_compressed(path, **payload)
    return path


def load_episode_set(path: Path) -> list[Episode]:
    with np.load(Path(path)) as d:
        seeds = d["seed"]
        xs = d["x"]
        ss = d["s"]
        a_cs = d["a_c"]
        f_cs = d["f_c"]
        phi_cs = d["phi_c"]
        a_ss = d["a_s"]
        f_ss = d["f_s"]
        phi_ss = d["phi_s"]
        sigmas = d["sigma"]
        csr_dbs = d["csr_db"]
        raw_dbs = d["raw_si_snr_db"]
    out = []
    for i in range(len(seeds)):
        out.append(
            Episode(
                seed=int(seeds[i]),
                x=xs[i],
                s=ss[i],
                a_c=float(a_cs[i]),
                f_c=float(f_cs[i]),
                phi_c=float(phi_cs[i]),
                a_s=float(a_ss[i]),
                f_s=float(f_ss[i]),
                phi_s=float(phi_ss[i]),
                sigma=float(sigmas[i]),
                csr_db=float(csr_dbs[i]),
                raw_si_snr_db=float(raw_dbs[i]),
            )
        )
    return out


def _smoke() -> None:
    eps = [make_episode(s) for s in range(20)]
    csr = np.array([e.csr_db for e in eps])
    raw = np.array([e.raw_si_snr_db for e in eps])
    print(f"20 episodes generated, n={SIGNAL.n}, fs={SIGNAL.fs} ({SIGNAL.duration_s} s)")
    print(f"  csr_db      median {np.median(csr):6.2f}  range [{csr.min():.2f}, {csr.max():.2f}]")
    print(f"  raw SI-SNR  median {np.median(raw):6.2f}  range [{raw.min():.2f}, {raw.max():.2f}]")
    a, b = make_episode(7), make_episode(7)
    print(f"  determinism: identical = {np.array_equal(a.x, b.x)}")
    print(f"  independence: seed 7 vs 8 differ = {not np.array_equal(a.x, make_episode(8).x)}")


def main() -> None:
    p = argparse.ArgumentParser(description="episode generation")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--freeze", action="store_true", help="write frozen episode sets")
    p.add_argument("--out", type=Path, default=Path("runs/episodes"))
    args = p.parse_args()
    if args.smoke:
        _smoke()
        return
    if args.freeze:
        summary = {}
        for name in ("walk-dev", "test"):
            eps = make_episode_set(name)
            path = save_episode_set(eps, args.out / f"{name}.npz")
            raw = np.array([e.raw_si_snr_db for e in eps])
            summary[name] = {
                "n": len(eps),
                "seeds": [eps[0].seed, eps[-1].seed],
                "raw_si_snr_median_db": float(np.median(raw)),
                "csr_db_range": [
                    float(min(e.csr_db for e in eps)),
                    float(max(e.csr_db for e in eps)),
                ],
                "path": str(path),
            }
            print(f"froze {name}: {len(eps)} episodes -> {path}")
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        return
    p.print_help()


if __name__ == "__main__":
    main()
