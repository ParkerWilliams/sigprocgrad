"""Episode generation: determinism, the spec 3.1 derived properties, freezing."""

from __future__ import annotations

import numpy as np
import pytest

from carrier.config import SIGNAL
from carrier.metrics import si_snr
from carrier.signals import load_episode_set, make_episode, make_episode_set, save_episode_set


def test_determinism():
    a, b = make_episode(42), make_episode(42)
    assert np.array_equal(a.x, b.x)
    assert np.array_equal(a.s, b.s)
    assert (a.a_c, a.f_c, a.phi_c, a.sigma) == (b.a_c, b.f_c, b.phi_c, b.sigma)


def test_seeds_are_independent():
    xs = [make_episode(s).x for s in range(5)]
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            assert not np.array_equal(xs[i], xs[j])


def test_components_reconstruct_x():
    ep = make_episode(3)
    t = np.arange(SIGNAL.n) / SIGNAL.fs
    carrier = ep.a_c * np.sin(2.0 * np.pi * ep.f_c * t + ep.phi_c)
    signal = ep.a_s * np.sin(2.0 * np.pi * ep.f_s * t + ep.phi_s)
    assert np.allclose(ep.s, signal, atol=1e-12)
    noise = ep.x - carrier - signal
    # the residual must look like the iid noise it is
    assert abs(np.std(noise) - ep.sigma) < 0.02 * ep.sigma


@pytest.mark.parametrize("seed_range", [range(0, 200), range(10000, 10200)])
def test_derived_properties_hold_on_both_sets(seed_range):
    """Spec 3.1: CSR spans ~24-40 dB, bands never overlap, raw SI-SNR very negative."""
    csr, raw = [], []
    for seed in seed_range:
        ep = make_episode(seed)  # asserts internally; this must not raise
        csr.append(ep.csr_db)
        raw.append(ep.raw_si_snr_db)
        assert ep.f_s > 15.0 * ep.f_c
    csr, raw = np.array(csr), np.array(raw)
    assert 24.0 <= csr.min() and csr.max() <= 41.0
    assert raw.max() < -20.0


def test_raw_si_snr_recomputes():
    ep = make_episode(11)
    assert si_snr(ep.x, ep.s) == pytest.approx(ep.raw_si_snr_db, abs=1e-12)


def test_freeze_roundtrip(tmp_path):
    eps = [make_episode(s) for s in range(5)]
    path = save_episode_set(eps, tmp_path / "mini.npz")
    back = load_episode_set(path)
    assert len(back) == len(eps)
    for a, b in zip(eps, back):
        assert a.seed == b.seed
        assert np.array_equal(a.x, b.x)
        assert np.array_equal(a.s, b.s)
        assert a.f_s == pytest.approx(b.f_s, abs=0.0)
        assert a.csr_db == pytest.approx(b.csr_db, abs=0.0)


def test_episode_set_names():
    assert [e.seed for e in make_episode_set("walk-dev")[:3]] == [0, 1, 2]
    assert make_episode_set("test")[0].seed == 10000
