"""Oracle module tests, plus gates M0-G2 and M0-G3 as pytests (spec 12)."""

from __future__ import annotations

import numpy as np
import pytest

from carrier.config import EXP, GRAMMAR, SIGNAL
from carrier.metrics import si_snr
from carrier.oracle import (
    apply_mask,
    naive_bandpass_reference,
    oracle_cap,
    oracle_theoretical_db,
)
from carrier.signals import make_episode, make_episode_set


@pytest.fixture(scope="module")
def walk_dev():
    return make_episode_set("walk-dev")


def test_apply_mask_identity():
    """A unit mask is the identity, and irfft is always given n= explicitly."""
    rng = np.random.default_rng(0)
    for n in (8192, 8191, 64, 63):  # even and odd lengths (spec 12, known traps)
        x = rng.normal(size=n)
        g = np.ones(n // 2 + 1)
        assert np.allclose(apply_mask(x, g, n), x, atol=1e-10)


def test_apply_mask_zero_kills_signal():
    x = make_episode(0).x
    g = np.zeros(SIGNAL.n // 2 + 1)
    assert np.allclose(apply_mask(x, g), 0.0)


def test_apply_mask_is_zero_phase():
    """Magnitude-only masking must not delay a passband tone (SI-SNR needs this).

    A real, non-negative mask is zero-phase by construction; this pins that
    property by showing a deliberately added linear phase is much worse.
    """
    ep = make_episode(0)
    f = np.fft.rfftfreq(SIGNAL.n, d=1.0 / SIGNAL.fs)
    g = (np.abs(f - ep.f_s) <= 20.0).astype(float)  # wide enough to keep the tone's leakage
    y = apply_mask(ep.s, g, SIGNAL.n)
    st = ep.s[SIGNAL.trim : -SIGNAL.trim]
    alpha = float(np.dot(y[SIGNAL.trim : -SIGNAL.trim], st) / np.dot(st, st))
    assert alpha == pytest.approx(1.0, abs=0.01)
    assert si_snr(y, ep.s) > 40.0

    # same magnitude, two samples of delay -> SI-SNR collapses
    delayed = np.fft.irfft(
        np.fft.rfft(ep.s, n=SIGNAL.n) * g * np.exp(-2j * np.pi * f * 2.0 / SIGNAL.fs),
        n=SIGNAL.n,
    )
    assert si_snr(delayed, ep.s) < si_snr(y, ep.s) - 30.0


def test_oracle_tracks_leakage_free_theory():
    """The measured cap sits close to the closed form of spec 3.4.

    It is not identical and can land on either side: the realised in-band noise
    fluctuates (only 32 rfft bins, chi-square with 64 dof, ~+/-1 dB) while
    spectral leakage of the truncated carrier pushes the other way. Tolerances
    here are descriptive of the measured distribution over all 200 walk-dev
    episodes (median -0.96 dB, range [-6.50, +2.70]); they exist to catch a
    gross error in either implementation, not to assert equality.
    """
    diffs = []
    for seed in range(200):
        ep = make_episode(seed)
        diffs.append(oracle_cap(ep) - oracle_theoretical_db(ep))
    diffs = np.array(diffs)
    assert -2.0 <= float(np.median(diffs)) <= 0.0
    assert diffs.min() >= -8.0
    assert diffs.max() <= 4.0


def test_oracle_exempt_from_floor():
    """The oracle must be a true 0/1 mask, not floor-clamped (spec 3.4)."""
    ep = make_episode(0)
    f = np.fft.rfftfreq(SIGNAL.n, d=1.0 / SIGNAL.fs)
    mask = (np.abs(f - ep.f_s) <= SIGNAL.oracle_halfwidth_hz).astype(float)
    floored = np.clip(mask, GRAMMAR.floor, GRAMMAR.ceil)
    assert oracle_cap(ep) > si_snr(apply_mask(ep.x, floored), ep.s) + 1.0


def test_gate_m0_g2_oracle_median_in_range(walk_dev):
    caps = np.array([oracle_cap(e) for e in walk_dev])
    lo, hi = EXP.g0_oracle_median_range_db
    med = float(np.median(caps))
    assert lo <= med <= hi, f"M0-G2a: oracle median {med:.2f} dB outside [{lo}, {hi}]"


def test_gate_m0_g2_oracle_beats_naive_bandpass(walk_dev):
    caps = np.array([oracle_cap(e) for e in walk_dev])
    naive = np.array([naive_bandpass_reference(e) for e in walk_dev])
    margin = float(np.median(caps - naive))
    assert margin >= EXP.g0_oracle_beats_naive_db, (
        f"M0-G2b: oracle beats naive bandpass by only {margin:.2f} dB"
    )


def test_gate_m0_g3_raw_input_median(walk_dev):
    raw = np.array([e.raw_si_snr_db for e in walk_dev])
    med = float(np.median(raw))
    assert med <= EXP.g0_raw_median_max_db, f"M0-G3: raw median {med:.2f} dB"
