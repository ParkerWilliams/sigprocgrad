"""Gate M0-G1: SI-SNR unit tests, including scale invariance and known answers."""

from __future__ import annotations

import numpy as np
import pytest

from carrier.config import SIGNAL
from carrier.metrics import si_snr, si_snr_torch, trim_edges


def _tone(freq: float = 100.0, amp: float = 0.2) -> np.ndarray:
    t = np.arange(SIGNAL.n) / SIGNAL.fs
    return amp * np.sin(2.0 * np.pi * freq * t)


def test_known_answer_orthogonal_residual():
    """With a residual orthogonal to the target, SI-SNR is exactly the power ratio."""
    rng = np.random.default_rng(0)
    n = 1024
    s = rng.normal(size=n)
    r = rng.normal(size=n)
    r -= s * (r @ s) / (s @ s)  # make r exactly orthogonal to s
    y = s + r
    expected = 10.0 * np.log10((s @ s) / (r @ r))
    assert si_snr(y, s, trim=0) == pytest.approx(expected, abs=1e-9)


def test_known_answer_hand_computed():
    """A tiny hand-checkable case: s=[1,0], y=[2,3] -> alpha=2, residual=[0,3]."""
    s = np.array([1.0, 0.0])
    y = np.array([2.0, 3.0])
    # alpha = <y,s>/<s,s> = 2 ; ||alpha s||^2 = 4 ; ||y - alpha s||^2 = 9
    assert si_snr(y, s, trim=0) == pytest.approx(10.0 * np.log10(4.0 / 9.0), abs=1e-12)


@pytest.mark.parametrize("c", [1e-6, 0.5, 1.0, 3.7, 1e6, -1.0, -3.7])
def test_scale_invariance(c):
    """SI-SNR is invariant to any non-zero rescaling of the estimate."""
    rng = np.random.default_rng(1)
    s = _tone()
    y = s + rng.normal(0.0, 0.05, SIGNAL.n)
    assert si_snr(c * y, s) == pytest.approx(si_snr(y, s), rel=1e-9, abs=1e-7)


def test_target_scale_does_not_matter():
    """Rescaling the *target* leaves SI-SNR unchanged too (alpha absorbs it)."""
    rng = np.random.default_rng(2)
    s = _tone()
    y = s + rng.normal(0.0, 0.05, SIGNAL.n)
    assert si_snr(y, 4.2 * s) == pytest.approx(si_snr(y, s), rel=1e-9, abs=1e-7)


def test_degenerate_cases():
    s = _tone()
    assert si_snr(s, s) == np.inf
    assert si_snr(2.0 * s, s) == np.inf
    # a tone at a different frequency is orthogonal on the trimmed window only
    # approximately, so use an exactly orthogonal construction instead.
    y = np.ones_like(s)
    st = trim_edges(s)
    yt = trim_edges(y)
    assert abs(yt @ st) / (np.linalg.norm(yt) * np.linalg.norm(st)) < 1e-3
    with pytest.raises(ValueError):
        si_snr(s, np.zeros_like(s))


def test_trim_is_applied():
    """Edge artefacts outside the trim window must not affect the metric."""
    rng = np.random.default_rng(3)
    s = _tone()
    y = s + rng.normal(0.0, 0.05, SIGNAL.n)
    y_bad = y.copy()
    y_bad[: SIGNAL.trim] += 1e3
    y_bad[-SIGNAL.trim :] -= 1e3
    assert si_snr(y_bad, s) == pytest.approx(si_snr(y, s), rel=1e-12)
    # ... and that it *would* matter without the trim
    assert si_snr(y_bad, s, trim=0) < si_snr(y, s, trim=0) - 20.0


def test_batched_matches_loop():
    rng = np.random.default_rng(4)
    s = _tone()
    ys = np.stack([s + rng.normal(0.0, 0.02 * k, SIGNAL.n) for k in (1, 2, 3, 4)])
    batched = si_snr(ys, s)
    loop = np.array([si_snr(y, s) for y in ys])
    assert np.allclose(batched, loop, rtol=1e-12)


def test_torch_parity():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    s = _tone()
    ys = np.stack([s + rng.normal(0.0, 0.02 * k, SIGNAL.n) for k in (1, 2, 3, 4)])
    ref = si_snr(ys, s)
    got = si_snr_torch(
        torch.as_tensor(ys, dtype=torch.float64), torch.as_tensor(s, dtype=torch.float64)
    ).numpy()
    assert np.allclose(ref, got, atol=1e-9)


def test_torch_gradient_flows():
    torch = pytest.importorskip("torch")
    s = torch.as_tensor(_tone(), dtype=torch.float64)
    y = (s + 0.05 * torch.randn(SIGNAL.n, dtype=torch.float64)).requires_grad_(True)
    (-si_snr_torch(y, s)).backward()
    assert torch.isfinite(y.grad).all()
    assert y.grad.abs().sum() > 0
