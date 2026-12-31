"""A real two-node derivative, separate from the hard choice and literal score."""

import numpy as np
import pytest
import torch

from carrier.exec_literal import run_cascade, run_literal
from carrier.metrics import si_snr, si_snr_torch
from carrier.oracle import oracle_cap
from carrier.signals import make_episode
from scripts.mirror_mixture import (
    BANKS, SCALES, choose_pair, circle_keys, gradients, programs, query_step, relaxed, responses,
    scale_for,
)
from scripts.report_mirror_mixture import key_tables, one_step_keys


def example():
    ep = make_episode(1)
    return torch.from_numpy(ep.x[None]), torch.from_numpy(ep.s[None])


def test_gradient_across_two_literal_mixtures():
    x, target = example()
    indices = [3, 55, 87]
    gains = responses("grid")[indices]
    source = [programs("grid")[i] for i in indices]
    divisor = scale_for(gains, x, "area")
    grad, uniform = gradients(x, target, gains)
    torch.testing.assert_close(grad[:, 0], grad[:, 1])
    assert grad[0, 0].abs().max() > 0.1

    # Independent reference. Mix *time-domain* outputs of literal programs.
    def value(a):
        y = x[0].numpy()
        for node in a:
            p = np.exp(node)
            p /= p.sum()
            y = sum(w * run_literal(src, y) / d for w, src, d in
                    zip(p, source, divisor[0].numpy(), strict=True))
        return si_snr(y, target[0].numpy())

    a = np.zeros((2, 3))
    assert value(a) == pytest.approx(float(uniform[0]), abs=1e-9)
    for node, column in np.ndindex(a.shape):
        h = np.zeros_like(a)
        h[node, column] = 1e-5
        centered = (value(a + h) - value(a - h)) / 2e-5
        assert centered == pytest.approx(float(grad[0, node, column]), abs=1e-6)


def test_positive_rescaling_cancels_after_normalization():
    x, target = example()
    gains = responses("grid")[::9]
    factors = torch.linspace(0.25, 6.0, len(gains), dtype=x.dtype)[:, None]
    for method in SCALES:
        g, _ = gradients(x, target, gains, method)
        scaled, _ = gradients(x, target, gains * factors, method)
        if method == "raw":
            assert not torch.allclose(g, scaled)
        else:
            torch.testing.assert_close(g, scaled, atol=1e-9, rtol=1e-9)


def test_gain_sum_normalization_is_an_implicit_logit_offset():
    x, target = example()
    gains = responses("grid")[::11]
    # Make the divisors very different without changing any single hard score.
    gains = gains * torch.linspace(0.25, 6.0, len(gains), dtype=x.dtype)[:, None]
    divisor = scale_for(gains, x, "area")
    gen = torch.Generator().manual_seed(912)
    logits = torch.randn(1, 2, len(gains), generator=gen, dtype=x.dtype, requires_grad=True)
    a = relaxed(x, logits, gains, divisor)
    b = relaxed(x, logits - divisor.log()[:, None], gains, torch.ones_like(divisor))
    sa, sb = (si_snr_torch(y, target).sum() for y in (a, b))
    torch.testing.assert_close(sa, sb, atol=1e-9, rtol=1e-9)
    ga, = torch.autograd.grad(sa, logits)
    gb, = torch.autograd.grad(sb, logits)
    torch.testing.assert_close(ga, gb, atol=1e-9, rtol=1e-9)


def test_query_update_matches_backpropagation():
    x, target = example()
    gains = responses("grid")
    divisor = scale_for(gains, x, "area")
    grad, _ = gradients(x, target, gains)
    gen = np.random.default_rng(291)
    for name, keys in key_tables(gen.normal(size=(101, 64)), gen.normal(size=(101, 64))):
        if name.endswith("_white"):
            torch.testing.assert_close(keys.T @ keys, torch.eye(64, dtype=x.dtype))
        q = x.new_zeros(1, 2, keys.shape[1], requires_grad=True)
        y = relaxed(x, q @ keys.T, gains, divisor)
        update, = torch.autograd.grad(si_snr_torch(y, target).sum(), q)
        torch.testing.assert_close(update @ keys.T, one_step_keys(grad, keys))


def test_response_normalizations_match_actual_programs():
    x, _ = example()
    wave = x[0].numpy()
    gains = responses("grid")[:4]
    impulse = np.zeros_like(wave)
    impulse[0] = 1
    for method, signal in (("impulse", impulse), ("input", wave)):
        norms = [np.linalg.norm(run_literal(src, signal)) for src in programs("grid")[:4]]
        np.testing.assert_allclose(scale_for(gains, x, method)[0].numpy(), norms, rtol=1e-10)


def test_union_returns_the_original_sources_twice():
    ep = make_episode(1)
    assert [len(programs(name)) for name in BANKS] == [101, 532, 1458, 1559, 632, 2090]
    score, pair = choose_pair(ep.x, ep.s)
    assert pair[0] == pair[1] and pair[0] in programs()
    assert score == si_snr(run_cascade(pair, ep.x), ep.s)
    assert oracle_cap(ep) - score <= 3


def test_circle_direct_update_matches_rotations_and_projected_gradient():
    x, target = example()
    gains = responses("grid")
    keys = circle_keys(len(gains))
    g, _ = gradients(x, target, gains)
    q = query_step(x, target, gains, keys)
    assert q.shape == (1, 2, 2)
    torch.testing.assert_close(q, g @ keys)
    torch.testing.assert_close(keys.norm(dim=1), torch.ones(len(keys), dtype=x.dtype))
    rotated = torch.roll(keys, 7, dims=0)
    other = query_step(x, target, gains, rotated)
    torch.testing.assert_close(other @ rotated.T, q @ keys.T)
    score, pair = choose_pair(x[0].numpy(), target[0].numpy(), bank="grid", keys=keys)
    assert pair[0] == pair[1] == programs("grid")[int((q @ keys.T)[0, 0].argmax())]
    assert score == pytest.approx(si_snr(run_cascade(pair, x[0].numpy()), target[0].numpy()))


def test_ordered_controls_have_the_declared_geometry():
    from scripts.mirror_dimensions import ordered, harmonics

    cosines = ordered(101, 64)
    np.testing.assert_allclose(cosines.T @ cosines, np.eye(64), atol=1e-12)
    waves = harmonics(101, 64)
    np.testing.assert_allclose(waves[:, :2], circle_keys(101).numpy(), atol=1e-12)
    np.testing.assert_allclose(waves.T @ waves, 50.5 * np.eye(64), atol=1e-11)
    for width in (2, 4, 8, 16, 32, 64):
        np.testing.assert_allclose((waves[:, :width] ** 2).sum(axis=1), width / 2)
    with pytest.raises(ValueError):
        circle_keys(101, 100)


def test_invalid_requests():
    x, target = example()
    with pytest.raises(ValueError):
        choose_pair(x[0].numpy(), np.zeros(x.shape[1]))
    with pytest.raises(ValueError):
        choose_pair(x[0].numpy(), target[0].numpy().astype(complex))
    with pytest.raises(ValueError):
        gradients(x, target, torch.zeros(4, x.shape[1] // 2 + 1))
    with pytest.raises(ValueError):
        gradients(x, target, x, nodes=2)
    with pytest.raises(ValueError):
        programs("missing")
