"""Tests for the development-only repeated-program control. No saved runs needed."""

import numpy as np
import pytest

from carrier.config import SIGNAL
from carrier.exec_literal import run_literal
from carrier.grammar import FAMILIES, sample_program
from carrier.metrics import si_snr, trim_edges
from carrier.render import is_canonical, parse, render
from carrier.signals import make_episode
from scripts.repeated_source import (
    WIDTHS, alternate, control, impulse_responses, propose, rank_programs, response_gradient,
    score, uphill_bin,
)


@pytest.mark.parametrize("n", [1024, 1025])
def test_response_gradient_matches_trimmed_finite_differences(n):
    rng = np.random.default_rng(501)
    s = rng.standard_normal(n)
    x = s + rng.standard_normal(n)
    g = response_gradient(x, s)
    spectrum = np.fft.rfft(x)
    # Check DC, the last bin (Nyquist only for even n), and a dense direction.
    for direction in (np.arange(len(g)) == 0, np.arange(len(g)) == len(g) - 1,
                      rng.standard_normal(len(g))):
        def value(h):
            return si_snr(np.fft.irfft(spectrum * (1 + h * direction), n=n), s)

        h = 1e-5
        assert g @ direction == pytest.approx((value(h) - value(-h)) / (2 * h), abs=1e-8)
    # Uniformly rescaling the output cannot change SI-SNR.
    assert abs(g.sum()) < 1e-11


def test_control_uses_the_same_canonical_source_at_both_nodes():
    episode = make_episode(7)
    x, s = episode.x, episode.s
    programs = propose(uphill_bin(x, s), len(x))
    assert all(map(is_canonical, programs))
    assert tuple(parse(p).slots[1] for p in programs) == WIDTHS
    assert len({parse(p).slots[0] for p in programs}) == 1
    for cap in (0.0, 20.0):
        row = control([x], [s], [cap])[0]
        for name, depth in (("once_db", 1), ("twice_db", 2)):
            expected = [cap - score([p] * depth, x, s) for p in programs]
            np.testing.assert_allclose(row[name], expected)
    assert score([programs[0] + "# noncanonical"], x, s) == -np.inf


def test_singular_identity_has_no_finite_derivative():
    with pytest.raises(ValueError, match="zero correlation"):
        response_gradient(np.zeros(SIGNAL.n), np.ones(SIGNAL.n))
    with pytest.raises(ValueError, match="perfect reconstruction"):
        response_gradient(np.ones(SIGNAL.n), np.ones(SIGNAL.n))


@pytest.mark.parametrize("n", [1024, 1025])
def test_program_directions_against_actual_execution(n):
    rng = np.random.default_rng(9)
    sources = [render(sample_program(rng, family.fid)) for family in FAMILIES]
    table = impulse_responses(sources, n)
    x = rng.normal(size=n)
    partner = run_literal(sources[1], x)
    target = x + rng.normal(size=n)
    inputs = np.stack([x, partner])
    targets = np.stack([target, target])
    args = inputs, targets, table, table**2
    gradient = rank_programs(*args, "gradient")
    direct = rank_programs(*args, "target")
    for i, wave in enumerate(inputs):
        outputs = np.stack([run_literal(src, wave) for src in sources])
        unit = outputs / np.linalg.norm(outputs, axis=1, keepdims=True)
        np.testing.assert_allclose(direct[i], trim_edges(unit) @ trim_edges(target), atol=1e-11)
        h = 1e-5
        delta = unit - wave
        fd = (si_snr(wave + h * delta, target) - si_snr(wave - h * delta, target)) / (2 * h)
        np.testing.assert_allclose(gradient[i], fd, rtol=1e-6, atol=1e-8)


def test_rejects_noncanonical_code_in_the_bank():
    with pytest.raises(ValueError, match="noncanonical"):
        impulse_responses(["# not a source"], SIGNAL.n)


@pytest.mark.parametrize("rule", ["gradient", "target", "static"])
def test_best_pair_and_repetition_checks_use_literal_scores(rule):
    eps = [make_episode(i) for i in (1, 7)]
    x = np.stack([ep.x for ep in eps])
    s = np.stack([ep.s for ep in eps])
    sources = [src for ep in eps for src in propose(uphill_bin(ep.x, ep.s), SIGNAL.n)]
    table = impulse_responses(sources, SIGNAL.n)
    caps = np.array([11.0, 23.0])
    result = alternate(sources, table, x, s, caps, rule)
    assert result["rank_scores_per_episode"] == len(sources) * (1 if rule == "static" else 4)
    for i, picks in enumerate(result["picks_by_episode"]):
        a, b, c, d = [sources[k] for k in picks]
        pairs = [(a, a), (a, b), (c, b), (c, d)]
        scores = [score(p, x[i], s[i]) for p in pairs]
        best = pairs[np.argmax(scores)]
        repeat = max(score([p, p], x[i], s[i]) for p in best)
        assert result["best_gap_db"][i] == pytest.approx(caps[i] - max(scores))
        assert result["pair_advantage_db"][i] == pytest.approx(max(scores) - repeat)
        if rule != "static":
            other = sources[result["picks_by_episode"][1 - i][0]]
            assert a != other
            # Rank on the alternative partner, but execute with the original.
            wave = run_literal(other, x[i])
            k = rank_programs(wave[None], s[i:i+1], table, table**2, rule).argmax()
            wrong = score([a, sources[k]], x[i], s[i])
            gain = result["partner_check"]["actual_partner_gain_db"][i]
            assert gain == pytest.approx(scores[1] - wrong)
