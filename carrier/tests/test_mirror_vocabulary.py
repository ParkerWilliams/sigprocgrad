"""Tests for discrete coordinate choices, including trim-aware surrogates."""

import numpy as np
import pytest

from carrier.exec_literal import run_cascade, run_literal
from carrier.metrics import si_snr, trim_edges
from carrier.signals import make_episode
from scripts.mirror_ablation import compare, reject_losses
from scripts.mirror_choice import CONTROLS, STEPS, choose_pair
from scripts.mirror_coordinate import replace
from scripts.mirror_extension import extend, revisits
from scripts.mirror_optimum import eligible, necessary, prepare, solve_subset, subset
from scripts.mirror_vocabulary import RULES, coefficients, dictionary, rank, search
from scripts.repeated_source import impulse_responses, rank_programs


@pytest.fixture(scope="module")
def library():
    keys, sources = dictionary()
    assert len(set(sources)) == len(keys) == 26064
    rng = np.random.default_rng(272)
    return [sources[i] for i in rng.choice(len(sources), size=25, replace=False)]


@pytest.mark.parametrize("seed", [1, 17])
def test_tangent_bounds_and_direction(library, seed):
    ep = make_episode(seed)
    h = impulse_responses(library, len(ep.x))
    a, b = library[:2]
    w = run_literal(a, ep.x)
    y = run_cascade([a, b], ep.x)
    outputs = np.stack([run_cascade([a, src], ep.x) for src in library])
    scores = si_snr(outputs, ep.s)
    ranks = {}
    for name in RULES:
        coeffs = [np.array([coef]) for coef in coefficients(w, ep.s, y, name)]
        ranks[name] = rank(coeffs, h, h**2, name)[0]
    delta = outputs - y
    h_fd = 1e-6 * np.linalg.norm(y) / np.linalg.norm(delta, axis=1).max()
    slope = (si_snr(y + h_fd * delta, ep.s) - si_snr(y - h_fd * delta, ep.s)) / (2 * h_fd)
    np.testing.assert_allclose((20 / np.log(10)) * (ranks["slope"] - ranks["slope"][1]),
                               slope, atol=1e-5, rtol=1e-5)

    def to_db(c):
        return 10 * np.log10(c**2 / (1 - c**2))

    fixed = to_db(ranks["bound"])
    projection = to_db(ranks["projection"])
    trim_edges(delta)[:] = 0
    t = trim_edges(ep.s) / np.linalg.norm(trim_edges(ep.s))
    z = trim_edges(outputs)
    corr = abs(z @ t) / np.sqrt(np.sum(z**2, axis=1) + np.sum(delta**2, axis=1))
    np.testing.assert_allclose(fixed, to_db(corr), atol=1e-7)
    for v in (fixed, projection):
        assert v[1] == pytest.approx(scores[1], abs=1e-7)
        assert (v <= scores + 1e-7).all()
    assert (projection >= fixed - 1e-7).all()
    assert (projection >= to_db(ranks["target"]) - 1e-7).all()


def test_small_dictionary_matches_alternation_and_replays_cache(library, tmp_path):
    episodes = [make_episode(i) for i in range(3)]
    waves = [(ep.x, ep.s) for ep in episodes]
    h = impulse_responses(library, len(episodes[0].x))
    result = search(library, waves, tmp_path, block=7)
    replay = search(library, waves, tmp_path, block=7)
    for name in RULES:
        np.testing.assert_array_equal(result[name], replay[name])
        scores = np.array(result[name])[:, :, 2]
        if name in ("bound", "projection"):
            assert np.min(np.diff(scores, axis=0)) >= -1e-7
        if name in ("target", "gradient"):
            for i, (x, s) in enumerate(waves):
                active = x
                for step in range(4):
                    k = rank_programs(active[None], s[None], h, h**2, name).argmax()
                    assert result[name][step][i][step % 2] == k
                    active = run_literal(library[k], x)


def test_exact_coordinate_beats_every_replacement_and_resumes(library, tmp_path):
    episodes = [make_episode(i) for i in range(4)]
    signals = [(ep.x, ep.s) for ep in episodes]
    last = [[0, 0, si_snr(run_cascade([library[0]] * 2, x), s)] for x, s in signals]
    for step in (1, 2, 3):
        path = tmp_path / f"progress-{step}.json"
        current, counts = replace(library, signals, last, step, state_file=path, block=7)
        assert (current, counts) == replace(library, signals, last, step, state_file=path)
        for i, (x, s) in enumerate(signals):
            fixed = 1 - step % 2
            assert current[i][fixed] == last[i][fixed]
            w = run_literal(library[last[i][fixed]], x)
            best = max(si_snr(run_literal(src, w), s) for src in library)
            assert current[i][2] == pytest.approx(best, abs=1e-7)
        last = current


@pytest.mark.parametrize("sign", [1, -1])
def test_global_screen_keeps_every_competitive_pair(library, sign, tmp_path):
    ep = make_episode(1)
    x, s = ep.x, sign * ep.s
    h = impulse_responses(library, len(x))
    u, v = np.triu_indices(len(h))
    truth = np.array([si_snr(run_cascade([library[a], library[b]], x), s)
                      for a, b in zip(u, v, strict=True)])
    levels = np.quantile(truth, [0.1, 0.9, 1])
    forms, tolerance = zip(*(necessary(x, s, level) for level in levels), strict=True)
    forms, slack = np.concatenate(forms), np.array(tolerance)
    screens = eligible(h, forms, slack)
    blocks, saved = prepare(library, tmp_path, tmp_path, forms, slack, block=7)
    np.testing.assert_array_equal(saved, screens)
    for mask, level in zip(screens, levels, strict=True):
        wanted = truth >= level
        assert mask[u[wanted]].all() and mask[v[wanted]].all()
        smaller = subset(blocks, np.flatnonzero(mask))
        np.testing.assert_array_equal(smaller, h[mask])
        _, _, score, _ = solve_subset(x, s, smaller, level)
        assert score == pytest.approx(truth.max(), abs=1e-7)
    with pytest.raises(ValueError):
        eligible(h * 0, forms, slack)


def test_extension_checks_next_node_and_chooses_by_actual_derivative(library, tmp_path):
    assert not revisits([(1, 1), (1, 1)])
    assert revisits([(1, 1), (1, 1), (1, 1)]) == 1
    ep = make_episode(1)
    ab = [[(0, 0), (0, 1), (2, 1), (2, 3)]]
    args = library, [(ep.x, ep.s)], ab
    paths = extend(*args, folder=tmp_path, limit=10, block=8)
    assert paths == extend(*args, folder=tmp_path, limit=10, block=8)
    path = paths[0]
    assert len(path) == 10 or revisits(path)
    for step in range(4, len(path)):
        old = path[step - 1]
        y = run_cascade([library[k] for k in old], ep.x)
        z = trim_edges(y)
        t = trim_edges(ep.s)
        r = z - (z @ t) / (t @ t) * t
        q = t / (z @ t) - r / (r @ r)
        fixed = 1 - step % 2
        assert old[fixed] == path[step][fixed]
        w = run_literal(library[old[fixed]], ep.x)
        scores = np.array([trim_edges(run_literal(src, w)) @ q for src in library])
        assert scores[path[step][step % 2]] == pytest.approx(scores.max(), abs=1e-7)


def test_control_factorial_compares_literal_directions(library, tmp_path):
    ep = make_episode(17)
    x, s = ep.x, ep.s
    t = trim_edges(s)
    for rule, (ref, norm) in CONTROLS.items():
        args = library, [(x, s)], [(1, 1)], rule
        path, = compare(*args, folder=tmp_path)
        assert len(path) == STEPS
        assert [path] == compare(*args, folder=tmp_path)
        for j, (before, after) in enumerate(zip(path[:-1], path[1:], strict=True), 1):
            free = j % 2
            assert before[1 - free] == after[1 - free]
            w = run_literal(library[before[1 - free]], x)
            q = t
            if ref != "target":
                z = trim_edges(w if ref == "gradient" else run_literal(library[before[free]], w))
                r = z - (z @ t) / (t @ t) * t
                q = t / (z @ t) - r / (r @ r)
            outputs = np.stack([run_literal(src, w) for src in library])
            scores = trim_edges(outputs) @ q
            if norm:
                scores /= np.linalg.norm(outputs, axis=1)
            assert scores[after[free]] == pytest.approx(scores.max(), abs=1e-7)


def test_choose_pair_uses_only_waveforms_and_returns_best_executed_source(library, tmp_path):
    ep = make_episode(17)
    waves = [(ep.x, ep.s)]
    baseline = search(library, waves)
    path = [r[0][:2] for r in baseline["slope"]]
    path, = extend(library, waves, [path], limit=STEPS)
    scores = [si_snr(run_cascade([library[k] for k in ab], ep.x), ep.s) for ab in path]
    value, pair, history = choose_pair(ep.x, ep.s, cache=tmp_path, sources=library)
    assert len(history) == STEPS
    np.testing.assert_allclose(history[:len(path)], scores, atol=1e-7)
    assert value == pytest.approx(max(scores))
    assert value == pytest.approx(si_snr(run_cascade(pair, ep.x), ep.s))
    with pytest.raises(ValueError):
        choose_pair(ep.x, ep.s[:-1], sources=library)
    with pytest.raises(ValueError):
        choose_pair(ep.x, ep.s, scans=0, sources=library)
    with pytest.raises(ValueError):
        choose_pair(ep.x, ep.s, sources=[])


def test_rejection_keeps_the_last_improving_state(library, tmp_path):
    ep = make_episode(17)
    keys = list(enumerate(range(len(library))))
    args = library, keys, [(ep.x, ep.s)], [[1, 1]], None, tmp_path
    trials, = reject_losses(*args)
    assert [trials] == reject_losses(*args)
    state = [1, 1]
    best = -np.inf
    for j, (key, donor, score) in enumerate(trials):
        assert key == donor
        ab = state.copy()
        ab[j % 2] = key
        result = si_snr(run_cascade([library[k] for k in ab], ep.x), ep.s)
        assert result == pytest.approx(score, abs=1e-7)
        if result > best + 1e-9:
            best, state = result, ab


def test_mixture_logit_derivative_is_probability_times_direction(library):
    ep = make_episode(17)
    outputs = np.stack([run_cascade([library[0], src], ep.x) for src in library[:6]])
    logits = np.linspace(-2, 2, len(outputs))

    def probabilities(v):
        exp = np.exp(v - v.max())
        return exp / exp.sum()

    def objective(v):
        return si_snr(probabilities(v) @ outputs, ep.s)

    p = probabilities(logits)
    mean = p @ outputs
    z, t = trim_edges(mean), trim_edges(ep.s)
    residual = z - (z @ t) / (t @ t) * t
    grad = (20 / np.log(10)) * (t / (z @ t) - residual / (residual @ residual))
    analytic = p * (trim_edges(outputs - mean) @ grad)
    h = 1e-5
    fd = [(objective(logits + d) - objective(logits - d)) / (2 * h)
          for d in h * np.eye(len(p))]
    np.testing.assert_allclose(fd, analytic, rtol=1e-5, atol=1e-7)
    assert abs(analytic.sum()) < 1e-10
