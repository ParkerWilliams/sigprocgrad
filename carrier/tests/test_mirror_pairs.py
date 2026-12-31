"""Independent checks of finite-library screening against unpruned scores."""

import numpy as np
import pytest

from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr, trim_edges
from carrier.signals import make_episode
from scripts.mirror_pairs import (
    episode_data, finalists, gradient_choices, load_sources, pair_scores,
    partial_gram, projection_weights, solve,
)
from scripts.repeated_source import impulse_responses, rank_programs


@pytest.fixture(scope="module")
def sources():
    library, raw_index = load_sources()
    assert len(library) == len(set(library)) == 1458
    assert np.all(np.diff(raw_index) > 0)
    return [library[i] for i in np.random.default_rng(970).choice(len(library), 56, replace=False)]


@pytest.mark.parametrize("n", [1024, 1025])
def test_bound_encloses_every_projection(sources, n):
    rng = np.random.default_rng(175)
    z = rng.normal(size=n)
    v = trim_edges(rng.normal(size=n))
    h = impulse_responses(sources[:20], n)
    w = projection_weights(np.fft.rfft(z), v, n)
    truth = np.array([[trim_edges(run_cascade([a, b], z)) @ v for b in sources[:20]]
                      for a in sources[:20]])
    np.testing.assert_allclose((h * w) @ h.T, truth, rtol=1e-10, atol=1e-10)
    for k in (1, 17, len(w)):
        approx, err = partial_gram(h, h**2, w, k)
        assert (np.abs(approx - truth) <= err + 1e-10).all()


@pytest.mark.parametrize("seed", [0, 4, 7, 19])
def test_pruning_preserves_optimum_and_all_better_pairs(sources, seed):
    episode = make_episode(seed)
    x, s = episode.x, episode.s
    h = impulse_responses(sources, len(x))
    i, j = np.triu_indices(len(h))
    all_scores = pair_scores(np.fft.rfft(x), s, h, i, j)
    winners, _ = solve(x, s, h, h**2)
    assert winners["best"][-1] == pytest.approx(all_scores.max(), abs=1e-8)
    assert winners["repeat"][-1] == pytest.approx(all_scores[i == j].max(), abs=1e-8)
    # Force tiny screening stages even on this small bank.
    threshold = np.quantile(all_scores, 0.9)
    a, b, _ = finalists(x, s, h, h**2, threshold, width=8, cutoff=1)
    needed = (i < j) & (all_scores >= threshold)
    assert set(zip(i[needed], j[needed])) <= set(zip(a, b))
    for left, right, value in winners.values():
        literal = run_cascade([sources[left], sources[right]], x)
        assert si_snr(literal, s) == pytest.approx(value, abs=1e-8)


def test_alternating_search_matches_previous_ranking(sources):
    episode = make_episode(3)
    x, s = episode.x, episode.s
    h = impulse_responses(sources, len(x))
    picks = gradient_choices(x, s, h, h**2)
    active = x[None]
    for step, pair in enumerate(picks):
        k = int(rank_programs(active, s[None], h, h**2, "gradient").argmax())
        assert pair[step % 2] == k
        active = run_cascade([sources[k]], x)[None]


@pytest.mark.parametrize("start,stop", [(-1, 10), (0, 201), (0, 0), (10000, 10001)])
def test_only_walk_dev(start, stop):
    with pytest.raises(ValueError, match="walk-dev"):
        list(episode_data(start, stop))
