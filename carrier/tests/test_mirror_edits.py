"""Directional derivative, lower-bound, clipping and literal execution checks."""

import numpy as np
import pytest

from carrier.exec_literal import run_cascade
from carrier.grammar import FAMILY_BY_NAME, Program, sample_program
from carrier.metrics import si_snr, si_snr_torch, trim_edges
from carrier.render import is_canonical, render
from carrier.signals import make_episode
from scripts.mirror_edits import RULES, Objective, literal, neighbors, nudge, walk
from scripts.mirror_noise import dictionary_pair, redraws
from scripts.mirror_scan import scan, stencils
from scripts.mirror_search import edit_slopes, search_pair
from scripts.mirror_single import single_bound
from scripts.mirror_starts import permutation, starters
from scripts.mirror_symmetry import Trace, inspect
from scripts.mirror_timing import measure
from scripts.mirror_widths import masks
from scripts.repeated_source import impulse_responses, rank_programs
from scripts.report_mirror_edits import mask_geometry


def mask(f0=70.6, bw=29.68, edge=5.602):
    return Program(FAMILY_BY_NAME["band_mask"].fid, (f0, bw, edge))


def test_one_call_bound_and_a_literal_filter():
    from carrier.oracle import oracle_cap

    ep = make_episode(171)
    result = single_bound(171)
    assert result["gap_lower"] == 10.93
    assert result["positive"] > 1e-5 and result["negative"] > 1e-5
    y = run_cascade([render(mask(ep.f_s, 4, 0.5))], ep.x)
    assert oracle_cap(ep) - si_snr(y, ep.s) > result["gap_lower"]


def test_timing_and_trace_do_not_change_walk():
    ep = make_episode(17)
    p = mask()
    counts, value = inspect(Trace(ep.x, ep.s), p, 17, "additive", 20)
    timed = measure(Objective(ep.x, ep.s), p, 17, 0, "additive", 20)
    assert timed["checked"] == counts["checked"] == counts["single"] + counts["tied"]
    assert timed["seconds"] > 0 and timed["impulses"] > 0
    assert timed["gap"] == pytest.approx(-value)
    assert counts["first_split"] == "none" and counts["flips"] == 0


def test_only_partially_overlapping_masks_set_different_sides():
    rows = {"a": ["10|4|0.5"] * 4,
            "b": ["12|4|0.5", "20|4|0.5", "10|2|1", "10|4|0.5"]}
    stats = mask_geometry(rows)
    assert stats["different_sides"] == 1
    assert stats["both_sharpest"] == 3
    assert stats["median_overlap_hz"] == 2


def test_autograd_on_arbitrary_program_outputs():
    torch = pytest.importorskip("torch")
    current = torch.tensor([2.0, -3.0], dtype=torch.double)
    edits = torch.tensor([[3.0, -3.0], [-1.0, 4.0], [2.0, -3.0]], dtype=torch.double)

    def score(y):
        torch.testing.assert_close(y, current, atol=0, rtol=0)
        return y[0]**2 * y[1]

    slopes = edit_slopes(current, edits, score)
    torch.testing.assert_close(slopes, (edits - current) @ current.new_tensor([-12, 4]))
    with pytest.raises(ValueError, match="nonempty"):
        edit_slopes(current, edits[:0], score)
    with pytest.raises(ValueError, match="scalar"):
        edit_slopes(current, edits, lambda y: y)


def test_autograd_sees_the_two_edit_gain():
    torch = pytest.importorskip("torch")
    ep = make_episode(17)
    p = mask()
    _, _, menu = next(t for t in stencils(p) if t[:2] == (0, 0.03))
    y = torch.from_numpy(literal((p, p), ep.x))
    choices = torch.from_numpy(np.stack([literal(pair, ep.x) for pair in menu]))
    target = torch.from_numpy(ep.s)
    slopes = edit_slopes(y, choices, lambda wave: si_snr_torch(wave, target))
    assert float(slopes[0] + slopes[1]) == pytest.approx(-0.875, abs=1e-3)
    assert float(slopes[2]) == pytest.approx(0.317, abs=1e-3)


def test_search_api_returns_executable_pair():
    ep = make_episode(17)
    p = mask()
    score, sources, trace = search_pair(ep.x, ep.s, steps=15, seed=17, initial=render(p))
    assert len(trace) == 16 and (np.diff(trace) >= 0).all()
    assert len(sources) == 2 and all(map(is_canonical, sources))
    assert trace[0] == pytest.approx(si_snr(literal((p, p), ep.x), ep.s))
    assert trace[-1] == score == pytest.approx(si_snr(run_cascade(sources, ep.x), ep.s))
    with pytest.raises(ValueError, match="canonical"):
        search_pair(ep.x, ep.s, initial="pass")
    with pytest.raises(ValueError, match="round count"):
        search_pair(ep.x, ep.s, steps=0)
    with pytest.raises(ValueError, match="equal length"):
        search_pair(ep.x, ep.s[:-1])


def test_actual_two_edit_counterexample():
    ep = make_episode(17)
    p = mask()
    _, row = scan(Objective(ep.x, ep.s), p)
    move = row["example"]
    assert (move["slot"], move["radius"]) == (0, 0.03)
    # Two one-sided losses, simultaneous gain, two tied losses.
    np.testing.assert_allclose(move["delta"], [-0.778, -2.417, 0.420, -6.097, -7.968],
                               atol=0.001)
    assert row["bound"]["false"] == 0
    predictions = move["prediction"]
    np.testing.assert_allclose([predictions[k] for k in ("additive", "slope", "bound")],
                               [-0.875, 0.317, -8.184], atol=0.001)
    assert row["slope"]["hidden_up"] >= 1
    assert row["additive"]["hidden_up"] < row["hidden"]


def test_mirror_and_controls_share_same_printed_edits():
    p = mask()
    for slot, radius, moves in stencils(p):
        plus, minus = nudge(p, slot, radius), nudge(p, slot, -radius)
        assert moves == [(plus, p), (p, minus), (plus, minus), (plus, plus), (minus, minus)]
    # Out-of-range perturbations or ones hidden by integer snapping are excluded.
    notch = Program(FAMILY_BY_NAME["comb_notch"].fid, (2, 1, 0.5))
    assert all(slot == 0 for slot, _, moves in stencils(notch))


@pytest.mark.parametrize("rule", RULES)
def test_legal_neighbors_and_policy_constraints(rule):
    p = mask(425, 23, 0.5)
    q = p if rule == "tied" else mask()
    for slot in range(3):
        menu = neighbors((p, q), slot, 0.025, rule)
        keys = set(map(frozenset, menu))
        assert frozenset((p, q)) not in keys
        assert len(keys) == len(menu) <= 8
        for u, v in menu:
            assert is_canonical(render(u)) and is_canonical(render(v))
            if rule == "tied":
                assert u == v
            if rule == "single":
                assert (p == u) != (q == v)
            if rule == "no_split":
                assert (u.slots[slot] - p.slots[slot]) * (v.slots[slot] - q.slots[slot]) >= 0
    if rule == "tied":
        with pytest.raises(ValueError):
            neighbors((p, mask()), 0, 0.025, rule)


@pytest.mark.parametrize("n", [1024, 1025, 8192])
def test_gradients_and_bounds_against_literal_waveforms(n):
    rng = np.random.default_rng(n)
    x = rng.normal(size=n)
    s = x + rng.normal(size=n)
    obj = Objective(x, s)
    for fid in range(8):
        base = sample_program(rng, fid)
        pair = base, base
        y = literal(pair, x)
        moves = neighbors(pair, 0, 0.03, "bound")
        ab = np.stack([literal(uv, x) for uv in moves])
        separate = np.stack([literal((u, base), x) + literal((base, v), x) - y
                             for u, v in moves])
        actual = si_snr(ab, s)
        np.testing.assert_allclose(obj.predict(pair, y, moves, "exact"), actual, atol=1e-8)
        for rule, direction in (("additive", separate - y), ("slope", ab - y)):
            h = 1e-6 / max(1, np.linalg.norm(direction) / np.linalg.norm(y))
            fd = (si_snr(y + h * direction, s) - si_snr(y - h * direction, s)) / (2 * h)
            np.testing.assert_allclose(obj.predict(pair, y, moves, rule), fd,
                                       rtol=1e-5, atol=1e-5)
        bound = obj.predict(pair, y, moves, "bound")
        assert (bound <= actual - si_snr(y, s) + 1e-8).all()
        # The difference in residual energies must be precisely the discarded edges.
        t = trim_edges(s) / np.linalg.norm(trim_edges(s))
        estimate = abs(trim_edges(ab) @ t)**2 / 10**((bound + si_snr(y, s)) / 10)
        exact = np.sum((trim_edges(ab) - np.outer(trim_edges(ab) @ t, t))**2, axis=1)
        discarded = np.sum((ab - y)**2, axis=1) - np.sum(trim_edges(ab - y)**2, axis=1)
        np.testing.assert_allclose(estimate - exact, discarded, rtol=1e-7, atol=1e-8)
        untrimmed = obj.predict(pair, y, moves, "untrimmed")
        np.testing.assert_allclose(untrimmed, abs(ab @ s) / np.linalg.norm(ab, axis=1))
        target = obj.predict(pair, y, moves, "target")
        np.testing.assert_allclose(target, abs(trim_edges(ab) @ t) / np.linalg.norm(ab, axis=1))


@pytest.mark.parametrize("rule", RULES)
def test_reproducible_walk_accepts_literal_improvements_only(rule):
    ep = make_episode(0)
    obj = Objective(ep.x, ep.s)
    first = mask()
    pair, path, counts = walk(obj, first, 0, rule, steps=12)
    again, values, _ = walk(obj, first, 0, rule, steps=12)
    assert pair == again
    np.testing.assert_array_equal(path, values)
    assert (np.diff(path) >= 0).all()
    assert counts["checked"] <= 12
    assert counts["ranked"] <= 8 * 12
    assert counts["accepted"] == (np.diff(path) > 0).sum()
    assert path[-1] == pytest.approx(si_snr(literal(pair, ep.x), ep.s))
    if rule == "tied":
        assert pair[0] == pair[1]


def test_shuffled_and_target_initializations():
    sources = [render(mask(f)) for f in (50, 100, 150, 180, 200)]
    ids = np.arange(len(sources)) + 10
    episodes = [make_episode(i) for i in range(6)]
    waves, targets = [np.stack([getattr(ep, field) for ep in episodes]) for field in ("x", "s")]
    starts = starters(sources, ids, waves, targets)
    h = impulse_responses(sources, waves.shape[1])
    for i, ep in enumerate(episodes):
        for ref in ("gradient", "target"):
            k = rank_programs(ep.x[None], ep.s[None], h, h**2, ref).argmax()
            assert starts[ref][i] == ids[k]
    np.testing.assert_array_equal(np.sort(starts["shuffle"]), np.sort(starts["gradient"]))
    order = permutation(200)
    np.testing.assert_array_equal(np.sort(order), np.arange(200))
    assert (order != np.arange(200)).all()


def test_noise_redraws_hold_carrier_and_clean_signal_fixed():
    from dataclasses import replace
    from carrier.config import SIGNAL

    ep = make_episode(2)
    a, b = redraws(ep, count=2)
    t = np.arange(len(ep.x)) / SIGNAL.fs
    carrier = ep.a_c * np.sin(2 * np.pi * ep.f_c * t + ep.phi_c)
    noise = np.random.default_rng([907, ep.seed, 0]).normal(0.0, ep.sigma, len(ep.x))
    np.testing.assert_allclose(a.x - carrier - a.s, noise, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(a.s, ep.s)
    assert a.f_c == ep.f_c and a.f_s == ep.f_s
    assert a.raw_si_snr_db == pytest.approx(si_snr(a.x, a.s))
    assert not np.array_equal(a.x, ep.x)
    assert not np.array_equal(a.x, b.x)
    with pytest.raises(ValueError):
        next(redraws(replace(ep, seed=-1)))


def test_fixed_dictionary_pair_uses_the_original_best_step():
    bank = masks()
    ids = list(bank)[:7]
    row = {}
    for i, k in enumerate(ids, 1):
        row.update({f"template_{i}": k, f"donor_{i}": k, f"gap_{i}": abs(4 - i)})
    pair, gap = dictionary_pair(row, bank)
    assert pair == [render(bank[ids[2]]), render(bank[ids[3]])]
    assert gap == 0
    row["gap_1"] = -1
    assert dictionary_pair(row, bank) == ([render(bank[ids[0]])] * 2, -1)
