"""Independent checks of the continuous bounds against literal NumPy programs."""

from itertools import product

import numpy as np
import pytest

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.grammar import FAMILIES, Program, sample_program
from carrier.metrics import si_snr
from carrier.render import render
from scripts.mirror_depth import WIDTHS, records
from scripts.mirror_envelopes import (
    CUT, F, LOW, MIN, PEAK, check_setup, envelope, full, mixed_box, sections,
)
from scripts.mirror_intervals import LOG_FLOOR, certify, low_bounds, peak_bounds
from scripts.mirror_limits import GAP, SEEDS, SPLIT
from scripts.mirror_pairs import episode_data
from scripts.mirror_witness import Problem, Region
from scripts.repeated_source import impulse_responses


@pytest.mark.parametrize("seed", SEEDS)
def test_depth_control_on_two_call_misses(seed):
    rows = list(records(episode_data(seed, seed + 1)))
    assert [r["width"] for r in rows] == list(WIDTHS)
    row = rows[WIDTHS.index(4)]
    assert row["two"] > 3 and row["steeper"] > 3
    assert row["three"] < 0 and row["deeper_floor"] < 0


def test_close_legal_pair():
    _, x, s, cap = next(episode_data(100, 101))
    slots = [(48.16, 90.03, 0.5), (91.18, 3.984, 0.5)]
    y = run_cascade([render(Program(6, sl)) for sl in slots], x)
    assert cap - si_snr(y, s) == pytest.approx(3.02073, abs=1e-5)


def test_linear_minimum_over_every_monotone_vertex():
    rng = np.random.default_rng(268)
    region = Region(np.full(8, 0.2), np.full(8, 0.7), (2, 6))
    corners = []
    for n in range(5):
        for a, b, c, d in product([0.2, 0.7], repeat=4):
            corners.append([a, b, *([0.2] * n), *([0.7] * (4 - n)), c, d])
    for w in rng.normal(size=(32, 8)):
        h = region.minimizing_gains(w)
        assert np.all(np.diff(h[2:6]) >= 0)
        assert w @ h == pytest.approx(min(corners @ w), abs=1e-13)


def test_refuse_invalid_regions():
    with pytest.raises(ValueError, match="constant"):
        Region(np.array([1.0, 0.5]), np.ones(2), (0, 2)).check()
    with pytest.raises(ValueError, match="bounds"):
        Region(np.ones(2), np.zeros(2)).check()


@pytest.mark.parametrize("seed", SEEDS)
def test_adjoint_and_opposite_sign(seed):
    rng = np.random.default_rng(seed)
    problem = Problem(seed, GAP)
    v = rng.normal(size=problem.d.size)
    u = rng.normal(size=problem.t.size)
    assert problem.forward(v) @ u == pytest.approx(v @ problem.adjoint(u), abs=1e-11)
    check_setup(problem)
    box = full(problem)
    q = problem.negative()
    assert problem.verify(q, box, -1) > 0.0006
    with pytest.raises(ValueError, match="perpendicular"):
        problem.verify(problem.t, box, 1)
    with pytest.raises(ValueError, match="insufficient"):
        problem.verify(np.zeros_like(q), box, 1)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_value_and_derivative_enclosures(n):
    rng = np.random.default_rng(n)
    for _ in range(25):
        f = np.linspace(-5, 5, 81) if n else np.linspace(0, 10, 80, endpoint=False)
        w = rng.normal(size=len(f))
        bounds = peak_bounds(w, f, n) if n else low_bounds(w, f)
        if n:
            center = rng.uniform([-13, -13, 0.2] * n, [-0.5, -0.5, 1.9] * n)
        else:
            center = rng.uniform([-1, 0.2], [6, 1.9])
        radius = rng.uniform(0.001, 0.09, size=len(center))
        cost, _, gl, gh = bounds(center[None], radius[None])

        def actual(point):
            if not n:
                t, rate = point
                return w @ np.maximum(F, 1 / (1 + np.exp(LOG_FLOOR + (t - f) * rate)))
            h = np.ones_like(f)
            for a, b, rate in point.reshape(-1, 3):
                gain = 1 / (1 + np.exp(a - rate * f)) / (1 + np.exp(b + rate * f))
                h *= np.maximum(F, gain)
            return w @ h

        x = center + radius * rng.uniform(-0.9, 0.9, size=len(center))
        assert actual(x) >= cost[0] - 1e-10
        deriv = [(actual(x + delta) - actual(x - delta)) / 2e-6
                 for delta in 1e-6 * np.eye(len(x))]
        assert np.all(gl[0] - 1e-7 <= deriv)
        assert np.all(gh[0] + 1e-7 >= deriv)


def test_subdivision_fails_closed():
    f = np.linspace(0, 10, 80, endpoint=False)
    bounds = low_bounds(np.cos(f), f)
    lo, hi = [0.0, 0.4], [4.0, 2.0]
    least, count = certify(bounds, lo, hi)
    assert count > 1
    assert certify(bounds, lo, hi, least - 0.01)[0] >= least - 0.01
    with pytest.raises(ValueError, match="inconclusive"):
        certify(bounds, lo, hi, least + 0.1)
    with pytest.raises(ValueError, match="inconclusive"):
        certify(bounds, lo, hi, max_boxes=1)


def assigned(p, programs, gains):
    """Map executed sources to one of the analytic cases and check its premise."""
    h = gains[0] * gains[1]
    f, j, k = p.f, p.carrier, p.peak
    v = float(np.clip(h[k], MIN, 1.0))
    if h[j] >= LOW:
        return "carrier", envelope(p, "carrier")
    if v <= PEAK:
        return "small", envelope(p, "small", MIN, PEAK)
    masks = [i for i in (0, 1) if programs[i].name == "band_mask"]
    for src in programs:
        assert src.name not in ("resonator", "lowpass", "gauss_smooth")
        if src.name == "comb_notch":
            assert src.slots[0] < 2.6
    narrow = [i for i in masks if gains[i][f.searchsorted(CUT)] <= F + 1e-13]
    if not narrow:
        if not masks:
            kind = "broad"
        elif programs[1 - masks[0]].name in ("comb_notch", "bandstop"):
            kind = "stop"
        else:
            kind = "rising"
        return kind, envelope(p, kind, v, v)

    low, _, near, _ = sections(p)
    assert np.allclose(gains[narrow[0]][low], F, atol=1e-12, rtol=0)
    for m in masks:
        f0, width, edge = programs[m].slots
        x = f[near] - f[k]
        a = (f0 - width / 2 - f[k]) / edge
        b = (f[k] - f0 - width / 2) / edge
        assert max(a, b) <= 0.85
        raw = 1 / (1 + np.exp(a - x / edge)) / (1 + np.exp(b + x / edge))
        np.testing.assert_allclose(np.maximum(raw, F), gains[m][near], atol=1e-12)
        if m not in narrow:
            t = f0 - width / 2 - edge * LOG_FLOOR
            assert -10 <= t <= 10
    if len(masks) == 2:
        return "two_narrow" if len(narrow) == 2 else "one_wide", full(p)

    other, gain = programs[1 - narrow[0]], gains[1 - narrow[0]]
    if other.name == "comb_notch":
        return "comb", mixed_box(p, "comb", 1)
    if gain[k] <= SPLIT:
        kind = "moderate"
    elif other.name == "bandpass":
        kind = "band"
    elif other.name == "highpass":
        kind = "turn_early"
    else:
        assert other.name == "bandstop"
        center, width, _ = other.slots
        valley = np.sqrt(max(center - width / 2, 1e-9) * (center + width / 2))
        kind = "turn_early" if valley <= 2 else "turn_late"
    return kind, mixed_box(p, kind, PEAK if kind == "moderate" else SPLIT)


def examples():
    """Include all family pairs and the rare low-carrier, high-peak cases."""
    rng = np.random.default_rng(365)
    for a, b in product(FAMILIES, repeat=2):
        for _ in range(10):
            yield sample_program(rng, a.fid), sample_program(rng, b.fid)
    for freq in [85, 85.125, 85.5, 86]:
        for bw, edge in product([1, 2, 4, 8, 55, 135], [0.5, 0.666, 0.667, 1, 10]):
            mask = Program(6, (freq, bw, edge))
            # Include a very low stop with a turning point on each side of 3 Hz.
            for other in [mask, Program(3, (6, 12, 8)), Program(3, (21, 41, 8)),
                          Program(4, (1.5, 6, 5)), Program(4, (5.999, 6, 5))]:
                yield mask, other

    for peak in [85.125, 91.25, 106.75, 157.5]:
        narrow = Program(6, (peak, 4, 0.5))
        wide = Program(6, ((peak + 9) / 2, peak - 5, 0.5))
        for other in [narrow, wide, Program(1, (peak * 0.5, 2)), Program(1, (peak * 0.8, 2)),
                      Program(2, (peak, 95, 8)), Program(3, (20, 39, 8)),
                      Program(4, (1.25, 6, 5))]:
            yield narrow, other
            yield wide, other


def test_all_family_pairs_and_edge_cases_inside_bounds():
    problems = [Problem(i, GAP) for i in SEEDS]
    seen = set()
    for pair in examples():
        gains = impulse_responses([render(p) for p in pair], SIGNAL.n)
        for src, gain in zip(pair, gains):
            if src.name == "resonator":
                gain /= 4
        h = gains[0] * gains[1]
        for p in problems:
            kind, box = assigned(p, pair, gains)
            seen.add(kind)
            box.check()
            assert np.all(h >= box.lower - 2e-10), (p.peak, kind, pair)
            assert np.all(h <= box.upper + 2e-10), (p.peak, kind, pair)
            if box.rising:
                i, j = box.rising
                assert np.all(np.diff(h[i:j]) >= -2e-10)
    assert seen == {"carrier", "small", "broad", "rising", "stop", "two_narrow",
                    "one_wide", "moderate", "band", "turn_early", "turn_late", "comb"}
