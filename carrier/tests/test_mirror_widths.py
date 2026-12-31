"""Copied-width legality, soft step cost, and full repeated-grid regression."""

import numpy as np
import pytest

from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from carrier.render import parse, render
from scripts.mirror_pairs import episode_data
from scripts.mirror_widths import (
    bracket, choose, copy_width, edge_error, grid_search, masks, projections, vocabulary,
)
from scripts.report_mirror_widths import paired


@pytest.fixture(scope="module")
def bank():
    return masks()


def test_coverage_and_literal_copy(bank):
    template, donor = vocabulary(bank)
    assert (len(template), len(donor)) == (181, 144)
    # Every FFT bin in the task's signal-frequency range has both shoulders.
    for k in range(480, 1281):
        left, right = bracket(template, donor, k / 8, 4)
        assert bank[left[0]].slots[0] >= k / 8 >= bank[right[0]].slots[0]
    for width in (1, 2, 4, 8):
        for (i, j) in bracket(template, donor, 114.875, width):
            new = copy_width(bank, (i, j))
            assert new.slots[::2] == bank[i].slots[::2]
            assert new.slots[1] == bank[j].slots[1]
            assert parse(render(new)) == new


@pytest.mark.parametrize("offset,edge", [(-1, 0.55), (0, 3), (1.7, 2.04)])
def test_soft_edge_error(offset, edge):
    z = np.linspace(-120, 120, 240000, endpoint=False) + 0.0005
    transition = (1 + np.tanh((z - offset) / (2 * edge))) / 2
    integral = np.sum(abs(transition - (z > 0))) * 0.001
    assert edge_error(offset, edge) == pytest.approx(integral, abs=1e-7)


def test_width_grid_matches_brute_force(bank):
    template, donor = vocabulary(bank)
    episodes = list(episode_data(0, 4))
    rows, probes = [], []
    grid = [(i, j) for i in list(template.values())[::19] for j in list(donor.values())[::17]]
    for _, x, s, _ in episodes:
        row, repeats = choose(bank, template, donor, x, s)
        grid.extend(row["fixed"])
        rows.append(row)
        probes.append(projections(x, s, repeats))
    waves, targets = (np.stack([ep[j] for ep in episodes]) for j in (1, 2))
    grid_search(bank, grid, waves, targets, rows, np.stack(probes, axis=1), block=17)
    for row, (_, x, s, _) in zip(rows, episodes, strict=True):
        codes = [copy_width(bank, spec) for spec in grid]
        best = max(si_snr(run_cascade([render(p)] * 2, x), s) for p in codes)
        assert row["grid_score"] == pytest.approx(best, abs=1e-8)
        assert row["survivors"] < len(grid)


def test_example_keeps_both_original_centers(bank):
    _, x, s, cap = next(episode_data(1, 2))
    row, _ = choose(bank, *vocabulary(bank), x, s)
    a, b = (copy_width(bank, spec) for spec in row["fixed"])
    assert a.slots == (130.2, 34.62, 0.9649)
    assert b.slots == (102.4, 28.92, 0.9169)
    assert (a.slots[0] - a.slots[1] / 2 + b.slots[0] + b.slots[1] / 2) / 2 == pytest.approx(114.875)
    assert cap - row["scores"][2] == pytest.approx(2.313, abs=0.001)
    assert min(cap - np.array(row["repeats"])) > 10


def test_comparison_preserves_pairing_and_counts_crossings():
    a = np.array([2, 7, 4, 1, 3])
    b = np.array([5, 2, 3, 0, 3])
    result = paired(a, b)
    assert result["median_gain_db"] == 1
    assert result["new_successes"] == 2
    assert result["lost_successes"] == 1
    assert result["success_change_pp"] == 20
    assert paired(a, a)["gain_ci95"] == [0, 0]
