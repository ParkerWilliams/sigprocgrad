"""Retargeting, published slots and the single-input lookup."""

import csv

import numpy as np
import pytest

from carrier.config import SIGNAL
from carrier.exec_literal import run_cascade
from carrier.metrics import si_snr
from carrier.oracle import oracle_cap
from carrier.render import parse
from carrier.signals import make_episode
from scripts import report_mirror_retarget as report
from scripts.mirror_geometry import TABLE, changes, check_table, distances
from scripts.mirror_lookup import lookup, peak, restore
from scripts.mirror_prefix import CENTERS
from scripts.mirror_retarget import DONOR, donor, goal
from scripts.report_mirror_retarget import nearest_request, published, published_grid


def test_all_final_sources_match_in_full():
    _, src = donor()
    outputs, panels = published()
    with report.GRID.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert set(panels["neighbor"]) == set(CENTERS)
    for m in CENTERS:
        assert int(rows[panels["donor"][m]]["origin"]) == DONOR
        target, prompt = goal(src, m)
        assert target.startswith(prompt)
        assert prompt.endswith("4.05, 0.5008\n")
        assert len(prompt) < len(target)
        chosen = panels["neighbor"][m]
        assert float(rows[chosen]["margin"]) >= 0.005
        assert outputs[chosen] == target
    assert goal(src, DONOR)[0] == src


def test_control_continuations_have_the_same_inputs():
    with report.GRID.open(newline="") as f:
        rows = list(csv.DictReader(f))
    left, right = [[r for r in rows if r["phase"] == name] for name in ("continue", "sharp")]
    assert len(left) == len(right) == 24
    for a, b in zip(left, right, strict=True):
        assert a["request"] == b["request"] == a["origin"] == b["origin"]
        assert float(a["start_margin"]) == pytest.approx(float(b["start_margin"]), abs=1e-5)


def test_bad_fit_parent_is_rejected(tmp_path, monkeypatch):
    copy = tmp_path / "bad_parent.csv"
    copy.write_text(report.GRID.read_text().replace("donor,60,108,", "donor,60,-1,", 1))
    monkeypatch.setattr(report, "GRID", copy)
    with pytest.raises(ValueError, match="invalid parent"):
        published()


def test_one_observed_tone_and_stronger_carrier():
    t = np.arange(SIGNAL.n) / SIGNAL.fs
    x = 8 * np.sin(2 * np.pi * 2.5 * t) + 0.1 * np.cos(2 * np.pi * 114.875 * t)
    assert peak(x) == 114.875
    src = lookup(x)
    assert parse(src).slots == (115.2, 4.05, 0.5008)
    np.testing.assert_array_equal(restore(x), run_cascade([src, src], x))


def test_lookup_rejects_invalid_waveforms():
    for x in (np.zeros(SIGNAL.n), np.ones(SIGNAL.n - 1), np.full(SIGNAL.n, np.nan),
              np.zeros(SIGNAL.n, dtype=np.complex128), np.zeros((2, SIGNAL.n))):
        with pytest.raises(ValueError):
            lookup(x)


def test_supervised_and_input_selection_on_episode_one():
    ep = make_episode(1)
    m = nearest_request(ep.x, ep.s)
    assert m == 115
    assert published_grid()[CENTERS.index(m)] == lookup(ep.x)


def test_input_only_lookup_against_dev_reference():
    misses = []
    for seed in range(SIGNAL.walk_dev_seeds[1]):
        ep = make_episode(seed)
        y = restore(ep.x)
        if oracle_cap(ep) - si_snr(y, ep.s) > 3:
            misses.append(seed)
    assert misses == [67, 100, 156, 185]


def test_midpoint_comparisons_and_neighbor_counts():
    check_table()
    with TABLE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    lag = np.array([abs(int(r["nearest"]) - int(r["request"])) for r in rows])
    assert (lag == 1).sum() == 12 and (lag % 10 == 0).sum() == 73
    z = np.random.default_rng(7).normal(size=(len(CENTERS), 64)).astype(np.float32)
    d = distances(z)
    assert np.isinf(d.diagonal()).all()
    np.testing.assert_array_equal(d.T, d)
    hits = {"mid1": 10, "mid10": 10, "float16": 101, "bfloat16": 96}
    for name, offset, vectors in changes(z):
        if offset:
            np.testing.assert_array_equal(vectors, (z[:-2 * offset] + z[2 * offset:]) / 2)
        assert len(vectors) == len(CENTERS) - 2 * offset
        exact = [row[name + "_exact"] for row in rows]
        assert exact.count("") == 2 * offset
        assert exact.count("1") == hits[name]
