"""Both executors, and the parity between them (spec 4.2, 4.3, gate M1-G2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from carrier.config import GRAMMAR, SIGNAL
from carrier.exec_diff import (
    apply_response,
    denorm_all_families,
    denorm_torch,
    response_all_families,
    response_diff,
    rfftfreq,
    run_diff,
    run_diff_mixture,
    run_diff_per_item,
    soft_clamp,
)
from carrier.exec_literal import LiteralExecError, run_cascade, run_literal, run_program
from carrier.grammar import (
    FAMILIES,
    FAMILY_BY_NAME,
    MAX_SLOTS,
    N_FAMILIES,
    Program,
    denormalize_slots,
    sample_program,
)
from carrier.render import render
from carrier.signals import make_episode


@pytest.fixture(scope="module")
def episode():
    return make_episode(0)


# --------------------------------------------------------------------------
# literal executor
# --------------------------------------------------------------------------


def test_literal_runs_every_family(episode):
    rng = np.random.default_rng(0)
    for fam in FAMILIES:
        y = run_program(sample_program(rng, fam.fid), episode.x)
        assert y.shape == episode.x.shape
        assert np.all(np.isfinite(y))


def test_literal_response_stays_within_clamps(episode):
    """No program may exceed the attenuation budget in either direction."""
    rng = np.random.default_rng(1)
    f = rfftfreq()
    for _ in range(200):
        prog = sample_program(rng)
        g = response_diff(prog.fid, torch.as_tensor([prog.slots], dtype=torch.float64), f,
                          soft=False)[0]
        assert float(g.min()) >= GRAMMAR.floor - 1e-12
        assert float(g.max()) <= GRAMMAR.ceil + 1e-12


@pytest.mark.parametrize(
    "src",
    [
        "def process(x, fs=1024.0):\n    return open('secrets')\n",
        "def process(x, fs=1024.0):\n    return eval('1')\n",
        "def process(x, fs=1024.0):\n    return exec('1')\n",
        "import os\ndef process(x, fs=1024.0):\n    return x\n",
        "def process(x, fs=1024.0):\n    import subprocess\n    return x\n",
        "def process(x, fs=1024.0):\n    return __import__('os')\n",
    ],
)
def test_literal_namespace_is_scrubbed(src, episode):
    with pytest.raises(LiteralExecError):
        run_literal(src, episode.x)


def test_literal_rejects_bad_output(episode):
    with pytest.raises(LiteralExecError):
        run_literal("def process(x, fs=1024.0):\n    return x[:10]\n", episode.x)
    with pytest.raises(LiteralExecError):
        run_literal("def process(x, fs=1024.0):\n    return x*float('nan')\n", episode.x)
    with pytest.raises(LiteralExecError):
        run_literal("def process(x, fs=1024.0):\n    return 1/0\n", episode.x)
    with pytest.raises(LiteralExecError):
        run_literal("not python at all", episode.x)
    with pytest.raises(LiteralExecError):
        run_literal("def other(x):\n    return x\n", episode.x)


def test_cascade_is_series_composition(episode):
    rng = np.random.default_rng(2)
    a, b = sample_program(rng), sample_program(rng)
    sa, sb = render(a), render(b)
    assert np.allclose(
        run_cascade([sa, sb], episode.x), run_literal(sb, run_literal(sa, episode.x))
    )


# --------------------------------------------------------------------------
# parity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fid", range(N_FAMILIES))
def test_parity_literal_vs_differentiable(fid, episode):
    """Gate M1-G2a per family, at hard clamps so it isolates the formulas."""
    rng = np.random.default_rng(100 + fid)
    x = torch.as_tensor(episode.x, dtype=torch.float64).unsqueeze(0)
    worst = 0.0
    for _ in range(40):
        prog = sample_program(rng, fid)
        y_lit = run_literal(render(prog), episode.x)
        y_diff = run_diff(fid, torch.as_tensor([prog.slots], dtype=torch.float64), x, soft=False)
        worst = max(worst, float(np.max(np.abs(y_lit - y_diff[0].numpy())) / np.max(np.abs(y_lit))))
    assert worst < 1e-6, f"{FAMILIES[fid].name} parity {worst:.2e}"


def test_parity_holds_for_odd_and_even_lengths():
    """rfft/irfft conventions: always pass n= (spec 12, known traps)."""
    rng = np.random.default_rng(3)
    prog = Program(FAMILY_BY_NAME["bandpass"].fid, (100.0, 20.0, 4.0))
    for n in (8192, 8191, 512, 511):
        x_np = rng.normal(size=n)
        y_lit = run_literal(render(prog), x_np)
        f = rfftfreq(n, SIGNAL.fs)
        g = response_diff(prog.fid, torch.as_tensor([prog.slots], dtype=torch.float64), f,
                          soft=False)
        y_diff = apply_response(torch.as_tensor(x_np).unsqueeze(0), g, n)[0].numpy()
        assert np.allclose(y_lit, y_diff, atol=1e-12), f"n={n}"


# --------------------------------------------------------------------------
# soft clamps and the mixture identity
# --------------------------------------------------------------------------


def test_soft_clamp_brackets_and_is_bounded():
    g = torch.linspace(-1.0, 6.0, 4001, dtype=torch.float64)
    hard = soft_clamp(g, soft=False)
    soft = soft_clamp(g, soft=True)
    assert float(hard.min()) >= GRAMMAR.floor - 1e-15
    assert float(hard.max()) <= GRAMMAR.ceil + 1e-15
    # the soft version overshoots by at most log(2)/beta at each clamp
    bound = 2.0 * float(np.log(2) / GRAMMAR.soft_beta)
    assert float((soft - hard).abs().max()) < bound


def test_soft_clamp_has_gradient_over_the_reachable_range():
    """Gradient must survive everywhere a response can actually land.

    Raw responses in this grammar live in [0, CEIL]: nothing exceeds the
    resonator's peak of exactly CEIL, and magnitudes are non-negative. Over that
    range the soft clamp's derivative is strictly positive. (Far outside it -- more
    than ln(1/tiny)/beta ~ 1.9 above CEIL -- the sigmoid underflows to exactly
    zero in float64, which no family can reach.)
    """
    g = torch.linspace(0.0, GRAMMAR.ceil, 4001, dtype=torch.float64).requires_grad_(True)
    soft_clamp(g, soft=True).sum().backward()
    assert float(g.grad.min()) > 0.0

    # the floor's gradient at the deepest possible stopband (G = 0) is small but
    # real; beta trades this against stopband gain accuracy (decision D7)
    deep = torch.zeros(4, dtype=torch.float64).requires_grad_(True)
    soft_clamp(deep, soft=True).sum().backward()
    assert 0.0 < float(deep.grad.min()) < 1e-3


def test_hard_clamp_has_dead_gradient_where_soft_does_not():
    deep = torch.full((16,), 1e-6, dtype=torch.float64).requires_grad_(True)
    soft_clamp(deep, soft=False).sum().backward()
    assert float(deep.grad.abs().max()) == 0.0


def test_mixture_equals_weighted_sum_of_runs(episode):
    """Linearity of irfft: the warmup mixture costs one transform, not eight."""
    rng = np.random.default_rng(4)
    x = torch.as_tensor(episode.x, dtype=torch.float64).unsqueeze(0)
    slots_pf = torch.zeros(1, N_FAMILIES, MAX_SLOTS, dtype=torch.float64)
    for fam in FAMILIES:
        p = sample_program(rng, fam.fid)
        slots_pf[0, fam.fid, : fam.n_slots] = torch.as_tensor(p.slots, dtype=torch.float64)
    w = torch.softmax(torch.as_tensor(rng.normal(size=(1, N_FAMILIES))), dim=-1)
    mixed = run_diff_mixture(w, slots_pf, x)
    manual = sum(
        w[0, fam.fid] * run_diff(fam.fid, slots_pf[:, fam.fid, : fam.n_slots], x)
        for fam in FAMILIES
    )
    assert torch.allclose(mixed, manual, atol=1e-12)


def test_per_item_families_match_single_family_runs(episode):
    """Batched hard-regime selection must equal running each item on its own."""
    rng = np.random.default_rng(5)
    b = 6
    x = torch.as_tensor(np.stack([make_episode(i).x for i in range(b)]), dtype=torch.float64)
    fids = torch.as_tensor(rng.integers(0, N_FAMILIES, b))
    slots_pf = torch.as_tensor(rng.uniform(0.1, 0.9, (b, N_FAMILIES, MAX_SLOTS)))
    phys = denorm_all_families(slots_pf)
    got = run_diff_per_item(fids, phys, x)
    for i in range(b):
        fid = int(fids[i])
        k = FAMILIES[fid].n_slots
        want = run_diff(fid, phys[i : i + 1, fid, :k], x[i : i + 1])
        assert torch.allclose(got[i : i + 1], want, atol=1e-12)


# --------------------------------------------------------------------------
# denormalisation
# --------------------------------------------------------------------------


def test_denorm_torch_matches_numpy_per_family():
    """Spec 12: a shared denormalisation across families is a silent unit bug."""
    rng = np.random.default_rng(6)
    for fam in FAMILIES:
        norm = rng.uniform(0.0, 1.0, (32, fam.n_slots))
        want = np.array([denormalize_slots(fam.fid, row) for row in norm])
        got = denorm_torch(fam.fid, torch.as_tensor(norm)).numpy()
        assert np.allclose(got, want, rtol=1e-12)


def test_denorm_all_families_uses_each_familys_own_ranges():
    norm = torch.full((4, N_FAMILIES, MAX_SLOTS), 0.5, dtype=torch.float64)
    phys = denorm_all_families(norm)
    for fam in FAMILIES:
        for j, slot in enumerate(fam.slots):
            want = slot.to_phys(0.5)
            assert float(phys[0, fam.fid, j]) == pytest.approx(want, rel=1e-12)


def test_response_all_families_matches_individual_calls():
    rng = np.random.default_rng(7)
    f = rfftfreq()
    norm = torch.as_tensor(rng.uniform(0.05, 0.95, (3, N_FAMILIES, MAX_SLOTS)))
    phys = denorm_all_families(norm)
    allr = response_all_families(phys, f)
    for fam in FAMILIES:
        one = response_diff(fam.fid, phys[:, fam.fid, : fam.n_slots], f)
        assert torch.allclose(allr[:, fam.fid], one, atol=1e-14)


# --------------------------------------------------------------------------
# gradients: the seam requirement
# --------------------------------------------------------------------------


def test_gradient_reaches_slots_and_input(episode):
    """The seam needs both: dL/dslots for this node, dL/dx for the node before it."""
    x = torch.as_tensor(episode.x, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    prog = Program(FAMILY_BY_NAME["band_mask"].fid, (110.0, 8.0, 0.8))
    slots = torch.tensor([prog.slots], dtype=torch.float64, requires_grad=True)
    run_diff(prog.fid, slots, x).pow(2).sum().backward()
    assert torch.isfinite(slots.grad).all() and float(slots.grad.abs().sum()) > 0
    assert torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0


def test_gradient_crosses_a_two_node_seam(episode):
    """dL/dz1 must exist *through* node 2's execution (spec 6.1)."""
    from carrier.metrics import si_snr_torch

    x = torch.as_tensor(episode.x, dtype=torch.float64).unsqueeze(0)
    s = torch.as_tensor(episode.s, dtype=torch.float64).unsqueeze(0)
    bm = FAMILY_BY_NAME["band_mask"].fid
    slots1 = torch.tensor([[222.0, 400.0, 0.5]], dtype=torch.float64, requires_grad=True)
    slots2 = torch.tensor([[episode.f_s, 6.0, 0.6]], dtype=torch.float64, requires_grad=True)
    m = run_diff(bm, slots1, x)
    y = run_diff(bm, slots2, m)
    (-si_snr_torch(y, s)).sum().backward()
    assert float(slots1.grad.abs().sum()) > 0, "node 1 received no gradient across the seam"
    assert float(slots2.grad.abs().sum()) > 0
