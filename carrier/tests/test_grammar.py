"""Grammar structure, slot normalisation, and edit semantics (spec 4.1, 5.1)."""

from __future__ import annotations

import numpy as np
import pytest

from carrier.config import AE, GRAMMAR
from carrier.grammar import (
    CARRYOVER_ROLES,
    EDIT_KINDS,
    FAMILIES,
    MAX_SLOTS,
    N_FAMILIES,
    Edit,
    Program,
    apply_edit,
    carryover_norm,
    denormalize_slots,
    neutral_program,
    normalize_slots,
    sample_edit,
    sample_program,
)


def test_table_matches_spec_shape():
    assert N_FAMILIES == 8 == GRAMMAR.n_families
    assert MAX_SLOTS == 3 == GRAMMAR.max_slots
    names = [f.name for f in FAMILIES]
    assert names == [
        "lowpass", "highpass", "bandpass", "bandstop",
        "comb_notch", "gauss_smooth", "band_mask", "resonator",
    ]
    for fam in FAMILIES:
        assert 1 <= fam.n_slots <= MAX_SLOTS
        for slot in fam.slots:
            assert slot.lo < slot.hi
            assert slot.role in ("centre", "width", "width_inv", "shape")


def test_every_family_has_exactly_one_centre_slot():
    """The carry-over table depends on this being unambiguous."""
    for fam in FAMILIES:
        centres = [s for s in fam.slots if s.role == "centre"]
        assert len(centres) == 1, f"{fam.name} has {len(centres)} centre slots"


@pytest.mark.parametrize("fid", range(N_FAMILIES))
def test_normalisation_roundtrip(fid):
    rng = np.random.default_rng(fid)
    fam = FAMILIES[fid]
    for _ in range(200):
        norm = rng.uniform(0.0, 1.0, fam.n_slots)
        phys = denormalize_slots(fid, norm)
        back = normalize_slots(fid, phys)
        assert np.allclose(back, norm, atol=1e-12)
        for slot, v in zip(fam.slots, phys):
            assert slot.lo - 1e-9 <= v <= slot.hi + 1e-9


@pytest.mark.parametrize("fid", range(N_FAMILIES))
def test_normalisation_endpoints(fid):
    fam = FAMILIES[fid]
    lo = denormalize_slots(fid, [0.0] * fam.n_slots)
    hi = denormalize_slots(fid, [1.0] * fam.n_slots)
    for slot, a, b in zip(fam.slots, lo, hi):
        assert a == pytest.approx(slot.lo, rel=1e-12)
        assert b == pytest.approx(slot.hi, rel=1e-12)


def test_program_snaps_to_printed_precision():
    """A program *is* its printed form; construction must canonicalise."""
    p = Program(FAMILIES[0].fid, (123.456789, 4.4444444))
    assert p.slots == (123.5, 4.444)
    # already-snapped values are unchanged (idempotent)
    assert Program(p.fid, p.slots).slots == p.slots


def test_program_clamps_and_rounds_integer_slots():
    comb = [f for f in FAMILIES if f.name == "comb_notch"][0]
    p = Program(comb.fid, (25.0, 3.7, 2.0))
    assert p.slots[1] == 4.0  # n_harm rounds
    assert Program(comb.fid, (25.0, 99.0, 2.0)).slots[1] == 6.0  # and clamps to range


def test_program_rejects_wrong_slot_count():
    with pytest.raises(ValueError):
        Program(FAMILIES[0].fid, (1.0, 2.0, 3.0))


def test_sampling_is_uniform_in_normalised_space():
    rng = np.random.default_rng(0)
    fam = [f for f in FAMILIES if f.name == "bandpass"][0]
    norms = np.array([sample_program(rng, fam.fid).norm() for _ in range(4000)])
    for k in range(fam.n_slots):
        # mean of U(0,1) is 0.5; snapping perturbs it only slightly
        assert abs(norms[:, k].mean() - 0.5) < 0.03
        assert norms[:, k].min() < 0.05 and norms[:, k].max() > 0.95


def test_edit_vector_encoding():
    e = Edit("family_switch", target_fid=3, magnitude=0.0, fresh=(0.1, 0.2, 0.3))
    v = e.to_vector()
    assert v.shape == (AE.edit_dim,)
    assert v[EDIT_KINDS.index("family_switch")] == 1.0
    assert v[3 + 3] == 1.0  # family one-hot
    assert v[3 : 3 + N_FAMILIES].sum() == 1.0
    assert v[3 + N_FAMILIES : 3 + N_FAMILIES + MAX_SLOTS].sum() == 0.0

    e2 = Edit("param_nudge", slot=2, magnitude=-0.25)
    v2 = e2.to_vector()
    assert v2[3 : 3 + N_FAMILIES].sum() == 0.0
    assert v2[3 + N_FAMILIES + 2] == 1.0
    assert v2[-1] == pytest.approx(-0.25)


def test_param_nudge_stays_in_family_and_moves_one_slot():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a = sample_program(rng)
        e = sample_edit(rng, a)
        if e.kind != "param_nudge":
            continue
        b = apply_edit(a, e)
        assert b.fid == a.fid
        changed = [i for i in range(len(a.slots)) if a.slots[i] != b.slots[i]]
        assert changed in ([], [e.slot])
        assert 0.0 <= b.norm()[e.slot] <= 1.0


def test_family_switch_carries_centre_frequency():
    """Spec 5.1: semantically shared slots carry over across a family switch."""
    rng = np.random.default_rng(2)
    carried = 0
    for _ in range(400):
        a = sample_program(rng)
        others = [f for f in range(N_FAMILIES) if f != a.fid]
        target = int(rng.choice(others))
        e = Edit("family_switch", target_fid=target, fresh=tuple(rng.uniform(0, 1, MAX_SLOTS)))
        b = apply_edit(a, e)
        assert b.fid == target
        a_centre = CARRYOVER_ROLES[a.fid]["centre"]
        b_centre = CARRYOVER_ROLES[b.fid]["centre"]
        # every family has a centre slot, so it must always carry
        assert b.norm()[b_centre] == pytest.approx(a.norm()[a_centre], abs=2e-3)
        carried += 1
    assert carried == 400


def test_width_carries_inverted_to_resonator_q():
    """A wide bandwidth must become a *low* q, not a high one."""
    bp = [f for f in FAMILIES if f.name == "bandpass"][0]
    res = [f for f in FAMILIES if f.name == "resonator"][0]
    wide = Program(bp.fid, denormalize_slots(bp.fid, [0.5, 0.95, 0.5]))
    got = carryover_norm(bp.fid, wide.norm(), res.fid)
    q_index = CARRYOVER_ROLES[res.fid]["width_inv"]
    assert got[q_index] == pytest.approx(1.0 - 0.95, abs=2e-3)


def test_apply_edit_is_pure():
    rng = np.random.default_rng(3)
    a = sample_program(rng)
    before = (a.fid, a.slots)
    e = sample_edit(rng, a)
    apply_edit(a, e)
    assert (a.fid, a.slots) == before


def test_edit_mixture_matches_spec_proportions():
    rng = np.random.default_rng(4)
    counts = dict.fromkeys(EDIT_KINDS, 0)
    n = 20_000
    p = sample_program(rng)
    for _ in range(n):
        counts[sample_edit(rng, p).kind] += 1
    for kind, want in zip(EDIT_KINDS, AE.edit_mix):
        assert abs(counts[kind] / n - want) < 0.02


def test_neutral_program_is_near_transparent():
    p = neutral_program()
    assert p.name == "gauss_smooth"
    assert p.slots == (150.0,)
