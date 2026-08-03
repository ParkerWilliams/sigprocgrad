"""Walk mechanics that must hold regardless of how well the autoencoder trained.

These test the *machinery* — the seam, the taxonomy, the schedules, the batching
invariants. Whether a walk actually reaches the oracle is a gate (M3-G1/G2) and a
result (E1), not a unit test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from carrier.config import SIGNAL, WALK
from carrier.exec_diff import apply_response, rfftfreq
from carrier.grammar import FAMILIES
from carrier.metrics import si_snr_torch
from carrier.walk import (
    CARRIER_ROLE_FIDS,
    SELECT_ROLE_FIDS,
    WalkProtocol,
    _lr_at,
    _tau_at,
    classify,
)


def test_tau_anneals_over_warmup_then_hardens():
    proto = WalkProtocol(warmup_steps=60, tau=(2.0, 0.1))
    assert _tau_at(0, proto) == pytest.approx(2.0)
    assert _tau_at(60, proto) == pytest.approx(0.1)
    mid = _tau_at(30, proto)
    assert 0.1 < mid < 2.0
    # monotone decreasing
    taus = [_tau_at(t, proto) for t in range(0, 61, 5)]
    assert all(a >= b for a, b in zip(taus, taus[1:]))


def test_warmup_zero_disables_soft_phase():
    proto = WalkProtocol(warmup_steps=0, tau=(2.0, 0.1))
    assert _tau_at(0, proto) == pytest.approx(0.1)


def test_lr_is_flat_then_cosine():
    proto = WalkProtocol(lr=3e-2, steps=400, cosine_decay_from=200)
    assert _lr_at(0, proto) == pytest.approx(3e-2)
    assert _lr_at(199, proto) == pytest.approx(3e-2)
    assert _lr_at(200, proto) == pytest.approx(3e-2)
    assert _lr_at(399, proto) < 1e-3
    lrs = [_lr_at(t, proto) for t in range(200, 400, 10)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_node_symmetry_is_exact_and_jitter_breaks_it():
    """Decision D15, reduced to arithmetic with no models involved.

    With G1 == G2 the cascade's two response gradients coincide, so identical
    latents can never differentiate. This pins the property that motivated the
    ``neutral_jitter`` init.
    """
    n = 1024
    f = rfftfreq(n, SIGNAL.fs)
    x = torch.as_tensor(np.random.default_rng(0).normal(size=(1, n)))
    s = torch.as_tensor(np.random.default_rng(1).normal(size=(1, n)))

    def cascade(g1, g2):
        return apply_response(apply_response(x, g1, n), g2, n)

    base = torch.sigmoid(torch.linspace(-3, 3, f.shape[0], dtype=torch.float64)).unsqueeze(0)
    g1 = base.clone().requires_grad_(True)
    g2 = base.clone().requires_grad_(True)
    (-si_snr_torch(cascade(g1, g2), s)).sum().backward()
    assert torch.allclose(g1.grad, g2.grad, atol=1e-12), "equal responses must give equal grads"

    # perturb one and the symmetry is gone
    g1b = (base + 0.01).clone().requires_grad_(True)
    g2b = base.clone().requires_grad_(True)
    (-si_snr_torch(cascade(g1b, g2b), s)).sum().backward()
    assert not torch.allclose(g1b.grad, g2b.grad, atol=1e-9)


def test_role_sets_are_disjoint_and_cover_the_named_families():
    assert set(CARRIER_ROLE_FIDS).isdisjoint(SELECT_ROLE_FIDS)
    names = {FAMILIES[f].name for f in CARRIER_ROLE_FIDS}
    assert names == {"highpass", "bandstop", "comb_notch"}
    names = {FAMILIES[f].name for f in SELECT_ROLE_FIDS}
    assert names == {"bandpass", "band_mask", "resonator"}


def _vp(step=20, valid=True, si=10.0, gap=1.0):
    from carrier.config import VerifyPoint

    return VerifyPoint(step=step, sources=("a", "b"), valid=valid, si_snr_db=si, gap_db=gap)


@pytest.mark.parametrize(
    "gap,diverged,verifs,fams,expected",
    [
        (1.0, False, [_vp()], (1, 2), "converged_ok"),
        (WALK.gap_ok_db, False, [_vp()], (1, 2), "converged_ok"),
        (5.0, False, [_vp()], (1, 2), "converged_partial"),
        (WALK.gap_partial_db, False, [_vp()], (1, 2), "converged_partial"),
        (50.0, True, [_vp()], (1, 2), "diverged"),
        (np.nan, False, [_vp(valid=False)], (1, 2), "decode_invalid"),
        (np.nan, False, [], (1, 2), "decode_invalid"),
    ],
)
def test_classify_taxonomy(gap, diverged, verifs, fams, expected):
    assert classify(gap, verifs, diverged, np.array(fams), WalkProtocol()) == expected


def test_classify_flags_wrong_division():
    """Both nodes in carrier-removal roles, or the identical band-select family."""
    both_carrier = np.array([CARRIER_ROLE_FIDS[0], CARRIER_ROLE_FIDS[1]])
    assert classify(30.0, [_vp()], False, both_carrier, WalkProtocol()) == "wrong_division"
    same_select = np.array([SELECT_ROLE_FIDS[0], SELECT_ROLE_FIDS[0]])
    assert classify(30.0, [_vp()], False, same_select, WalkProtocol()) == "wrong_division"
    # a genuine split at a large gap is a stall, not a division failure
    split = np.array([CARRIER_ROLE_FIDS[0], SELECT_ROLE_FIDS[0]])
    assert classify(30.0, [_vp()], False, split, WalkProtocol()) == "stalled"


def test_diverged_beats_a_good_gap():
    """A walk that escaped the manifold is reported as such, not as a success."""
    assert classify(0.5, [_vp()], True, np.array([1, 2]), WalkProtocol()) == "diverged"


def test_protocol_serialises_round_trip():
    proto = WalkProtocol(init="neutral_jitter", fixed_families=(6, 6), lr=1e-2)
    d = proto.as_dict()
    assert d["init"] == "neutral_jitter"
    assert d["fixed_families"] == [6, 6]
    assert d["lr"] == 1e-2
    import json

    json.dumps(d)  # must be JSONL-safe
