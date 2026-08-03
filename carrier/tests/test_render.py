"""Rendering, parsing, and the exact round-trip requirement (spec 4.2, gate M1-G1)."""

from __future__ import annotations

import numpy as np
import pytest

from carrier.config import AE, GRAMMAR
from carrier.grammar import FAMILIES, FAMILY_BY_NAME, Program, sample_program
from carrier.render import ParseError, is_canonical, max_rendered_length, parse, render


def test_roundtrip_exact_on_random_programs():
    """Reduced-n version of gate M1-G1; the full 10k run lives in gates_m1."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        prog = sample_program(rng)
        src = render(prog)
        assert parse(src) == prog
        assert is_canonical(src)


def test_every_parameter_appears_exactly_once():
    """Single source of truth: a decoded program cannot say one thing and do another."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        prog = sample_program(rng)
        src = render(prog)
        for slot, value in zip(prog.family.slots, prog.slots):
            text = str(int(value)) if slot.integer else GRAMMAR.fmt % value
            # the printed value may coincide with another literal in the body, so
            # check the assignment line specifically
            assign = [ln for ln in src.splitlines() if ln.strip().startswith(
                ", ".join(s.name for s in prog.family.slots) + " =")]
            assert len(assign) == 1
            assert text in assign[0]


def test_source_states_the_attenuation_floor():
    """Spec 4.2: the floor is stated in the source, so the program is honest."""
    src = render(sample_program(np.random.default_rng(2)))
    assert f"FLOOR, CEIL = {GRAMMAR.fmt % GRAMMAR.floor}, {GRAMMAR.fmt % GRAMMAR.ceil}" in src
    assert "np.clip(G, FLOOR, CEIL)" in src


def test_source_is_self_contained_and_defines_process():
    src = render(sample_program(np.random.default_rng(3)))
    assert src.startswith("def process(x, fs=")
    assert "import numpy as np" in src
    assert src.endswith("\n")


def test_all_families_render_and_declare_themselves():
    for fam in FAMILIES:
        prog = Program(fam.fid, [s.to_phys(0.5) for s in fam.slots])
        src = render(prog)
        assert f"    # family: {fam.name}\n" in src
        assert parse(src).fid == fam.fid


def test_worst_case_length_fits_max_len():
    worst, _ = max_rendered_length()
    assert worst <= AE.max_len - 1


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "def process(x, fs=1024):\n    return x\n",  # no family comment
        "def process(x, fs=1024):\n    # family: nonsense\n    return x\n",
        "def process(x, fs=1024):\n    # family: lowpass\n    return x\n",  # no params
    ],
)
def test_parse_rejects_malformed(bad):
    with pytest.raises(ParseError):
        parse(bad)


def test_parse_rejects_out_of_range_values():
    src = render(Program(FAMILY_BY_NAME["lowpass"].fid, (200.0, 4.0)))
    assert parse(src)  # sanity
    bad = src.replace("fc, roll = 200, 4", "fc, roll = 9999, 4")
    with pytest.raises(ParseError):
        parse(bad)


def test_parse_rejects_non_numeric():
    src = render(Program(FAMILY_BY_NAME["lowpass"].fid, (200.0, 4.0)))
    with pytest.raises(ParseError):
        parse(src.replace("fc, roll = 200, 4", "fc, roll = abc, 4"))


def test_is_canonical_detects_body_drift():
    """Parseable and executable is not the same as canonical; both are reported."""
    src = render(Program(FAMILY_BY_NAME["lowpass"].fid, (200.0, 4.0)))
    drifted = src.replace("(2*roll)", "(3*roll)")
    assert parse(drifted).slots == (200.0, 4.0)  # still parses
    assert not is_canonical(drifted)  # but is not canonical
    assert is_canonical(src)


def test_integer_slot_renders_without_decimal_point():
    comb = FAMILY_BY_NAME["comb_notch"]
    src = render(Program(comb.fid, (2.5, 4.0, 1.5)))
    assert "f0, n_harm, bw = 2.5, 4, 1.5" in src
    assert "range(1, n_harm + 1)" in src
