"""The 8-family LTI grammar (spec 4.1), slot normalisation, and edits (spec 5.1).

Every family is defined by a parametric frequency-response magnitude ``G(f; theta)``
applied via FFT. The response math itself lives in :mod:`render` (as the text of
the literal program) and :mod:`exec_diff` (as torch); this module owns the
*structure*: which families exist, what slots they have, how slots map to
[0, 1], which slots are semantically the same across families, and how programs
are sampled and edited.

Slot normalisation rule: a slot measured in Hz (a frequency or a width in Hz) is
normalised in log2; a dimensionless slot (``roll``, ``n_harm``, ``q``) is
normalised linearly. Spec 5.1 states the sampling half of this rule
("log-uniform (frequencies) / uniform (others)"); the normalisation follows it so
that sampling is uniform in normalised space for every slot.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .config import AE, GRAMMAR, GrammarCfg

__all__ = [
    "Slot",
    "Family",
    "FAMILIES",
    "FAMILY_BY_NAME",
    "Program",
    "Edit",
    "MAX_SLOTS",
    "N_FAMILIES",
    "normalize_slots",
    "denormalize_slots",
    "sample_program",
    "sample_edit",
    "apply_edit",
    "carryover_norm",
    "CARRYOVER_ROLES",
    "SLOT_ROLE_SETS",
]

# slot semantic roles, used by the family-switch carry-over table (spec 5.1).
ROLE_CENTRE = "centre"  # centre-frequency-like: fc / f0 / sigma_f
ROLE_WIDTH = "width"  # bandwidth-like, in Hz
ROLE_WIDTH_INV = "width_inv"  # inverse-bandwidth-like: resonator q
ROLE_SHAPE = "shape"  # dimensionless sharpness: roll / n_harm / edge


@dataclass(frozen=True)
class Slot:
    name: str
    lo: float
    hi: float
    log2: bool  # True -> normalise in log2 (Hz-valued), False -> linear
    role: str
    integer: bool = False  # rendered and literally executed as an integer

    def to_norm(self, value: float) -> float:
        if self.log2:
            return (np.log2(value) - np.log2(self.lo)) / (np.log2(self.hi) - np.log2(self.lo))
        return (value - self.lo) / (self.hi - self.lo)

    def to_phys(self, norm: float) -> float:
        norm = float(np.clip(norm, 0.0, 1.0))
        if self.log2:
            lo, hi = np.log2(self.lo), np.log2(self.hi)
            return float(2.0 ** (lo + norm * (hi - lo)))
        return float(self.lo + norm * (self.hi - self.lo))


@dataclass(frozen=True)
class Family:
    fid: int
    name: str
    slots: tuple[Slot, ...]

    @property
    def n_slots(self) -> int:
        return len(self.slots)

    def slot_index(self, name: str) -> int:
        return [s.name for s in self.slots].index(name)


# --------------------------------------------------------------------------
# the table (spec 4.1)
#
# band_mask carries (f0, bw, edge) rather than (f_lo, f_hi, edge); the rendered
# source still prints a low and a high edge, computed from f0 and bw. See
# decision D3 for why: (f_lo, f_hi) is a conditional range and a
# near-cancellation exactly where the task needs precision.
# --------------------------------------------------------------------------

FAMILIES: tuple[Family, ...] = (
    Family(0, "lowpass", (
        Slot("fc", 2.0, 400.0, True, ROLE_CENTRE),
        Slot("roll", 1.0, 8.0, False, ROLE_SHAPE),
    )),
    Family(1, "highpass", (
        Slot("fc", 2.0, 400.0, True, ROLE_CENTRE),
        Slot("roll", 1.0, 8.0, False, ROLE_SHAPE),
    )),
    Family(2, "bandpass", (
        Slot("f0", 5.0, 400.0, True, ROLE_CENTRE),
        Slot("bw", 1.0, 100.0, True, ROLE_WIDTH),
        Slot("roll", 1.0, 8.0, False, ROLE_SHAPE),
    )),
    Family(3, "bandstop", (
        Slot("f0", 1.0, 400.0, True, ROLE_CENTRE),
        Slot("bw", 1.0, 100.0, True, ROLE_WIDTH),
        Slot("roll", 1.0, 8.0, False, ROLE_SHAPE),
    )),
    Family(4, "comb_notch", (
        Slot("f0", 1.0, 50.0, True, ROLE_CENTRE),
        Slot("n_harm", 1.0, 6.0, False, ROLE_SHAPE, integer=True),
        Slot("bw", 0.5, 5.0, True, ROLE_WIDTH),
    )),
    Family(5, "gauss_smooth", (
        Slot("sigma_f", 5.0, 300.0, True, ROLE_CENTRE),
    )),
    Family(6, "band_mask", (
        Slot("f0", 1.0, 425.0, True, ROLE_CENTRE),
        Slot("bw", 1.0, 400.0, True, ROLE_WIDTH),
        Slot("edge", 0.5, 10.0, True, ROLE_SHAPE),
    )),
    Family(7, "resonator", (
        Slot("f0", 5.0, 400.0, True, ROLE_CENTRE),
        Slot("q", 1.0, 60.0, False, ROLE_WIDTH_INV),
    )),
)

FAMILY_BY_NAME = {fam.name: fam for fam in FAMILIES}
N_FAMILIES = len(FAMILIES)
MAX_SLOTS = max(fam.n_slots for fam in FAMILIES)

assert N_FAMILIES == GRAMMAR.n_families
assert MAX_SLOTS == GRAMMAR.max_slots
assert all(fam.fid == i for i, fam in enumerate(FAMILIES))

# per-family index of each role, or None. This is the explicit carry-over table
# spec 5.1 requires: on a family switch, a slot whose role exists in the target
# family carries its *normalised* value over; ROLE_WIDTH <-> ROLE_WIDTH_INV
# carries as 1 - x, because a high q means a narrow band while a high bw means a
# wide one. Unmatched slots are sampled fresh.
CARRYOVER_ROLES: tuple[dict[str, int], ...] = tuple(
    {slot.role: i for i, slot in enumerate(fam.slots)} for fam in FAMILIES
)

# spec 4.1 notes: which families can play which pipeline role. Frozen here,
# before any experiment runs, for E2. E2 additionally scores roles functionally
# from the measured response, because a family name is not a role (see the
# brainstorm note on (band_mask, band_mask)).
SLOT_ROLE_SETS = {
    "carrier_removal": ("highpass", "bandstop", "comb_notch"),
    "band_select": ("bandpass", "band_mask", "resonator"),
}


# --------------------------------------------------------------------------
# programs
# --------------------------------------------------------------------------


def _snap(value: float, cfg: GrammarCfg = GRAMMAR) -> float:
    """Round to the precision the source text prints at.

    A program *is* its printed form: this makes render/parse round-trip exact by
    construction rather than by luck (gate M1-G1).
    """
    return float(cfg.fmt % value)


@dataclass(frozen=True)
class Program:
    fid: int
    slots: tuple[float, ...]  # physical units, snapped to rendered precision

    def __post_init__(self) -> None:
        fam = FAMILIES[self.fid]
        if len(self.slots) != fam.n_slots:
            raise ValueError(
                f"{fam.name} takes {fam.n_slots} slots, got {len(self.slots)}"
            )
        snapped = []
        for slot, v in zip(fam.slots, self.slots):
            v = float(np.clip(v, slot.lo, slot.hi))
            if slot.integer:
                v = float(int(round(v)))
            snapped.append(_snap(v))
        object.__setattr__(self, "slots", tuple(snapped))

    @property
    def family(self) -> Family:
        return FAMILIES[self.fid]

    @property
    def name(self) -> str:
        return self.family.name

    def norm(self) -> np.ndarray:
        return normalize_slots(self.fid, self.slots)

    def padded_norm(self) -> np.ndarray:
        """Normalised slots padded to MAX_SLOTS with zeros, plus a validity mask."""
        out = np.zeros(MAX_SLOTS)
        out[: len(self.slots)] = self.norm()
        return out

    def slot_mask(self) -> np.ndarray:
        m = np.zeros(MAX_SLOTS)
        m[: self.family.n_slots] = 1.0
        return m

    def describe(self) -> str:
        kv = ", ".join(
            f"{s.name}={GRAMMAR.fmt % v}" for s, v in zip(self.family.slots, self.slots)
        )
        return f"{self.name}({kv})"


def normalize_slots(fid: int, slots_phys: Sequence[float]) -> np.ndarray:
    fam = FAMILIES[fid]
    return np.array(
        [s.to_norm(float(v)) for s, v in zip(fam.slots, slots_phys)], dtype=np.float64
    )


def denormalize_slots(fid: int, slots_norm: Sequence[float]) -> tuple[float, ...]:
    fam = FAMILIES[fid]
    return tuple(s.to_phys(float(v)) for s, v in zip(fam.slots, slots_norm))


def sample_program(rng: np.random.Generator, fid: int | None = None) -> Program:
    """Uniform over families, uniform in *normalised* slot space (spec 5.1)."""
    if fid is None:
        fid = int(rng.integers(N_FAMILIES))
    fam = FAMILIES[fid]
    norm = rng.uniform(0.0, 1.0, fam.n_slots)
    return Program(fid, denormalize_slots(fid, norm))


# --------------------------------------------------------------------------
# edits (spec 5.1)
# --------------------------------------------------------------------------

EDIT_KINDS = ("param_nudge", "param_set", "family_switch")


@dataclass(frozen=True)
class Edit:
    kind: str
    slot: int = -1  # which slot, for param edits
    target_fid: int = -1  # for family_switch
    magnitude: float = 0.0  # signed, in normalised slot units
    fresh: tuple[float, ...] = ()  # normalised values for slots sampled fresh

    def __post_init__(self) -> None:
        if self.kind not in EDIT_KINDS:
            raise ValueError(f"unknown edit kind {self.kind!r}")

    def to_vector(self) -> np.ndarray:
        """The 15-dim encoding of spec 5.1: 3 type + 8 family + 3 slot + 1 magnitude."""
        v = np.zeros(AE.edit_dim, dtype=np.float64)
        v[EDIT_KINDS.index(self.kind)] = 1.0
        if self.target_fid >= 0:
            v[3 + self.target_fid] = 1.0
        if self.slot >= 0:
            v[3 + N_FAMILIES + self.slot] = 1.0
        v[3 + N_FAMILIES + MAX_SLOTS] = self.magnitude
        return v


def sample_edit(rng: np.random.Generator, prog: Program) -> Edit:
    """Sample an edit for ``prog`` with the spec 5.1 mixture (60/20/20)."""
    kind = EDIT_KINDS[int(rng.choice(len(EDIT_KINDS), p=list(AE.edit_mix)))]
    fam = prog.family
    if kind == "param_nudge":
        slot = int(rng.integers(fam.n_slots))
        lo, hi = AE.nudge_frac_range
        step = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        # keep the nudge inside [0, 1] by reflecting the sign when it would clip
        cur = prog.norm()[slot]
        if cur + sign * step > 1.0 or cur + sign * step < 0.0:
            sign = -sign
        return Edit(kind, slot=slot, magnitude=float(np.clip(sign * step, -1.0, 1.0)))
    if kind == "param_set":
        slot = int(rng.integers(fam.n_slots))
        new = float(rng.uniform(0.0, 1.0))
        cur = prog.norm()[slot]
        return Edit(kind, slot=slot, magnitude=float(new - cur), fresh=(new,))
    # family_switch: a uniformly random *other* family
    others = [f for f in range(N_FAMILIES) if f != prog.fid]
    target = int(rng.choice(others))
    n_fresh = FAMILIES[target].n_slots
    return Edit(kind, target_fid=target, fresh=tuple(rng.uniform(0.0, 1.0, n_fresh)))


def carryover_norm(src_fid: int, src_norm: Sequence[float], dst_fid: int) -> dict[int, float]:
    """Normalised slot values that carry from ``src_fid`` to ``dst_fid`` by role."""
    out: dict[int, float] = {}
    src_roles = CARRYOVER_ROLES[src_fid]
    dst_roles = CARRYOVER_ROLES[dst_fid]
    for role, si in src_roles.items():
        value = float(src_norm[si])
        if role in dst_roles:
            out[dst_roles[role]] = value
        elif role == ROLE_WIDTH and ROLE_WIDTH_INV in dst_roles:
            out[dst_roles[ROLE_WIDTH_INV]] = 1.0 - value
        elif role == ROLE_WIDTH_INV and ROLE_WIDTH in dst_roles:
            out[dst_roles[ROLE_WIDTH]] = 1.0 - value
    return out


def apply_edit(prog: Program, edit: Edit) -> Program:
    """``B = apply_edit(A, e)`` (spec 5.1). Pure; never mutates ``prog``."""
    norm = prog.norm()
    if edit.kind == "param_nudge":
        new = norm.copy()
        new[edit.slot] = float(np.clip(new[edit.slot] + edit.magnitude, 0.0, 1.0))
        return Program(prog.fid, denormalize_slots(prog.fid, new))
    if edit.kind == "param_set":
        new = norm.copy()
        new[edit.slot] = float(np.clip(edit.fresh[0], 0.0, 1.0))
        return Program(prog.fid, denormalize_slots(prog.fid, new))
    # family_switch: shared slots carry over by role, the rest come from `fresh`
    target = edit.target_fid
    new = np.array(edit.fresh[: FAMILIES[target].n_slots], dtype=np.float64)
    for idx, value in carryover_norm(prog.fid, norm, target).items():
        new[idx] = value
    return Program(target, denormalize_slots(target, new))


# --------------------------------------------------------------------------
# corpus-level helpers
# --------------------------------------------------------------------------


def neutral_program() -> Program:
    """The walk's init program: near-transparent, no information about the answer."""
    from .config import WALK

    fam = FAMILY_BY_NAME[WALK.neutral_family]
    return Program(fam.fid, WALK.neutral_slots)


def program_key(prog: Program) -> tuple:
    """Dedup key at printed precision (spec 5.1)."""
    return (prog.fid, prog.slots)


def _smoke() -> None:
    rng = np.random.default_rng(0)
    print(f"{N_FAMILIES} families, MAX_SLOTS={MAX_SLOTS}")
    for fam in FAMILIES:
        slots = ", ".join(
            f"{s.name}[{s.lo:g},{s.hi:g}]{'log2' if s.log2 else 'lin'}:{s.role}"
            for s in fam.slots
        )
        print(f"  {fam.fid} {fam.name:13s} {slots}")
    print("\nsample programs:")
    for _ in range(5):
        print("  ", sample_program(rng).describe())
    print("\nedits:")
    p = sample_program(rng)
    for _ in range(6):
        e = sample_edit(rng, p)
        q = apply_edit(p, e)
        detail = f"slot={e.slot}" if e.slot >= 0 else f"-> {FAMILIES[e.target_fid].name}"
        print(f"  {e.kind:14s} {detail:22s} {p.describe()}  ==>  {q.describe()}")
        p = q
    print(f"\nedit vector dim = {sample_edit(rng, p).to_vector().shape[0]} (spec: {AE.edit_dim})")
    print(f"neutral init    = {neutral_program().describe()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="grammar")
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
