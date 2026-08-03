"""``render(prog) -> str`` and ``parse(src) -> Program``, exact round-trip (spec 4.2).

The rendered program is a short, self-contained NumPy function. Every parameter
appears exactly once, in a named assignment; the body refers to the names. That
matters: it makes the printed values the single source of truth, so a decoded
program cannot claim one thing in a comment and compute another in the body.

The attenuation floor is stated in the source, as spec 4.2 requires, so the
program is honest about its own limits.

``parse`` recovers ``(family, slots)`` from the comment line and the parameter
assignment. ``is_canonical`` additionally checks that the whole source is
byte-identical to ``render(parse(src))``; both numbers are reported at gate time
because a decoded program can be executable and parseable while its body has
drifted, and spec 12's order of trust puts literal execution first.
"""

from __future__ import annotations

import argparse
import re

from .config import GRAMMAR, SIGNAL, GrammarCfg
from .grammar import FAMILIES, FAMILY_BY_NAME, Program

__all__ = ["render", "parse", "is_canonical", "ParseError", "max_rendered_length"]


class ParseError(ValueError):
    """Raised when a source string is not a renderable program of this grammar."""


# body of each family: the lines between the parameter assignment and the final
# clamp. `G` must be defined by the end. Written to be readable and to avoid
# overflow warnings (tanh rather than exp for the sigmoid edges).
_BODIES: dict[str, tuple[str, ...]] = {
    "lowpass": (
        "G = 1.0/(1.0 + (f/fc)**(2*roll))",
    ),
    "highpass": (
        "G = 1.0/(1.0 + (fc/np.maximum(f, 1e-09))**(2*roll))",
    ),
    "bandpass": (
        "f_lo = max(f0 - bw/2, 1e-09)",
        "G = 1.0/(1.0 + (f_lo/np.maximum(f, 1e-09))**(2*roll))/(1.0 + (f/(f0 + bw/2))**(2*roll))",
    ),
    "bandstop": (
        "f_lo = max(f0 - bw/2, 1e-09)",
        "G = 1.0 - 1.0/(1.0 + (f_lo/np.maximum(f, 1e-09))**(2*roll))/(1.0 + (f/(f0 + bw/2))**(2*roll))",
    ),
    "comb_notch": (
        "s = bw/2.355",
        "G = np.ones_like(f)",
        "for k in range(1, n_harm + 1):",
        "    if k*f0 < fs/2:",
        "        G = G*(1.0 - np.exp(-(f - k*f0)**2/(2*s**2)))",
    ),
    "gauss_smooth": (
        "G = np.exp(-f**2/(2*sigma_f**2))",
    ),
    "band_mask": (
        "G = 0.25*(1.0 + np.tanh((f - f0 + bw/2)/(2*edge)))*(1.0 + np.tanh((f0 + bw/2 - f)/(2*edge)))",
    ),
    "resonator": (
        "g = max(f0/q, 1e-09)",
        "G = 1.0 + (CEIL - 1.0)/(1.0 + ((f - f0)/(g/2))**2)",
    ),
}

assert set(_BODIES) == {fam.name for fam in FAMILIES}

_IND = "    "
_HEADER = "def process(x, fs={fs}):"
_COMMENT = "# family: {name}"
_PRELUDE = (
    "import numpy as np",
    "FLOOR, CEIL = {floor}, {ceil}",
    "n = x.shape[-1]",
    "f = np.fft.rfftfreq(n, d=1.0/fs)",
)
_EPILOGUE = (
    "G = np.clip(G, FLOOR, CEIL)",
    "return np.fft.irfft(np.fft.rfft(x)*G, n=n)",
)


def _fmt(value: float, cfg: GrammarCfg = GRAMMAR) -> str:
    return cfg.fmt % value


def render(prog: Program, cfg: GrammarCfg = GRAMMAR) -> str:
    fam = prog.family
    names = ", ".join(s.name for s in fam.slots)
    values = ", ".join(
        str(int(v)) if s.integer else _fmt(v, cfg)
        for s, v in zip(fam.slots, prog.slots)
    )
    lines = [
        _HEADER.format(fs=_fmt(SIGNAL.fs, cfg)),
        _COMMENT.format(name=fam.name),
        *[
            line.format(floor=_fmt(cfg.floor, cfg), ceil=_fmt(cfg.ceil, cfg))
            for line in _PRELUDE
        ],
        f"{names} = {values}",
        *_BODIES[fam.name],
        *_EPILOGUE,
    ]
    return lines[0] + "\n" + "".join(_IND + ln + "\n" for ln in lines[1:])


_COMMENT_RE = re.compile(r"^ {4}# family: ([a-z_]+)$", re.MULTILINE)


def parse(src: str, cfg: GrammarCfg = GRAMMAR) -> Program:
    """Recover ``(family, slots)``. Raises :class:`ParseError` on anything else."""
    if not isinstance(src, str):
        raise ParseError("source is not a string")
    m = _COMMENT_RE.search(src)
    if m is None:
        raise ParseError("no '# family: <name>' comment")
    name = m.group(1)
    fam = FAMILY_BY_NAME.get(name)
    if fam is None:
        raise ParseError(f"unknown family {name!r}")
    names = ", ".join(s.name for s in fam.slots)
    pat = re.compile(rf"^ {{4}}{re.escape(names)} = (.+)$", re.MULTILINE)
    pm = pat.search(src)
    if pm is None:
        raise ParseError(f"no parameter assignment for {name} ({names})")
    parts = [p.strip() for p in pm.group(1).split(",")]
    if len(parts) != fam.n_slots:
        raise ParseError(f"{name}: expected {fam.n_slots} values, got {len(parts)}")
    slots = []
    for slot, text in zip(fam.slots, parts):
        try:
            value = float(text)
        except ValueError as exc:
            raise ParseError(f"{name}.{slot.name}: {text!r} is not a number") from exc
        if not (slot.lo - 1e-9) <= value <= (slot.hi + 1e-9):
            raise ParseError(
                f"{name}.{slot.name} = {value} outside [{slot.lo}, {slot.hi}]"
            )
        slots.append(value)
    return Program(fam.fid, tuple(slots))


def is_canonical(src: str, cfg: GrammarCfg = GRAMMAR) -> bool:
    """True iff ``src`` is byte-identical to the rendering of what it parses to."""
    try:
        return render(parse(src, cfg), cfg) == src
    except ParseError:
        return False


def max_rendered_length() -> tuple[int, str]:
    """Longest possible rendered program, for the ``max_len`` assertion (spec 5.2)."""
    from .grammar import denormalize_slots

    # The printed length of one slot does not depend on the others, so maximising
    # each slot independently on a fine grid is exact, not a heuristic.
    grid = [i / 4096.0 for i in range(4097)]
    worst_len, worst_name = 0, ""
    for fam in FAMILIES:
        chosen = []
        for i, slot in enumerate(fam.slots):
            longest, pick = -1, 0.0
            for u in grid:
                v = denormalize_slots(fam.fid, [u] * fam.n_slots)[i]
                text = str(int(v)) if slot.integer else GRAMMAR.fmt % v
                if len(text) > longest:
                    longest, pick = len(text), u
            chosen.append(pick)
        src = render(Program(fam.fid, denormalize_slots(fam.fid, chosen)))
        if len(src.encode()) > worst_len:
            worst_len, worst_name = len(src.encode()), fam.name
    return worst_len, worst_name


def _smoke() -> None:
    import numpy as np

    from .grammar import sample_program

    rng = np.random.default_rng(0)
    print(render(Program(FAMILY_BY_NAME["bandpass"].fid, (95.42, 18.3, 4.0))))
    print("-" * 70)
    print(render(Program(FAMILY_BY_NAME["comb_notch"].fid, (2.5, 4.0, 1.5))))
    print("-" * 70)
    lengths = {}
    for fam in FAMILIES:
        n = max(len(render(sample_program(rng, fam.fid)).encode()) for _ in range(2000))
        lengths[fam.name] = n
    for k, v in sorted(lengths.items(), key=lambda kv: -kv[1]):
        print(f"  {k:13s} max sampled length {v:4d} bytes")
    worst, who = max_rendered_length()
    print(f"\nworst-case rendered length: {worst} bytes ({who})")
    ok = 0
    for _ in range(2000):
        p = sample_program(rng)
        src = render(p)
        q = parse(src)
        ok += int(q == p and is_canonical(src))
    print(f"round-trip on 2000 programs: {ok}/2000 exact")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="render / parse")
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
