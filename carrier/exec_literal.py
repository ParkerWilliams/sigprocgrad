"""The literal executor: plain NumPy, the actual rendered source, never differentiated.

This is the ground truth of what a program does. Every reported result in the
project is scored on literal execution (spec 4.2, spec 12 order of trust).

The source is executed in a scrubbed namespace: no ``open``, no ``eval``, no
``exec``, no attribute access to the host module. ``__import__`` is present
because the rendered program imports numpy, which is what makes it
self-contained.
"""

from __future__ import annotations

import argparse
from typing import Callable

import numpy as np

from .render import ParseError, render

__all__ = ["run_literal", "compile_literal", "LiteralExecError", "run_program"]


class LiteralExecError(RuntimeError):
    """The source failed to compile, define ``process``, or run."""


_ALLOWED_IMPORTS = frozenset({"numpy"})


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    """``__import__`` restricted to what a rendered program legitimately needs."""
    if name.split(".")[0] not in _ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not permitted in a program")
    return __import__(name, globals, locals, fromlist, level)


_SAFE_BUILTINS = {
    "__import__": _safe_import,
    "range": range,
    "int": int,
    "float": float,
    "max": max,
    "min": min,
    "abs": abs,
    "round": round,
    "len": len,
    "enumerate": enumerate,
    "True": True,
    "False": False,
    "None": None,
}

_cache: dict[str, Callable] = {}
_CACHE_LIMIT = 8192


def compile_literal(src: str) -> Callable[..., np.ndarray]:
    """Compile ``src`` and return its ``process`` function. Cached by source text."""
    fn = _cache.get(src)
    if fn is not None:
        return fn
    if not isinstance(src, str):
        raise LiteralExecError("source is not a string")
    namespace: dict = {"__builtins__": dict(_SAFE_BUILTINS)}
    try:
        code = compile(src, "<program>", "exec")
        exec(code, namespace)  # noqa: S102 -- executing generated programs is the point
    except Exception as exc:  # noqa: BLE001
        raise LiteralExecError(f"{type(exc).__name__}: {exc}") from exc
    fn = namespace.get("process")
    if not callable(fn):
        raise LiteralExecError("source does not define a callable 'process'")
    if len(_cache) < _CACHE_LIMIT:
        _cache[src] = fn
    return fn


def run_literal(src: str, x: np.ndarray, fs: float | None = None) -> np.ndarray:
    """Execute ``src`` on ``x``. Raises :class:`LiteralExecError` on any failure."""
    fn = compile_literal(src)
    try:
        y = fn(x) if fs is None else fn(x, fs)
    except Exception as exc:  # noqa: BLE001
        raise LiteralExecError(f"{type(exc).__name__}: {exc}") from exc
    y = np.asarray(y)
    if y.shape != x.shape:
        raise LiteralExecError(f"output shape {y.shape} != input {x.shape}")
    if not np.all(np.isfinite(y)):
        raise LiteralExecError("output contains non-finite values")
    return y


def run_program(prog, x: np.ndarray) -> np.ndarray:
    """Convenience: render ``prog`` and literally execute it."""
    return run_literal(render(prog), x)


def run_cascade(sources: list[str], x: np.ndarray) -> np.ndarray:
    """Run programs in series -- the two-node pipeline, literally executed."""
    y = x
    for src in sources:
        y = run_literal(src, y)
    return y


def _smoke() -> None:
    from .grammar import FAMILIES, sample_program
    from .metrics import si_snr
    from .signals import make_episode

    rng = np.random.default_rng(0)
    ep = make_episode(0)
    print(f"episode 0: f_c={ep.f_c:.2f} f_s={ep.f_s:.2f} raw SI-SNR {ep.raw_si_snr_db:.2f} dB")
    for fam in FAMILIES:
        prog = sample_program(rng, fam.fid)
        y = run_program(prog, ep.x)
        print(f"  {fam.name:13s} {prog.describe():44s} -> SI-SNR {si_snr(y, ep.s):8.2f} dB")

    # the intended two-node solution, as literal source
    from .grammar import FAMILY_BY_NAME, Program

    node1 = Program(FAMILY_BY_NAME["band_mask"].fid, (222.0, 400.0, 0.5))
    node2 = Program(FAMILY_BY_NAME["band_mask"].fid, (ep.f_s, 4.0, 0.5))
    y = run_cascade([render(node1), render(node2)], ep.x)
    from .oracle import oracle_cap

    print(f"\ncascade {node1.describe()} -> {node2.describe()}")
    print(f"  SI-SNR {si_snr(y, ep.s):.2f} dB   oracle {oracle_cap(ep):.2f} dB   "
          f"gap {oracle_cap(ep) - si_snr(y, ep.s):.2f} dB")

    # scrubbed namespace
    for bad in (
        "def process(x, fs=1024.0):\n    return open('x')\n",
        "def process(x, fs=1024.0):\n    return eval('1')\n",
        "import os\ndef process(x, fs=1024.0):\n    return x\n",
    ):
        try:
            run_literal(bad, ep.x)
            print(f"  SECURITY: {bad!r} was allowed")
        except LiteralExecError as exc:
            print(f"  blocked: {str(exc)[:60]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="literal executor")
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
