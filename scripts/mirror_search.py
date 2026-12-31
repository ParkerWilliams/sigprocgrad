"""Try the joint program derivative on literal outputs or on a waveform pair.

The PyTorch example differentiates an output interpolation at the current
program. The faster signal search uses its analytic SI-SNR derivative and
the fact that this particular grammar has real, commuting FFT gains.
"""

from __future__ import annotations

import numpy as np

from carrier.metrics import si_snr_torch, trim_edges
from carrier.render import is_canonical, parse, render
from scripts.mirror_edits import Objective, literal, walk
from scripts.mirror_pairs import episode_data, load_sources
from scripts.mirror_scan import stencils
from scripts.repeated_source import impulse_responses, rank_programs
from scripts.report_mirror_widths import TABLE


def edit_slopes(current, alternatives, score):
    """Differentiate a scalar score w.r.t. weights on complete replacements.

    Supply tensors shaped (...) and (number_of_edits, ...). Each alternative
    is an already executed result with *all* changes applied together. At
    zero weights the forward value is exactly the current output. A positive
    slope suggests a small uphill step. Always check the discrete replacement.
    """
    import torch

    if (alternatives.shape[1:] != current.shape or alternatives.ndim != current.ndim + 1
            or not len(alternatives) or not current.is_floating_point()
            or current.dtype != alternatives.dtype or current.device != alternatives.device):
        raise ValueError("need a nonempty stack with the same shape, floating dtype and device")
    if not (torch.isfinite(current).all() and torch.isfinite(alternatives).all()):
        raise ValueError("expected finite program outputs")
    with torch.enable_grad():
        weights = current.new_zeros(len(alternatives), requires_grad=True)
        y = current + torch.tensordot(weights, alternatives - current, dims=1)
        value = score(y)
        if value.ndim or not torch.isfinite(value):
            raise ValueError("expected a finite scalar score")
        slopes, = torch.autograd.grad(value, weights)
    if not torch.isfinite(slopes).all():
        raise ValueError("non-finite score derivative")
    return slopes


def search_pair(x, s, *, steps=400, seed=0, initial=None):
    """Return literal SI-SNR, both sources and the score trace including round 0.

    By default a gradient chooses the starting source from the decoder bank.
    Supply a canonical source string to start from your own filter instead.
    The seed controls the edit radii. The reference signal is the clean target,
    and the search never needs the hidden tone frequency or oracle score.
    """
    x, s = np.asarray(x, dtype=float), np.asarray(s, dtype=float)
    if x.ndim != 1 or x.shape != s.shape or not np.isfinite([x, s]).all():
        raise ValueError("expected finite 1-D input and target of equal length")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("expected a positive integer round count")
    if not np.linalg.norm(trim_edges(s)):
        raise ValueError("zero-energy target")
    if initial is None:
        sources, _ = load_sources()
        h = impulse_responses(sources, len(x))
        ranks = rank_programs(x[None], s[None], h, h**2, "gradient")
        initial = sources[int(np.argmax(ranks))]
    if not is_canonical(initial):
        raise ValueError("expected a canonical starting source")
    pair, path, _ = walk(Objective(x, s), parse(initial), seed, "slope", steps)
    if not np.isfinite(path).all():
        raise ValueError("the score derivative needs a nondegenerate signal pair")
    return float(path[-1]), tuple(map(render, pair)), path


def verify():
    """Differentiate every one-step proposal directly through the torch score."""
    import torch

    table = np.genfromtxt(TABLE, delimiter=",", dtype=None, names=True)
    sources, indices = load_sources()
    bank = dict(zip(indices, sources, strict=True))
    count, worst = 0, 0.0
    for i, x, s, _ in episode_data(0, len(table)):
        p = parse(bank[table[i]["repeat_a"]])
        menu = [ab for _, _, moves in stencils(p) for ab in moves]
        y = literal((p, p), x)
        z = np.stack([literal(ab, x) for ab in menu])
        target = torch.from_numpy(s)
        actual = edit_slopes(torch.from_numpy(y), torch.from_numpy(z),
                             lambda a: si_snr_torch(a, target)).numpy()
        fast = Objective(x, s).predict((p, p), y, menu, "slope")
        np.testing.assert_allclose(actual, fast, atol=1e-7, rtol=0)
        worst = max(worst, float(abs(actual - fast).max()))
        count += len(menu)
    print(f"Replayed {count} literal alternatives, maximum slope difference {worst:.3g}")


if __name__ == "__main__":
    verify()
