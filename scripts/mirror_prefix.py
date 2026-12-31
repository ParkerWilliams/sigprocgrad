"""Steer a fixed byte decoder toward a requested source prefix.

Only z changes. The objective uses the frozen decoder's ordinary next-byte
logits conditioned on the desired history. Actual readout is greedy from BOS.
The experiment builds a grid without seeing any waveforms or episode scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from carrier.grammar import FAMILY_BY_NAME, Program
from carrier.models.decoder import TextDecoder
from carrier.models.encoder import Encoder
from carrier.render import render
from carrier.tokenizer import BOS, encode

WEIGHTS = Path("runs/gpu_encsup_v1/checkpoints/arm1_mse_w40_final.pt")
SHA = "09684013de374ac031f7b629ceea9271b879236d849aec354a1719b6baba46a4"
CENTERS = range(60, 161)
METHODS = ("prefix", "line", "ce", "plain")
DEFAULT = Path("runs/mirror/prefix")
BUDGET = 80
STOP = 0.005
MARGIN = 0.04
PENALTY = 1e-4


@dataclass
class Fit:
    z: torch.Tensor
    margin: float
    start_margin: float
    calls: int
    best_at: int


def load_frozen(path=WEIGHTS):
    """Read the existing MSE-40 checkpoint. Keep every parameter frozen."""
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA:
        raise ValueError("expected the MSE-40 checkpoint from the GPU supervision study")
    state = torch.load(path, map_location="cpu", weights_only=True)["state"]
    encoder, decoder = Encoder(), TextDecoder()
    for name, model in (("encoder", encoder), ("decoder", decoder)):
        model.load_state_dict(state[name])
        model.eval().requires_grad_(False)
    return encoder, decoder


def prefix_ids(prefix: str, decoder):
    """BOS and the requested bytes. The decoder is free after the last byte."""
    data = prefix.encode("utf-8")
    if not 0 < len(data) < decoder.cfg.max_len:
        raise ValueError("expected a nonempty prefix within the decoder length limit")
    return torch.tensor([[BOS, *data]], device=next(decoder.parameters()).device)


def objective(logits, labels, *, ce=False):
    """Return a scalar loss and the smallest winning margin over all positions."""
    target = labels.unsqueeze(-1)
    difference = logits - logits.gather(-1, target)
    rivals = difference.scatter(-1, target, -torch.inf)
    minimum = -rivals.amax()
    loss = (torch.logsumexp(difference, -1).sum() if ce
            else (rivals + MARGIN).relu().square().sum())
    return loss, minimum


def fit_prefix(decoder, initial, prefix: str, *, budget=BUDGET, ce=False):
    """Tune a single latent with L-BFGS. Return the best visited minimum margin.

    initial is a 1-D latent on the same device as the decoder. The budget
    counts all objective calls, including line search. Stop on the first robust
    match. This is an inverse search for tokens, with no loss on the suffix.
    """
    if decoder.training or initial.shape != (decoder.cfg.d_z,) or not torch.isfinite(initial).all():
        raise ValueError("expected an eval-mode decoder and a single finite latent")
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("expected a positive evaluation budget")
    tokens = prefix_ids(prefix, decoder)
    anchor = initial.detach()
    best = Fit(anchor.clone(), -np.inf, -np.inf, 0, 0)

    class Done(Exception):
        pass

    @torch.enable_grad()
    def evaluate(values):
        z = torch.as_tensor(values, dtype=anchor.dtype, device=anchor.device).requires_grad_()
        logits = decoder(z[None], tokens[:, :-1])
        loss, margin = objective(logits, tokens[:, 1:], ce=ce)
        value = float(margin.detach())
        if not np.isfinite(value):
            raise FloatingPointError("non-finite prefix margin")
        best.calls += 1
        if best.calls == 1:
            best.start_margin = value
        if value > best.margin:
            best.z = z.detach().clone()
            best.margin = value
            best.best_at = best.calls
        if value >= STOP or best.calls >= budget:
            raise Done
        total = loss + PENALTY * (z - anchor).square().sum()
        grad, = torch.autograd.grad(total, z)
        return float(total.detach()), grad.double().cpu().numpy()

    try:
        minimize(evaluate, anchor.double().cpu().numpy(), method="L-BFGS-B", jac=True,
                 options={"maxiter": budget, "ftol": 1e-11, "gtol": 1e-7})
    except Done:
        pass
    return best


def request(center, method="prefix"):
    """Make a starting string and a target ending after the dot or assignment."""
    if center not in CENTERS or method not in METHODS:
        raise ValueError("unknown grid point or method")
    # Use endings seen in actual emitted numbers. The short spelling is a control.
    f0 = center + (0.14 if center < 100 else 0.2)
    bw, edge = (4.0, 0.5) if method == "plain" else (3.006, 0.5433)
    src = render(Program(FAMILY_BY_NAME["band_mask"].fid, (f0, bw, edge)))
    offset = src.index("edge = ") + len("edge = ")
    end = src.index("\n" if method == "line" else ".", offset) + 1
    return src, src[:end]


def fingerprint():
    return hashlib.sha256(Path(__file__).read_bytes() + SHA.encode()).hexdigest()


def read_result(folder, method, center):
    row = json.loads((folder / method / f"{center:03}.json").read_text())
    if (row["fingerprint"], row["method"], row["center"]) != (fingerprint(), method, center):
        raise ValueError("stale prefix search or mismatched grid point")
    return row


def run(path, folder, methods, centers):
    torch.set_num_threads(1)
    encoder, decoder = load_frozen(path)
    signature = fingerprint()
    for method in methods:
        sub = folder / method
        sub.mkdir(exist_ok=True, parents=True)
        for m in centers:
            dest = sub / f"{m:03}.json"
            if dest.exists():
                read_result(folder, method, m)
                continue
            src, prefix = request(m, method)
            z0 = encoder(torch.tensor(encode(src))[None])[0]
            t = time.process_time()
            result = fit_prefix(decoder, z0, prefix, ce=method == "ce")
            seconds = time.process_time() - t
            row = dict(fingerprint=signature, method=method, center=m, initial=z0.tolist(),
                       z=result.z.tolist(), margin=result.margin, start_margin=result.start_margin,
                       calls=result.calls, best_at=result.best_at, cpu=seconds)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(dest)
            print(method, m, result.calls, round(result.margin, 5), round(seconds, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--start", type=int, default=CENTERS.start)
    parser.add_argument("--stop", type=int, default=CENTERS.stop)
    args = parser.parse_args()
    if not CENTERS.start <= args.start < args.stop <= CENTERS.stop:
        parser.error("expected a nonempty subset of the frequency grid")
    run(args.checkpoint, args.out, args.methods, range(args.start, args.stop))
