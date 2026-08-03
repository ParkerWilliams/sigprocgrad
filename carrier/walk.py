"""The walk: gradient descent on latents through real differentiable execution (spec 6).

The gradient path, exactly as spec 6.1 specifies it:

    loss L  = -SI-SNR(y_hat, s_true)
    y_hat   = diffexec(fam2, slots2, m)          node 2, real math
    m       = diffexec(fam1, slots1, x)          node 1, real math
    fam_i   = argmax(family_logits(p(z_i)))      HARD -- no gradient
    slots_i = denormalize(slot_head(p(z_i))[fam_i])   SOFT -- gradient path to z_i

Both ``dL/dz2`` and ``dL/dz1`` exist because execution is differentiable with
respect to its slot parameters *and* its input signal. Node 1's gradient arrives
*through node 2's execution* -- that is the seam crossing under test.

Two facts the spec asks to be explicit about:

1. **Parameters walk; families flip.** The task gradient reaches ``z`` only through
   the slot heads. Family identity changes only when the walking ``z`` crosses a
   family-logit decision boundary, which is checked every step (argmax is free).
   Whether code-trained geometry entangles slots and families richly enough for
   slot-gradients to carry ``z`` across a family boundary is a *finding*, not an
   assumption -- E1/E3/E5 measure it.
2. **The probe heads are the one learned link in the chain.** Everything else in
   the gradient path is exact DSP math. If the walk misbehaves, M2-G4 and M2-G10
   are the first suspects.

Everything is vectorised over a batch of episodes (decision D6): ``z`` has shape
``[B, n_nodes, d_z]`` and every operation is elementwise per item, so a walk's
result does not depend on what else is in its batch. ``run_episode`` is the B=1
case, kept because spec 7.1 defines the interface that way.

The *reported* number is never the differentiable executor's. Every
``verify_every`` steps the latents are decoded to source, parsed, and the cascade
is run by the **literal** executor; early stopping and the final result use that
number (spec 6.3, spec 12 order of trust).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import GRAMMAR, SIGNAL, WALK, Episode, VerifyPoint, WalkCfg, WalkRecord
from .exec_diff import (
    apply_response,
    denorm_all_families,
    response_all_families,
    rfftfreq,
)
from .exec_literal import LiteralExecError, run_literal
from .grammar import FAMILIES, MAX_SLOTS, N_FAMILIES, neutral_program
from .metrics import si_snr, si_snr_torch
from .render import ParseError, parse, render
from .tokenizer import decode as tok_decode
from .tokenizer import encode

__all__ = ["walk_batch", "run_episode", "WalkProtocol", "neutral_z", "classify"]


@dataclass(frozen=True)
class WalkProtocol:
    """Everything E5 is allowed to sweep, frozen before E1 runs on test episodes."""

    lr: float = WALK.lr
    steps: int = WALK.steps
    cosine_decay_from: int = WALK.cosine_decay_from
    warmup_steps: int = WALK.warmup_steps  # T_w; 0 disables the soft-family phase
    tau: tuple[float, float] = WALK.tau
    verify_every: int = WALK.verify_every
    patience: int = WALK.patience
    divergence_radius: float = WALK.divergence_radius
    n_nodes: int = WALK.n_nodes
    init: str = "neutral"  # 'neutral' | 'neutral_jitter' | 'random'
    fixed_families: tuple[int, ...] | None = None  # baseline B4: routing given
    soft_exec: bool = True  # soft clamps in the differentiable executor

    def as_dict(self) -> dict:
        return {
            "lr": self.lr,
            "steps": self.steps,
            "cosine_decay_from": self.cosine_decay_from,
            "warmup_steps": self.warmup_steps,
            "tau": list(self.tau),
            "verify_every": self.verify_every,
            "patience": self.patience,
            "divergence_radius": self.divergence_radius,
            "n_nodes": self.n_nodes,
            "init": self.init,
            "fixed_families": list(self.fixed_families) if self.fixed_families else None,
            "soft_exec": self.soft_exec,
        }


# --------------------------------------------------------------------------
# initialisation
# --------------------------------------------------------------------------


@torch.no_grad()
def neutral_z(
    bundle, n_nodes: int, b: int, jitter: float = 0.0, seed: int = 0
) -> torch.Tensor:
    """``z_i = E(render(neutral))`` for every node (spec 6.3).

    ``gauss_smooth(sigma_f=150)`` is near-transparent and carries no information
    about the answer, which is the point: any structure the walk finds it found
    through the gradient.

    **The exactly-identical version is degenerate for more than one node.** With
    ``z_1 = z_2`` the responses are equal, and since ``dy/dG_1 = X * G_2`` while
    ``dy/dG_2 = X * G_1``, the two gradients are *provably identical* whenever
    ``G_1 = G_2``. Adam's state starts identical too, so ``z_1 = z_2`` holds for
    every subsequent step and the two-node pipeline collapses to one node applied
    twice -- no division of labour is reachable, whatever the geometry can support.
    Measured at the neutral init: ``|dL/dz_1| = |dL/dz_2|`` to all printed digits.

    ``jitter > 0`` adds independent per-node noise of that scale, which breaks the
    tie without supplying any information about the answer. The natural scale is
    ``sigma_lat``, the calibrated width of the tube the decoder is trained to
    project from, so the init stays on-manifold in the decoder's own terms. See
    notes/decisions.md D15; E5 selects among neutral / neutral_jitter / random on
    walk-dev.
    """
    ids = torch.as_tensor(
        np.stack([encode(render(neutral_program()))]), device=bundle.device
    )
    z0 = bundle.encoder(ids).float()[0]
    z = z0.view(1, 1, -1).expand(b, n_nodes, -1).contiguous()
    if jitter > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 7919 + 13)
        noise = torch.randn(z.shape, generator=gen, dtype=z.dtype).to(z.device)
        z = z + jitter * noise
    return z


@torch.no_grad()
def random_program_z(bundle, n_nodes: int, b: int, seed: int) -> torch.Tensor:
    """E5's alternative init: independent random programs per node."""
    from .grammar import sample_program

    rng = np.random.default_rng([31, seed])
    srcs = [render(sample_program(rng)) for _ in range(b * n_nodes)]
    ids = torch.as_tensor(np.stack([encode(s) for s in srcs]), device=bundle.device)
    return bundle.encoder(ids).float().view(b, n_nodes, -1).contiguous()


def _tau_at(step: int, proto: WalkProtocol) -> float:
    """Cosine anneal tau over the warmup phase (spec 6.2: 2.0 -> 0.1)."""
    hi, lo = proto.tau
    if proto.warmup_steps <= 0:
        return lo
    frac = min(1.0, step / proto.warmup_steps)
    return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * frac))


def _lr_at(step: int, proto: WalkProtocol) -> float:
    """Constant, then cosine decay after ``cosine_decay_from`` (spec 6.3)."""
    if step < proto.cosine_decay_from:
        return proto.lr
    span = max(1, proto.steps - proto.cosine_decay_from)
    frac = (step - proto.cosine_decay_from) / span
    return proto.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))


# --------------------------------------------------------------------------
# the differentiable forward pass
# --------------------------------------------------------------------------


def _forward(
    bundle,
    z: torch.Tensor,
    x: torch.Tensor,
    f: torch.Tensor,
    proto: WalkProtocol,
    tau: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the cascade. Returns (output, per-node family argmax, per-node slots).

    ``tau`` not None selects the soft-family mixture of spec 6.2; otherwise the
    hard argmax regime. In both cases each family's slots are denormalised with
    *that family's own* ranges (spec 12).
    """
    b, n_nodes, _ = z.shape
    y = x
    fams, slots_out = [], []
    for node in range(n_nodes):
        logits, slots_norm = bundle.probes(z[:, node, :])  # [B,8], [B,8,3]
        phys = denorm_all_families(slots_norm.double())
        g_all = response_all_families(phys, f, GRAMMAR, soft=proto.soft_exec)

        if proto.fixed_families is not None:
            fid = torch.full(
                (b,), proto.fixed_families[node], dtype=torch.long, device=z.device
            )
        else:
            fid = logits.argmax(dim=-1)

        if tau is None or proto.fixed_families is not None:
            idx = fid.view(-1, 1, 1).expand(-1, 1, g_all.shape[-1])
            g = torch.gather(g_all, 1, idx).squeeze(1)
        else:
            w = torch.softmax(logits.double() / tau, dim=-1)
            g = (w.unsqueeze(-1) * g_all).sum(dim=1)

        y = apply_response(y, g, y.shape[-1])
        fams.append(fid)
        picked = torch.gather(
            phys, 1, fid.view(-1, 1, 1).expand(-1, 1, MAX_SLOTS)
        ).squeeze(1)
        slots_out.append(picked)
    return y, torch.stack(fams, dim=1), torch.stack(slots_out, dim=1)


# --------------------------------------------------------------------------
# verification: decode -> parse -> literal execution
# --------------------------------------------------------------------------


@torch.no_grad()
def verify(bundle, z: torch.Tensor, episodes: list[Episode]) -> tuple[list, np.ndarray]:
    """Decode every node of every item, literally execute the cascade, score it.

    Returns per-item (sources, valid, si_snr) and the SI-SNR array. A single
    unparseable or non-executable node invalidates that item's cascade -- the
    pipeline is only as real as the code it decodes to.
    """
    b, n_nodes, _ = z.shape
    ids = bundle.decoder.greedy(z.reshape(b * n_nodes, -1))
    rows = ids.cpu().numpy()
    out, scores = [], np.full(b, np.nan)
    for i, ep in enumerate(episodes):
        sources, ok = [], True
        for node in range(n_nodes):
            try:
                src = tok_decode(rows[i * n_nodes + node])  # strict (spec 12)
                parse(src)  # must be a program of this grammar
            except (UnicodeDecodeError, ParseError, Exception) as exc:  # noqa: BLE001
                if isinstance(exc, (UnicodeDecodeError, ParseError)):
                    sources.append("")
                    ok = False
                    continue
                raise
            sources.append(src)
        if ok:
            try:
                y = ep.x
                for src in sources:
                    y = run_literal(src, y)
                scores[i] = si_snr(y, ep.s)
            except LiteralExecError:
                ok = False
        out.append((tuple(sources), ok))
    return out, scores


# --------------------------------------------------------------------------
# the walk
# --------------------------------------------------------------------------


def walk_batch(
    bundle,
    episodes: list[Episode],
    oracle_db: np.ndarray,
    proto: WalkProtocol = WalkProtocol(),
    walk_seed: int = 0,
    device: str | None = None,
    trace_stride: int = 5,
    progress: bool = False,
) -> list[WalkRecord]:
    """Walk one batch of episodes. One :class:`WalkRecord` per episode."""
    device = device or bundle.device
    t0 = time.time()
    b, n_nodes = len(episodes), proto.n_nodes
    x = torch.as_tensor(
        np.stack([e.x for e in episodes]), dtype=torch.float64, device=device
    )
    s = torch.as_tensor(
        np.stack([e.s for e in episodes]), dtype=torch.float64, device=device
    )
    f = rfftfreq(x.shape[-1], SIGNAL.fs, device=device, dtype=torch.float64)

    if proto.init == "neutral":
        z_init = neutral_z(bundle, n_nodes, b)
    elif proto.init == "neutral_jitter":
        # jitter at the calibrated tube width breaks the node symmetry that makes
        # the exact neutral init degenerate for n_nodes > 1 (decision D15)
        z_init = neutral_z(
            bundle, n_nodes, b, jitter=bundle.sigma_lat or 0.1, seed=walk_seed
        )
    elif proto.init == "random":
        z_init = random_program_z(bundle, n_nodes, b, walk_seed)
    else:
        raise ValueError(f"unknown init {proto.init!r}")
    z = z_init.clone().to(device).requires_grad_(True)
    z_init = z_init.detach().clone()

    opt = torch.optim.Adam([z], lr=proto.lr)
    radius = proto.divergence_radius * (bundle.median_inter or 1.0)

    trace: dict[str, list] = {
        "step": [], "loss": [], "families": [], "slots": [], "grad_norm": [], "tau": [],
        "z_drift": [],
    }
    verifications: list[list[VerifyPoint]] = [[] for _ in range(b)]
    best_score = np.full(b, -np.inf)
    best_step = np.full(b, -1, dtype=int)
    best_sources: list[tuple[str, ...]] = [() for _ in range(b)]
    stalled = np.zeros(b, dtype=int)
    diverged = np.zeros(b, dtype=bool)
    frozen = np.zeros(b, dtype=bool)  # stopped improving; kept for a clean record

    for step in range(proto.steps):
        tau = _tau_at(step, proto) if step < proto.warmup_steps else None
        for group in opt.param_groups:
            group["lr"] = _lr_at(step, proto)

        opt.zero_grad(set_to_none=True)
        y, fams, slots = _forward(bundle, z, x, f, proto, tau)
        per_item = -si_snr_torch(y, s)
        # sum: Adam on z is elementwise, so summing keeps each item's update
        # independent of the others (decision D6)
        per_item.sum().backward()
        grad_norm = z.grad.detach().norm(dim=-1)  # [B, n_nodes]

        # freeze items that have diverged so they cannot pollute the trace
        with torch.no_grad():
            drift = (z.detach() - z_init).norm(dim=-1).max(dim=-1).values
            newly = (drift > radius).cpu().numpy() & ~diverged
            diverged |= newly
            if diverged.any():
                z.grad[torch.as_tensor(diverged, device=device)] = 0.0
        opt.step()

        if step % trace_stride == 0 or step == proto.steps - 1:
            trace["step"].append(step)
            trace["loss"].append(per_item.detach().cpu().numpy().tolist())
            trace["families"].append(fams.detach().cpu().numpy().tolist())
            trace["slots"].append(slots.detach().cpu().numpy().tolist())
            trace["grad_norm"].append(grad_norm.cpu().numpy().tolist())
            trace["tau"].append(tau)
            trace["z_drift"].append(drift.cpu().numpy().tolist())

        is_last = step == proto.steps - 1
        if (step % proto.verify_every == 0 and step > 0) or is_last:
            results, scores = verify(bundle, z.detach(), episodes)
            for i, (sources, ok) in enumerate(results):
                gap = oracle_db[i] - scores[i] if ok else float("nan")
                verifications[i].append(
                    VerifyPoint(
                        step=step,
                        sources=sources,
                        valid=bool(ok),
                        si_snr_db=float(scores[i]) if ok else float("nan"),
                        gap_db=float(gap) if ok else float("nan"),
                    )
                )
                if ok and scores[i] > best_score[i]:
                    best_score[i] = scores[i]
                    best_step[i] = step
                    best_sources[i] = sources
                    stalled[i] = 0
                else:
                    stalled[i] += 1
            frozen = stalled >= proto.patience
            if progress:
                med = np.nanmedian(oracle_db - best_score)
                print(
                    f"    step {step:4d} tau={tau if tau else float('nan'):.2f} "
                    f"median gap {med:6.2f} dB  "
                    f"stopped {int((frozen | diverged).sum())}/{b}",
                    flush=True,
                )
            if bool((frozen | diverged).all()):
                break

    final_families = fams.detach().cpu().numpy()
    wall = time.time() - t0
    records = []
    for i, ep in enumerate(episodes):
        gap = float(oracle_db[i] - best_score[i]) if np.isfinite(best_score[i]) else float("nan")
        records.append(
            WalkRecord(
                episode_seed=ep.seed,
                walk_seed=walk_seed,
                protocol=proto.as_dict(),
                n_nodes=n_nodes,
                oracle_db=float(oracle_db[i]),
                trace={
                    "step": trace["step"],
                    "tau": trace["tau"],
                    "loss": [row[i] for row in trace["loss"]],
                    "families": [row[i] for row in trace["families"]],
                    "slots": [row[i] for row in trace["slots"]],
                    "grad_norm": [row[i] for row in trace["grad_norm"]],
                    "z_drift": [row[i] for row in trace["z_drift"]],
                },
                verifications=tuple(verifications[i]),
                best_verify_step=int(best_step[i]),
                best_si_snr_db=float(best_score[i]),
                best_gap_db=gap,
                final_families=tuple(int(v) for v in final_families[i]),
                label=classify(
                    gap, verifications[i], bool(diverged[i]), final_families[i], proto
                ),
                wall_time_s=wall / b,
            )
        )
    return records


def run_episode(
    bundle, episode: Episode, oracle_db: float, proto: WalkProtocol = WalkProtocol(), **kw
) -> WalkRecord:
    """Spec 7.1's interface: a pure function of (episode, protocol, seed)."""
    return walk_batch(bundle, [episode], np.array([oracle_db]), proto, **kw)[0]


# --------------------------------------------------------------------------
# failure taxonomy (spec 6.4)
# --------------------------------------------------------------------------

CARRIER_ROLE_FIDS = tuple(
    fam.fid for fam in FAMILIES if fam.name in ("highpass", "bandstop", "comb_notch")
)
SELECT_ROLE_FIDS = tuple(
    fam.fid for fam in FAMILIES if fam.name in ("bandpass", "band_mask", "resonator")
)


def classify(
    gap_db: float,
    verifications: list[VerifyPoint],
    diverged: bool,
    final_families: np.ndarray,
    proto: WalkProtocol,
) -> str:
    """One label per walk (spec 6.4).

    Order matters: mechanical failures (diverged, decode_invalid) are reported as
    themselves rather than as a bad gap, so the census in M4 separates "the walk
    went somewhere illegal" from "the walk worked and the answer was poor".
    """
    if diverged:
        return "diverged"
    if not verifications or not any(v.valid for v in verifications):
        return "decode_invalid"
    if not np.isfinite(gap_db):
        return "decode_invalid"
    if gap_db <= WALK.gap_ok_db:
        return "converged_ok"
    if gap_db <= WALK.gap_partial_db:
        return "converged_partial"
    # >10 dB: distinguish "both nodes took the same role" from a plain stall
    fams = [int(v) for v in final_families]
    if len(fams) == 2:
        both_select = all(v in SELECT_ROLE_FIDS for v in fams)
        both_carrier = all(v in CARRIER_ROLE_FIDS for v in fams)
        if both_carrier or (both_select and fams[0] == fams[1]):
            return "wrong_division"
    return "stalled"


def record_to_json(record: WalkRecord) -> dict:
    """JSONL-ready dict (spec 7.1)."""
    return {
        "episode_seed": record.episode_seed,
        "walk_seed": record.walk_seed,
        "protocol": record.protocol,
        "n_nodes": record.n_nodes,
        "oracle_db": record.oracle_db,
        "trace": record.trace,
        "verifications": [
            {
                "step": v.step,
                "valid": v.valid,
                "si_snr_db": v.si_snr_db,
                "gap_db": v.gap_db,
                "sources": list(v.sources),
            }
            for v in record.verifications
        ],
        "best_verify_step": record.best_verify_step,
        "best_si_snr_db": record.best_si_snr_db,
        "best_gap_db": record.best_gap_db,
        "final_families": list(record.final_families),
        "final_family_names": [FAMILIES[f].name for f in record.final_families],
        "label": record.label,
        "wall_time_s": record.wall_time_s,
    }
