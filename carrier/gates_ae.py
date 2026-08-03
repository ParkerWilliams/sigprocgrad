"""M2 gate suite (spec 5.5). All ten gates, on held-out programs.

    M2-G1  decode validity                 >= 0.98
    M2-G2  round-trip semantics            >= 0.95   (slots within 1% normalised)
    M2-G3  probe family accuracy           >= 0.995
    M2-G4  probe slot R^2, clean / noisy    >= 0.99 / 0.97
    M2-G5  edit prediction top-1 of 1024   >= 0.90
    M2-G6  edit direction cosine           >= 0.80
    M2-G7  effective rank (participation)  >= 24 of 64
    M2-G8  edit sensitivity ratio          in [0.05, 0.8]
    M2-G9  cross-family chord validity     >= 0.90
    M2-G10 slot-direction alignment        >= 0.5

Spec 5.5 also says how to read failures: G5/G6 passing while G10 fails means the
space knows where edits land but its local axes are tangled -- expect walk trouble.
G7 or G8 failing means tune ``lambda_vic`` / ``lambda_edit`` before anything else.
Those readings are printed with the report so they are not left to memory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import AE, AE_GATES, AECfg, AEGateCfg
from .corpus import load_corpus
from .exec_literal import LiteralExecError, run_literal
from .grammar import FAMILIES, MAX_SLOTS, N_FAMILIES, Program, apply_edit, denormalize_slots
from .grammar import sample_edit as sample_edit_for
from .render import ParseError, is_canonical, parse, render
from .signals import make_episode
from .tokenizer import decode as tok_decode
from .tokenizer import encode
from .train_ae import Batcher, load_bundle

__all__ = ["run_all_gates"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


@torch.no_grad()
def _embed(bundle, ids: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    out = []
    for start in range(0, ids.shape[0], chunk):
        out.append(bundle.encoder(ids[start : start + chunk]).float())
    return torch.cat(out)


@torch.no_grad()
def _greedy_sources(bundle, z: torch.Tensor, chunk: int = 256) -> list[str | None]:
    """Greedy-decode ``z`` to source text. ``None`` where the bytes are not valid."""
    srcs: list[str | None] = []
    for start in range(0, z.shape[0], chunk):
        ids = bundle.decoder.greedy(z[start : start + chunk])
        for row in ids.cpu().numpy():
            try:
                srcs.append(tok_decode(row))  # errors='strict' (spec 12)
            except Exception:  # noqa: BLE001
                srcs.append(None)
    return srcs


def _parse_or_none(src: str | None) -> Program | None:
    if src is None:
        return None
    try:
        return parse(src)
    except ParseError:
        return None


# --------------------------------------------------------------------------
# G1 / G2  decode validity and round-trip semantics
# --------------------------------------------------------------------------


def gate_g1_g2(bundle, batcher: Batcher, n: int, cfg: AEGateCfg = AE_GATES) -> dict:
    pool = batcher.c.heldout_idx[:n]
    batch = batcher.programs(pool)
    z = _embed(bundle, batch["ids"])
    srcs = _greedy_sources(bundle, z)

    x = make_episode(0).x  # any real signal; we only need "does it execute"
    n_valid = n_exec = n_canonical = n_semantic = 0
    slot_errs: list[float] = []
    for i, src in enumerate(srcs):
        prog = _parse_or_none(src)
        if prog is None:
            continue
        n_valid += 1
        try:
            run_literal(src, x)
            n_exec += 1
        except LiteralExecError:
            continue
        n_canonical += int(is_canonical(src))
        truth_fid = int(batch["fid"][i])
        if prog.fid != truth_fid:
            continue
        want = batch["slots"][i, : prog.family.n_slots].cpu().numpy()
        got = prog.norm()
        err = float(np.max(np.abs(got - want)))
        slot_errs.append(err)
        n_semantic += int(err <= cfg.g2_slot_tol_norm)

    total = len(srcs)
    return {
        "g1": {
            "name": "M2-G1 decode validity",
            "value": n_exec / total,
            "threshold": cfg.g1_decode_validity,
            "passed": bool(n_exec / total >= cfg.g1_decode_validity),
            "detail": f"{n_valid}/{total} parsed, {n_exec}/{total} parsed and executed, "
            f"{n_canonical}/{total} byte-identical to canonical",
        },
        "g2": {
            "name": "M2-G2 round-trip semantics",
            "value": n_semantic / total,
            "threshold": cfg.g2_roundtrip_semantics,
            "passed": bool(n_semantic / total >= cfg.g2_roundtrip_semantics),
            "detail": f"family and slots recovered within {cfg.g2_slot_tol_norm} normalised; "
            f"median slot error {float(np.median(slot_errs)) if slot_errs else float('nan'):.5f}, "
            f"p90 {float(np.percentile(slot_errs, 90)) if slot_errs else float('nan'):.5f}",
            "median_slot_error_norm": float(np.median(slot_errs)) if slot_errs else None,
            "p90_slot_error_norm": float(np.percentile(slot_errs, 90)) if slot_errs else None,
            # the walk needs much better than 1% on the centre slot to hold a narrow
            # passband; reported so E4 can be read against it
            "frac_within_0.002": float(np.mean(np.array(slot_errs) <= 0.002)) if slot_errs else None,
        },
        "n": total,
    }


# --------------------------------------------------------------------------
# G3 / G4  probe accuracy and slot fidelity
# --------------------------------------------------------------------------


def gate_g3_g4(bundle, batcher: Batcher, n: int, cfg: AEGateCfg = AE_GATES) -> dict:
    pool = batcher.c.heldout_idx[:n]
    batch = batcher.programs(pool)
    z = _embed(bundle, batch["ids"])
    noisy = z + torch.randn_like(z) * bundle.sigma_lat

    with torch.no_grad():
        logits, slots = bundle.probes(z)
        _, slots_noisy = bundle.probes(noisy)
    acc = float((logits.argmax(dim=-1) == batch["fid"]).float().mean())

    def per_slot_r2(pred_all: torch.Tensor) -> dict:
        """R^2 per (family, slot), pooled and worst-case, on the true family's row."""
        idx = batch["fid"].view(-1, 1, 1).expand(-1, 1, MAX_SLOTS)
        pred = torch.gather(pred_all, 1, idx).squeeze(1).cpu().numpy()
        want = batch["slots"].cpu().numpy()
        fid = batch["fid"].cpu().numpy()
        per: dict[str, float] = {}
        worst = 1.0
        for fam in FAMILIES:
            sel = fid == fam.fid
            if sel.sum() < 8:
                continue
            for j in range(fam.n_slots):
                y, p = want[sel, j], pred[sel, j]
                var = float(np.var(y))
                r2 = 1.0 - float(np.mean((y - p) ** 2)) / var if var > 0 else float("nan")
                per[f"{fam.name}.{fam.slots[j].name}"] = r2
                if np.isfinite(r2):
                    worst = min(worst, r2)
        return {"per_slot": per, "worst": worst, "mean": float(np.nanmean(list(per.values())))}

    clean_r2 = per_slot_r2(slots)
    noisy_r2 = per_slot_r2(slots_noisy)
    return {
        "g3": {
            "name": "M2-G3 probe family accuracy",
            "value": acc,
            "threshold": cfg.g3_probe_family_acc,
            "passed": bool(acc >= cfg.g3_probe_family_acc),
        },
        "g4": {
            "name": "M2-G4 probe slot fidelity (worst per-slot R^2)",
            "value_clean": clean_r2["worst"],
            "value_noisy": noisy_r2["worst"],
            "threshold_clean": cfg.g4_slot_r2_clean,
            "threshold_noisy": cfg.g4_slot_r2_noisy,
            "passed": bool(
                clean_r2["worst"] >= cfg.g4_slot_r2_clean
                and noisy_r2["worst"] >= cfg.g4_slot_r2_noisy
            ),
            "mean_r2_clean": clean_r2["mean"],
            "mean_r2_noisy": noisy_r2["mean"],
            "per_slot_clean": clean_r2["per_slot"],
            "per_slot_noisy": noisy_r2["per_slot"],
            "sigma_lat": bundle.sigma_lat,
        },
    }


# --------------------------------------------------------------------------
# G5 / G6 / G8  edit prediction
# --------------------------------------------------------------------------


def gate_g5_g6_g8(bundle, batcher: Batcher, cfg: AEGateCfg = AE_GATES, seed: int = 0) -> dict:
    n = cfg.g5_n_candidates
    batcher.rng = np.random.default_rng([7, seed])
    edits = batcher.sample_edits(n)
    z_a = _embed(bundle, edits["ids_a"])
    z_b = _embed(bundle, edits["ids_b"])
    with torch.no_grad():
        pred = bundle.predictor(z_a, edits["edit"])

    sim = F.normalize(pred, dim=-1) @ F.normalize(z_b, dim=-1).T
    top1 = float((sim.argmax(dim=-1) == torch.arange(n, device=sim.device)).float().mean())
    direction = float(F.cosine_similarity(pred - z_a, z_b - z_a, dim=-1).mean())

    # G8 uses nudge edits only (spec 5.5)
    kind = edits["edit"][:, 0] > 0.5  # param_nudge is index 0 of the type one-hot
    moves = (z_b - z_a).norm(dim=-1)
    nudge_move = float(moves[kind].median()) if bool(kind.any()) else float("nan")
    ratio = nudge_move / bundle.median_inter if bundle.median_inter > 0 else float("nan")
    lo, hi = cfg.g8_edit_sensitivity
    return {
        "g5": {
            "name": f"M2-G5 edit prediction top-1 of {n}",
            "value": top1,
            "threshold": cfg.g5_edit_retrieval_top1,
            "passed": bool(top1 >= cfg.g5_edit_retrieval_top1),
        },
        "g6": {
            "name": "M2-G6 edit direction cosine",
            "value": direction,
            "threshold": cfg.g6_edit_direction_cos,
            "passed": bool(direction >= cfg.g6_edit_direction_cos),
        },
        "g8": {
            "name": "M2-G8 edit sensitivity",
            "value": ratio,
            "threshold": list(cfg.g8_edit_sensitivity),
            "passed": bool(lo <= ratio <= hi),
            "detail": f"median nudge move {nudge_move:.4f}, median inter-program "
            f"distance {bundle.median_inter:.4f}",
        },
    }


# --------------------------------------------------------------------------
# G7  no collapse
# --------------------------------------------------------------------------


def gate_g7(bundle, batcher: Batcher, n: int, cfg: AEGateCfg = AE_GATES) -> dict:
    pool = batcher.c.heldout_idx[:n]
    z = _embed(bundle, batcher.programs(pool)["ids"])
    centred = z - z.mean(dim=0, keepdim=True)
    ev = torch.linalg.svdvals(centred) ** 2
    pr = float(ev.sum() ** 2 / (ev**2).sum())
    return {
        "name": "M2-G7 effective rank (participation ratio)",
        "value": pr,
        "threshold": cfg.g7_effective_rank,
        "passed": bool(pr >= cfg.g7_effective_rank),
        "detail": f"of {z.shape[1]} dimensions; per-dim std mean {float(z.std(0).mean()):.4f}",
    }


# --------------------------------------------------------------------------
# G9  cross-family chords (the tube)
# --------------------------------------------------------------------------


def gate_g9(bundle, batcher: Batcher, cfg: AEGateCfg = AE_GATES, seed: int = 0) -> dict:
    """Decode validity along linear chords between programs of different families.

    This is the closest static proxy for what the walk does: leave the data
    manifold and ask whether the decoder still lands on runnable code.
    """
    rng = np.random.default_rng([11, seed])
    pool = np.asarray(batcher.c.heldout_idx)
    fids = np.asarray(batcher.c.prog_fid)[pool]
    pairs = []
    while len(pairs) < cfg.g9_n_chords:
        i, j = rng.integers(0, len(pool), 2)
        if fids[i] != fids[j]:
            pairs.append((pool[i], pool[j]))
    a = _embed(bundle, batcher.programs(np.array([p[0] for p in pairs]))["ids"])
    b = _embed(bundle, batcher.programs(np.array([p[1] for p in pairs]))["ids"])

    ts = torch.linspace(0, 1, cfg.g9_interior_points + 2)[1:-1].to(a.device)
    zs = torch.cat([(1 - t) * a + t * b for t in ts])
    srcs = _greedy_sources(bundle, zs)
    x = make_episode(0).x
    ok = 0
    families_seen: dict[str, int] = {}
    samples: list[str] = []
    for k, src in enumerate(srcs):
        prog = _parse_or_none(src)
        if prog is None:
            continue
        try:
            run_literal(src, x)
        except LiteralExecError:
            continue
        ok += 1
        families_seen[prog.name] = families_seen.get(prog.name, 0) + 1
        if len(samples) < 10 and k % max(1, len(srcs) // 10) == 0:
            samples.append(prog.describe())
    return {
        "name": "M2-G9 cross-family chord validity",
        "value": ok / len(srcs),
        "threshold": cfg.g9_chord_validity,
        "passed": bool(ok / len(srcs) >= cfg.g9_chord_validity),
        "detail": f"{ok}/{len(srcs)} interior points decode, parse and execute "
        f"({cfg.g9_n_chords} chords x {cfg.g9_interior_points} points)",
        "families_along_chords": families_seen,
        "samples": samples,
    }


# --------------------------------------------------------------------------
# G10  slot-direction alignment
# --------------------------------------------------------------------------


def gate_g10(bundle, batcher: Batcher, n: int = 512, cfg: AEGateCfg = AE_GATES, seed: int = 0) -> dict:
    """For single-slot nudges, is the latent displacement aligned with the probe
    Jacobian direction that changes that slot?

    The probe Jacobian row for slot ``j`` is ``d slot_j / d z``; the direction in
    z-space that most increases slot ``j`` is that row. So the test is
    ``cos(E(B) - E(A), sign(delta) * J_j)``. This is the gate that decides whether
    the task gradient, which arrives *through* the slot head, moves ``z`` along the
    manifold or across it -- spec 5.5 flags it as the first suspect for walk
    trouble.
    """
    rng = np.random.default_rng([13, seed])
    pool = np.asarray(batcher.c.heldout_idx)
    cosines: list[float] = []
    per_slot: dict[str, list[float]] = {}

    picks = pool[rng.integers(0, len(pool), n)]
    for idx in picks:
        prog = batcher.c.program(int(idx))
        fam = prog.family
        slot = int(rng.integers(fam.n_slots))
        norm = prog.norm()
        step = float(rng.uniform(0.05, 0.30)) * (1.0 if rng.random() < 0.5 else -1.0)
        if not 0.0 <= norm[slot] + step <= 1.0:
            step = -step
        if not 0.0 <= norm[slot] + step <= 1.0:
            continue
        target = norm.copy()
        target[slot] += step
        prog_b = Program(prog.fid, denormalize_slots(prog.fid, target))
        if prog_b.slots == prog.slots:
            continue

        ids = torch.as_tensor(
            np.stack([encode(render(prog)), encode(render(prog_b))]), device=bundle.device
        )
        z = bundle.encoder(ids).float()
        delta = (z[1] - z[0]).detach()

        za = z[0:1].detach().clone().requires_grad_(True)
        _, slots = bundle.probes(za)
        slots[0, prog.fid, slot].backward()
        jac = za.grad[0].detach()
        if float(jac.norm()) < 1e-12 or float(delta.norm()) < 1e-12:
            continue
        c = float(F.cosine_similarity(delta, np.sign(step) * jac, dim=0))
        cosines.append(c)
        per_slot.setdefault(f"{fam.name}.{fam.slots[slot].name}", []).append(c)

    arr = np.array(cosines) if cosines else np.array([np.nan])
    return {
        "name": "M2-G10 slot-direction alignment",
        "value": float(np.mean(arr)),
        "threshold": cfg.g10_slot_direction_cos,
        "passed": bool(np.mean(arr) >= cfg.g10_slot_direction_cos),
        "n_scored": len(cosines),
        "median": float(np.median(arr)),
        "per_slot_mean": {k: float(np.mean(v)) for k, v in sorted(per_slot.items())},
    }


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def run_all_gates(
    checkpoint: Path,
    corpus_dir: Path = Path("runs/corpus"),
    n_heldout: int = 2000,
    device: str | None = None,
    cfg: AECfg = AE,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_bundle(checkpoint, device, cfg)
    corpus = load_corpus(corpus_dir)
    batcher = Batcher(corpus, device, cfg)
    n = min(n_heldout, len(corpus.heldout_idx))

    g12 = gate_g1_g2(bundle, batcher, n)
    g34 = gate_g3_g4(bundle, batcher, n)
    g568 = gate_g5_g6_g8(bundle, batcher)
    report = {
        "checkpoint": str(checkpoint),
        "meta": bundle.meta,
        "sigma_lat": bundle.sigma_lat,
        "median_nn": bundle.median_nn,
        "median_inter": bundle.median_inter,
        "n_heldout": n,
        "gates": {
            "G1": g12["g1"],
            "G2": g12["g2"],
            "G3": g34["g3"],
            "G4": g34["g4"],
            "G5": g568["g5"],
            "G6": g568["g6"],
            "G7": gate_g7(bundle, batcher, n),
            "G8": g568["g8"],
            "G9": gate_g9(bundle, batcher),
            "G10": gate_g10(bundle, batcher),
        },
    }
    report["all_passed"] = all(g["passed"] for g in report["gates"].values())
    report["reading"] = _reading(report["gates"])
    return report


def _reading(g: dict) -> list[str]:
    """Spec 5.5's own failure interpretations, applied to the numbers."""
    notes = []
    if g["G5"]["passed"] and g["G6"]["passed"] and not g["G10"]["passed"]:
        notes.append(
            "G5/G6 pass but G10 fails: the space knows where edits land but its local "
            "axes are tangled. Spec 5.5 says expect walk trouble and diagnose before "
            "proceeding to M3."
        )
    if not g["G7"]["passed"] or not g["G8"]["passed"]:
        notes.append(
            "G7 or G8 failed: tune lambda_vic / lambda_edit before anything else "
            "(spec 5.5)."
        )
    if not g["G4"]["passed"]:
        notes.append(
            "G4 failed: the probe slot head is the only learned link in the walk's "
            "gradient path (spec 6.1); a walk built on this will not tune slots."
        )
    if g["G2"].get("frac_within_0.002") is not None and g["G2"]["frac_within_0.002"] < 0.5:
        notes.append(
            f"G2 passes at the spec's 1% tolerance but only "
            f"{g['G2']['frac_within_0.002']:.2f} of decodes land within 0.2% normalised. "
            "A near-oracle solution needs a centre frequency good to roughly that, so "
            "expect the reported (literal-execution) numbers to sit below what the walk "
            "achieves internally. E4 measures this directly."
        )
    return notes


def _render_md(report: dict) -> str:
    lines = [
        f"# M2 gate report -- `{report['checkpoint']}`",
        "",
        f"held-out programs: {report['n_heldout']}  |  "
        f"sigma_lat {report['sigma_lat']:.4f}  |  "
        f"median NN {report['median_nn']:.4f}  |  "
        f"median inter-program {report['median_inter']:.4f}",
        "",
        "| gate | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for key, g in report["gates"].items():
        if key == "G4":
            val = f"{g['value_clean']:.4f} clean / {g['value_noisy']:.4f} noisy"
            thr = f"{g['threshold_clean']} / {g['threshold_noisy']}"
        else:
            val = f"{g['value']:.4f}"
            thr = str(g["threshold"])
        lines.append(f"| {key} {g['name'].split(maxsplit=1)[1]} | {val} | {thr} | "
                     f"{'PASS' if g['passed'] else '**FAIL**'} |")
    lines.append("")
    for key, g in report["gates"].items():
        if g.get("detail"):
            lines.append(f"- **{key}**: {g['detail']}")
    if report["reading"]:
        lines += ["", "## how to read this (spec 5.5)", ""]
        lines += [f"- {n}" for n in report["reading"]]
    lines += ["", "## detail", "", "```json", json.dumps(report, indent=2, default=str), "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="M2 gate suite")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--corpus", type=Path, default=Path("runs/corpus"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--device")
    ap.add_argument("--out", type=Path, default=Path("runs/gates"))
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    report = run_all_gates(args.checkpoint, args.corpus, args.n, args.device)
    tag = args.tag or Path(args.checkpoint).parent.name
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"m2_{tag}.json").write_text(json.dumps(report, indent=2, default=str))
    (args.out / f"m2_{tag}.md").write_text(_render_md(report))
    print(_render_md(report).split("## detail")[0])
    if not report["all_passed"]:
        raise SystemExit("M2 gates FAILED -- diagnose or report and stop (spec 12)")


if __name__ == "__main__":
    main()
