"""M1 gate suite (spec 9): grammar, rendering, executors, corpus.

    M1-G1  render/parse round-trip exact on 10k programs
    M1-G2  executor parity < 1e-6 relative on 1k (program, signal) pairs;
           finite-difference slot-gradient check, relative error < 1e-3
    M1-G3  no rendered program exceeds max_len; corpus histograms (artifact)
    M1-G4  attenuation-budget arithmetic: the best single program must fall far
           short of the oracle while the best two-program cascade must nearly
           reach it. Thresholds tightened per decision D2 -- the spec's own
           version (cascade within 6 dB) is too loose to protect E1's 3 dB
           headline gate, which is how the -25 dB FLOOR miscalibration survived
           to be found by measurement.

Writes ``runs/gates/m1.json`` + ``m1.md``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .config import AE, EXP, GRAMMAR, SIGNAL
from .exec_diff import denorm_torch, response_diff, rfftfreq, run_diff
from .exec_literal import LiteralExecError, run_literal
from .grammar import FAMILIES, MAX_SLOTS, sample_program
from .metrics import si_snr_torch
from .render import is_canonical, max_rendered_length, parse, render
from .tokenizer import decode, encode

__all__ = ["gate_g1", "gate_g2_parity", "gate_g2_finite_diff", "gate_g3", "gate_g4"]


# --------------------------------------------------------------------------
# M1-G1  render / parse round-trip
# --------------------------------------------------------------------------


def gate_g1(n: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    exact = canonical = tok = 0
    failures = []
    for _ in range(n):
        prog = sample_program(rng)
        src = render(prog)
        try:
            back = parse(src)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{prog.describe()}: {exc}")
            continue
        if back == prog:
            exact += 1
        elif len(failures) < 5:
            failures.append(f"{prog.describe()} -> {back.describe()}")
        canonical += int(is_canonical(src))
        tok += int(decode(encode(src)) == src)
    return {
        "name": "M1-G1 render/parse round-trip",
        "n": n,
        "exact_fraction": exact / n,
        "canonical_fraction": canonical / n,
        "tokenizer_roundtrip_fraction": tok / n,
        "passed": exact == n and canonical == n and tok == n,
        "threshold": 1.0,
        "failures": failures[:5],
    }


# --------------------------------------------------------------------------
# M1-G2  executor parity and gradient correctness
# --------------------------------------------------------------------------


def gate_g2_parity(n: int = 1_000, seed: int = 0) -> dict:
    """Literal vs differentiable on the *same* closed form (hard clamps).

    The soft clamps of spec 4.3 are a deliberate, separately-measured deviation;
    comparing against them here would confuse a formula error with the clamp
    softness, so parity is tested at ``soft=False`` and the soft-vs-hard
    discrepancy is reported next to it (decision D7).
    """
    rng = np.random.default_rng(seed)
    f = rfftfreq()
    worst = 0.0
    worst_family = ""
    per_family: dict[str, float] = {}
    for i in range(n):
        prog = sample_program(rng)
        # a mix of signal-like and noise-like inputs
        if i % 2 == 0:
            x_np = rng.normal(size=SIGNAL.n)
        else:
            t = np.arange(SIGNAL.n) / SIGNAL.fs
            x_np = 7.0 * np.sin(2 * np.pi * rng.uniform(1, 4) * t) + rng.normal(0, 0.1, SIGNAL.n)
        y_lit = run_literal(render(prog), x_np)
        slots = torch.as_tensor([prog.slots], dtype=torch.float64)
        y_diff = run_diff(prog.fid, slots, torch.as_tensor(x_np).unsqueeze(0), soft=False)
        rel = float(
            np.max(np.abs(y_lit - y_diff[0].numpy())) / max(np.max(np.abs(y_lit)), 1e-300)
        )
        per_family[prog.name] = max(per_family.get(prog.name, 0.0), rel)
        if rel > worst:
            worst, worst_family = rel, prog.describe()

    # soft-vs-hard clamp discrepancy, reported not gated
    soft_gap: dict[str, float] = {}
    for fam in FAMILIES:
        gaps = []
        for _ in range(50):
            prog = sample_program(rng, fam.fid)
            slots = torch.as_tensor([prog.slots], dtype=torch.float64)
            gh = response_diff(fam.fid, slots, f, soft=False)
            gs = response_diff(fam.fid, slots, f, soft=True)
            gaps.append(float((gs - gh).abs().max()))
        soft_gap[fam.name] = max(gaps)

    return {
        "name": "M1-G2a executor parity (hard clamps)",
        "n": n,
        "max_relative_error": worst,
        "threshold": 1e-6,
        "passed": worst < 1e-6,
        "worst_case": worst_family,
        "per_family_max": per_family,
        "soft_vs_hard_clamp_max_abs_G": soft_gap,
        "soft_beta": GRAMMAR.soft_beta,
        "note": (
            "log(2)/beta = %.2e bounds the soft-clamp gain error at the floor; "
            "comb_notch is larger because its harmonic count is also softened "
            "(D4)." % (np.log(2) / GRAMMAR.soft_beta)
        ),
    }


def gate_g2_finite_diff(n: int = 200, seed: int = 0, eps: float = 1e-5) -> dict:
    """Central differences vs autograd for ``dL/dslots`` in normalised space.

    ``L = -SI-SNR`` of a two-node cascade on a synthetic episode, which is the
    actual loss the walk descends. The finite difference is taken on the same
    soft-clamped forward pass, so this isolates the *gradient*; the forward pass
    itself is pinned to the literal executor by M1-G2a above.

    Cases whose gradient norm is numerically negligible are excluded and counted:
    a relative error is meaningless there, and a program whose response does not
    touch the signal band legitimately has no gradient.
    """
    from .signals import make_episode

    rng = np.random.default_rng(seed)
    ep = make_episode(0)
    x = torch.as_tensor(ep.x, dtype=torch.float64).unsqueeze(0)
    s = torch.as_tensor(ep.s, dtype=torch.float64).unsqueeze(0)

    def loss_of(norm: torch.Tensor, fids) -> torch.Tensor:
        y = x
        for node, fid in enumerate(fids):
            k = FAMILIES[fid].n_slots
            y = run_diff(fid, denorm_torch(fid, norm[:, node, :k]), y, soft=True)
        return -si_snr_torch(y, s)[0]

    rel_errors, skipped = [], 0
    for _ in range(n):
        fids = (int(rng.integers(len(FAMILIES))), int(rng.integers(len(FAMILIES))))
        norm = torch.as_tensor(
            rng.uniform(0.05, 0.95, (1, 2, MAX_SLOTS)), dtype=torch.float64
        )
        p = norm.clone().requires_grad_(True)
        loss_of(p, fids).backward()
        analytic = p.grad[0].clone()

        numeric = torch.zeros_like(analytic)
        for node, fid in enumerate(fids):
            for j in range(FAMILIES[fid].n_slots):
                plus, minus = norm.clone(), norm.clone()
                plus[0, node, j] += eps
                minus[0, node, j] -= eps
                with torch.no_grad():
                    numeric[node, j] = (loss_of(plus, fids) - loss_of(minus, fids)) / (2 * eps)

        mask = torch.zeros_like(analytic, dtype=torch.bool)
        for node, fid in enumerate(fids):
            mask[node, : FAMILIES[fid].n_slots] = True
        a, b = analytic[mask], numeric[mask]
        if b.norm() < 1e-6:
            skipped += 1
            continue
        rel_errors.append(float((a - b).norm() / b.norm()))

    rel = np.array(rel_errors) if rel_errors else np.array([np.inf])
    return {
        "name": "M1-G2b finite-difference slot gradient",
        "n": n,
        "n_scored": len(rel_errors),
        "n_skipped_flat_gradient": skipped,
        "median_relative_error": float(np.median(rel)),
        "p95_relative_error": float(np.percentile(rel, 95)),
        "max_relative_error": float(rel.max()),
        "threshold": 1e-3,
        "passed": bool(np.percentile(rel, 95) < 1e-3),
        "fd_epsilon_normalised": eps,
    }


# --------------------------------------------------------------------------
# M1-G3  lengths and corpus histograms
# --------------------------------------------------------------------------


def gate_g3(corpus_dir: Path = Path("runs/corpus")) -> dict:
    worst_len, worst_family = max_rendered_length()
    out = {
        "name": "M1-G3 source length and corpus histograms",
        "worst_case_rendered_bytes": worst_len,
        "worst_case_family": worst_family,
        "max_len": AE.max_len,
        "threshold": AE.max_len - 1,
        "passed": worst_len <= AE.max_len - 1,
    }
    stats_path = Path(corpus_dir) / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        hist = stats["family_histogram"]
        counts = np.array(list(hist.values()), dtype=float)
        out.update(
            {
                "corpus_n_programs": stats["n_programs"],
                "corpus_n_edits": stats["n_edits"],
                "family_histogram": hist,
                "family_max_over_min": float(counts.max() / counts.min()),
                "family_capacity_limited": stats["family_capacity_limited"],
                "edit_kind_fractions": stats["edit_kind_fractions"],
                "corpus_max_source_bytes": stats["max_source_bytes"],
            }
        )
        out["passed"] = bool(
            out["passed"] and stats["max_source_bytes"] <= AE.max_len - 1
        )
    else:
        out["corpus"] = "not built"
    return out


# --------------------------------------------------------------------------
# M1-G4  attenuation budget
# --------------------------------------------------------------------------


def gate_g4(n_episodes: int | None = None, device: str = "cpu", verbose: bool = True) -> dict:
    from .baselines import single_and_cascade_ceiling
    from .signals import make_episode

    n_episodes = n_episodes or EXP.g4_n_episodes
    episodes = [make_episode(s) for s in range(n_episodes)]
    res = single_and_cascade_ceiling(episodes, device=device, verbose=verbose)
    g1, g2 = res["gap_single_db"], res["gap_cascade_db"]

    single_ok = float(np.median(g1)) >= EXP.g4_single_min_gap_db
    cascade_ok = (
        float(np.median(g2)) <= EXP.g4_cascade_max_median_gap_db
        and float(np.percentile(g2, 90)) <= EXP.g4_cascade_max_p90_gap_db
    )
    from collections import Counter

    return {
        "name": "M1-G4 attenuation budget",
        "n_episodes": n_episodes,
        "floor": GRAMMAR.floor,
        "floor_db": GRAMMAR.floor_db,
        "passed": bool(single_ok and cascade_ok),
        "single_gap_db": {
            "median": float(np.median(g1)),
            "p10": float(np.percentile(g1, 10)),
            "min": float(g1.min()),
            "threshold_median_min": EXP.g4_single_min_gap_db,
            "passed": bool(single_ok),
        },
        "cascade_gap_db": {
            "median": float(np.median(g2)),
            "p90": float(np.percentile(g2, 90)),
            "max": float(g2.max()),
            "threshold_median_max": EXP.g4_cascade_max_median_gap_db,
            "threshold_p90_max": EXP.g4_cascade_max_p90_gap_db,
            "passed": bool(cascade_ok),
        },
        "composition_margin_db": float(np.median(g1) - np.median(g2)),
        "best_single_families": {
            "+".join(k): v for k, v in Counter(res["single"]["winner_names"]).most_common()
        },
        "best_cascade_pairs": {
            "+".join(k): v for k, v in Counter(res["cascade"]["winner_names"]).most_common(10)
        },
        "cascade_compute": res["cascade"]["compute"],
    }


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def _render_md(report: dict) -> str:
    lines = [
        "# M1 gate report",
        "",
        f"FLOOR = {GRAMMAR.floor} ({GRAMMAR.floor_db:.1f} dB), "
        f"CEIL = {GRAMMAR.ceil}, soft beta = {GRAMMAR.soft_beta}",
        f"max_len = {AE.max_len}",
        "",
        "| gate | key value | threshold | pass |",
        "|---|---|---|---|",
    ]
    rows = [
        ("M1-G1 round-trip", f"{report['g1']['exact_fraction']:.4f} exact", "1.0", report["g1"]["passed"]),
        ("M1-G2a parity", f"{report['g2a']['max_relative_error']:.2e} rel", "1e-6", report["g2a"]["passed"]),
        ("M1-G2b finite diff", f"{report['g2b']['p95_relative_error']:.2e} p95 rel", "1e-3", report["g2b"]["passed"]),
        ("M1-G3 length/corpus", f"{report['g3']['worst_case_rendered_bytes']} bytes worst case", f"<= {report['g3']['threshold']}", report["g3"]["passed"]),
    ]
    if "g4" in report:
        g4 = report["g4"]
        rows += [
            ("M1-G4 single-node gap", f"{g4['single_gap_db']['median']:.2f} dB median", f">= {g4['single_gap_db']['threshold_median_min']}", g4["single_gap_db"]["passed"]),
            ("M1-G4 cascade gap", f"{g4['cascade_gap_db']['median']:.2f} med / {g4['cascade_gap_db']['p90']:.2f} p90", f"<= {g4['cascade_gap_db']['threshold_median_max']} / {g4['cascade_gap_db']['threshold_p90_max']}", g4["cascade_gap_db"]["passed"]),
        ]
    for name, val, thr, ok in rows:
        lines.append(f"| {name} | {val} | {thr} | {'PASS' if ok else '**FAIL**'} |")
    lines += ["", "## detail", "", "```json", json.dumps(report, indent=2, default=str), "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 gates")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-g4", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/gates"))
    args = ap.parse_args()

    n1 = 500 if args.smoke else 10_000
    n2 = 100 if args.smoke else 1_000
    n2b = 40 if args.smoke else 200
    corpus = Path("runs/corpus_smoke") if args.smoke else Path("runs/corpus")

    report = {
        "milestone": "M1",
        "g1": gate_g1(n1),
        "g2a": gate_g2_parity(n2),
        "g2b": gate_g2_finite_diff(n2b),
        "g3": gate_g3(corpus),
    }
    if not args.skip_g4:
        report["g4"] = gate_g4(
            n_episodes=4 if args.smoke else None, device=args.device, verbose=not args.smoke
        )
    report["all_passed"] = all(
        report[k]["passed"] for k in ("g1", "g2a", "g2b", "g3") + (("g4",) if "g4" in report else ())
    )

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    (args.out / f"m1{suffix}.json").write_text(json.dumps(report, indent=2, default=str))
    (args.out / f"m1{suffix}.md").write_text(_render_md(report))
    print(_render_md(report).split("## detail")[0])
    if not report["all_passed"]:
        raise SystemExit("M1 gates FAILED -- stop and diagnose (spec 12: gates are stop signs)")


if __name__ == "__main__":
    main()
