"""M3 gate suite (spec 9): walk machinery.

    M3-G1  single-node sanity: on 20 synthetic "easy" episodes (carrier removed,
           signal + noise only) a one-node walk from neutral init reaches
           gap <= 3 dB on >= 80%. Tests the z -> slots -> execution path in
           isolation.
    M3-G2  B4 (families fixed) on 20 walk-dev episodes: median gap <= 3 dB.
           **If this fails, stop**: the latent slot-tuning path is broken and
           composition cannot be tested (falsification #2).
    M3-G3  walk determinism: same seed -> identical WalkRecord.

Also produces the M3 artifact: five fully-plotted walk traces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import EXP, WALK
from .episode_loop import B4_FAMILIES, easy_episode, load_episodes_and_oracle, run_walks
from .grammar import FAMILIES
from .oracle import oracle_cap
from .walk import WalkProtocol, record_to_json

__all__ = ["gate_g1", "gate_g2", "gate_g3", "plot_traces"]


def gate_g1(bundle, n: int | None = None, proto_kw: dict | None = None) -> dict:
    """Single-node walk on carrier-free episodes."""
    n = n or EXP.g3_easy_episodes
    episodes, _ = load_episodes_and_oracle("walk-dev", limit=n)
    easy = [easy_episode(e) for e in episodes]
    oracle = np.array([oracle_cap(e) for e in easy])
    proto = WalkProtocol(n_nodes=1, **(proto_kw or {}))
    rows = run_walks(
        bundle, easy, oracle, proto, tag="m3g1", progress=False,
        batch_size=n, out_jsonl=Path("runs/walks/m3g1.jsonl"),
    )
    gaps = np.array([r["best_gap_db"] for r in rows], dtype=float)
    ok = np.isfinite(gaps) & (gaps <= WALK.gap_ok_db)
    frac = float(ok.mean())
    return {
        "name": "M3-G1 single-node sanity on easy episodes",
        "value": frac,
        "threshold": EXP.g3_easy_frac,
        "passed": bool(frac >= EXP.g3_easy_frac),
        "median_gap_db": float(np.nanmedian(gaps)),
        "n": len(rows),
        "detail": f"{int(ok.sum())}/{len(rows)} within {WALK.gap_ok_db} dB; "
        f"median gap {float(np.nanmedian(gaps)):.2f} dB; "
        f"raw input SI-SNR median {float(np.median([e.raw_si_snr_db for e in easy])):.2f} dB",
        "labels": dict(
            sorted(
                {label: sum(1 for r in rows if r["label"] == label) for label in
                 {r["label"] for r in rows}}.items()
            )
        ),
    }


def gate_g2(bundle, n: int | None = None, proto_kw: dict | None = None) -> dict:
    """B4: routing given, slots walked through the latents."""
    n = n or EXP.g4_n_episodes
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=n)
    proto = WalkProtocol(fixed_families=B4_FAMILIES, **(proto_kw or {}))
    rows = run_walks(
        bundle, episodes, oracle, proto, tag="m3g2", progress=False,
        batch_size=n, out_jsonl=Path("runs/walks/m3g2.jsonl"),
    )
    gaps = np.array([r["best_gap_db"] for r in rows], dtype=float)
    med = float(np.nanmedian(gaps))
    return {
        "name": "M3-G2 B4 fixed-family walk",
        "value": med,
        "threshold": EXP.g3_b4_median_gap_db,
        "passed": bool(med <= EXP.g3_b4_median_gap_db),
        "fixed_families": [FAMILIES[f].name for f in B4_FAMILIES],
        "n": len(rows),
        "p90_gap_db": float(np.nanpercentile(gaps, 90)),
        "frac_within_3db": float(np.mean(gaps[np.isfinite(gaps)] <= 3.0)),
        "detail": "if this fails, the latent slot-tuning path is broken and "
        "composition cannot be tested (spec 8, falsification #2)",
    }


def gate_g3(bundle, n: int = 4) -> dict:
    """Same seed, same batch configuration -> identical record."""
    episodes, oracle = load_episodes_and_oracle("walk-dev", limit=n)
    proto = WalkProtocol(steps=60, warmup_steps=20, verify_every=20, cosine_decay_from=40)
    a = run_walks(bundle, episodes, oracle, proto, tag="det_a", progress=False, batch_size=n)
    b = run_walks(bundle, episodes, oracle, proto, tag="det_b", progress=False, batch_size=n)

    def strip(rows):
        out = []
        for row in rows:
            row = dict(row)
            row.pop("wall_time_s", None)
            row.pop("tag", None)
            out.append(row)
        return out

    identical = strip(a) == strip(b)
    # batch-composition invariance is measured, not asserted (decision D6)
    single = run_walks(
        bundle, episodes[:1], oracle[:1], proto, tag="det_c", progress=False, batch_size=1
    )
    drift = abs(single[0]["best_si_snr_db"] - a[0]["best_si_snr_db"])
    return {
        "name": "M3-G3 walk determinism",
        "value": float(identical),
        "threshold": 1.0,
        "passed": bool(identical),
        "batch_composition_si_snr_drift_db": float(drift),
        "detail": "same seed and batch configuration must give bit-identical records; "
        "invariance to batch *composition* is reported as a tolerance because batched "
        "cuFFT need not be bit-identical to the single-row case (decision D6)",
    }


def plot_traces(jsonl: Path, out_path: Path, n: int = 5) -> Path:
    """The M3 artifact: loss, families, slots and gradient norms against step."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in Path(jsonl).read_text().splitlines()]
    rows = rows[:n]
    fig, axes = plt.subplots(len(rows), 4, figsize=(18, 3.0 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        tr = row["trace"]
        steps = tr["step"]
        n_nodes = row["n_nodes"]

        ax = axes[r][0]
        ax.plot(steps, tr["loss"], lw=1, color="k")
        ax.set_ylabel(f"ep {row['episode_seed']}\n-SI-SNR (dB)")
        ax.axhline(-row["oracle_db"], color="tab:green", ls="--", lw=1, label="oracle")
        for v in row["verifications"]:
            if v["valid"]:
                ax.plot(v["step"], -v["si_snr_db"], "o", ms=4, color="tab:red")
        if r == 0:
            ax.set_title("loss (dots: literal-execution verifications)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

        ax = axes[r][1]
        fams = np.array(tr["families"])
        for node in range(n_nodes):
            ax.step(
                steps, fams[:, node] + 0.08 * node, where="post",
                lw=2.4 - 1.2 * node, ls=["-", "--", ":"][node % 3],
                label=f"node {node + 1}",
            )
        ax.set_yticks(range(len(FAMILIES)))
        ax.set_yticklabels([f.name for f in FAMILIES], fontsize=6)
        if row["trace"]["tau"][0] is not None:
            last = max((i for i, t in enumerate(tr["tau"]) if t is not None), default=0)
            ax.axvline(steps[last], color="0.5", ls=":", lw=1)
        if r == 0:
            ax.set_title("family argmax (dotted: warmup ends)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

        ax = axes[r][2]
        slots = np.array(tr["slots"])
        for node in range(n_nodes):
            for j in range(slots.shape[2]):
                ax.plot(
                    steps, slots[:, node, j], lw=2.2 - 1.1 * node,
                    ls=["-", "--", ":"][node % 3], label=f"n{node + 1}s{j}",
                )
        ax.set_yscale("symlog")
        if r == 0:
            ax.set_title("denormalised slots (physical)")
        ax.legend(fontsize=6, ncol=2)
        ax.grid(alpha=0.3)

        ax = axes[r][3]
        gn = np.array(tr["grad_norm"])
        # node curves can coincide exactly (see D15), so vary width and dash
        for node in range(n_nodes):
            ax.plot(
                steps, gn[:, node], lw=2.4 - 1.2 * node,
                ls=["-", "--", ":"][node % 3], alpha=0.85,
                label=f"|dL/dz{node + 1}|",
            )
        ax.set_yscale("log")
        ax2 = ax.twinx()
        ax2.plot(steps, tr["z_drift"], color="tab:purple", lw=1, ls="--")
        ax2.set_ylabel("||z - z_init||", color="tab:purple", fontsize=7)
        if r == 0:
            ax.set_title("gradient norms (node 1's arrives across the seam)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        axes[r][3].set_xlabel("walk step")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _render_md(report: dict) -> str:
    lines = [
        "# M3 gate report",
        "",
        f"checkpoint: `{report['checkpoint']}`",
        "",
        "| gate | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for key in ("G1", "G2", "G3"):
        g = report["gates"][key]
        lines.append(
            f"| {g['name']} | {g['value']:.4f} | {g['threshold']} | "
            f"{'PASS' if g['passed'] else '**FAIL**'} |"
        )
    lines.append("")
    for key in ("G1", "G2", "G3"):
        g = report["gates"][key]
        if g.get("detail"):
            lines.append(f"- **{key}**: {g['detail']}")
    lines += ["", "## detail", "", "```json", json.dumps(report, indent=2, default=str), "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="M3 gates")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--out", type=Path, default=Path("runs/gates"))
    args = ap.parse_args()

    from .train_ae import load_bundle

    bundle = load_bundle(args.checkpoint, args.device or "cuda")
    kw = {"steps": 60, "warmup_steps": 20, "verify_every": 20, "cosine_decay_from": 40} if args.smoke else {}
    n = 4 if args.smoke else None

    report = {
        "checkpoint": str(args.checkpoint),
        "smoke": args.smoke,
        "gates": {
            "G1": gate_g1(bundle, n, kw),
            "G2": gate_g2(bundle, n, kw),
            "G3": gate_g3(bundle),
        },
    }
    report["all_passed"] = all(g["passed"] for g in report["gates"].values())
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    (args.out / f"m3{suffix}.json").write_text(json.dumps(report, indent=2, default=str))
    (args.out / f"m3{suffix}.md").write_text(_render_md(report))
    print(_render_md(report).split("## detail")[0])
    fig = plot_traces(Path("runs/walks/m3g2.jsonl"), Path(f"runs/figures/m3_traces{suffix}.png"))
    print(f"figure -> {fig}")
    if not report["all_passed"]:
        raise SystemExit("M3 gates FAILED -- stop and diagnose (spec 12)")


if __name__ == "__main__":
    main()
