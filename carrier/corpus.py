"""Program corpus and edit pairs (spec 5.1).

150k programs sampled uniformly over families, uniform in normalised slot space,
deduplicated at printed precision, split 140k / 5k / 5k. 450k edit triples
``(A, e, B)`` with A drawn only from the *train* split, so val and held-out
programs never appear in edit training.

One deviation, forced by the grammar (decision D10): ``gauss_smooth`` has a
single slot and therefore only about 14.6k distinct programs at ``%.4g``
precision, below the 18,750 uniform quota. Its quota is filled as far as it goes
and the deficit is redistributed over the other seven families, so the total
stays at 150k. The resulting histogram is reported rather than assumed uniform.

Arrays are written as ``.npy`` and read with ``mmap_mode='r'`` so training never
loads the whole corpus into RAM.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import AE, SALT_CORPUS, SALT_EDITS, AECfg
from .grammar import (
    EDIT_KINDS,
    FAMILIES,
    MAX_SLOTS,
    N_FAMILIES,
    Program,
    apply_edit,
    program_key,
    sample_edit,
    sample_program,
)
from .render import render
from .tokenizer import encode_bytes

__all__ = ["build_corpus", "load_corpus", "Corpus"]

DEFAULT_DIR = Path("runs/corpus")


@dataclass
class Corpus:
    """Memory-mapped view of a built corpus."""

    root: Path
    prog_bytes: np.ndarray  # uint8 [N, max_len]
    prog_len: np.ndarray  # int32 [N]
    prog_fid: np.ndarray  # uint8 [N]
    prog_slots_norm: np.ndarray  # float32 [N, MAX_SLOTS]
    prog_slots_mask: np.ndarray  # uint8  [N, MAX_SLOTS]
    train_idx: np.ndarray
    val_idx: np.ndarray
    heldout_idx: np.ndarray
    edit_a_idx: np.ndarray  # int32 [M] -- index into prog_* arrays
    edit_vec: np.ndarray  # float32 [M, 15]
    edit_kind: np.ndarray  # uint8 [M]
    edit_b_bytes: np.ndarray  # uint8 [M, max_len]
    edit_b_len: np.ndarray  # int32 [M]
    edit_b_fid: np.ndarray  # uint8 [M]
    edit_b_slots_norm: np.ndarray  # float32 [M, MAX_SLOTS]
    stats: dict

    @property
    def n_programs(self) -> int:
        return int(self.prog_len.shape[0])

    @property
    def n_edits(self) -> int:
        return int(self.edit_a_idx.shape[0])

    def program(self, i: int) -> Program:
        fid = int(self.prog_fid[i])
        n = FAMILIES[fid].n_slots
        from .grammar import denormalize_slots

        return Program(fid, denormalize_slots(fid, self.prog_slots_norm[i, :n]))

    def source(self, i: int) -> str:
        return bytes(self.prog_bytes[i, : self.prog_len[i]]).decode("utf-8")


def _family_quotas(total: int, capacity: dict[int, int]) -> dict[int, int]:
    """Uniform quotas, with any family's shortfall spread over the rest."""
    quotas = {fam.fid: total // N_FAMILIES for fam in FAMILIES}
    quotas[FAMILIES[0].fid] += total - sum(quotas.values())
    while True:
        deficit = 0
        flexible = []
        for fid, q in quotas.items():
            cap = capacity.get(fid)
            if cap is not None and q > cap:
                deficit += q - cap
                quotas[fid] = cap
            elif cap is None or q < cap:
                flexible.append(fid)
        if deficit == 0 or not flexible:
            return quotas
        share, extra = divmod(deficit, len(flexible))
        for j, fid in enumerate(flexible):
            quotas[fid] += share + (1 if j < extra else 0)


def _sample_family_programs(
    fid: int, quota: int, rng: np.random.Generator, patience: int = 400
) -> list[Program]:
    """Unique programs of one family, stopping when the family is exhausted."""
    seen: set = set()
    out: list[Program] = []
    misses = 0
    while len(out) < quota and misses < patience:
        prog = sample_program(rng, fid)
        key = program_key(prog)
        if key in seen:
            misses += 1
            continue
        misses = 0
        seen.add(key)
        out.append(prog)
    return out


def build_corpus(
    out_dir: Path = DEFAULT_DIR,
    cfg: AECfg = AE,
    scale: float = 1.0,
    verbose: bool = True,
) -> Corpus:
    """Build and write the corpus. ``scale`` shrinks everything for smoke runs."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_programs = max(N_FAMILIES * 4, int(cfg.n_programs * scale))
    n_edits = max(64, int(cfg.n_edits * scale))
    split = tuple(max(1, int(s * scale)) for s in cfg.split)

    # ---- programs -------------------------------------------------------
    rng = np.random.default_rng([SALT_CORPUS, 0])
    # measure each family's capacity at printed precision, then set quotas
    capacity: dict[int, int] = {}
    probe_rng = np.random.default_rng([SALT_CORPUS, 1])
    per_family_target = n_programs // N_FAMILIES
    for fam in FAMILIES:
        got = _sample_family_programs(fam.fid, per_family_target + 1, probe_rng)
        if len(got) <= per_family_target:
            capacity[fam.fid] = len(got)
    quotas = _family_quotas(n_programs, capacity)

    programs: list[Program] = []
    for fam in FAMILIES:
        got = _sample_family_programs(fam.fid, quotas[fam.fid], rng)
        programs.extend(got)
        if verbose:
            print(f"  {fam.name:13s} quota {quotas[fam.fid]:6d} -> {len(got):6d} unique")
    rng.shuffle(programs)
    if verbose:
        print(f"  {len(programs)} programs in {time.time() - t0:.1f}s")

    n = len(programs)
    prog_bytes = np.zeros((n, cfg.max_len), dtype=np.uint8)
    prog_len = np.zeros(n, dtype=np.int32)
    prog_fid = np.zeros(n, dtype=np.uint8)
    prog_slots_norm = np.zeros((n, MAX_SLOTS), dtype=np.float32)
    prog_slots_mask = np.zeros((n, MAX_SLOTS), dtype=np.uint8)
    max_seen = 0
    for i, prog in enumerate(programs):
        src = render(prog)
        byts, length = encode_bytes(src, cfg)  # raises if it exceeds max_len - 1
        prog_bytes[i] = byts
        prog_len[i] = length
        prog_fid[i] = prog.fid
        prog_slots_norm[i] = prog.padded_norm()
        prog_slots_mask[i] = prog.slot_mask()
        max_seen = max(max_seen, length)

    # ---- split ----------------------------------------------------------
    n_train, n_val, n_held = split
    total_needed = n_train + n_val + n_held
    if total_needed > n:
        # keep the requested proportions when the corpus came out smaller
        frac = np.array(split, dtype=float) / sum(split)
        n_train, n_val = int(frac[0] * n), int(frac[1] * n)
        n_held = n - n_train - n_val
    perm = np.random.default_rng([SALT_CORPUS, 2]).permutation(n)
    train_idx = np.sort(perm[:n_train]).astype(np.int32)
    val_idx = np.sort(perm[n_train : n_train + n_val]).astype(np.int32)
    heldout_idx = np.sort(perm[n_train + n_val : n_train + n_val + n_held]).astype(np.int32)

    # ---- edit pairs -----------------------------------------------------
    t1 = time.time()
    erng = np.random.default_rng([SALT_EDITS, 0])
    edit_a_idx = erng.integers(0, len(train_idx), n_edits).astype(np.int32)
    edit_a_idx = train_idx[edit_a_idx]
    edit_vec = np.zeros((n_edits, cfg.edit_dim), dtype=np.float32)
    edit_kind = np.zeros(n_edits, dtype=np.uint8)
    edit_b_bytes = np.zeros((n_edits, cfg.max_len), dtype=np.uint8)
    edit_b_len = np.zeros(n_edits, dtype=np.int32)
    edit_b_fid = np.zeros(n_edits, dtype=np.uint8)
    edit_b_slots_norm = np.zeros((n_edits, MAX_SLOTS), dtype=np.float32)
    kind_counts = dict.fromkeys(EDIT_KINDS, 0)
    for j in range(n_edits):
        a = programs[int(edit_a_idx[j])]
        edit = sample_edit(erng, a)
        b = apply_edit(a, edit)
        byts, length = encode_bytes(render(b), cfg)
        edit_vec[j] = edit.to_vector()
        edit_kind[j] = EDIT_KINDS.index(edit.kind)
        edit_b_bytes[j] = byts
        edit_b_len[j] = length
        edit_b_fid[j] = b.fid
        edit_b_slots_norm[j] = b.padded_norm()
        kind_counts[edit.kind] += 1
    if verbose:
        print(f"  {n_edits} edit pairs in {time.time() - t1:.1f}s")

    # ---- write ----------------------------------------------------------
    arrays = {
        "prog_bytes": prog_bytes,
        "prog_len": prog_len,
        "prog_fid": prog_fid,
        "prog_slots_norm": prog_slots_norm,
        "prog_slots_mask": prog_slots_mask,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "heldout_idx": heldout_idx,
        "edit_a_idx": edit_a_idx,
        "edit_vec": edit_vec,
        "edit_kind": edit_kind,
        "edit_b_bytes": edit_b_bytes,
        "edit_b_len": edit_b_len,
        "edit_b_fid": edit_b_fid,
        "edit_b_slots_norm": edit_b_slots_norm,
    }
    for name, arr in arrays.items():
        np.save(out_dir / f"{name}.npy", arr)

    fam_hist = {FAMILIES[f].name: int((prog_fid == f).sum()) for f in range(N_FAMILIES)}
    stats = {
        "n_programs": n,
        "n_edits": n_edits,
        "split": {"train": len(train_idx), "val": len(val_idx), "heldout": len(heldout_idx)},
        "family_histogram": fam_hist,
        "family_capacity_limited": {FAMILIES[f].name: c for f, c in capacity.items()},
        "edit_kind_counts": kind_counts,
        "edit_kind_fractions": {k: v / n_edits for k, v in kind_counts.items()},
        "max_source_bytes": int(max_seen),
        "max_len": cfg.max_len,
        "source_bytes_mean": float(prog_len.mean()),
        "build_seconds": time.time() - t0,
        "scale": scale,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    if verbose:
        print(f"  wrote {out_dir}  ({stats['build_seconds']:.1f}s total)")
    return load_corpus(out_dir)


def load_corpus(root: Path = DEFAULT_DIR) -> Corpus:
    root = Path(root)

    def m(name):
        return np.load(root / f"{name}.npy", mmap_mode="r")

    return Corpus(
        root=root,
        prog_bytes=m("prog_bytes"),
        prog_len=m("prog_len"),
        prog_fid=m("prog_fid"),
        prog_slots_norm=m("prog_slots_norm"),
        prog_slots_mask=m("prog_slots_mask"),
        train_idx=np.load(root / "train_idx.npy"),
        val_idx=np.load(root / "val_idx.npy"),
        heldout_idx=np.load(root / "heldout_idx.npy"),
        edit_a_idx=np.load(root / "edit_a_idx.npy"),
        edit_vec=m("edit_vec"),
        edit_kind=np.load(root / "edit_kind.npy"),
        edit_b_bytes=m("edit_b_bytes"),
        edit_b_len=m("edit_b_len"),
        edit_b_fid=np.load(root / "edit_b_fid.npy"),
        edit_b_slots_norm=m("edit_b_slots_norm"),
        stats=json.loads((root / "stats.json").read_text()),
    )


def plot_corpus_stats(corpus: Corpus, path: Path) -> Path:
    """Artifact for gate M1-G3: family and slot histograms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    ax = axes[0, 0]
    names = [f.name for f in FAMILIES]
    counts = [int((np.asarray(corpus.prog_fid) == f.fid).sum()) for f in FAMILIES]
    ax.barh(names, counts, color="tab:blue")
    ax.axvline(corpus.n_programs / N_FAMILIES, color="k", ls="--", lw=1, label="uniform")
    ax.set_xlabel("programs")
    ax.set_title("family histogram")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    norms = np.asarray(corpus.prog_slots_norm)
    mask = np.asarray(corpus.prog_slots_mask).astype(bool)
    for k in range(MAX_SLOTS):
        vals = norms[mask[:, k], k]
        ax.hist(vals, bins=50, histtype="step", label=f"slot {k} (n={len(vals)})")
    ax.set_xlabel("normalised slot value")
    ax.set_title("slot histograms (should be flat)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.hist(np.asarray(corpus.prog_len), bins=60, color="tab:green")
    ax.axvline(corpus.stats["max_len"] - 1, color="r", ls="--", lw=1, label="max_len - 1")
    ax.set_xlabel("rendered source bytes")
    ax.set_title("source length")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    kinds = list(EDIT_KINDS)
    kc = [corpus.stats["edit_kind_counts"][k] for k in kinds]
    ax.bar(kinds, kc, color="tab:orange")
    for want, k, c in zip(AE.edit_mix, kinds, kc):
        ax.axhline(want * corpus.n_edits, color="k", ls="--", lw=0.8)
    ax.set_title(f"edit kinds (target {AE.edit_mix})")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="corpus generation")
    ap.add_argument("--smoke", action="store_true", help="1% scale")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--fig", type=Path, default=Path("runs/figures/m1_corpus.png"))
    args = ap.parse_args()
    scale = 0.01 if args.smoke else args.scale
    out = Path(str(args.out) + "_smoke") if args.smoke else args.out
    corpus = build_corpus(out, scale=scale)
    print(json.dumps(corpus.stats, indent=2))
    print(f"figure -> {plot_corpus_stats(corpus, args.fig)}")


if __name__ == "__main__":
    main()
