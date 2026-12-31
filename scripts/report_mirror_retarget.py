"""Verify every retargeted latent and score ordinary greedy readout on walk-dev."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from carrier.config import SIGNAL
from carrier.grammar import Program
from carrier.render import parse, render
from scripts.mirror_pairs import DATA, episode_data
from scripts.mirror_prefix import CENTERS, STOP, WEIGHTS, fingerprint, load_frozen, request
from scripts.mirror_readout import greedy, literal_source, margin_at, text_of
from scripts import mirror_retarget
from scripts.mirror_retarget import CALLS, DONOR, PHASES, donor, goal, nearest
from scripts.mirror_sharpen import SCALE
from scripts.repeated_source import impulse_responses, rank_programs, uphill_bin
from scripts.report_mirror_prefix import literal_value, unique_sources, verify_table
from scripts.report_mirror_widths import write_csv

STAGES = (*PHASES, "sharp")
ARCHIVE = mirror_retarget.DEFAULT / "retarget.npz"
GRID = DATA / "retarget.csv"
SCORES = DATA / "retarget_scores.csv"


def build(folder, decoder):
    z0, _ = donor()
    signature = hashlib.sha256(Path(mirror_retarget.__file__).read_bytes() + fingerprint().encode()
                               + z0.numpy().tobytes()).hexdigest()
    attempts = []
    for phase in STAGES:
        for path in sorted((folder / phase).glob("???.json")):
            row = json.loads(path.read_text())
            if (row["signature"], row["m"], row["phase"]) != (signature, int(path.stem), phase):
                raise ValueError("stale retargeting result")
            attempts.append(row)
    data = {key: np.array([r[key] for r in attempts])
            for key in ("phase", "m", "origin", "margin", "start_margin", "best_at", "calls", "cpu")}
    data["z"] = np.array([r["z"] for r in attempts], dtype=np.float32)
    data["ids"] = greedy(decoder, data["z"])
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARCHIVE, **data)


def load_attempts(path=ARCHIVE):
    if not path.is_file():
        raise FileNotFoundError("Run scripts.mirror_retarget, scripts.mirror_sharpen and "
                                "scripts.report_mirror_retarget --runs runs/mirror/retarget first")
    with np.load(path, allow_pickle=False) as f:
        return {name: f[name] for name in f}


def lineage(data):
    """Validate the stage, parent and best result. Resolve local vectors when present."""
    z0, src = donor()
    best = {}
    i = 0
    origins, panels = [], {}
    for phase in STAGES:
        if phase == "sharp":
            # This comparison and the continuation have identical parents.
            best = panels["donor"].copy()
        completed = {m: k for m, k in best.items() if data["margin"][k] >= STOP}
        for m in CENTERS:
            if m in completed:
                continue
            origin = DONOR if phase == "donor" else m
            if phase == "neighbor":
                origin = nearest(m, completed, src)
            if (data["phase"][i], data["m"][i], data["origin"][i]) != (phase, m, origin):
                raise ValueError("invalid parent or stage")
            if not (1 <= data["best_at"][i] <= data["calls"][i] <= CALLS and
                    data["margin"][i] >= data["start_margin"][i] and data["cpu"][i] > 0):
                raise ValueError("invalid fit")
            if "z" in data:
                z = z0.numpy() if phase == "donor" else data["z"][best[origin]]
                if data["best_at"][i] == 1:
                    np.testing.assert_array_equal(data["z"][i], z)
                origins.append(z)
            if m not in best or data["margin"][i] > data["margin"][best[m]]:
                best[m] = i
            i += 1
        panels[phase] = best.copy()
    if any(len(x) != i for x in data.values()):
        raise ValueError("unexpected extra attempts")
    return np.array(origins), panels


def grid_rows(data, origins):
    z0, src = donor()
    for i, m in enumerate(data["m"]):
        z = data["z"][i]
        target, prefix = goal(src, int(m))
        raw = text_of(data["ids"][i])
        current = literal_source(data["ids"][i])
        if current and parse(current).name != "band_mask":
            raise ValueError("the result table only supports band masks")
        if abs(data["margin"][i]) > 1e-4 and raw and (data["margin"][i] > 0) != raw.startswith(prefix):
            raise ValueError("margin and observed prefix disagree")
        yield dict(index=i, scale=SCALE if data["phase"][i] == "sharp" else 1, phase=data["phase"][i], request=int(m), origin=int(data["origin"][i]),
                   wanted=parse(target).slots[0], valid=int(current is not None),
                   exact=int(raw == target), slots="|".join(map(str, parse(current).slots)) if current else "",
                   drift=round(float(np.linalg.norm(z - z0.numpy())), 7),
                   move=round(float(np.linalg.norm(z - origins[i])), 7),
                   **{k: data[k][i].item() for k in ("start_margin", "margin", "best_at", "calls", "cpu")})


def published():
    """Rebuild canonical programs from reported slots. No model files needed."""
    with GRID.open(newline="") as f:
        rows = list(csv.DictReader(f))
    _, original = donor()
    family = parse(original).fid
    sources = []
    for i, row in enumerate(rows):
        m = int(row["request"])
        target, _ = goal(original, m)
        values = row["slots"]
        src = render(Program(family, tuple(map(float, values.split("|"))))) if values else None
        if (int(row["index"]) != i or int(row["valid"]) != int(src is not None)
                or int(row["exact"]) != int(src == target)
                or float(row["wanted"]) != parse(target).slots[0]):
            raise ValueError("reported source and requested program disagree")
        sources.append(src)
    fields = {"phase": str, "request": int, "origin": int, "margin": float,
              "start_margin": float, "best_at": int, "calls": int, "cpu": float}
    data = {k: np.array([convert(row[k]) for row in rows]) for k, convert in fields.items()}
    data["m"] = data.pop("request")
    _, panels = lineage(data)
    return sources, panels


def published_grid():
    """The selected 101 source strings in increasing request order."""
    outputs, panels = published()
    return tuple(outputs[panels["neighbor"][m]] for m in CENTERS)


def nearest_request(x, s):
    """Pick the closest nominal center to the strongest uphill FFT bin."""
    hz = uphill_bin(x, s) * SIGNAL.fs / len(x)
    return min(CENTERS, key=lambda m: abs(parse(request(m)[0]).slots[0] - hz))


def select(x, s, stage="neighbor"):
    """Return the requested integer, one frozen-decoder latent and its exact greedy source."""
    data = load_attempts()
    _, panels = lineage(data)
    m = nearest_request(x, s)
    k = panels[stage][m]
    return m, data["z"][k], literal_source(data["ids"][k])


def performance(sources, episodes, label):
    library, keys = unique_sources(sources)
    x, s = [np.stack([ep[i] for ep in episodes]) for i in (1, 2)]
    h = impulse_responses(library, SIGNAL.n)**2
    order = np.argsort(-rank_programs(x, s, h, h**2, "gradient"), axis=1, kind="stable")
    for j, (i, wave, target, cap) in enumerate(episodes):
        m = nearest_request(wave, target)
        chosen = sources[m]
        gap = "" if chosen is None else round(cap - literal_value(chosen, chosen, wave, target), 9)
        row = dict(stage=label, episode=i, request=m, direct_gap=gap)
        best = None
        for k, v in enumerate(order[j, :8], 1):
            src = library[v]
            value = literal_value(src, src, wave, target)
            if best is None or value > best[0]:
                best = (value, keys[v])
            if k in (1, 2, 4, 8):
                row[f"choice_{k}"] = best[1]
                row[f"gap_{k}"] = round(cap - best[0], 9)
        yield row


def score_rows(outputs, panels):
    _, src = donor()
    episodes = list(episode_data(0, SIGNAL.walk_dev_seeds[1]))
    targets = {m: goal(src, m)[0] for m in CENTERS}
    yield from performance(targets, episodes, "requested_code")
    for name, panel in panels.items():
        sources = {m: outputs[i] for m, i in panel.items()}
        yield from performance(sources, episodes, name)


def verify_decoder(decoder, data, origins):
    z0, src = donor()
    if literal_source(decoder.greedy(z0[None])[0].numpy()) != src:
        raise ValueError("donor and stored source disagree")
    for i, m in enumerate(data["m"]):
        _, prefix = goal(src, int(m))
        for key, z in (("margin", data["z"][i]), ("start_margin", origins[i])):
            value = margin_at(decoder, z, prefix)
            np.testing.assert_allclose(value, data[key][i], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(greedy(decoder, data["z"]), data["ids"])
    print("Verified every latent and greedy token", len(origins), flush=True)


def run(folder=None, checkpoint=None):
    torch.set_num_threads(1)
    if folder is not None or checkpoint is not None:
        _, decoder = load_frozen(checkpoint or WEIGHTS)
        if folder is not None:
            build(folder, decoder)
        data = load_attempts()
        origins, panels = lineage(data)
        grid = list(grid_rows(data, origins))
        if folder is not None:
            write_csv(GRID, grid)
        else:
            verify_table(GRID, grid)
            verify_decoder(decoder, data, origins)
    outputs, panels = published()
    if folder is not None or checkpoint is not None:
        if outputs != list(map(literal_source, data["ids"])):
            raise ValueError("reconstructed sources differ from actual greedy output")
    scores = list(score_rows(outputs, panels))
    if folder is not None:
        write_csv(SCORES, scores)
    else:
        verify_table(SCORES, scores)
    _, original = donor()
    for stage in ("requested_code", *panels):
        correct = len(CENTERS) if stage == "requested_code" else sum(
            outputs[i] == goal(original, m)[0] for m, i in panels[stage].items())
        rows = [r for r in scores if r["stage"] == stage]
        counts = [sum(r[k] != "" and r[k] <= 3.0 for r in rows)
                  for k in ("direct_gap", "gap_1", "gap_2", "gap_4", "gap_8")]
        print(stage, "exact", correct, "passes", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="replay the actual frozen decoder")
    parser.add_argument("--runs", type=Path, help="rebuild from raw local retargeting results")
    args = parser.parse_args()
    run(args.runs, args.checkpoint)
