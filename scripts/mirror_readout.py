"""Archive and independently replay ordinary greedy text from the prefix grid.

No token is supplied to greedy readout beyond the standard BOS. Results include
every output, even if it is invalid or misses its requested prefix. All tables
can be analyzed from the compressed NumPy archive without a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from carrier.config import AE
from carrier.render import is_canonical, parse
from carrier.tokenizer import TokenizerError, decode, encode
from scripts.mirror_pairs import DATA
from scripts.mirror_prefix import (
    BUDGET, CENTERS, METHODS, WEIGHTS, fingerprint, fit_prefix, load_frozen, objective,
    prefix_ids, read_result, request,
)
from scripts.report_mirror_widths import write_csv

ARCHIVE = DATA / "prefix_vectors.npz"
TABLE = DATA / "prefixes.csv"
ARMS = ("initial", "random", "reverse", "prefix", "ce", "line", "plain_start", "plain", "shared")
TUNED = (*METHODS, "shared")
MIDPOINT = 110
BATCH = 8


def method_for(arm):
    if arm == "plain_start":
        return "plain"
    return arm if arm in METHODS else "prefix"


def control(z0, z, arm, m):
    """Compare the same start, the same distance in a random direction or its reverse."""
    if arm in ("initial", "plain_start"):
        return z0
    if arm == "reverse":
        return z0 - (z - z0)
    if arm == "random":
        unit = np.random.default_rng([909, m]).standard_normal(len(z))
        unit /= np.linalg.norm(unit)
        return (z0 + np.linalg.norm(z - z0) * unit).astype(z0.dtype)
    if arm not in TUNED:
        raise ValueError("unexpected arm")
    return z


def text_of(ids):
    """Keep malformed text out of the executor. Tokens remain in the archive."""
    try:
        return decode(ids)
    except (UnicodeDecodeError, TokenizerError):
        return ""


def literal_source(ids):
    src = text_of(ids)
    return src if is_canonical(src) else None


@torch.no_grad()
def greedy(decoder, vectors):
    rows = []
    for i in range(0, len(vectors), BATCH):
        z = torch.from_numpy(vectors[i:i + BATCH])
        rows.append(decoder.greedy(z).cpu().numpy().astype(np.int16))
    return np.concatenate(rows)


def margin_at(decoder, z, desired):
    # Use the same differentiable forward pass as the inverse search.
    tokens = prefix_ids(desired, decoder)
    with torch.enable_grad():
        x = torch.from_numpy(z).requires_grad_()
        scores = decoder(x[None], tokens[:, :-1])
        return float(objective(scores, tokens[:, 1:])[1].detach())


def start_vectors(panels, arm):
    if arm == "shared":
        z = panels["initial"]["z"][CENTERS.index(MIDPOINT)]
        return np.repeat(z[None], len(CENTERS), axis=0)
    return panels["plain_start" if arm in ("plain", "plain_start") else "initial"]["z"]


def shared_rows(folder, decoder):
    """Hold the encoder input fixed at the midpoint for every requested prefix."""
    start = read_result(folder, "prefix", MIDPOINT)["initial"]
    z = torch.tensor(start, dtype=torch.float32)
    cache = folder / "shared"
    cache.mkdir(exist_ok=True)
    for m in CENTERS:
        desired = request(m)[1]
        key = hashlib.sha256(fingerprint().encode() + z.numpy().tobytes() + desired.encode()).hexdigest()
        path = cache / f"{m:03}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["key"] != key:
                raise ValueError("stale shared initial vector or prefix")
        else:
            t = time.process_time()
            fit = fit_prefix(decoder, z, desired)
            cpu = time.process_time() - t
            row = dict(key=key, center=m, initial=start, z=fit.z.tolist(), margin=fit.margin,
                       start_margin=fit.start_margin, calls=fit.calls, best_at=fit.best_at, cpu=cpu)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            print("shared", m, fit.calls, round(fit.margin, 5), round(cpu, 3), flush=True)
        yield row


def inputs(folder, decoder, arm):
    rows = (list(shared_rows(folder, decoder)) if arm == "shared" else
            [read_result(folder, method_for(arm), m) for m in CENTERS])
    vectors = []
    for row in rows:
        a, b = (np.array(row[key], dtype=np.float32) for key in ("initial", "z"))
        vectors.append(control(a, b, arm, row["center"]))
    result = dict(z=np.stack(vectors))
    if arm in TUNED:
        for key in ("calls", "best_at", "cpu", "margin", "start_margin"):
            result[key] = np.array([r[key] for r in rows])
    return result


def check_vectors(arm, data, initial):
    if data["z"].shape != (len(CENTERS), AE.d_z) or data["z"].dtype != np.float32:
        raise ValueError("wrong latent shape or dtype")
    if data["ids"].shape != (len(CENTERS), AE.max_len) or data["ids"].dtype != np.int16:
        raise ValueError("wrong token shape or dtype")
    if not np.isfinite(data["z"]).all():
        raise ValueError("non-finite latent")
    if arm in TUNED:
        ok = (1 <= data["best_at"]) & (data["best_at"] <= data["calls"]) & (data["calls"] <= BUDGET)
        if not np.all(ok & (data["margin"] >= data["start_margin"]) & (data["cpu"] > 0)):
            raise ValueError("invalid fit trace")
        if np.any((data["best_at"] == 1) & np.any(data["z"] != initial, axis=1)):
            raise ValueError("initial evaluation should leave the latent unchanged")


def rows(panels):
    for arm in ARMS:
        data = panels[arm]
        initial = start_vectors(panels, arm)
        check_vectors(arm, data, initial)
        for i, m in enumerate(CENTERS):
            z0, z = initial[i], data["z"][i]
            if arm not in TUNED:
                expected = control(z0, panels[method_for(arm)]["z"][i], arm, m)
                np.testing.assert_allclose(z, expected, atol=1e-6, rtol=0)
            src = text_of(data["ids"][i])
            valid = is_canonical(src)
            p = parse(src) if valid else None
            seed, desired = request(m, method_for(arm))
            prefix = request(m)[1]
            if arm in TUNED:
                margin = data["margin"][i]
                if abs(margin) > 1e-4 and src and (margin > 0) != src.startswith(desired):
                    raise ValueError(f"teacher prefix disagrees with greedy output on {arm} {m}")
            yield dict(arm=arm, center=m, canonical=int(valid),
                       family=p.name if valid else "", slots="|".join(map(str, p.slots)) if valid else "",
                       prefix=int(src.startswith(prefix)), requested=int(src.startswith(desired)),
                       exact=int(src == seed), drift=round(float(np.linalg.norm(z - z0)), 7),
                       **{k: data[k][i].item() if k in data else ""
                          for k in ("calls", "best_at", "start_margin", "margin", "cpu")})


def open_panels(path=ARCHIVE):
    with np.load(path, allow_pickle=False) as files:
        return {a: {k.split("/", 1)[1]: files[k] for k in files if k.startswith(a + "/")}
                for a in ARMS}


def read_panel(folder, decoder, arm):
    """Cache one ordinary readout per set of inputs and decoder weights."""
    cache = folder / "greedy"
    cache.mkdir(exist_ok=True)
    data = inputs(folder, decoder, arm)
    key = hashlib.sha256(fingerprint().encode() + str(BATCH).encode()
                         + data["z"].tobytes()).hexdigest()
    path = cache / f"{arm}-{key}.npy"
    if not path.exists():
        ids = greedy(decoder, data["z"])
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, ids, allow_pickle=False)
        tmp.replace(path)
    data["ids"] = np.load(path, allow_pickle=False)
    return data


def build(folder, decoder):
    arrays = {}
    for arm in ARMS:
        data = read_panel(folder, decoder, arm)
        arrays.update({arm + "/" + k: v for k, v in data.items()})
        print(arm, "read", len(data["ids"]), flush=True)
    np.savez_compressed(ARCHIVE, **arrays)
    write_csv(TABLE, rows(open_panels()))


def verify(encoder, decoder, panels):
    """Re-encode both seeds, validate the stored margins and re-decode every latent."""
    for arm in ARMS:
        data = panels[arm]
        for i, m in enumerate(CENTERS):
            start, desired = request(m, method_for(arm))
            if arm in ("initial", "plain_start"):
                actual = encoder(torch.tensor(encode(start))[None])[0].numpy()
                np.testing.assert_allclose(actual, data["z"][i], atol=1e-5, rtol=0)
            if arm in TUNED:
                init = start_vectors(panels, arm)[i]
                for key, z in (("start_margin", init), ("margin", data["z"][i])):
                    value = margin_at(decoder, z, desired)
                    np.testing.assert_allclose(value, data[key][i], atol=1e-4, rtol=0)
        fresh = greedy(decoder, data["z"])
        np.testing.assert_array_equal(fresh, data["ids"])
        print(arm, "identical token arrays", len(fresh), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--runs", type=Path, help="build the archive from local fit results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    enc, dec = load_frozen(args.checkpoint)
    if args.runs:
        build(args.runs, dec)
    else:
        verify(enc, dec, open_panels())
