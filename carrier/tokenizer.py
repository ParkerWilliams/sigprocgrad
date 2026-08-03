"""Byte-level tokenizer (spec 5.2): VOCAB = 259, max_len = 448 (see D9).

    ids 0..255   the raw bytes of the source text
    PAD  = 256   padding; the *first* PAD also serves as EOS (spec 5.4)
    BOS  = 257   prepended to every sequence
    RSV  = 258   reserved, never emitted by ``encode``

Decoding uses ``errors="strict"`` everywhere except explicit debug printing, so
an invalid byte sequence fails loudly rather than silently becoming U+FFFD
(spec 12).
"""

from __future__ import annotations

import argparse

import numpy as np

from .config import AE, AECfg

__all__ = ["PAD", "BOS", "RSV", "encode", "decode", "encode_bytes", "ids_from_bytes"]

PAD = 256
BOS = 257
RSV = 258

assert AE.vocab == 259 == RSV + 1


class TokenizerError(ValueError):
    pass


def encode_bytes(src: str, cfg: AECfg = AE) -> tuple[np.ndarray, int]:
    """Raw bytes of ``src``, zero-padded to ``max_len``, plus the true length.

    Storing bytes rather than ids keeps the corpus in uint8; ``ids_from_bytes``
    adds BOS/PAD at batch time.
    """
    raw = src.encode("utf-8")
    if len(raw) > cfg.max_len - 1:
        raise TokenizerError(
            f"source is {len(raw)} bytes, exceeds max_len - 1 = {cfg.max_len - 1}"
        )
    out = np.zeros(cfg.max_len, dtype=np.uint8)
    out[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return out, len(raw)


def ids_from_bytes(byts: np.ndarray, lengths: np.ndarray, cfg: AECfg = AE) -> np.ndarray:
    """``[B, max_len]`` uint8 bytes + lengths -> ``[B, max_len]`` int64 ids.

    Layout: ``BOS, b0, b1, ..., b(L-1), PAD, PAD, ...`` -- the BOS occupies the
    first position, so the last byte of a maximal-length program lands exactly on
    the final slot and its EOS is the implicit end of sequence.
    """
    byts = np.atleast_2d(byts)
    lengths = np.atleast_1d(lengths)
    b, n = byts.shape
    ids = np.full((b, n), PAD, dtype=np.int64)
    ids[:, 0] = BOS
    pos = np.arange(n - 1)[None, :]
    keep = pos < lengths[:, None]
    ids[:, 1:][keep] = byts[:, : n - 1][keep]
    return ids


def encode(src: str, cfg: AECfg = AE) -> np.ndarray:
    """Full id sequence for one source string."""
    byts, length = encode_bytes(src, cfg)
    return ids_from_bytes(byts, np.array([length]), cfg)[0]


def decode(ids, cfg: AECfg = AE, errors: str = "strict") -> str:
    """Ids -> source text. Stops at the first PAD (its EOS role).

    Raises ``UnicodeDecodeError`` on invalid bytes when ``errors='strict'``,
    which is what makes decode-validity measurable.
    """
    ids = np.asarray(ids).reshape(-1)
    out = []
    for i, tok in enumerate(ids):
        tok = int(tok)
        if tok == BOS:
            if i == 0:
                continue
            raise TokenizerError("BOS appeared after position 0")
        if tok == PAD:
            break
        if tok == RSV:
            raise TokenizerError("reserved token emitted")
        if not 0 <= tok <= 255:
            raise TokenizerError(f"token {tok} out of range")
        out.append(tok)
    return bytes(out).decode("utf-8", errors=errors)


def _smoke() -> None:
    from .grammar import sample_program
    from .render import render

    rng = np.random.default_rng(0)
    progs = [sample_program(rng) for _ in range(2000)]
    srcs = [render(p) for p in progs]
    lens = [len(s.encode()) for s in srcs]
    print(f"max_len = {AE.max_len}; longest of 2000 rendered programs = {max(lens)} bytes")
    ok = sum(decode(encode(s)) == s for s in srcs)
    print(f"encode/decode round-trip: {ok}/{len(srcs)}")

    byts = np.stack([encode_bytes(s)[0] for s in srcs[:8]])
    lengths = np.array([encode_bytes(s)[1] for s in srcs[:8]])
    ids = ids_from_bytes(byts, lengths)
    print(f"batched ids shape {ids.shape}, first row starts {ids[0, :6].tolist()}")
    assert all(decode(ids[i]) == srcs[i] for i in range(8))
    print("batched decode matches")

    bad = np.array([BOS, 0xFF, 0xFE, PAD])
    try:
        decode(bad)
        print("FAIL: invalid utf-8 decoded silently")
    except UnicodeDecodeError:
        print("invalid bytes raise UnicodeDecodeError (strict), as required")
    # ascii(...) so this stays printable on a cp1252 console
    print(f"lenient debug decode: {ascii(decode(bad, errors='replace'))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="tokenizer")
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
