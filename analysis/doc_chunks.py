"""Which part of its document is each cached sequence?

    python analysis/doc_chunks.py --cache DIR [--fresh 1000]

Training sequences are every ``seq_len``-token chunk of every long-enough document, in the order the
dataset gives them, so most start in the middle of a document. The held-out documents are different:
each is the first ``seq_len`` tokens of a document. To compare like with like, this streams the cache's
dataset again (so it needs the network unless the cache was built from local files), cuts it exactly as
``cache_acts.py`` did, checks every sequence against the cached token ids, and saves
``DIR/doc_chunk.npy``: one int per cached sequence, 0 for the first chunk of a document, 1 for the
second, and so on. ``analysis/seen_vs_unseen.py --chunks first|later`` reads it.

``--fresh N`` also saves the next N sequences of the stream, starting at the first document after
the one the cache stops in: ``DIR/fresh_ids.npy`` (token ids) and ``DIR/fresh_chunk.npy``. No run
trained on the cache has read them, and they are cut the way training sequences are, so they are a
larger test set of the training kind (``analysis/seen_vs_unseen.py --fresh``). Evaluation needs only
token ids, so nothing is added to the cache itself and training on it is unchanged.

No model is loaded, only the tokenizer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qkn.cache import ActCache  # noqa: E402
from qkn.data import heldout_and_train  # noqa: E402

NAME = "doc_chunk.npy"
FRESH_IDS, FRESH_CHUNK = "fresh_ids.npy", "fresh_chunk.npy"


def rows_of(tok, texts, seq_len: int):
    """(chunk number within its document, token ids) of every training sequence, in the cache's order."""
    for text in texts:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        for j, s in enumerate(range(0, len(ids) - seq_len + 1, seq_len)):
            yield j, ids[s:s + seq_len]


def chunk_numbers(rows, cached_ids, n_seq: int, every: int = 0) -> np.ndarray:
    """The chunk number within its document of each of the first ``n_seq`` sequences of ``rows`` (from
    ``rows_of``). Stops with an error at the first sequence whose tokens differ from ``cached_ids``."""
    out = np.zeros(n_seq, np.int32)
    for at in range(n_seq):
        j, ids = next(rows, (None, None))
        if ids is None:
            raise SystemExit(f"the dataset ended after {at} of {n_seq} cached sequences")
        if not np.array_equal(np.asarray(cached_ids[at]), np.asarray(ids, dtype=np.int32)):
            raise SystemExit(f"the dataset stream does not match the cached tokens at sequence {at}")
        out[at] = j
        if every and (at + 1) % every == 0:
            print(f"  {at + 1}/{n_seq} sequences matched", flush=True)
    return out


def fresh_rows(rows, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The next ``n`` sequences of ``rows`` from the first new document on, so that none continues a document
    the cache already holds part of: (token ids of shape (n, seq_len), chunk numbers)."""
    ids, chunk = [], []
    for j, row in rows:
        if j == 0 or ids:
            ids.append(row)
            chunk.append(j)
            if len(ids) == n:
                return np.asarray(ids, np.int32), np.asarray(chunk, np.int32)
    raise SystemExit(f"the dataset ended after {len(ids)} of {n} fresh sequences")


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fresh", type=int, default=0, help="also save this many sequences from just after the cache")
    a = ap.parse_args()
    cache = ActCache(a.cache)
    m = cache.meta
    tok = AutoTokenizer.from_pretrained(m["model"])
    held, texts = heldout_and_train(tok, m["dataset"], m["dataset_name"] or None, m["split"], m["text_field"],
                                    m["seq_len"], m["heldout_docs"], m["data_files"])
    if not np.array_equal(held.numpy(), cache.heldout.numpy()):
        raise SystemExit("the dataset stream now gives different held-out documents")
    rows = rows_of(tok, texts, m["seq_len"])
    chunk = chunk_numbers(rows, cache.ids, cache.n_seq, every=5000)
    np.save(cache.path / NAME, chunk)
    if a.fresh:
        ids, fresh_chunk = fresh_rows(rows, a.fresh)
        np.save(cache.path / FRESH_IDS, ids)
        np.save(cache.path / FRESH_CHUNK, fresh_chunk)
        print(f"saved {a.fresh} fresh sequences ({int((fresh_chunk == 0).sum())} open a document) as "
              f"{cache.path / FRESH_IDS} and {FRESH_CHUNK}")
    counts = np.bincount(np.minimum(chunk, 4))
    print(json.dumps({"sequences": int(cache.n_seq), "documents": int((chunk == 0).sum()),
                      "first_chunks": int(counts[0]), "second": int(counts[1]) if len(counts) > 1 else 0,
                      "third": int(counts[2]) if len(counts) > 2 else 0,
                      "fourth": int(counts[3]) if len(counts) > 3 else 0,
                      "fifth_or_later": int(counts[4]) if len(counts) > 4 else 0,
                      "share_first": round(float((chunk == 0).mean()), 4)}))
    print(f"saved {cache.path / NAME}")


if __name__ == "__main__":
    main()
