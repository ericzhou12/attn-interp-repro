"""Does a run do better on text it was trained on than on text it never saw?

    python analysis/seen_vs_unseen.py RUN_DIR --cache DIR [--groups 4] [--out FILE.json]
    python analysis/seen_vs_unseen.py RUN_DIR --cache BIGGER_DIR --row-range FIRST END [--out FILE.json]
    python analysis/seen_vs_unseen.py RUN_DIR --cache DIR --chunks first|later [--row-range FIRST END]
    python analysis/seen_vs_unseen.py RUN_DIR --cache DIR --fresh [--chunks first|later]

Cached runs re-read the same tokens several times. If that made the neurons memorise the training
text, the evaluation numbers would be clearly better on training sequences than on the held-out
documents. This evaluates the run's last checkpoint on the held-out documents and on several
equally sized groups of training sequences, spread evenly through the cache. The spread between
the training groups shows how much the numbers move from one sample of text to another, which is
the yardstick for the seen-versus-unseen difference.

The held-out documents are not cut the same way as the training sequences: each is the first
``seq_len`` tokens of a document, while training sequences are every ``seq_len``-token chunk of a
document, so most of them start in the middle of one. A difference between the two can therefore
come from the kind of text as well as from having seen it. ``--row-range FIRST END`` takes the groups
only from cache rows FIRST to END-1. With a cache that was extended after the run was trained, the
rows the run never read are text of exactly the training kind that it has not seen, which separates
the two. ``--chunks first`` keeps only sequences that open a document, as every held-out document
does, and ``--chunks later`` only the rest; both need ``DIR/doc_chunk.npy`` from
``analysis/doc_chunks.py``. ``--fresh`` takes the groups from ``DIR/fresh_ids.npy`` instead of the
cache: sequences from just after the cache's end (``analysis/doc_chunks.py --fresh N``), which no run
trained on the cache has read. With any of these options the groups are saved under "groups" instead
of "seen", because whether the run has seen them depends on the option. ``--each-heldout`` also scores
every held-out document on its own.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qkn.cache import ActCache  # noqa: E402
from qkn.metrics import evaluate  # noqa: E402
from train import build_from_args, load_model, pick_device  # noqa: E402

KEYS = ("kl_attn_pattern", "kl_next_token", "attn_output_nmse")
CHUNK_FILE, FRESH_IDS, FRESH_CHUNK = "doc_chunk.npy", "fresh_ids.npy", "fresh_chunk.npy"  # analysis/doc_chunks.py


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--groups", type=int, default=4, help="number of training groups, each as large as the held-out set")
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--row-range", type=int, nargs=2, default=None, metavar=("FIRST", "END"),
                    help="take the groups only from cache rows FIRST to END-1 (default: the whole cache)")
    ap.add_argument("--chunks", choices=["first", "later"], default=None,
                    help="use only sequences that open their document, or only later chunks (needs doc_chunk.npy "
                         "in the cache folder, from analysis/doc_chunks.py)")
    ap.add_argument("--fresh", action="store_true",
                    help="take the groups from the sequences just after the cache (fresh_ids.npy in the cache folder, "
                         "from analysis/doc_chunks.py --fresh N); --row-range and --chunks then count within those")
    ap.add_argument("--each-heldout", action="store_true",
                    help="also evaluate every held-out document on its own (saved as unseen_each), to see whether a "
                         "few documents carry the held-out numbers")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    ck = torch.load(f"{a.run}/{a.ckpt}", map_location="cpu")
    cfg = argparse.Namespace(**ck["args"])
    dev = pick_device(a.device)
    model = load_model(cfg.model, getattr(torch, cfg.dtype)).to(dev).eval()
    _, qn, kn = build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    qn.to(dev); kn.to(dev)
    cache = ActCache(a.cache)
    held = cache.heldout
    n = held.shape[0]
    pool, chunk_file, kind = cache.ids, CHUNK_FILE, "cache"
    if a.fresh:
        if not (cache.path / FRESH_IDS).exists():
            raise SystemExit(f"--fresh needs {cache.path / FRESH_IDS}: run analysis/doc_chunks.py --cache {a.cache} --fresh N")
        pool, chunk_file, kind = np.load(cache.path / FRESH_IDS), FRESH_CHUNK, "fresh"
    lo, hi = a.row_range or (0, len(pool))
    if not 0 <= lo < hi <= len(pool) or hi - lo < a.groups * n:
        raise SystemExit(f"--row-range {lo} {hi} must lie inside the {len(pool)} {kind} rows "
                         f"and hold at least {a.groups * n}")
    rows = np.linspace(lo, hi - 1, a.groups * n).astype(int)
    if a.chunks:
        if not (cache.path / chunk_file).exists():
            raise SystemExit(f"--chunks needs {cache.path / chunk_file}: run analysis/doc_chunks.py --cache {a.cache}")
        chunk = np.load(cache.path / chunk_file)
        if len(chunk) < hi:
            raise SystemExit(f"{chunk_file} covers {len(chunk)} sequences, fewer than the {hi} asked for")
        ok = np.arange(lo, hi)[(chunk[lo:hi] == 0) if a.chunks == "first" else (chunk[lo:hi] > 0)]
        if len(ok) < a.groups * n:
            raise SystemExit(f"only {len(ok)} sequences in rows {lo} to {hi - 1} are {a.chunks} chunks; "
                             f"{a.groups * n} are needed")
        rows = ok[np.linspace(0, len(ok) - 1, a.groups * n).astype(int)]
    ranged = bool(a.row_range or a.chunks or a.fresh)
    what = {None: "", "first": " (document openings)", "later": " (later chunks)"}[a.chunks]
    key, name = ("groups", f"{kind} rows {lo} to {hi - 1}{what}, group") if ranged else ("seen", "training group")
    res = {"run": a.run, "ckpt": a.ckpt, "sequences_per_group": n, "unseen": None, key: []}
    if ranged:
        res["cache"], res["row_range"] = Path(a.cache).name, [lo, hi]
    if a.chunks:
        res["chunks"] = a.chunks
    if a.fresh:
        res["fresh"] = True
    ev = evaluate(model, cfg.layer, qn, kn, held)
    res["unseen"] = {k: ev[k] for k in KEYS}
    print("held-out (never trained on):", json.dumps(res["unseen"]))
    if a.each_heldout:
        res["unseen_each"] = []
        for i in range(n):
            ev = evaluate(model, cfg.layer, qn, kn, held[i:i + 1])
            res["unseen_each"].append({k: ev[k] for k in KEYS})
        for k in KEYS:
            vals = sorted(d[k] for d in res["unseen_each"])
            print(f"{k}, held-out documents one at a time: median {vals[n // 2]:.5f}, lowest {vals[0]:.5f}, "
                  f"three highest {vals[-3]:.5f} {vals[-2]:.5f} {vals[-1]:.5f}")
    for g in range(a.groups):
        # interleaved, so every group is spread over the whole cache
        ids = torch.from_numpy(np.stack([pool[i] for i in rows[g::a.groups]])).long()
        ev = evaluate(model, cfg.layer, qn, kn, ids)
        res[key].append({k: ev[k] for k in KEYS})
        print(f"{name} {g}:", json.dumps(res[key][-1]))
    for k in KEYS:
        vals = [s[k] for s in res[key]]
        print(f"{k}: {'held-out' if ranged else 'unseen'} {res['unseen'][k]:.5f}; "
              f"{'groups' if ranged else 'seen'} mean {sum(vals) / len(vals):.5f}, "
              f"range {min(vals):.5f} to {max(vals):.5f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
