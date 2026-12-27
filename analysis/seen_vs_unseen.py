"""Does a run do better on text it was trained on than on text it never saw?

    python analysis/seen_vs_unseen.py RUN_DIR --cache DIR [--groups 4] [--out FILE.json]

Cached runs re-read the same tokens several times. If that made the neurons memorise the training
text, the evaluation numbers would be clearly better on training sequences than on the held-out
documents. This evaluates the run's last checkpoint on the held-out documents and on several
equally sized groups of training sequences, spread evenly through the cache. The spread between
the training groups shows how much the numbers move from one sample of text to another, which is
the yardstick for the seen-versus-unseen difference.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--groups", type=int, default=4, help="number of training groups, each as large as the held-out set")
    ap.add_argument("--ckpt", default="ckpt_last.pt")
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
    rows = np.linspace(0, cache.n_seq - 1, a.groups * n).astype(int)
    res = {"run": a.run, "ckpt": a.ckpt, "sequences_per_group": n, "unseen": None, "seen": []}
    ev = evaluate(model, cfg.layer, qn, kn, held)
    res["unseen"] = {k: ev[k] for k in KEYS}
    print("held-out (never trained on):", json.dumps(res["unseen"]))
    for g in range(a.groups):
        # interleaved, so every group is spread over the whole cache
        ids = torch.from_numpy(np.stack([cache.ids[i] for i in rows[g::a.groups]])).long()
        ev = evaluate(model, cfg.layer, qn, kn, ids)
        res["seen"].append({k: ev[k] for k in KEYS})
        print(f"training group {g}:", json.dumps(res["seen"][-1]))
    for k in KEYS:
        vals = [s[k] for s in res["seen"]]
        print(f"{k}: unseen {res['unseen'][k]:.5f}; seen mean {sum(vals) / len(vals):.5f}, "
              f"range {min(vals):.5f} to {max(vals):.5f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
