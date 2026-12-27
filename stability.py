"""Two-seed stability: share of neurons in run A with a Pearson r > 0.7 match in run B.

    python stability.py RUN_A RUN_B [--cache DIR] [--ckpt ckpt_last.pt] [--out FILE.json]

With --ckpt ckpt_init.pt the same number is computed before any training, which shows how much
of the agreement the two runs already had from their (ICA) starting points.
"""
from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoTokenizer

from qkn.cache import ActCache
from qkn.data import heldout_and_train
from qkn.metrics import activations, best_match
from train import build_from_args, load_model, pick_device

R_MIN, BINS = 0.7, 20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--cache", default=None, help="take the held-out documents from this activation cache")
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="checkpoint file inside each run folder")
    ap.add_argument("--out", default=None, help="also write the result, with histograms, to this JSON file")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    ck_a, ck_b = (torch.load(f"{r}/{a.ckpt}", map_location="cpu") for r in (a.run_a, a.run_b))
    cfg = argparse.Namespace(**ck_a["args"])
    dev = pick_device(a.device)
    model = load_model(cfg.model, getattr(torch, cfg.dtype)).to(dev).eval()
    if a.cache:
        held = ActCache(a.cache).heldout
    else:
        tok = AutoTokenizer.from_pretrained(cfg.model)
        held, _ = heldout_and_train(tok, cfg.dataset, cfg.dataset_name or None, cfg.split, cfg.text_field,
                                    cfg.seq_len, cfg.heldout_docs, cfg.data_files)
    res = {"run_a": a.run_a, "run_b": a.run_b, "ckpt": a.ckpt, "r_min": R_MIN, "tokens": held.numel(),
           "bins": [i / BINS for i in range(BINS + 1)]}
    for side, key in (("query", "qn"), ("key", "kn")):
        acts = []
        for ck in (ck_a, ck_b):
            _, qn, kn = build_from_args(model, ck["args"])
            mod = qn if key == "qn" else kn
            mod.load_state_dict(ck[key])
            acts.append(activations(model, cfg.layer, mod.to(dev), held))
        best = best_match(*acts)                                  # (heads, neurons)
        res[side] = (best > R_MIN).float().mean().item()
        res[f"per_head_{side}"] = (best > R_MIN).float().mean(-1).tolist()
        res[f"hist_{side}"] = torch.histc(best.clamp(0, 1), bins=BINS, min=0.0, max=1.0).int().tolist()
        res[f"median_r_{side}"] = best.median().item()
    print(json.dumps({k: res[k] for k in ("query", "key", "median_r_query", "median_r_key")}, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
