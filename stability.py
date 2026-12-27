"""Two-seed stability: share of neurons in run A with a Pearson r > 0.7 match in run B."""
from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoTokenizer

from qkn.data import heldout_and_train
from qkn.metrics import activations, two_seed_stability
from train import build, load_model, pick_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    ck_a, ck_b = (torch.load(f"{r}/ckpt_last.pt", map_location="cpu") for r in (a.run_a, a.run_b))
    cfg = argparse.Namespace(**ck_a["args"])
    dev = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    model = load_model(cfg.model, getattr(torch, cfg.dtype)).to(dev).eval()
    held, _ = heldout_and_train(tok, cfg.dataset, cfg.dataset_name or None, cfg.split, cfg.text_field,
                                cfg.seq_len, cfg.heldout_docs, cfg.data_files)
    res = {}
    for side, key in (("query", "qn"), ("key", "kn")):
        acts = []
        for ck in (ck_a, ck_b):
            _, qn, kn = build(model, cfg.layer, cfg.neurons_per_head)
            mod = qn if key == "qn" else kn
            mod.load_state_dict(ck[key])
            acts.append(activations(model, cfg.layer, mod.to(dev), held))
        res[side] = two_seed_stability(*acts)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
