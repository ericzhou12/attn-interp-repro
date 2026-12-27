"""Count the ORIGINAL model's strong attention links at every layer, on the held-out documents of a cache.

    python analysis/links_by_layer.py --cache ~/.cache/qkn/Qwen3-1.7B_L12 [--out runs/strong_links_by_layer.json]

A strong link is the post's: a head puts at least 30% of its attention on a key position s >= 1, at a query
position t >= 32 (`strong_links` in analysis/pair_metrics.py). No neurons and no training are involved, so the
count depends only on the model, the layer and the text. It is a check on which layer a count belongs to.
CPU only. Numbers from a tiny random test model are toy and say nothing about real models.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from pair_metrics import strong_links  # noqa: E402
from qkn.attn import attn_forward, decoder_layers  # noqa: E402
from qkn.cache import ActCache  # noqa: E402


@torch.no_grad()
def count_links(model, held: torch.Tensor) -> dict:
    """Strong links per layer, with and without links from a word to itself, and per head."""
    layers = [lyr for lyr in decoder_layers(model) if hasattr(lyr, "self_attn")]
    box: dict[int, tuple] = {}
    handles = [lyr.self_attn.register_forward_pre_hook(
        lambda mod, args, kwargs, i=i: box.__setitem__(
            i, (kwargs["hidden_states"] if "hidden_states" in kwargs else args[0], kwargs["position_embeddings"])),
        with_kwargs=True) for i, lyr in enumerate(layers)]
    total = torch.zeros(len(layers), dtype=torch.long)
    no_self = torch.zeros(len(layers), dtype=torch.long)
    per_head: list[torch.Tensor | None] = [None] * len(layers)
    try:
        for doc in held:
            model(input_ids=doc[None])          # one pass; every attention block's inputs are caught on the way
            for i, lyr in enumerate(layers):
                h, pos = box[i]
                logp = attn_forward(lyr.self_attn, h.float(), tuple(p.float() for p in pos))[1][0]
                lk = strong_links(logp)
                total[i] += len(lk)
                no_self[i] += int((lk[:, 1] != lk[:, 2]).sum())
                heads = lk[:, 0].bincount(minlength=logp.shape[0])
                per_head[i] = heads if per_head[i] is None else per_head[i] + heads
    finally:
        for hd in handles:
            hd.remove()
    return {"strong_links": total.tolist(), "strong_links_without_self": no_self.tolist(),
            "per_head": [p.tolist() for p in per_head]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "runs" / "strong_links_by_layer.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cache = ActCache(a.cache)
    name, held = cache.meta["model"], cache.heldout
    toy = Path(name).exists()   # a folder on disk is one of the tests' random models
    tag = "toy: " if toy else ""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval().requires_grad_(False)
    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "heldout_docs": len(held),
           "seq_len": held.shape[1], "cache_layer": cache.meta["layer"], **count_links(model, held)}
    for i, (n, m) in enumerate(zip(res["strong_links"], res["strong_links_without_self"])):
        print(f"{tag}layer {i:2d}: {n:7d} strong links ({m:7d} without self-links)")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
