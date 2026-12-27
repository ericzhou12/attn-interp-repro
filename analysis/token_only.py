"""How much of this layer's attention follows from which token sits at each position, and nothing else?

    python analysis/token_only.py --cache ~/.cache/qkn/Qwen3-1.7B_L12 [--seqs 3000] [--out runs/token_only.json]

The counting baseline: run text through the model, and for every token in the vocabulary store the AVERAGE input
this layer's attention sees at positions holding that token. Then rebuild the queries and keys from that table
alone (the token's average, whatever the context) and compare the attention patterns with the real layer's on the
held-out documents (query positions >= 32). Relative position still enters through the model's own rotary
embedding, so this is "token identity plus distance". A token never seen in the counted text gets the overall
average. The first position of a sequence is where these heads rest most of their attention, whatever token is
there, so it gets its own table row (the average input at position 0); --no-first leaves that out.
No neurons, no training, CPU only.
Numbers from a tiny random test model are toy and say nothing about real models.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl, query_weight  # noqa: E402
from qkn.cache import ActCache  # noqa: E402

SKIP = 32


def token_means(cache: ActCache, n_seq: int, vocab: int, chunk: int = 50) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per token id, the mean cached input over the first n_seq sequences (float32), how often it was seen, and
    the mean input at the first position of a sequence."""
    total = torch.zeros(vocab, cache.meta["d_model"], dtype=torch.float32)
    count = torch.zeros(vocab, dtype=torch.long)
    first = torch.zeros(cache.meta["d_model"], dtype=torch.float32)
    for start in range(0, n_seq, chunk):
        rows = slice(start, min(start + chunk, n_seq))
        h = torch.from_numpy(np.asarray(cache.h[rows], dtype=np.float32))
        first += h[:, 0].sum(0)
        h = h.flatten(0, 1)
        ids = torch.from_numpy(np.asarray(cache.ids[rows], dtype=np.int64)).flatten()
        total.index_add_(0, ids, h)
        count += torch.bincount(ids, minlength=vocab)
    overall = total.sum(0) / count.sum()
    mean = total / count.clamp(min=1)[:, None]
    mean[count == 0] = overall
    return mean, count, first / n_seq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seqs", type=int, default=3000, help="cached training sequences to count over")
    ap.add_argument("--no-first", action="store_true", help="no separate table row for the first position")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "runs" / "token_only.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cache = ActCache(a.cache)
    name, layer = cache.meta["model"], cache.meta["layer"]
    toy = Path(name).exists()
    tag = "toy: " if toy else ""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1)
    model.eval().requires_grad_(False)
    attn = get_attn(model, layer)
    vocab = model.get_input_embeddings().num_embeddings
    n_seq = min(a.seqs, cache.n_seq)
    table, count, first = token_means(cache, n_seq, vocab)
    Wq, Wk = query_weight(attn).detach(), attn.k_proj.weight.detach()
    names = ("queries and keys from the token table", "queries from the table, real keys", "real queries, keys from the table")
    tot, seen, n_tok = [0.0, 0.0, 0.0], 0, 0
    per_head = None
    with torch.no_grad():
        for doc in cache.heldout:
            h, pos = block_inputs(model, layer, doc[None])
            h, pos = h.float(), tuple(p.float() for p in pos)
            lp0 = attn_forward(attn, h, pos)[1]
            t = table[doc][None].clone()                           # (1, T, d_model): each position's token average
            if not a.no_first:
                t[0, 0] = first
            q_fn, k_fn = (lambda z: t @ Wq.T), (lambda z: t @ Wk.T)
            for i, fns in enumerate(((q_fn, k_fn), (q_fn, None), (None, k_fn))):
                kl = pattern_kl(lp0, attn_forward(attn, h, pos, *fns)[1])[:, :, SKIP:]
                tot[i] += kl.mean().item()
                if i == 0:
                    per_head = kl.mean((0, 2)) if per_head is None else per_head + kl.mean((0, 2))
            seen += int((count[doc] >= 10).sum())
            n_tok += len(doc)
    n = len(cache.heldout)
    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "layer": layer, "counted_sequences": n_seq,
           "counted_tokens": n_seq * cache.seq_len, "first_position_row": not a.no_first, "distinct_tokens_seen": int((count > 0).sum()), "vocab": vocab,
           "heldout_tokens_seen_10_times": seen / n_tok, "table_numbers": vocab * cache.meta["d_model"],
           "kl_attn_pattern": {k: v / n for k, v in zip(names, tot)}, "kl_per_head": (per_head / n).tolist()}
    print(f"{tag}counted {res['counted_tokens']:,} tokens, {res['distinct_tokens_seen']:,} distinct of a vocabulary of {vocab:,}; "
          f"{100 * res['heldout_tokens_seen_10_times']:.1f}% of held-out positions hold a token counted at least 10 times")
    for k, v in res["kl_attn_pattern"].items():
        print(f"{tag}{k:42s} attention-pattern KL {v:.4f}")
    print(f"{tag}per head (both from the table): " + " ".join(f"{v:.2f}" for v in res["kl_per_head"]))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
