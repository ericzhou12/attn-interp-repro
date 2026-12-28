"""How much of a head's query and key vectors is one constant vector, and do the neurons reproduce it?

    python analysis/constant_part.py --cache DIR [--runs RUN[:CKPT] ...] [--docs 24] [--out FILE.json]

The model normalises each head's query and key vector (a per-head RMS norm) before the dot product, so
only a vector's direction counts. If most of a head's vectors point the same way, that shared part is
one constant vector per head: it sets the head's default attention pattern and how sharp the pattern is.
A neuron that may fire on only a few percent of tokens cannot carry a constant, and the neuron module
has no constant term, so this asks three things:

1. Of the original vectors after the norm, what share of the second moment is the head's mean vector?
2. For a trained checkpoint: how far are the neurons' normalised vectors from the original ones, and how
   much of that difference is one constant vector per head?
3. What does the attention-pattern KL on held-out documents become if one constant vector per head is
   added to the neurons' output (the average of original minus neurons over cached tokens)? At the
   start of training this is a fair test of a better starting point. On a trained checkpoint it is not
   a fair test of training with such a constant, because the neurons have adapted to not having one.

Runs on the CPU (the model is loaded only up to the layer in question), so it can run while the GPU trains.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl, query_weight  # noqa: E402
from qkn.cache import ActCache  # noqa: E402

SKIP = 32  # query positions left out, as in the evaluation


class Moments:
    """Running sums over tokens for vectors a (original) and, optionally, b (neurons), both (tokens, heads, dim)."""

    def __init__(self):
        self.n = 0
        self.a1 = self.a2 = self.e1 = self.e2 = self.cos = None

    def add(self, a: torch.Tensor, b: torch.Tensor | None = None) -> None:
        a = a.double()
        parts = [a.sum(0), a.pow(2).sum((0, 2))]
        if b is not None:
            e = a - b.double()
            parts += [e.sum(0), e.pow(2).sum((0, 2)), F.cosine_similarity(a, b.double(), dim=-1).sum(0)]
        if self.n == 0:
            self.a1, self.a2 = parts[:2]
            if b is not None:
                self.e1, self.e2, self.cos = parts[2:]
        else:
            self.a1 += parts[0]; self.a2 += parts[1]
            if b is not None:
                self.e1 += parts[2]; self.e2 += parts[3]; self.cos += parts[4]
        self.n += len(a)

    def result(self) -> dict:
        """Per-head lists. ``constant_share``: |mean a|^2 / E|a|^2. With b: the error E|a - b|^2 as a multiple of
        the varying part of a (E|a - mean a|^2), the share of that error that is its own mean, the error left
        once that mean is taken off (same unit), and the mean cosine between a and b."""
        mean = self.a1 / self.n
        second = self.a2 / self.n
        varying = second - mean.pow(2).sum(-1)
        out = {"constant_share": (mean.pow(2).sum(-1) / second).tolist()}
        if self.e1 is not None:
            em, e2 = self.e1 / self.n, self.e2 / self.n
            out.update(error_over_varying=(e2 / varying).tolist(), error_constant_share=(em.pow(2).sum(-1) / e2).tolist(),
                       error_without_constant_over_varying=((e2 - em.pow(2).sum(-1)) / varying).tolist(),
                       cosine=(self.cos / self.n).tolist())
        return out


def mean_of(values: list[float]) -> float:
    return sum(values) / len(values)


def row(values: list[float], scale: float = 100.0) -> str:
    return " ".join(f"{scale * v:.0f}" for v in values) + f" | mean {scale * mean_of(values):.1f}"


def main() -> None:
    from transformers import AutoModelForCausalLM

    from train import build_from_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="run folders, optionally RUN:CKPT (default ckpt_last.pt)")
    ap.add_argument("--docs", type=int, default=24, help="held-out documents for the KL part")
    ap.add_argument("--seqs", type=int, default=100, help="cached sequences for the vector statistics and the constants")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    cache = ActCache(a.cache)
    name, layer = cache.meta["model"], cache.meta["layer"]
    toy = Path(name).exists()
    tag = "toy: " if toy else ""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1).eval()
    attn = get_attn(model, layer)
    hd = attn.head_dim
    weights = {"q": query_weight(attn).detach(), "k": attn.k_proj.weight.detach()}
    norms = {"q": attn.q_norm, "k": attn.k_norm}
    rows = np.linspace(0, cache.n_seq - 1, min(a.seqs, cache.n_seq)).astype(int)  # spread over the whole cache

    def tokens():
        for i in range(0, len(rows), 4):
            yield cache.read(rows[i:i + 4])[:, SKIP:].float().flatten(0, 1)

    def normed(side: str, v: torch.Tensor) -> torch.Tensor:
        return norms[side](v.unflatten(-1, (-1, hd)))

    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "layer": layer, "cached_sequences": len(rows),
           "heldout_docs": min(a.docs, len(cache.heldout)), "original": {}, "runs": []}
    print(f"{tag}original vectors after the per-head norm: share of the second moment that is the head's mean vector (%), per head")
    for side, label in (("q", "queries"), ("k", "keys")):
        m = Moments()
        for x in tokens():
            m.add(normed(side, x @ weights[side].T))
        res["original"][side] = m.result()
        print(f"{tag}  {label:8s} {row(res['original'][side]['constant_share'])}")

    inputs = [block_inputs(model, layer, d[None]) for d in cache.heldout[:a.docs]] if a.runs else []
    inputs = [(h.float(), tuple(p.float() for p in pos)) for h, pos in inputs]
    native = [attn_forward(attn, h, pos)[1] for h, pos in inputs]

    def kl(q_fn, k_fn) -> float:
        return mean_of([pattern_kl(lp0, attn_forward(attn, h, pos, q_fn, k_fn)[1])[:, :, SKIP:].mean().item()
                        for (h, pos), lp0 in zip(inputs, native)])

    for spec in a.runs:
        run, _, ckpt = spec.partition(":")
        ckpt = ckpt or "ckpt_last.pt"
        ck = torch.load(Path(run) / ckpt, map_location="cpu", weights_only=False)
        _, qn, kn = build_from_args(model, ck["args"])
        qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
        mods = {"q": qn.eval(), "k": kn.eval()}
        entry = {"run": run, "ckpt": ckpt, "train_tokens": ck["args"].get("tokens") if ckpt == "ckpt_last.pt" else None}
        print(f"{tag}{run}:{ckpt}")
        const = {}
        for side, label in (("q", "queries"), ("k", "keys")):
            m, total, n = Moments(), 0.0, 0
            for x in tokens():
                orig, ours = x @ weights[side].T, mods[side](x)
                m.add(normed(side, orig), normed(side, ours))
                total, n = total + (orig - ours).double().sum(0), n + len(x)
            const[side] = (total / n).float()
            s = entry[side] = m.result()
            print(f"{tag}  {label}: difference from the original, as % of the original's varying part: {row(s['error_over_varying'])}")
            print(f"{tag}     share of that difference that is one constant vector per head (%): {row(s['error_constant_share'])}")
            print(f"{tag}     difference left without that constant, % of the varying part: {row(s['error_without_constant_over_varying'])}")
            print(f"{tag}     mean cosine with the original (x100): {row(s['cosine'])}")
        fns = {"q": (qn, lambda h: qn(h) + const["q"]), "k": (kn, lambda h: kn(h) + const["k"])}
        entry["kl_attn_pattern"] = {
            "as_saved": kl(fns["q"][0], fns["k"][0]), "constant_on_queries": kl(fns["q"][1], fns["k"][0]),
            "constant_on_keys": kl(fns["q"][0], fns["k"][1]), "constant_on_both": kl(fns["q"][1], fns["k"][1])}
        print(f"{tag}  attention-pattern KL on {res['heldout_docs']} held-out documents: "
              + ", ".join(f"{k.replace('_', ' ')} {v:.4f}" for k, v in entry["kl_attn_pattern"].items()), flush=True)
        res["runs"].append(entry)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
