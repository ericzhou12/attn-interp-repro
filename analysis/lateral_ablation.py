"""Which part of the second pass does a two-pass run depend on? Switch parts off and re-measure.

    python analysis/lateral_ablation.py RUN_DIR --cache DIR [--ckpt ckpt_last.pt] [--docs 24] [--out FILE.json]

A two-pass neuron (train.py --lateral) makes a first guess z1 from its own read u of the input, then fires on
u + (S z1) + b, where S[a, m] is the learned amount neuron m of the same head adds to neuron a's input for every unit
it fired in the first guess. This takes one trained checkpoint, changes nothing in it, and evaluates the attention
pattern on the held-out documents with parts of that second pass switched off on both the query and the key side:

- ``as trained``: nothing switched off. Must reproduce the run's own attention-pattern KL.
- ``no recruits``: a neuron that did not fire in the first guess is kept silent. The neurons that fired in both
  passes keep their second-pass values.
- ``no silencing``: only the positive entries of S are used, so no neuron is pushed down by another.
- ``no pushing up``: only the negative entries of S are used, so no neuron is pushed up by another.
- ``second pass off``: S z1 is left out, so each neuron fires on u + b, its own read with the second pass's bias.
- ``first guess as the output``: z1 itself is written out in place of the second firing.

For each it reports the attention-pattern KL to the original layer and the neurons firing per token, because a
variant that fires fewer neurons is worse for that reason alone (the firing-count line in docs/REPORT.md).

What it can show: how much the trained layer leans on each part. What it cannot show: how good a layer trained
without that part would be. The layer was trained with the whole second pass in place and had no reason to work
without it; the matched run without a second pass is the answer to that question.

Loads the model up to the layer only, so it runs on the CPU while the GPU is busy (a few minutes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl  # noqa: E402
from qkn.cache import ActCache  # noqa: E402

SKIP = 32  # query positions below this are left out, as in qkn.metrics.evaluate
VARIANTS = ["as trained", "no recruits", "no silencing", "no pushing up", "second pass off", "first guess as the output"]


def variant_z(mod, x: torch.Tensor, variant: str) -> torch.Tensor:
    """Activations (..., heads, neurons) of a folded two-pass module with part of its second pass switched off."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if not getattr(mod, "lateral", False) or mod.pin:
        raise ValueError("needs a two-pass module in its saved (folded) form")
    u = mod._linear(x)
    z1 = mod._first_pass(u)
    if variant == "first guess as the output":
        return z1
    if variant == "second pass off":
        return F.relu(u + mod.b)
    S = mod.S
    if variant == "no silencing":
        S = S.clamp(min=0)
    elif variant == "no pushing up":
        S = S.clamp(max=0)
    z = F.relu(u + torch.einsum("...hm,hnm->...hn", z1, S) + mod.b)
    return z * (z1 > 0) if variant == "no recruits" else z


def variant_fn(mod, variant: str, counts: list):
    """A stand-in for the module's forward that also notes how many neurons fired per token (positions from SKIP on)."""
    def f(h: torch.Tensor) -> torch.Tensor:
        z = variant_z(mod, h, variant)
        counts.append((z[:, SKIP:] > 0).float().sum(-1).mean().item())
        out = torch.einsum("...hn,hnk->...hk", z, mod.directions())
        if mod.out_bias:
            out = out + mod.c
        return out.flatten(-2).to(h.dtype)
    return f


def main() -> None:
    from transformers import AutoModelForCausalLM

    from train import build_from_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--docs", type=int, default=24)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    cache = ActCache(a.cache)
    name, layer = cache.meta["model"], cache.meta["layer"]
    toy = Path(name).exists()
    tag = "toy: " if toy else ""
    ck = torch.load(Path(a.run) / a.ckpt, map_location="cpu", weights_only=False)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1).eval()
    attn = get_attn(model, layer)
    _, qn, kn = build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    qn, kn = qn.eval(), kn.eval()
    inputs = [block_inputs(model, layer, d[None]) for d in cache.heldout[:a.docs]]
    inputs = [(h.float(), tuple(p.float() for p in pos)) for h, pos in inputs]
    native = [attn_forward(attn, h, pos)[1] for h, pos in inputs]
    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "layer": layer, "run": a.run, "ckpt": a.ckpt,
           "heldout_docs": len(inputs), "variants": []}
    base = None
    for variant in VARIANTS:
        qc, kc = [], []
        rows = torch.cat([pattern_kl(lp0, attn_forward(attn, h, pos, variant_fn(qn, variant, qc), variant_fn(kn, variant, kc))[1])[0, :, SKIP:]
                          for (h, pos), lp0 in zip(inputs, native)], dim=1)
        kl = rows.double().mean().item()
        base = kl if base is None else base
        entry = {"variant": variant, "kl_attn_pattern": kl, "against_as_trained": kl / base - 1,
                 "q_firing_per_token": sum(qc) / len(qc), "k_firing_per_token": sum(kc) / len(kc),
                 "per_head": rows.double().mean(1).tolist()}
        res["variants"].append(entry)
        print(f"{tag}{variant:27s} attention-pattern KL {kl:.4f} ({100 * entry['against_as_trained']:+.0f}%), "
              f"firing {entry['q_firing_per_token']:.1f} / {entry['k_firing_per_token']:.1f} per token")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
