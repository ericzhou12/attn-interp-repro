"""Is a run better on every head, or only on a few? Attention-pattern KL head by head.

    python analysis/per_head_kl.py RUN_DIR [RUN_DIR ...] --cache DIR [--docs 24] [--out FILE.json]

The usual evaluation reports one attention-pattern KL: the mean over heads and attention rows. A lower mean can
come from every head improving a little or from a few heads improving a lot, and from typical rows or from a
few bad ones. This evaluates each run's last checkpoint on the held-out documents and reports the KL of every
query head, how the per-row KL is spread (median, 90th and 99th percentile, the share of all KL carried by the
worst tenth of rows), and for each head how much of its attention the original puts on the first token and how
spread out its patterns are (entropy), so a difference between runs can be set against what kind of head it is.
With two or more runs the first is the reference and each other run's change is printed per head.

Loads the model up to the layer only, so it runs on the CPU while the GPU trains (about a minute for two runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl  # noqa: E402
from qkn.cache import ActCache  # noqa: E402

SKIP = 32  # query positions below this are left out, as in qkn.metrics.evaluate


def row_stats(rows: torch.Tensor) -> dict:
    """Spread of the per-row KL. ``rows`` is (heads, attention rows)."""
    flat = rows.flatten().double()
    worst = flat.sort(descending=True).values[: max(1, flat.numel() // 10)]
    thin = flat[:: max(1, flat.numel() // 200_000)]  # torch.quantile has a size limit
    return {"per_head": rows.double().mean(1).tolist(), "mean": flat.mean().item(), "median_row": flat.median().item(),
            "p90_row": thin.quantile(0.9).item(), "p99_row": thin.quantile(0.99).item(),
            "share_of_kl_in_worst_tenth_of_rows": (worst.sum() / flat.sum().clamp_min(1e-30)).item()}


def main() -> None:
    from transformers import AutoModelForCausalLM

    from train import build_from_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cache", required=True)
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
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1).eval()
    attn = get_attn(model, layer)
    inputs = [block_inputs(model, layer, d[None]) for d in cache.heldout[:a.docs]]
    inputs = [(h.float(), tuple(p.float() for p in pos)) for h, pos in inputs]
    native = [attn_forward(attn, h, pos)[1] for h, pos in inputs]
    first = torch.stack([lp[0, :, SKIP:, 0].exp().mean(-1) for lp in native]).mean(0)
    entropy = torch.stack([-(lp.exp() * lp.clamp_min(-50)).sum(-1)[0, :, SKIP:].mean(-1) for lp in native]).mean(0)
    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "layer": layer, "heldout_docs": len(inputs),
           "original": {"first_token_mass": first.tolist(), "entropy": entropy.tolist()}, "runs": []}
    for run in a.runs:
        ck = torch.load(Path(run) / "ckpt_last.pt", map_location="cpu", weights_only=False)
        _, qn, kn = build_from_args(model, ck["args"])
        qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
        rows = torch.cat([pattern_kl(lp0, attn_forward(attn, h, pos, qn.eval(), kn.eval())[1])[0, :, SKIP:]
                          for (h, pos), lp0 in zip(inputs, native)], dim=1)
        s = row_stats(rows)
        res["runs"].append({"run": run, **s})
        print(f"{tag}{run}: mean {s['mean']:.4f}, median row {s['median_row']:.4f}, 90th pct {s['p90_row']:.4f}, "
              f"99th pct {s['p99_row']:.4f}, worst tenth of rows carries {100 * s['share_of_kl_in_worst_tenth_of_rows']:.0f}% of the KL")
    ref = res["runs"][0]["per_head"]
    print(f"{tag}head  on first token  entropy  " + "  ".join(f"run {i}" + ("        " if i else "  ") for i in range(len(a.runs))))
    for h in range(len(ref)):
        cells = [f"{ref[h]:.4f}"] + [f"{r['per_head'][h]:.4f} ({100 * (r['per_head'][h] / ref[h] - 1):+.0f}%)" for r in res["runs"][1:]]
        print(f"{tag}{h:4d}  {100 * first[h]:13.0f}%  {entropy[h]:7.2f}  " + "  ".join(cells))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
