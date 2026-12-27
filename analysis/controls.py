"""Reference points for the two held-out KLs: what do crude changes to the same layer cost?

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python analysis/controls.py

Every control is a replacement for the attention block's output at one layer, computed from that
layer's native inputs. The rest of the model is native. Documents and conventions are those of
qkn.metrics.evaluate: KL(native || modified) in nats, next-token KL averaged over all positions,
attention-pattern KL averaged over heads and over query positions >= 32.

    native        the native layer recomputed by hand (noise floor, should be about 0)
    uniform       uniform attention over the allowed (causal) positions, native values
    first_token   every query attends to position 0 only, native values
    removed       block output set to zero
    mean_ablated  block output replaced by its mean vector over all held-out positions

The pattern KL of first_token is infinite (native attention has mass elsewhere), and removed and
mean_ablated have no pattern, so those entries are null. Writes runs/controls_L<layer>.json and
appends one entry to docs/LOG.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qkn.attn import (_native_q, attn_forward, block_inputs, decoder_layers, get_attn, pattern_kl,  # noqa: E402
                      swapped)
from qkn.cache import ActCache  # noqa: E402
from train import load_model, pick_device  # noqa: E402

CONTROLS = {
    "native": "native layer recomputed by hand (noise floor)",
    "uniform": "uniform attention over causal positions, native values",
    "first_token": "all attention on position 0, native values",
    "removed": "attention block output set to zero",
    "mean_ablated": "attention block output replaced by its mean over all held-out positions",
}


class ZeroQueries(torch.nn.Module):
    """Stand-in for q_proj (without gate): all-zero queries, so every attention score is equal."""

    def __init__(self, attn):
        super().__init__()
        self.width = attn.o_proj.in_features

    def forward(self, h):
        return h.new_zeros(*h.shape[:-1], self.width)


def attend(attn, h: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """Block output for a given log attention pattern, with native values, gate and output map."""
    B, T, _ = h.shape
    v = attn.v_proj(h).view(B, T, -1, attn.head_dim).transpose(1, 2)
    v = v.repeat_interleave(attn.num_key_value_groups, dim=1)
    out = (logp.exp().to(v.dtype) @ v).transpose(1, 2).reshape(B, T, -1)
    gate = _native_q(attn, h)[1]
    return attn.o_proj(out if gate is None else out * torch.sigmoid(gate))


def first_token_pattern(logp: torch.Tensor) -> torch.Tensor:
    out = torch.full_like(logp, float("-inf"))
    out[..., 0] = 0.0
    return out


def uniform_error(logp: torch.Tensor) -> float:
    """Largest deviation of a pattern from 1/(t+1) on positions 0..t and 0 after t."""
    T = logp.shape[-1]
    want = torch.ones(T, T, device=logp.device).tril() / torch.arange(1, T + 1, device=logp.device)[:, None]
    return (logp.exp() - want).abs().max().item()


@contextmanager
def block_output(attn, out: torch.Tensor):
    """Replace the attention block's output by ``out`` inside the model."""
    handle = attn.register_forward_hook(lambda mod, args, res: (out.to(res[0].dtype), *res[1:]))
    try:
        yield
    finally:
        handle.remove()


def residual_error(model, layer: int, ids: torch.Tensor, out: torch.Tensor) -> float:
    """Largest entry of |residual after the block - (residual before it + out)| with ``out`` hooked in."""
    lyr, box = decoder_layers(model)[layer], {}
    handles = [lyr.input_layernorm.register_forward_pre_hook(lambda m, a: box.update(before=a[0])),
               lyr.post_attention_layernorm.register_forward_pre_hook(lambda m, a: box.update(after=a[0]))]
    try:
        with block_output(lyr.self_attn, out):
            model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    return (box["after"] - (box["before"] + out)).abs().max().item()


def log_probs(model, ids: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(model(input_ids=ids).logits.float(), -1)


def next_token_kl(ln: torch.Tensor, ls: torch.Tensor) -> torch.Tensor:
    """KL(native || modified) at each position, as in evaluate()."""
    return (ln.exp() * (ln - ls)).sum(-1)


@torch.no_grad()
def mean_block_output(model, layer: int, ids: torch.Tensor, batch: int = 2) -> torch.Tensor:
    attn, dev = get_attn(model, layer), next(model.parameters()).device
    total = 0.0
    for chunk in ids.split(batch):
        h, pos = block_inputs(model, layer, chunk.to(dev))
        total = total + attn_forward(attn, h, pos)[0].cpu().double().sum((0, 1))
    return total / ids.numel()


@torch.no_grad()
def run_controls(model, layer: int, ids: torch.Tensor, batch: int = 2, skip: int = 32, verbose: bool = False) -> dict:
    attn, dev = get_attn(model, layer), next(model.parameters()).device
    dtype = attn.o_proj.weight.dtype
    mean = mean_block_output(model, layer, ids, batch).to(dtype).to(dev)
    zero_q = ZeroQueries(attn)
    pat = {"native": [], "uniform": []}
    kl = {name: [] for name in CONTROLS}
    ce = []
    checks = {"uniform_pattern_max_abs_error": 0.0, "uniform_attend_vs_attn_forward_max_abs_diff": 0.0}
    for i, chunk in enumerate(ids.split(batch)):
        chunk = chunk.to(dev)
        h, pos = block_inputs(model, layer, chunk)
        out_n, lp_n = attn_forward(attn, h, pos)
        out_u, lp_u = attn_forward(attn, h, pos, q_fn=zero_q)
        outs = {"native": out_n, "uniform": out_u, "first_token": attend(attn, h, first_token_pattern(lp_n)),
                "removed": torch.zeros_like(out_n), "mean_ablated": mean.expand_as(out_n)}
        lp_again = attn_forward(attn, h, pos)[1]
        for name, lp in (("native", lp_again), ("uniform", lp_u)):
            pat[name] += pattern_kl(lp_n, lp)[:, :, skip:].mean((1, 2)).tolist()
        checks["uniform_pattern_max_abs_error"] = max(checks["uniform_pattern_max_abs_error"], uniform_error(lp_u))
        checks["uniform_attend_vs_attn_forward_max_abs_diff"] = max(
            checks["uniform_attend_vs_attn_forward_max_abs_diff"], (attend(attn, h, lp_u) - out_u).abs().max().item())
        del lp_n, lp_u, lp_again

        ln = log_probs(model, chunk)
        ce += (-ln[:, :-1].gather(-1, chunk[:, 1:, None])).mean((1, 2)).tolist()
        for name, out in outs.items():
            with block_output(attn, out):
                ls = log_probs(model, chunk)
            kl[name] += next_token_kl(ln, ls).mean(1).tolist()
            del ls
        if i == 0:  # the hook puts exactly this output into the residual stream; and evaluate()'s own swap agrees
            checks["residual_max_abs_error"] = {n: residual_error(model, layer, chunk, o) for n, o in outs.items()}
            with swapped(attn, zero_q, attn.k_proj):
                ls = log_probs(model, chunk)
            checks["uniform_first_batch_kl_via_swapped_q_proj"] = next_token_kl(ln, ls).mean().item()
            checks["uniform_first_batch_kl_via_output_hook"] = sum(kl["uniform"]) / len(kl["uniform"])
            del ls
        del ln
        if verbose:
            print(f"  {min((i + 1) * batch, len(ids))}/{len(ids)} documents", flush=True)

    def avg(x):
        return sum(x) / len(x)

    res = {"documents": len(ids), "tokens": ids.numel(), "skipped_query_positions": skip,
           "units": "nats; KL(native || modified)", "cross_entropy_per_token": avg(ce)}
    for name, what in CONTROLS.items():
        t = torch.tensor(kl[name], dtype=torch.float64)
        res[name] = {"what": what, "kl_attn_pattern": avg(pat[name]) if name in pat else None,
                     "kl_next_token": t.mean().item(),
                     "kl_next_token_sem_over_docs": (t.std() / len(t) ** 0.5).item(),
                     "kl_next_token_over_cross_entropy": t.mean().item() / avg(ce)}
    res["first_token"]["note"] = "kl_attn_pattern is infinite: native attention has mass on other positions"
    res["checks"] = checks
    return res


def table(res: dict) -> str:
    rows = [f"{'control':<14}{'pattern KL':>12}{'next-token KL':>15}{'+/- sem':>10}{'% of CE':>9}"]
    for name in CONTROLS:
        r = res[name]
        p = "inf" if name == "first_token" else "-" if r["kl_attn_pattern"] is None else f"{r['kl_attn_pattern']:.4g}"
        rows.append(f"{name:<14}{p:>12}{r['kl_next_token']:>15.4g}{r['kl_next_token_sem_over_docs']:>10.2g}"
                    f"{100 * r['kl_next_token_over_cross_entropy']:>9.3g}")
    return "\n".join(rows + [f"mean next-token cross-entropy: {res['cross_entropy_per_token']:.4f} nats per token"])


def append_log(args, res: dict, out: Path) -> None:
    toy = "toy, " if Path(args.model).exists() else ""
    nums = "; ".join(
        f"{name}: " + (f"kl_attn_pattern {res[name]['kl_attn_pattern']:.4g}, "
                       if res[name]["kl_attn_pattern"] is not None else "")
        + f"kl_next_token {res[name]['kl_next_token']:.4g}" for name in CONTROLS)
    with (ROOT / "docs" / "LOG.md").open("a") as f:
        f.write(f"\n### {res['date']}: {toy}{args.model} layer {args.layer}, reference controls (no training)\n\n"
                f"- command: `python {' '.join(sys.argv)}`\n"
                f"- data: held-out ids of `{args.cache}`, {res['documents']} documents, {res['tokens']} tokens\n"
                f"- {toy}numbers: {nums}; cross-entropy {res['cross_entropy_per_token']:.4g} nats per token\n"
                f"- results: `{out}`\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--layer", type=int, default=12, help="0-indexed decoder layer")
    ap.add_argument("--cache", default="~/.cache/qkn/Qwen3-1.7B_L12", help="only its held-out ids are used")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    args = ap.parse_args()

    cache = ActCache(args.cache)
    if cache.meta["model"] != args.model:
        raise ValueError(f"cache holds token ids for {cache.meta['model']}, not {args.model}")
    model = load_model(args.model, getattr(torch, args.dtype)).to(pick_device(args.device)).eval()
    model.requires_grad_(False)
    res = {"model": args.model, "layer": args.layer, "date": date.today().isoformat(),
           "command": f"python {' '.join(sys.argv)}", "dtype": args.dtype,
           **run_controls(model, args.layer, cache.heldout, args.batch, verbose=True)}
    out = Path("runs") / f"controls_L{args.layer}.json"
    (ROOT / out).parent.mkdir(exist_ok=True)
    (ROOT / out).write_text(json.dumps(res, indent=2))
    print(table(res))
    print("checks:", json.dumps(res["checks"], indent=2))
    append_log(args, res, out)


if __name__ == "__main__":
    main()
