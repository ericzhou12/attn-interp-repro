"""Train sparse query/key neurons on one attention layer, with the rest of the model frozen.

Local objective (no next-token logits involved): match the native layer's attention
pattern and attention block output, with a cap on each neuron's firing rate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from qkn.attn import (attn_forward, block_inputs, full_attention_layers, get_attn, n_query_heads,
                      pattern_kl, query_weight)
from qkn.data import batches, heldout_and_train
from qkn.metrics import evaluate
from qkn.neurons import HeadNeurons, init_split_sign_ica, n_params, rate_cap_penalty


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_factor(step: int, total: int, warmup: float = 0.02, cooldown: float = 0.25) -> float:
    """Linear warmup, flat, then cosine cooldown over the last quarter."""
    x = step / max(total, 1)
    if x < warmup:
        return x / warmup
    if x > 1 - cooldown:
        return 0.5 * (1 + math.cos(math.pi * (x - (1 - cooldown)) / cooldown))
    return 1.0


def load_model(name: str, dtype):
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except Exception as err:  # multimodal checkpoints without a causal-LM mapping
        from transformers import AutoModelForImageTextToText
        print(f"AutoModelForCausalLM failed ({type(err).__name__}); loading the full multimodal model")
        return AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)


def build(model, layer: int, neurons_per_head: int | None):
    attn = get_attn(model, layer)
    d, hd = attn.k_proj.in_features, attn.head_dim
    n = neurons_per_head or 2 * hd
    qn = HeadNeurons(d, n_query_heads(attn), hd, n)
    kn = HeadNeurons(d, attn.k_proj.out_features // hd, hd, n)
    return attn, qn, kn


def append_log(args, log: dict, out: Path) -> None:
    """One entry in docs/LOG.md per finished run: command, model, data, numbers, date."""
    path = Path(__file__).parent / "docs" / "LOG.md"
    if not path.exists():
        return
    toy = "toy, " if Path(args.model).exists() else ""
    last = log["evals"][-1]
    keys = ["kl_next_token", "kl_attn_pattern", "attn_output_nmse", "q_neurons_active_per_token",
            "k_neurons_active_per_token", "q_dead_fraction", "k_dead_fraction"]
    nums = ", ".join(f"{k} {last[k]:.4g}" for k in keys if k in last)
    data = args.data_files or f"{args.dataset} {args.dataset_name}"
    with path.open("a") as f:
        f.write(f"\n### {date.today().isoformat()}: {toy}{args.model} layer {args.layer}, cap {args.rate_cap:g}, "
                f"seed {args.seed}\n\n- command: `python {' '.join(sys.argv)}`\n- data: {data}, "
                f"{last['train_tokens'] / 1e6:.2f}M training tokens, {last['tokens']} held-out tokens\n"
                f"- {toy}numbers: {nums}\n- results: `{out / 'results.json'}`\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--layer", type=int, default=12, help="0-indexed decoder layer")
    ap.add_argument("--neurons-per-head", type=int, default=None, help="default: 2 x head_dim")
    ap.add_argument("--rate-cap", type=float, default=0.07)
    ap.add_argument("--tokens", type=float, default=100e6, help="training tokens")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-out", type=float, default=1.0, help="weight of the block-output term")
    ap.add_argument("--w-rate", type=float, default=100.0, help="weight of the rate-cap term")
    ap.add_argument("--calib-tokens", type=int, default=200_000)
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    ap.add_argument("--dataset-name", default="sample-10BT")
    ap.add_argument("--data-files", default=None, help="local files, e.g. with --dataset text --dataset-name ''")
    ap.add_argument("--split", default="train")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--heldout-docs", type=int, default=24)
    ap.add_argument("--eval-every", type=float, default=10e6, help="tokens between evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = pick_device(args.device)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, getattr(torch, args.dtype)).to(dev).eval()
    model.requires_grad_(False)
    out = Path(args.out or f"runs/{args.model.split('/')[-1]}_L{args.layer}_cap{args.rate_cap:g}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    attn, qn, kn = build(model, args.layer, args.neurons_per_head)
    native = query_weight(attn).numel() + attn.k_proj.weight.numel()
    budget = n_params(qn, kn) / native
    print(f"device={dev}  layer={args.layer} (softmax layers: {full_attention_layers(model)})  "
          f"heads={qn.n_heads}q/{kn.n_heads}k x {qn.head_dim}d, {qn.n_neurons} neurons each  "
          f"neuron params = {100 * budget:.1f}% of native Q+K")

    held, texts = heldout_and_train(tok, args.dataset, args.dataset_name or None, args.split, args.text_field,
                                    args.seq_len, args.heldout_docs, args.data_files)
    stream = batches(tok, texts, args.seq_len, args.batch)

    # calibration activations for the ICA init, skipping the first 16 positions of each sequence
    calib = []
    while sum(c.shape[0] for c in calib) < args.calib_tokens:
        h, _ = block_inputs(model, args.layer, next(stream).to(dev))
        calib.append(h[:, 16:].flatten(0, 1).float().cpu())
    calib = torch.cat(calib)[: args.calib_tokens]
    t0 = time.time()
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=None, seed=args.seed)
    qn.to(dev); kn.to(dev)
    log = {"args": vars(args), "param_budget": budget, "evals": []}
    exact = evaluate(model, args.layer, qn, kn, held[:4])
    log["init_zero_bias"] = exact
    print(f"ICA init {time.time() - t0:.0f}s. zero-bias check: attn KL {exact['kl_attn_pattern']:.2e}, "
          f"next-token KL {exact['kl_next_token']:.2e}")
    # now set biases for the target firing rate
    for mod in (qn, kn):
        pre = torch.cat([mod.pre(c.to(dev)).cpu() for c in calib[:100_000].split(4096)])
        mod.b.data.copy_((-torch.quantile(pre, 1.0 - args.rate_cap, dim=0)).to(mod.b))
    del calib
    ev = evaluate(model, args.layer, qn, kn, held)
    ev["train_tokens"] = 0
    log["evals"].append(ev)
    print("after bias init:", json.dumps(ev))

    opt = torch.optim.AdamW([
        {"params": [qn.W, qn.D, kn.W, kn.D], "lr": args.lr},
        {"params": [qn.b, kn.b, qn.g, kn.g], "lr": args.lr},
    ], betas=(0.9, 0.95), weight_decay=0.0)
    per_step = args.batch * args.seq_len
    total = int(args.tokens // per_step)
    next_eval = args.eval_every
    t0 = time.time()
    for step in range(total):
        ids = next(stream).to(dev)
        with torch.no_grad():
            h, pos = block_inputs(model, args.layer, ids)
            out_n, lp_n = attn_forward(attn, h, pos)
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        l_attn = pattern_kl(lp_n, lp_s).mean()
        l_out = F.mse_loss(out_s.float(), out_n.float()) / out_n.float().var()
        l_rate = rate_cap_penalty(qn.last_pre, args.rate_cap) + rate_cap_penalty(kn.last_pre, args.rate_cap)
        loss = l_attn + args.w_out * l_out + args.w_rate * l_rate
        f = lr_factor(step, total)
        for gp in opt.param_groups:
            gp["lr"] = args.lr * f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        seen = (step + 1) * per_step
        if step % 20 == 0:
            rate = (step + 1) * per_step / (time.time() - t0)
            print(f"step {step}/{total} tok {seen / 1e6:.2f}M  attn_kl {l_attn.item():.4f}  out {l_out.item():.4f}  "
                  f"rate_pen {l_rate.item():.5f}  {rate:.0f} tok/s", flush=True)
        if seen >= next_eval or step == total - 1:
            next_eval += args.eval_every
            ev = evaluate(model, args.layer, qn, kn, held)
            ev["train_tokens"] = seen
            log["evals"].append(ev)
            print("eval:", json.dumps(ev), flush=True)
            torch.save({"qn": qn.state_dict(), "kn": kn.state_dict(), "args": vars(args)}, out / "ckpt_last.pt")
            (out / "results.json").write_text(json.dumps(log, indent=2))
    (out / "results.json").write_text(json.dumps(log, indent=2))
    append_log(args, log, out)
    print(f"done. results in {out / 'results.json'}")


if __name__ == "__main__":
    main()
