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
from qkn.cache import ActCache
from qkn.data import batches, heldout_and_train
from qkn.metrics import evaluate
from qkn.neurons import (CAP_GAIN, CapController, balance_penalty, init_split_sign_ica, key_cap, make_neurons,
                         n_params, rate_cap_penalty)
from qkn.optim import ADJUST_LR_FNS, make_optimizer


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


def build(model, layer: int, neurons_per_head: int | None, enc_rank: int | None = None,
          freeze_proj: bool = False, pin: str = "none", act: str = "relu", jump_eps: float | None = None,
          out_bias: bool = False, enc_hidden: int | None = None, cap_mode: str = "penalty",
          experts: int | None = None, lateral: bool = False):
    """The layer's attention module and fresh (uninitialised) query and key neuron modules.

    neurons_per_head: default 2 x head_dim; either even and at most 2 x head_dim, or a multiple
        2 x head_dim x m (m >= 2 split-sign bases).
    enc_rank: None for the full encoder W, else a factored encoder U P of that rank (<= head_dim).
    freeze_proj: keep P at its initial value (factored encoder only).
    pin: sides whose pre-activations are standardised during training ("none", "k" or "qk").
    act, jump_eps: activation function, and the jump's gradient window (None: the default in qkn/neurons.py).
    out_bias: add a trained constant vector per head to the output.
    enc_hidden: width of a hidden encoder layer per side (None: none); full encoder and relu only.
    cap_mode: how the rate cap is enforced in training ("penalty" or "control"); the modules are the same, but
        "control" does not support the jump activation.
    experts: split each head's neurons into this many blocks, one of which a trained router picks per token.
    lateral: fire in two passes, the second read adding S z1 from the first pass's activations (full encoder, relu,
        no experts).
    """
    if cap_mode not in ("penalty", "control"):
        raise ValueError(f"cap_mode must be penalty or control, got {cap_mode}")
    if cap_mode == "control" and act != "relu":
        raise ValueError("--cap-mode control does not support --act jump")
    attn = get_attn(model, layer)
    d, hd = attn.k_proj.in_features, attn.head_dim
    n = neurons_per_head or 2 * hd
    if n % 2 or n <= 0 or (n > 2 * hd and n % (2 * hd)):
        raise ValueError(f"neurons_per_head must be even and at most 2 x head_dim = {2 * hd}, or a multiple of "
                         f"{2 * hd} (one split-sign basis each), got {n}")
    if enc_rank is not None and not 0 < enc_rank <= hd:
        raise ValueError(f"enc_rank must be in 1..head_dim = {hd}, got {enc_rank} (larger ranks are not supported)")
    qn = make_neurons(d, n_query_heads(attn), hd, n, enc_rank, freeze_proj, pin == "qk", act, jump_eps,
                      out_bias, enc_hidden, experts, lateral)
    kn = make_neurons(d, attn.k_proj.out_features // hd, hd, n, enc_rank, freeze_proj, pin in ("k", "qk"),
                       act, jump_eps, out_bias, enc_hidden, experts, lateral)
    return attn, qn, kn


def build_from_args(model, cfg):
    """build() from a checkpoint's saved args (a dict or Namespace). Fields that older
    checkpoints lack (enc_rank, freeze_proj, act, out_bias, enc_hidden, cap_mode, experts, lateral) take their defaults. ``pin`` is ignored on purpose: it
    says how a run was trained, and checkpoints hold the folded, plain form of a pinned module."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
    return build(model, get("layer"), get("neurons_per_head"), get("enc_rank"), bool(get("freeze_proj", False)),
                 act=get("act") or "relu", jump_eps=get("jump_eps"), out_bias=bool(get("out_bias", False)),
                 enc_hidden=get("enc_hidden"), cap_mode=get("cap_mode") or "penalty", experts=get("experts"),
                 lateral=bool(get("lateral", False)))


def variant_suffix(neurons_per_head: int | None, enc_rank: int | None, freeze_proj: bool, head_dim: int,
                   pin: str = "none", act: str = "relu", jump_eps: float | None = None, opt: str = "adamw",
                   out_bias: bool = False, enc_hidden: int | None = None, cap_mode: str = "penalty",
                   experts: int | None = None, rate_cap_k: float | None = None, lateral: bool = False) -> str:
    """'' for the default variant, else e.g. '_n192_r128_frozenP' or '_pink_jump_muon'."""
    s = ""
    if neurons_per_head and neurons_per_head != 2 * head_dim:
        s += f"_n{neurons_per_head}"
    if enc_rank is not None:
        s += f"_r{enc_rank}"
    if freeze_proj:
        s += "_frozenP"
    if pin != "none":
        s += f"_pin{pin}"
    if act != "relu":
        s += f"_{act}" + ("" if jump_eps is None else f"_eps{jump_eps:g}")
    if opt != "adamw":
        s += f"_{opt}"
    if out_bias:
        s += "_obias"
    if enc_hidden is not None:
        s += f"_ench{enc_hidden}"
    if cap_mode == "control":
        s += "_capctl"
    if experts:
        s += f"_exp{experts}"
    if rate_cap_k is not None:
        s += f"_capk{rate_cap_k:g}"
    if lateral:
        s += "_lat"
    return s


def describe_variant(qn) -> str:
    enc = "full encoder W" if qn.enc_rank is None else (
        f"factored encoder U P, rank {qn.enc_rank}" + (", P frozen" if qn.freeze_proj else ""))
    bases = qn.n_neurons // (2 * qn.head_dim)
    return f"{qn.n_neurons} neurons/head" + (f" ({bases} split-sign bases)" if bases > 1 else "") + f", {enc}" + (
        f", jump activation (window {qn.jump_eps:g} spreads)" if qn.act == "jump" else "") + (
        ", trained output offset" if qn.out_bias else "") + (
        f", hidden encoder layer of {qn.enc_hidden}" if getattr(qn, "enc_hidden", None) else "") + (
        f", {qn.experts} routed blocks of {qn.n_neurons // qn.experts}" if qn.experts else "") + (
        ", two passes with lateral weights S" if getattr(qn, "lateral", False) else "")


def block_shares(mod) -> str:
    """Share of the (token, head) pairs each block got in the module's last forward pass, averaged over heads, and
    the smallest share of any one head's block."""
    share = mod.last_route.detach().flatten(0, -3).mean(0)
    return " ".join(f"{v:.3f}" for v in share.mean(0).tolist()) + f" (min {share.min().item():.3f})"


def param_breakdown(qn, kn) -> dict:
    """Stored parameter counts per module and name, plus totals (frozen P included in total)."""
    out = {}
    for side, mod in (("q", qn), ("k", kn)):
        for name, p in mod.named_parameters():
            out[f"{side}.{name}"] = p.numel()
    out["trainable"] = sum(p.numel() for m in (qn, kn) for p in m.parameters() if p.requires_grad)
    out["total"] = n_params(qn, kn)
    return out


def tilde(text) -> str:
    """The repo is public, so what a run writes says `~` where the home folder's path would be."""
    return str(text).replace(str(Path.home()), "~")


def write_results(out: Path, log: dict) -> None:
    (out / "results.json").write_text(tilde(json.dumps(log, indent=2)))


def save_ckpt(qn, kn, args, path: Path) -> None:
    """Weights in plain form (pinning folded away; args["pin"] still says it was used) and the run's args."""
    torch.save({"qn": qn.folded().state_dict(), "kn": kn.folded().state_dict(), "args": vars(args)}, path)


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
    cached = ""
    if "cache" in log:
        c = log["cache"]
        cached = (f" ({c['epochs']:.2f} epochs over {c['unique_tokens'] / 1e6:.2f}M unique cached tokens "
                  f"from `{c['dir']}`)")
    variant = (f"- variant: {log.get('variant', 'baseline')}; neuron params {100 * log['param_budget']:.1f}% of "
               f"native Q+K ({log.get('total_params', '?')} stored, {log.get('trainable_params', '?')} trained)"
               + "".join(f"; basis {b} median |cos| with earlier bases {sorted(v)[len(v) // 2]:.3f} (middle key head)"
                         + (f", rotated for key heads {log['init']['rotated_fallback'][b]}"
                            if b in log["init"]["rotated_fallback"] else "")
                         for b, v in log.get("init", {}).get("basis_similarity", {}).items()) + "\n")
    entry = (f"\n### {date.today().isoformat()}: {toy}{args.model} layer {args.layer}, cap {args.rate_cap:g}, "
             + (f"key cap {args.rate_cap_k:g}, " if getattr(args, "rate_cap_k", None) is not None else "") +
             f"seed {args.seed}\n\n- command: `python {' '.join(sys.argv)}`\n{variant}- data: {data}, "
             f"{last['train_tokens'] / 1e6:.2f}M training tokens{cached}, {last['tokens']} held-out tokens\n"
             f"- {toy}numbers: {nums}\n- results: `{out / 'results.json'}`\n")
    with path.open("a") as f:
        f.write(tilde(entry))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--layer", type=int, default=12, help="0-indexed decoder layer")
    ap.add_argument("--neurons-per-head", type=int, default=None,
                    help="default: 2 x head_dim; smaller (even) values keep the highest-variance ICA axes")
    ap.add_argument("--enc-rank", type=int, default=None,
                    help="factor each head's encoder as U P with P of this rank (<= head_dim); default: full W")
    ap.add_argument("--freeze-proj", action="store_true", help="with --enc-rank: do not train P")
    ap.add_argument("--rate-cap", type=float, default=0.07)
    ap.add_argument("--pin", default="none", choices=["none", "k", "qk"],
                    help="standardise the pre-activations of the key (k) or of both (qk) sides' neurons during training")
    ap.add_argument("--act", default="relu", choices=["relu", "jump"],
                    help="jump: a neuron that is on passes its whole pre-bias value, not the part above its threshold")
    ap.add_argument("--jump-eps", type=float, default=None,
                    help="with --act jump: width of the threshold's gradient window, in units of each neuron's "
                         "spread at initialisation (default 0.1)")
    ap.add_argument("--out-bias", action="store_true",
                    help="add a trained constant vector to each head's output, started at the mean the neurons miss")
    ap.add_argument("--tokens", type=float, default=100e6, help="training tokens")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4, help="chosen by a 5M-token check, see docs/LOG.md")
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon"],
                    help="optimizer for the weight matrices (W or U/P, and D); everything else always uses AdamW")
    ap.add_argument("--lr-mat", type=float, default=None, help="learning rate of the weight matrices; default: --lr")
    ap.add_argument("--muon-adjust-lr", default="original", choices=ADJUST_LR_FNS,
                    help="torch.optim.Muon's adjust_lr_fn, applied to each head's matrix shape")
    ap.add_argument("--fix-norm", action="store_true",
                    help="after each step, rescale each head's weight matrices to their Frobenius norm at the start")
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
    ap.add_argument("--cache", default=None, help="directory written by cache_acts.py: train from saved layer inputs")
    ap.add_argument("--enc-hidden", type=int, default=None,
                    help="width H of a hidden layer per side: each neuron reads W x + W2 gelu(V x + v0), W2 from zero")
    ap.add_argument("--cap-mode", default="penalty", choices=["penalty", "control"],
                    help="control: no rate penalty and no gradient on the biases; after each step every bias is moved "
                         "so its neuron fires on --rate-cap of tokens on average (qkn/neurons.py CapController)")
    ap.add_argument("--cap-gain", type=float, default=None,
                    help=f"with --cap-mode control: share of the estimated bias error corrected per step "
                         f"(default {CAP_GAIN:g})")
    ap.add_argument("--experts", type=int, default=None,
                    help="split each head's neurons into this many equal blocks; a trained router sends each token to "
                         "one block and only that block fires (default: off)")
    ap.add_argument("--w-balance", type=float, default=10.0,
                    help="with --experts: weight of the term that keeps the blocks' token shares equal (KL from the "
                         "batch's shares to equal ones); 10 chosen by a toy check, see README")
    ap.add_argument("--rate-cap-k", type=float, default=None,
                    help="firing-rate cap of the key neurons; --rate-cap then caps the query neurons only "
                         "(default: --rate-cap for both sides)")
    ap.add_argument("--lateral", action="store_true",
                    help="fire in two passes: a second read adds S z1, the first pass's activations through a trained "
                         "per-head neuron-to-neuron matrix S that starts at zero (default: off)")
    args = ap.parse_args()
    if args.freeze_proj and args.enc_rank is None:
        raise SystemExit("--freeze-proj needs --enc-rank")
    if args.jump_eps is not None and args.act != "jump":
        raise SystemExit("--jump-eps needs --act jump")
    if args.enc_hidden is not None and (args.enc_rank is not None or args.act == "jump" or args.fix_norm
                                        or args.enc_hidden < 1):
        raise SystemExit("--enc-hidden needs a positive width and does not combine with --enc-rank, --act jump or --fix-norm")
    if args.cap_gain is not None and args.cap_mode != "control":
        raise SystemExit("--cap-gain needs --cap-mode control")
    if args.rate_cap_k is not None and not 0 < args.rate_cap_k < 1:
        raise SystemExit(f"--rate-cap-k must be between 0 and 1, got {args.rate_cap_k:g}")
    cap_k = key_cap(args)  # the key neurons' cap; --rate-cap is the query neurons'
    if args.cap_mode == "control":
        args.cap_gain = CAP_GAIN if args.cap_gain is None else args.cap_gain  # so the run records the value it used
    if args.experts is not None and (args.enc_rank is not None or args.act != "relu" or args.enc_hidden is not None):
        raise SystemExit("--experts works with the full encoder and --act relu only, not --enc-rank, --act jump or "
                         "--enc-hidden")
    if args.lateral and (args.enc_rank is not None or args.act != "relu" or args.fix_norm or args.experts is not None):
        raise SystemExit("--lateral works with the full encoder and --act relu only, not --enc-rank, --act jump, "
                         "--fix-norm or --experts")
    cache = ActCache(args.cache) if args.cache else None
    if cache:
        for k in ("model", "layer", "seq_len", "heldout_docs"):
            if cache.meta[k] != getattr(args, k):
                raise SystemExit(f"--cache was made with {k}={cache.meta[k]}, this run has {getattr(args, k)}")
        for k in ("dataset", "dataset_name", "data_files", "split", "text_field"):
            setattr(args, k, cache.meta[k])  # so the run records the data it really used

    torch.manual_seed(args.seed)
    dev = pick_device(args.device)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, getattr(torch, args.dtype)).to(dev).eval()
    model.requires_grad_(False)
    try:
        attn, qn, kn = build(model, args.layer, args.neurons_per_head, args.enc_rank, args.freeze_proj,
                             args.pin, args.act, args.jump_eps, args.out_bias, args.enc_hidden, args.cap_mode,
                             args.experts, args.lateral)
    except ValueError as err:
        raise SystemExit(str(err))
    suffix = variant_suffix(args.neurons_per_head, args.enc_rank, args.freeze_proj, qn.head_dim,
                            args.pin, args.act, args.jump_eps, args.opt, args.out_bias, args.enc_hidden,
                            args.cap_mode, args.experts, args.rate_cap_k, args.lateral)
    if args.act == "jump":
        args.jump_eps = qn.jump_eps  # so the run records the value it used
    args.variant = suffix.lstrip("_") or "baseline"
    out = Path(args.out or f"runs/{args.model.split('/')[-1]}_L{args.layer}_cap{args.rate_cap:g}_seed{args.seed}{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    native = query_weight(attn).numel() + attn.k_proj.weight.numel()
    counts = param_breakdown(qn, kn)
    budget = counts["total"] / native
    print(f"device={dev}  layer={args.layer} (softmax layers: {full_attention_layers(model)})  "
          f"heads={qn.n_heads}q/{kn.n_heads}k x {qn.head_dim}d, variant {args.variant}: {describe_variant(qn)}")
    print("neuron params: " + ", ".join(f"{k} {v:,}" for k, v in counts.items() if "." in k))
    print(f"neuron params = {counts['total']:,} stored ({counts['trainable']:,} trained) against {native:,} native "
          f"Q+K = {100 * budget:.1f}% (trained {100 * counts['trainable'] / native:.1f}%)")

    per_step = args.batch * args.seq_len
    total = int(args.tokens // per_step)
    if cache:
        held, dtype = cache.heldout, attn.k_proj.weight.dtype
        pos = tuple(p.to(dev, dtype) for p in cache.pos)
        calib_inputs = (cache.read(range(i, min(i + args.batch, cache.n_seq)))
                        for i in range(0, cache.n_seq, args.batch))
        train_inputs = ((h.to(dev).to(dtype), pos) for h in cache.shuffled(args.batch, total, args.seed))
        n_calib = min(args.calib_tokens, cache.n_seq * (args.seq_len - 16))
        epochs = total * per_step / cache.tokens
        print(f"cache {tilde(cache.path)}: {cache.tokens} unique tokens, {epochs:.2f} epochs"
              + (" (the data repeats)" if epochs > 1 else "") + f", {n_calib} calibration tokens")
    else:
        held, texts = heldout_and_train(tok, args.dataset, args.dataset_name or None, args.split, args.text_field,
                                        args.seq_len, args.heldout_docs, args.data_files)
        stream = batches(tok, texts, args.seq_len, args.batch)
        train_inputs = (block_inputs(model, args.layer, ids.to(dev)) for ids in stream)
        calib_inputs = (h for h, _ in train_inputs)
        n_calib = args.calib_tokens

    # calibration activations for the ICA init, skipping the first 16 positions of each sequence
    calib = []
    while sum(c.shape[0] for c in calib) < n_calib:
        h = next(calib_inputs)
        calib.append(h[:, 16:].flatten(0, 1).float().cpu())
    calib = torch.cat(calib)[:n_calib]
    t0 = time.time()
    init_info = init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=None,
                                    seed=args.seed)
    for b, sims in init_info["basis_similarity"].items():
        rot = init_info["rotated_fallback"].get(b, [])
        print(f"basis {b}: median largest |cos| with earlier bases (whitened), per key head: "
              + " ".join(f"{x:.3f}" for x in sims) + (f"; rotated fallback for key heads {rot}" if rot else ""))
    qn.to(dev); kn.to(dev)
    log = {"args": vars(args), "variant": f"{args.variant} ({describe_variant(qn)})", "param_budget": budget,
           "total_params": counts["total"], "trainable_params": counts["trainable"],
           "native_qk_params": native, "param_counts": counts, "init": init_info, "evals": []}
    if cache:
        log["cache"] = {"dir": str(cache.path), "unique_tokens": cache.tokens, "epochs": epochs,
                        "model_dtype": cache.meta["dtype"], "stored_dtype": cache.meta["stored_dtype"]}
    exact = evaluate(model, args.layer, qn.folded(), kn.folded(), held[:4])
    log["init_zero_bias"] = exact
    print(f"ICA init {time.time() - t0:.0f}s. zero-bias check: attn KL {exact['kl_attn_pattern']:.2e}, "
          f"next-token KL {exact['kl_next_token']:.2e}")
    # evaluations and checkpoints use folded(): the plain form of a pinned module (an unpinned one is its own)
    # now set biases for the target firing rate
    for mod, weight, cap in ((qn, query_weight(attn), args.rate_cap), (kn, attn.k_proj.weight, cap_k)):
        if args.enc_hidden is not None:
            mod.scale_hidden(calib[:100_000])
        mod.calibrate(calib[:100_000], cap)
        if args.out_bias:
            mod.set_offset(calib[:100_000], weight)
    del calib
    ev = evaluate(model, args.layer, qn.folded(), kn.folded(), held)
    ev["train_tokens"] = 0
    log["evals"].append(ev)
    print("after bias init:", json.dumps(ev))
    # the starting point, kept so that later analyses can separate what training did from the init
    save_ckpt(qn, kn, args, out / "ckpt_init.pt")

    control = args.cap_mode == "control"
    if control:  # the biases are moved by the controllers only: no gradient, not in the optimizer
        ctl = [CapController(m, cap, args.cap_gain) for m, cap in ((qn, args.rate_cap), (kn, cap_k))]
        qn.b.requires_grad_(False); kn.b.requires_grad_(False)
    mats = qn.encoder_params() + [qn.D] + kn.encoder_params() + [kn.D]
    others = ([] if control else [qn.b, kn.b]) + [qn.g, kn.g] + [m.c for m in (qn, kn) if m.out_bias]
    others += [p for p in mats if p.ndim == 1]  # the hidden layer's bias v0 (--enc-hidden) goes with the biases
    others += qn.router_params() + kn.router_params()  # --experts: the routers
    opt = make_optimizer(args.opt, [p for p in mats if p.ndim > 1], others,
                         args.lr, args.lr_mat, args.fix_norm, args.muon_adjust_lr)
    next_eval = args.eval_every
    t0 = time.time()
    for step in range(total):
        h, pos = next(train_inputs)
        with torch.no_grad():
            out_n, lp_n = attn_forward(attn, h, pos)
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        l_attn = pattern_kl(lp_n, lp_s).mean()
        l_out = F.mse_loss(out_s.float(), out_n.float()) / out_n.float().var()
        if control:  # the penalty is only printed
            with torch.no_grad():
                l_rate = rate_cap_penalty(qn.last_pre, args.rate_cap) + rate_cap_penalty(kn.last_pre, cap_k)
            loss = l_attn + args.w_out * l_out
        else:
            l_rate = rate_cap_penalty(qn.last_pre, args.rate_cap) + rate_cap_penalty(kn.last_pre, cap_k)
            loss = l_attn + args.w_out * l_out + args.w_rate * l_rate
        if args.experts:
            l_bal = balance_penalty(qn.last_route) + balance_penalty(kn.last_route)
            loss = loss + args.w_balance * l_bal
        f = lr_factor(step, total)
        for gp in opt.param_groups:
            gp["lr"] = gp["base_lr"] * f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if control:
            batch_rates = [c.step() for c in ctl]
        seen = (step + 1) * per_step
        if step % 20 == 0:
            rate = (step + 1) * per_step / (time.time() - t0)
            print(f"step {step}/{total} tok {seen / 1e6:.2f}M  attn_kl {l_attn.item():.4f}  out {l_out.item():.4f}  "
                  f"rate_pen {l_rate.item():.5f}  {rate:.0f} tok/s"
                  + ("  batch rate mean/max Q {:.4f}/{:.4f} K {:.4f}/{:.4f}".format(
                      *(v for r in batch_rates for v in (r.mean().item(), r.max().item()))) if control else ""),
                  flush=True)
            if args.experts:
                print(f"  balance {l_bal.item():.5f}  block shares Q {block_shares(qn)}  K {block_shares(kn)}  firing "
                      f"per head per token Q {(qn.last_pre > 0).float().sum(-1).mean().item():.2f} "
                      f"K {(kn.last_pre > 0).float().sum(-1).mean().item():.2f}", flush=True)
        if seen >= next_eval or step == total - 1:
            next_eval += args.eval_every
            ev = evaluate(model, args.layer, qn.folded(), kn.folded(), held)
            ev["train_tokens"] = seen
            log["evals"].append(ev)
            print("eval:", json.dumps(ev), flush=True)
            save_ckpt(qn, kn, args, out / "ckpt_last.pt")
            write_results(out, log)
    write_results(out, log)
    append_log(args, log, out)
    print(f"done. results in {out / 'results.json'}")


if __name__ == "__main__":
    main()
