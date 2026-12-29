"""End-to-end fine-tuning of a trained run's neurons: lower the next-token KL directly.

    python finetune_e2e.py RUN_DIR --cache DIR --out OUT_DIR [--ckpt ckpt_last.pt] [--tokens 2e6] [--batch 2]
        [--lr 1e-4] [--train dec|all] [--w-e2e 1.0] [--w-attn 1.0] [--w-out 1.0] [--w-rate 100]
        [--kl-positions 256] [--eval-every 0.5e6] [--seed 0] [--device auto]
        [--cap-mode penalty|control] [--cap-gain 0.02] [--warmup TOKENS]

train.py fits the neurons to their own layer only (attention pattern and block output). This continues from one
of its checkpoints with one more term: the KL between the original model's next-token distribution and the
patched model's, with the gradient flowing back through the frozen later layers into the neurons (the end-to-end
fine-tune known from sparse autoencoders, applied here to query/key neurons). The local terms stay, with the
same definitions as in train.py.

Each step takes cached token ids, runs the frozen layers before the replaced one without a gradient to get the
residual stream there, then runs the rest of the model twice: native (no gradient) and with the neurons. The
next-token KL uses --kl-positions random positions per sequence at or after position 32, so that the 152k-wide
unembedding is computed only there. (The cached block inputs alone are not enough to continue the model: they
are the normed residual stream, and the residual stream itself is needed. See qkn/e2e.py.)

--train dec (default) trains the output side only (D, g, and c if the run has one). The encoder and the biases
are frozen, so which neurons fire on which tokens is unchanged and no rate penalty is needed. --train all trains
every neuron parameter in its plain (folded) form: W, S (--lateral), D, g, the biases, and whatever else train.py
trains. A pinned run is not re-standardised.

How --train all holds the firing cap:
  --cap-mode penalty (default): train.py's per-batch rate penalty, weight --w-rate, on the biases' gradient too.
      At 2 sequences per step its estimate of each neuron's rate is noisy, which pushes neurons under the cap.
  --cap-mode control: train.py's CapController (qkn/neurons.py), gain --cap-gain. The biases get no gradient and
      are not in the optimizer; after every step each one is moved so its neuron fires on the cap's share of the
      batch's tokens on average. The rate penalty is printed only.

Standardising. A checkpoint holds the folded form of a pinned run (train.py save_ckpt): W and b already include
the standardising, and a --lateral run's first pass reads lat_scale * W x + lat_shift + b with those two fixed.
The fine-tune trains that plain form as it is and does not restore per-batch standardising: the training forward
pass is then the very function that is evaluated and saved (no batch statistics, which at 2 sequences per step
would make the firing of every neuron jitter between batches), a zero learning rate changes nothing, and the
result is saved in the same form as any train.py checkpoint. The controller works on unpinned neurons by keeping
each bias in units of its neuron's running spread (CapController's unpinned rule). What is lost: the first pass's
scale and shift stay fixed while W and S move, and the gradient no longer flows through batch statistics.

Learning rate: linear warmup over --warmup tokens (default 5% of the run), then cosine down to zero; the peak is
--lr. A run started from a finished, cooled-down layer has no use for a long flat phase, and Adam needs a few dozen
steps to estimate its gradient scales before full-size steps.

With --lr 0 the final evaluation is compared with the run's own last one ("zero_lr_check" in results.json). Nothing
trains then, so with --cap-mode penalty or --train dec the numbers must reproduce (else the script exits with an
error); with --cap-mode control the controller still moves the biases, and the check reports by how much that alone
changes the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import torch

from qkn.attn import block_inputs
from qkn.cache import ActCache
from qkn.e2e import e2e_losses, kl_positions, trainable
from qkn.metrics import evaluate
from qkn.neurons import CAP_GAIN, CapController, key_cap, rate_cap_penalty
from train import build_from_args, load_model, lr_factor, pick_device, save_ckpt, tilde, write_results

SKIP = 32  # the next-token term uses positions from here on, like the evaluation's pattern KL
COMPARE = ("kl_attn_pattern", "kl_next_token", "attn_output_nmse")
INIT_TOL = 0.01  # relative; the first evaluation must reproduce the run's own last one this closely


def schedule(step: int, total: int, warmup: float = 0.05) -> float:
    """Linear warmup over the first ``warmup`` share of the steps, then cosine to zero."""
    return lr_factor(step, total, warmup=warmup, cooldown=1 - warmup)


def warmup_share(args, total: int, per_step: int) -> float:
    """--warmup in tokens as a share of the run's steps (default 5%), at most half of it."""
    if args.warmup is None:
        return 0.05
    return min(args.warmup / (total * per_step), 0.5)


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a train.py run folder (results.json and a checkpoint)")
    ap.add_argument("--cache", required=True, help="the cache the run was trained on (token ids, held-out ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--tokens", type=float, default=2e6, help="training tokens")
    ap.add_argument("--batch", type=int, default=2, help="sequences per step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train", default="dec", choices=["dec", "all"])
    ap.add_argument("--w-e2e", type=float, default=1.0, help="weight of the next-token KL")
    ap.add_argument("--w-attn", type=float, default=1.0, help="weight of the attention-pattern KL")
    ap.add_argument("--w-out", type=float, default=1.0, help="weight of the block-output NMSE")
    ap.add_argument("--w-rate", type=float, default=100.0, help="weight of the rate-cap term (--train all only)")
    ap.add_argument("--kl-positions", type=int, default=256, help="positions per sequence for the next-token KL")
    ap.add_argument("--eval-every", type=float, default=0.5e6, help="tokens between evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cap-mode", default="penalty", choices=["penalty", "control"],
                    help="--train all: hold the cap with the rate penalty (penalty) or with train.py's controller, "
                         "which moves the biases after every step and gives them no gradient (control)")
    ap.add_argument("--cap-gain", type=float, default=None,
                    help=f"with --cap-mode control: the controller's gain (default {CAP_GAIN:g}, as in train.py)")
    ap.add_argument("--warmup", type=float, default=None,
                    help="tokens of linear learning-rate warmup before the cosine decay (default: 5%% of --tokens)")
    args = ap.parse_args(argv)
    if args.cap_mode == "control" and args.train != "all":
        ap.error("--cap-mode control needs --train all (with --train dec the biases and the encoder are frozen)")
    if args.cap_gain is not None and args.cap_mode != "control":
        ap.error("--cap-gain needs --cap-mode control")
    if args.warmup is not None and args.warmup < 0:
        ap.error("--warmup must be at least 0")
    if args.lr < 0:
        ap.error("--lr must be at least 0")
    if args.cap_mode == "control" and args.cap_gain is None:
        args.cap_gain = CAP_GAIN  # so the run records the value it used
    return args


def append_log(args, run_args: dict, log: dict, out: Path) -> None:
    """One docs/LOG.md entry: command, model, data, starting point, numbers, date (like train.py's)."""
    path = Path(__file__).parent / "docs" / "LOG.md"
    if not path.exists():
        return
    toy = "toy, " if Path(run_args["model"]).exists() else ""
    first, last = log["evals"][0], log["evals"][-1]
    keys = ["kl_next_token", "kl_attn_pattern", "attn_output_nmse", "q_neurons_active_per_token",
            "k_neurons_active_per_token", "q_dead_fraction", "k_dead_fraction"]
    nums = lambda e: ", ".join(f"{k} {e[k]:.4g}" for k in keys if k in e)  # noqa: E731
    c = log["cache"]
    entry = (f"\n### {date.today().isoformat()}: {toy}end-to-end fine-tune, {run_args['model']} layer "
             f"{run_args['layer']}, --train {args.train}, seed {args.seed}\n\n"
             f"- command: `python {' '.join(sys.argv)}`\n"
             f"- from: `{log['init_from']['run']}/{log['init_from']['ckpt']}` ({log['variant']})\n"
             f"- loss: {args.w_e2e:g} x next-token KL at {args.kl_positions} positions per sequence + {args.w_attn:g} x "
             f"attention-pattern KL + {args.w_out:g} x block-output NMSE"
             + (f" + {args.w_rate:g} x rate cap {run_args['rate_cap']:g}"
                + (f" (keys {run_args['rate_cap_k']:g})" if run_args.get("rate_cap_k") is not None else "")
                if args.train == "all" and args.cap_mode == "penalty" else "")
             + (f"; cap {run_args['rate_cap']:g}"
                + (f" (keys {run_args['rate_cap_k']:g})" if run_args.get("rate_cap_k") is not None else "")
                + f" held by the controller, gain {args.cap_gain:g}, biases not trained by gradient"
                if args.cap_mode == "control" else "")
             + f"; lr {args.lr:g}, batch {args.batch}, {log['trainable_params']} parameters trained\n"
             f"- data: token ids of `{c['dir']}`, {last['train_tokens'] / 1e6:.2f}M training tokens "
             f"({c['epochs']:.3f} epochs over {c['unique_tokens'] / 1e6:.2f}M), {last['tokens']} held-out tokens\n"
             f"- {toy}before: {nums(first)}\n- {toy}after: {nums(last)}\n"
             + (f"- zero learning rate: final evaluation against the run's own last one (relative): "
                + ", ".join(f"{k} {v:+.2e}" for k, v in log["zero_lr_check"].items()) + "\n"
                if "zero_lr_check" in log else "")
             + f"- speed: {log['tokens_per_second']:.0f} training tokens/s on {log['device']}\n"
             f"- results: `{out / 'results.json'}`\n")
    with path.open("a") as f:
        f.write(tilde(entry))


def zero_lr_check(args, log: dict, want: dict) -> None:
    """With --lr 0: the final evaluation against ``want`` (the run's own last one), relative, into
    log["zero_lr_check"]."""
    last = log["evals"][-1]
    keys = COMPARE + ("q_firing_rate_mean", "k_firing_rate_mean")
    gap = log["zero_lr_check"] = {k: last[k] / want[k] - 1 for k in keys if k in want and want[k]}
    print("--lr 0: final evaluation against the run's own last one (relative): "
          + ", ".join(f"{k} {v:+.2e}" for k, v in gap.items())
          + ("; the controller still moved the biases" if args.cap_mode == "control" else ""))


def main(argv=None) -> None:
    args = parse(argv)
    run, out = Path(args.run), Path(args.out)
    ck = torch.load(run / args.ckpt, map_location="cpu")
    run_args = dict(ck["args"])
    stored = json.loads((run / "results.json").read_text())
    cache = ActCache(args.cache)
    for k in ("model", "layer", "seq_len"):
        if cache.meta[k] != run_args[k]:
            raise SystemExit(f"--cache was made with {k}={cache.meta[k]}, the run has {run_args[k]}")
    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    model = load_model(run_args["model"], getattr(torch, run_args.get("dtype", "float32"))).to(dev).eval()
    model.requires_grad_(False)
    layer = run_args["layer"]
    _, qn, kn = build_from_args(model, run_args)
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    qn.to(dev); kn.to(dev)
    control = args.cap_mode == "control"
    params = trainable(qn, args.train, bias=not control) + trainable(kn, args.train, bias=not control)
    n_trained = sum(p.numel() for p in params)
    held = cache.heldout
    per_step = args.batch * cache.seq_len
    total = int(args.tokens // per_step)
    if total < 1:
        raise SystemExit(f"--tokens {args.tokens:g} is less than one step of {per_step} tokens")
    out.mkdir(parents=True, exist_ok=True)
    variant = f"{run_args.get('variant', 'baseline')}+e2e_{args.train}" + ("_capctl" if control else "")
    ft = {k: tilde(v) if isinstance(v, str) else v for k, v in vars(args).items()}
    print(f"device={dev}  {run_args['model']} layer {layer}, from {tilde(run / args.ckpt)} ({variant}); "
          f"training {n_trained:,} parameters ({args.train}); {total} steps of {args.batch} x {cache.seq_len} tokens")

    log = {"args": {**run_args, **ft, "variant": variant},
           "init_from": {"run": tilde(run), "ckpt": args.ckpt, "run_args": run_args,
                         "stored_last_eval": stored["evals"][-1]},
           "variant": variant, "param_budget": stored.get("param_budget") or 0, "total_params": stored.get("total_params"),
           "trainable_params": n_trained, "device": dev,
           "cache": {"dir": tilde(cache.path), "unique_tokens": cache.tokens, "epochs": total * per_step / cache.tokens},
           "evals": []}
    # the checkpoint keeps the run's own args (what built the neurons and which data it read), so that the analysis
    # scripts rebuild and treat it like the run; the fine-tune's settings go under their own key
    ck_args = argparse.Namespace(**{**run_args, "variant": variant, "finetune_e2e": {**ft, "init_from": log["init_from"]["run"]}})

    def do_eval(seen: int) -> dict:
        qn.eval(); kn.eval()
        ev = evaluate(model, layer, qn, kn, held)
        qn.train(); kn.train()
        ev["train_tokens"] = seen
        log["evals"].append(ev)
        print(f"eval at {seen / 1e6:.3f}M: next-token KL {ev['kl_next_token']:.5f}  attn KL {ev['kl_attn_pattern']:.4f}  "
              f"out NMSE {ev['attn_output_nmse']:.4f}  firing per token Q {ev['q_neurons_active_per_token']:.2f} "
              f"K {ev['k_neurons_active_per_token']:.2f}  dead Q {ev['q_dead_fraction']:.3f} K {ev['k_dead_fraction']:.3f}",
              flush=True)
        return ev

    ev0 = do_eval(0)
    if args.ckpt == "ckpt_last.pt":
        want = stored["evals"][-1]
        gap = {k: ev0[k] / want[k] - 1 for k in COMPARE if k in want}
        log["init_check"] = gap
        print("start against the run's own last evaluation (relative): "
              + ", ".join(f"{k} {v:+.2e}" for k, v in gap.items()))
        if any(abs(v) > INIT_TOL for v in gap.values()):
            raise SystemExit(f"the loaded checkpoint does not reproduce {tilde(run / 'results.json')} "
                             f"(more than {INIT_TOL:.0%} off); not fine-tuning")

    opt = torch.optim.AdamW([{"params": params, "lr": args.lr, "base_lr": args.lr}], betas=(0.9, 0.95),
                            weight_decay=0.0)
    gen = torch.Generator().manual_seed(args.seed)
    rate_cap, rate_cap_k = run_args["rate_cap"], key_cap(run_args)  # the query and the key neurons' caps
    if control:  # the biases move only through the controllers (checked in tests/test_finetune_capctl.py)
        try:
            ctl = [CapController(m, cap, args.cap_gain) for m, cap in ((qn, rate_cap), (kn, rate_cap_k))]
        except ValueError as err:
            raise SystemExit(str(err))
    warm = warmup_share(args, total, per_step)
    next_eval = args.eval_every
    t0 = time.time()
    for step, (rows, ids) in enumerate(cache.shuffled_ids(args.batch, total, args.seed)):
        ids = ids.to(dev)
        if step == 0:  # the cache's block inputs and the model must agree, else the ids belong to other text
            h, _ = block_inputs(model, layer, ids)
            cached = cache.read(rows).to(dev).float()
            err = ((h.float() - cached).abs().max() / cached.abs().max()).item()
            print(f"first batch: recomputed block inputs vs the cache's float16 copy, largest difference "
                  f"{err:.2e} of the largest value")
            if err > 1e-2:
                raise SystemExit("the cache's block inputs do not match the model on its own token ids")
            del h, cached
        pos = kl_positions(ids.shape[0], ids.shape[1], args.kl_positions, SKIP, gen).to(dev)
        terms = e2e_losses(model, layer, qn, kn, ids, pos)
        loss = args.w_e2e * terms["e2e"] + args.w_attn * terms["attn"] + args.w_out * terms["out"]
        if args.train == "all" and not control:
            terms["rate"] = rate_cap_penalty(qn.last_pre, rate_cap) + rate_cap_penalty(kn.last_pre, rate_cap_k)
            loss = loss + args.w_rate * terms["rate"]
        elif control:  # printed only
            with torch.no_grad():
                terms["rate"] = rate_cap_penalty(qn.last_pre, rate_cap) + rate_cap_penalty(kn.last_pre, rate_cap_k)
        f = schedule(step, total, warm)
        for gp in opt.param_groups:
            gp["lr"] = gp["base_lr"] * f
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if control:
            batch_rates = [c.step() for c in ctl]
        seen = (step + 1) * per_step
        log["tokens_per_second"] = seen / (time.time() - t0)
        if step % 10 == 0 or step == total - 1:
            print(f"step {step}/{total} tok {seen / 1e6:.3f}M  "
                  + "  ".join(f"{k} {v.item():.5f}" for k, v in terms.items())
                  + f"  lr {args.lr * f:.2e}  {log['tokens_per_second']:.0f} tok/s"
                  + ("  batch rate mean/max Q {:.4f}/{:.4f} K {:.4f}/{:.4f}".format(
                      *(v for r in batch_rates for v in (r.mean().item(), r.max().item()))) if control else ""),
                  flush=True)
        if seen >= next_eval or step == total - 1:
            next_eval += args.eval_every
            t_eval = time.time()
            do_eval(seen)
            save_ckpt(qn, kn, ck_args, out / "ckpt_last.pt")
            write_results(out, log)
            t0 += time.time() - t_eval  # tokens/s counts training time only
    if args.lr == 0:
        # against the run's results.json when the checkpoint is the one it describes, else against the first evaluation
        zero_lr_check(args, log, stored["evals"][-1] if args.ckpt == "ckpt_last.pt" else log["evals"][0])
    write_results(out, log)
    append_log(args, run_args, log, out)
    if "zero_lr_check" in log and args.cap_mode != "control" and any(
            abs(v) > INIT_TOL for v in log["zero_lr_check"].values()):
        raise SystemExit("with --lr 0 nothing trains, yet the final evaluation does not reproduce the run's own "
                         f"(more than {INIT_TOL:.0%} off)")
    print(f"done. results in {tilde(out / 'results.json')}")


if __name__ == "__main__":
    main()
