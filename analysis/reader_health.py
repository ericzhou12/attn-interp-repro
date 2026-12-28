"""What state are a run's query/key neurons in, where is its error, and how hard does one optimizer step hit it?

    python analysis/reader_health.py RUN_DIR[/ckpt_x.pt] ... --cache DIR [--steps N] [--out FILE.json]

No training: checkpoints are read, never written, and everything runs on the CPU. For each checkpoint:
params  effective rank, largest singular value and row norms of the read matrix W (= U P when factored), of U and
        of P; share of gains at the clamp limits; how far W moved from the run's own ckpt_init.pt.
acts    firing rates on the held-out documents: dead neurons, neurons above the cap, both per head, and how the dead
        ones differ from the living.
error   attention-pattern KL per head and by query position, split exactly (chain rule of KL) into "how much
        attention goes to the document's first token" and "how the rest is shared out".
step    (with --steps N) the AdamW update that N cached training batches would give if the weights stayed put, applied
        once to a copy: how far it moves the pre-activations, in units of each neuron's own spread, and what it does to
        the attention-pattern KL and to the whole training loss. "slope" and "curvature_cost" are the odd and even parts
        of that change (step forward against step backward): a step that is too long shows as a curvature cost larger
        than the slope's gain. "no penalty" leaves the rate cap out of the gradient. A factored
        reader is also folded into W = U P, which is the same function with the full reader's parameters, so "U+P"
        against "W" differs only in what the optimizer steps on.
Effective rank is the participation ratio (sum s^2)^2 / sum s^4 of the singular values s.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl  # noqa: E402
from qkn.cache import ActCache  # noqa: E402
from qkn.neurons import key_cap, rate_cap_penalty, refuse_experts, refuse_hidden, refuse_lateral  # noqa: E402
from train import build_from_args  # noqa: E402

SKIP = 32  # query positions left out of the pattern KL, as in qkn.metrics.evaluate
BETAS, EPS = (0.9, 0.95), 1e-8  # train.py's AdamW


def eff_rank(s: torch.Tensor) -> torch.Tensor:
    return s.pow(2).sum(-1).pow(2) / s.pow(4).sum(-1)


def med(x: torch.Tensor) -> float:
    return x.float().median().item()


def matrix_stats(M: torch.Tensor) -> dict:
    """M: (heads, rows, columns)."""
    s = torch.linalg.svdvals(M)
    return {"rms": M.pow(2).mean().sqrt().item(), "row_norm_median": med(M.norm(dim=-1)),
            "sv1": s[:, 0].tolist(), "sv2": s[:, 1].tolist(), "eff_rank": eff_rank(s).tolist()}


def param_stats(mod, init) -> dict:
    W, W0 = mod.W.detach(), init.W.detach()
    out = {"W": matrix_stats(W), "W_moved": ((W - W0).norm() / W0.norm()).item(),
           "gain_at_min": (mod.g <= mod.gain_min).float().mean().item(),
           "gain_at_max": (mod.g >= mod.gain_max).float().mean().item(),
           "bias_median": med(mod.b), "bias_moved_max": (mod.b - init.b).abs().max().item(),
           "write_cos_to_init_median": med(F.cosine_similarity(mod.D, init.D, dim=-1))}
    if mod.enc_rank is not None:
        for name in ("U", "P"):
            M, M0 = getattr(mod, name).detach(), getattr(init, name).detach()
            out[name] = matrix_stats(M) | {"moved": ((M - M0).norm() / M0.norm()).item()}
    return out


def rate_stats(pre: torch.Tensor, cap: float) -> dict:
    """pre: (tokens, heads, neurons)."""
    fires = pre > 0
    rate, dead = fires.float().mean(0), ~fires.any(0)
    return {"dead": int(dead.sum()), "neurons": dead.numel(), "dead_per_head": dead.sum(-1).tolist(),
            "over_cap_per_head": (rate > cap).sum(-1).tolist(), "rate_max": rate.max().item(),
            "active_per_token_per_head": rate.sum(-1).tolist()}


def dead_profile(pre: torch.Tensor, pre0: torch.Tensor, is_first: torch.Tensor, b: torch.Tensor) -> dict | None:
    """Dead against living neurons: did the neuron fire on document-first tokens at the start (pre0), its bias, and
    how many of its own standard deviations its mean pre-activation sits below zero. None if nothing is dead."""
    dead = ~(pre > 0).any(0)
    if not dead.any() or dead.all():
        return None
    on_first = ((pre0[is_first] > 0).float().mean(0) > 0.5).float()
    rest = pre[~is_first]
    z = rest.mean(0) / rest.std(0)
    return {name: {"fired_on_first_token_at_init": on_first[m].mean().item(), "bias_median": med(b[m]),
                   "mean_over_spread_median": med(z[m])} for name, m in (("dead", dead), ("alive", ~dead))}


def first_token_split(logp: torch.Tensor, logq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(p || q) per attention row, and the part of it that is about how much goes to key 0 in total.
    The remainder is (1 - p0) * KL between the two patterns renormalised over the other keys (chain rule)."""
    def rest(lp):  # log of the mass on keys >= 1; -inf for the first row, which has none
        return torch.logsumexp(lp[..., 1:], -1)
    p0, r_p, r_q = logp[..., 0].exp(), rest(logp), rest(logq)
    tail = torch.where(torch.isfinite(r_p), r_p.exp() * (r_p - r_q), torch.zeros_like(p0))
    return pattern_kl(logp, logq), p0 * (logp[..., 0] - logq[..., 0]) + tail


@torch.no_grad()
def error_stats(attn, hs: torch.Tensor, pos, qn, kn) -> dict:
    kl, first, p0, q0 = [], [], [], []
    for h in hs.split(2):
        _, ln = attn_forward(attn, h, pos)
        _, ls = attn_forward(attn, h, pos, qn, kn)
        a, b = first_token_split(ln, ls)
        kl.append(a[..., SKIP:]); first.append(b[..., SKIP:])
        p0.append(ln[..., SKIP:, 0].exp().mean((0, 2))); q0.append(ls[..., SKIP:, 0].exp().mean((0, 2)))
    kl, first = torch.cat(kl), torch.cat(first)
    edges, T = [SKIP], hs.shape[1]
    while edges[-1] < T:
        edges.append(min(2 * edges[-1], T))
    return {"kl": kl.mean().item(), "kl_first_token_share": first.mean().item(),
            "kl_rest": (kl - first).mean().item(), "kl_per_head": kl.mean((0, 2)).tolist(),
            "kl_first_per_head": first.mean((0, 2)).tolist(),
            "kl_by_query_position": {f"{a}-{b}": kl[..., a - SKIP:b - SKIP].mean().item()
                                     for a, b in zip(edges, edges[1:])},
            "first_token_attention": {"native": torch.stack(p0).mean().item(),
                                      "swapped": torch.stack(q0).mean().item()}}


class Adam:
    """The bias-corrected AdamW update (without lr) after a list of gradients at fixed weights."""

    def __init__(self):
        self.m, self.v, self.t = 0.0, 0.0, 0

    def add(self, g: torch.Tensor) -> None:
        self.t += 1
        self.m = BETAS[0] * self.m + (1 - BETAS[0]) * g
        self.v = BETAS[1] * self.v + (1 - BETAS[1]) * g * g

    def update(self) -> torch.Tensor:
        return -(self.m / (1 - BETAS[0] ** self.t)) / ((self.v / (1 - BETAS[1] ** self.t)).sqrt() + EPS)


def folded(mod):
    """A copy with the full reader W = U P: the same function, the full reader's parameters.
    The activation (relu or jump, with a jump module's buffers) and an output offset are carried over."""
    from qkn.neurons import HeadNeurons
    act = getattr(mod, "act", "relu")
    out = HeadNeurons(mod.d_model, mod.n_heads, mod.head_dim, mod.n_neurons, mod.gain_min, mod.gain_max, act=act,
                      jump_eps=getattr(mod, "jump_eps", None), out_bias=mod.out_bias)
    with torch.no_grad():
        out.W.copy_(mod.W); out.b.copy_(mod.b); out.D.copy_(mod.D); out.g.copy_(mod.g)
        if act == "jump":
            out.jump_width.copy_(mod.jump_width); out.u_shift.copy_(mod.u_shift)
        if mod.out_bias:
            out.c.copy_(mod.c)
    return out


def reader_grads(mod, gW: torch.Tensor) -> dict:
    """Gradients of the parameters the optimizer steps on, from dL/dW (chain rule through W = U P)."""
    if mod.enc_rank is None:
        return {"W": gW}
    U, P = mod.U.detach(), mod.P.detach()
    return {"W": gW, "U": gW @ P.mT, "P": U.mT @ gW}


def delta_W(mod, upd: dict, arm: str, lr: float) -> torch.Tensor:
    """Change of the effective W for one step of size lr on the named parameters."""
    if arm == "W":
        return lr * upd["W"]
    U, P = mod.U.detach(), mod.P.detach()
    dU = lr * upd["U"] if "U" in arm else torch.zeros_like(U)
    dP = lr * upd["P"] if "P" in arm else torch.zeros_like(P)
    return (U + dU) @ (P + dP) - U @ P


def common_share(d: torch.Tensor) -> torch.Tensor:
    """Per head, the share of the pre-activation change (tokens, heads, neurons) that is one pattern over tokens
    shared by all neurons (largest squared singular value over their sum)."""
    s = torch.linalg.svdvals(d.transpose(0, 1))
    return s[:, 0].pow(2) / s.pow(2).sum(-1)


def one_probe(attn, cache: ActCache, pos, mods: dict, full: dict, args: dict, n_steps: int, seed: int) -> tuple:
    """Adam updates at fixed weights from n_steps training batches: {"all": with the rate penalty, "fit": without}
    -> side -> parameter -> update, and the mean ratio of penalty to fit gradient norm."""
    cap, cap_k, w_rate, w_out = args["rate_cap"], key_cap(args), args["w_rate"], args["w_out"]
    opt = {t: {s: {} for s in mods} for t in ("all", "fit")}
    ratio = {s: {} for s in mods}
    for h in cache.shuffled(args["batch"], n_steps, seed):
        h = h.float()
        with torch.no_grad():
            out_n, lp_n = attn_forward(attn, h, pos)
        out_s, lp_s = attn_forward(attn, h, pos, full["q"], full["k"])
        fit = pattern_kl(lp_n, lp_s).mean() + w_out * F.mse_loss(out_s, out_n) / out_n.var()
        pen = w_rate * (rate_cap_penalty(full["q"].last_pre, cap) + rate_cap_penalty(full["k"].last_pre, cap_k))
        Ws = [full[s].W for s in mods]
        g_pen = torch.autograd.grad(pen, Ws, retain_graph=True)
        g_fit = torch.autograd.grad(fit, Ws)
        for s, a, b in zip(mods, g_fit, g_pen):
            ga, gb = reader_grads(mods[s], a), reader_grads(mods[s], b)
            for k in ga:
                ratio[s][k] = ratio[s].get(k, 0.0) + (gb[k].norm() / ga[k].norm()).item() / n_steps
                opt["all"][s].setdefault(k, Adam()).add(ga[k] + gb[k])
                opt["fit"][s].setdefault(k, Adam()).add(ga[k])
    return {t: {s: {k: o.update() for k, o in opt[t][s].items()} for s in mods} for t in opt}, ratio


def step_stats(attn, cache: ActCache, pos, mods: dict, args: dict, n_steps: int, lrs, hs_eval: torch.Tensor,
               seeds: int) -> dict:
    full = {s: folded(m) for s, m in mods.items()}
    x = hs_eval.flatten(0, 1)[::4]
    base = {s: full[s].W.detach().clone() for s in mods}
    sd = {s: full[s].pre(x).detach().std(0) for s in mods}
    with torch.no_grad():
        native = [attn_forward(attn, h, pos) for h in hs_eval.split(2)]

    @torch.no_grad()
    def score(dW: dict) -> torch.Tensor:
        """(pattern KL as in evaluate, the whole training loss) on the held-out documents."""
        for s in mods:
            full[s].W.copy_(base[s] + dW[s])
        kl, fit, pre = 0.0, 0.0, {s: [] for s in mods}
        for h, (out_n, lp_n) in zip(hs_eval.split(2), native):
            out, lp = attn_forward(attn, h, pos, full["q"], full["k"])
            rows, w = pattern_kl(lp_n, lp), len(h) / len(hs_eval)
            kl += w * rows[..., SKIP:].mean().item()
            fit += w * (rows.mean() + args["w_out"] * F.mse_loss(out, out_n) / out_n.var()).item()
            for s in mods:
                pre[s].append(full[s].last_pre)
        caps = {"q": args["rate_cap"], "k": key_cap(args)}
        pen = sum(rate_cap_penalty(torch.cat(pre[s]), caps[s]).item() for s in mods)
        for s in mods:
            full[s].W.copy_(base[s])
        return torch.tensor([kl, fit + args["w_rate"] * pen], dtype=torch.float64)

    zero = score({s: torch.zeros_like(base[s]) for s in mods})
    factored = mods["q"].enc_rank is not None
    plan = [("all", arm, lr) for lr in lrs for arm in (["W", "U", "P", "U+P"] if factored else ["W"])]
    plan += [("fit", arm, lrs[0]) for arm in (["W", "U+P"] if factored else ["W"])]
    runs, ratios = {}, []
    for seed in range(seeds):
        upd, ratio = one_probe(attn, cache, pos, mods, full, args, n_steps, 12345 + seed)
        ratios.append(ratio)
        for terms, arm, lr in plan:
            dW = {s: delta_W(mods[s], upd[terms][s], arm, lr) for s in mods}
            dpre = {s: torch.einsum("td,hnd->thn", x, dW[s]) for s in mods}
            up, down = score(dW) - zero, score({s: -d for s, d in dW.items()}) - zero
            r = {f"move_over_spread_{s}": med(dpre[s].pow(2).mean(0).sqrt() / sd[s]) for s in mods}
            r |= {f"common_share_{s}": med(common_share(dpre[s])) for s in mods}
            for i, name in enumerate(("kl", "loss")):
                r |= {f"{name}_change": up[i].item(), f"{name}_slope": (up[i] - down[i]).item() / 2,
                      f"{name}_curvature_cost": (up[i] + down[i]).item() / 2}
            label = f"{arm} lr {lr:g}" + (", no penalty" if terms == "fit" else "")
            runs.setdefault(label, []).append(r)
    return {"batches": n_steps, "seeds": seeds, "eval_tokens": hs_eval.shape[0] * hs_eval.shape[1],
            "kl0": zero[0].item(), "loss0": zero[1].item(), "penalty_over_fit_grad_norm": ratios,
            "arms": {label: {k: [r[k] for r in rs] for k in rs[0]} for label, rs in runs.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+", help="run folders (their ckpt_last.pt) or checkpoint files")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--steps", type=int, default=0, help="training batches for the step probe; 0 skips it")
    ap.add_argument("--lrs", type=float, nargs="+", default=[6e-4, 2e-4])
    ap.add_argument("--step-seeds", type=int, default=3, help="repeat the probe with other training batches")
    ap.add_argument("--step-docs", type=int, default=8, help="held-out documents used to score a step")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for name in a.ckpts:  # before any work: W x is not the whole read of a neuron with a hidden encoder layer
        ck = torch.load(Path(name) if name.endswith(".pt") else Path(name) / "ckpt_last.pt", map_location="cpu")
        refuse_hidden(ck, "reader_health.py")
        refuse_experts(ck, "reader_health.py")  # nor with routed blocks
        refuse_lateral(ck, "reader_health.py")  # nor with a second pass
    torch.set_num_threads(a.threads)
    cache = ActCache(a.cache)
    layer = cache.meta["layer"]
    # only the layers up to this one are needed
    model = AutoModelForCausalLM.from_pretrained(cache.meta["model"], dtype=torch.float32, num_hidden_layers=layer + 1)
    model.eval().requires_grad_(False)
    attn, pos = get_attn(model, layer), tuple(p.float() for p in cache.pos)
    hs = torch.cat([block_inputs(model, layer, c)[0] for c in cache.heldout.split(4)])
    tilde = lambda s: str(s).replace(str(Path.home()), "~")  # noqa: E731
    res = {}
    for name in a.ckpts:
        path = Path(name) if name.endswith(".pt") else Path(name) / "ckpt_last.pt"
        ck, ck0 = (torch.load(p, map_location="cpu") for p in (path, path.with_name("ckpt_init.pt")))
        _, qn, kn = build_from_args(model, ck["args"])
        _, q0, k0 = build_from_args(model, ck0["args"])
        for mod, sd in ((qn, ck["qn"]), (kn, ck["kn"]), (q0, ck0["qn"]), (k0, ck0["kn"])):
            mod.load_state_dict(sd)
        r = res[tilde(path)] = {"params": {"q": param_stats(qn, q0), "k": param_stats(kn, k0)}}
        with torch.no_grad():
            is_first = torch.zeros(hs.shape[:2], dtype=torch.bool)
            is_first[:, 0] = True
            r["acts"] = {}
            for s, m, m0 in (("q", qn, q0), ("k", kn, k0)):
                pre = m.pre(hs.flatten(0, 1))
                r["acts"][s] = rate_stats(pre, ck["args"]["rate_cap"] if s == "q" else key_cap(ck["args"]))
                pre0 = m0.pre(hs.flatten(0, 1))
                r["acts"][s]["dead_against_alive"] = dead_profile(pre, pre0, is_first.flatten(), m.b)
        r["error"] = error_stats(attn, hs, pos, qn, kn)
        if a.steps:
            r["step"] = step_stats(attn, cache, pos, {"q": qn, "k": kn}, ck["args"], a.steps, a.lrs,
                                   hs[:a.step_docs], a.step_seeds)
        print(tilde(path), json.dumps(r, indent=1), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
