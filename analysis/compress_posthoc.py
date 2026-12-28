"""How much of a trained layer can be removed after training, with no retraining?

    python analysis/compress_posthoc.py RUN_DIR --cache DIR --out FILE.json

Each setting changes a copy of the run's last checkpoint and evaluates it on the cache's held-out
documents. Nothing is retrained, so every number is a floor for what compressing and then
fine-tuning could reach, and says nothing about training a smaller design from scratch.

  rank_svd     each head's encoder W replaced by its best rank-R approximation (plain SVD)
  rank_input   the rank-R approximation with the smallest error on real inputs x, E|(W - W')x|^2
  keep_size    the N neurons per head with the largest mean contribution, mean of z_a |g * D_a|
  keep_rate    the N neurons per head that fire most often
  keep_random  N random neurons per head: the control that shows whether the ranking matters
  both         keep_size, then the better of the two rank approximations on what is left

Input statistics and importances come from cached training tokens, never from the held-out ones.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qkn.attn import query_weight  # noqa: E402
from qkn.cache import ActCache  # noqa: E402
from qkn.metrics import evaluate  # noqa: E402
from qkn.neurons import HeadNeurons, refuse_experts, refuse_hidden, refuse_lateral, refuse_offset  # noqa: E402
from train import build_from_args, load_model, pick_device  # noqa: E402

SKIP = 16  # first positions of each sequence, left out as in train.py's calibration
METRICS = ("kl_attn_pattern", "kl_next_token", "attn_output_nmse", "q_neurons_active_per_token",
           "k_neurons_active_per_token", "q_firing_rate_max", "k_firing_rate_max")


def stored_params(n_heads: int, n: int, head_dim: int, d_model: int, rank: int | None = None) -> int:
    """Encoder (full, or two factors), biases, write directions and gain of all heads."""
    enc = n * d_model if rank is None else n * rank + rank * d_model
    return n_heads * (enc + n + n * head_dim + head_dim)


def energies(W: torch.Tensor, C: torch.Tensor | None = None):
    """Eigenvalues (descending) and eigenvectors of W C W^T for one head, C = identity if None.
    They are the squared singular values and left singular vectors of W C^(1/2)."""
    W = W.double()
    vals, vecs = torch.linalg.eigh(W @ W.T if C is None else W @ C @ W.T)
    return vals.flip(0).clamp_min(0), vecs.flip(1)


def low_rank(W: torch.Tensor, rank: int, C: torch.Tensor | None = None) -> torch.Tensor:
    """Best rank-``rank`` W' for E|(W - W')x|^2 with C = E[x x^T]; plain SVD if C is None.
    Truncating the SVD of W C^(1/2) and mapping back is U U^T W, with U its top left vectors."""
    if rank >= min(W.shape):
        return W.clone()
    U = energies(W, C)[1][:, :rank]
    return (U @ (U.T @ W.double())).to(W)


def with_rank(mod: HeadNeurons, rank: int, C: torch.Tensor | None = None) -> HeadNeurons:
    return keep(mod, None, torch.stack([low_rank(W, rank, C) for W in mod.W.data]))


def keep(mod: HeadNeurons, idx: torch.Tensor | None, W: torch.Tensor | None = None) -> HeadNeurons:
    """A copy with only the neurons idx (n_heads, N) of each head (all if None), and encoder W if given.
    The activation (relu or jump, with a jump module's per-neuron buffers) is carried over."""
    if idx is None:
        idx = torch.arange(mod.n_neurons).expand(mod.n_heads, -1)
    act = getattr(mod, "act", "relu")
    new = HeadNeurons(mod.d_model, mod.n_heads, mod.head_dim, idx.shape[1], mod.gain_min, mod.gain_max, act=act,
                      jump_eps=getattr(mod, "jump_eps", None))
    heads = torch.arange(mod.n_heads)[:, None]
    new.W.data = (mod.W.data if W is None else W)[heads, idx].clone()
    new.b.data, new.D.data, new.g.data = mod.b.data[heads, idx], mod.D.data[heads, idx], mod.g.data.clone()
    if act == "jump":
        new.jump_width.copy_(mod.jump_width[heads, idx]); new.u_shift.copy_(mod.u_shift[heads, idx])
    return new


def top(score: torch.Tensor, n: int) -> torch.Tensor:
    """Indices of the n largest scores per head, in their original order."""
    return score.topk(n, dim=-1).indices.sort(-1).values


@torch.no_grad()
def input_stats(chunks, mods: dict):
    """C = E[x x^T], tokens used, and per module the mean contribution size and firing rate of each neuron."""
    C, n = 0.0, 0
    size = {s: 0.0 for s in mods}
    rate = {s: 0.0 for s in mods}
    for x in chunks:
        C = C + x.double().T @ x.double()
        n += len(x)
        for s, mod in mods.items():
            z = mod.activate(mod.pre(x))
            size[s] = size[s] + z.double().sum(0)
            rate[s] = rate[s] + (z > 0).double().sum(0)
    # a neuron writes z_a * (g * D_a), and the gain g is per head dimension, so its size is z_a |g * D_a|
    size = {s: size[s] / n * mods[s].directions().norm(dim=-1) for s in mods}
    return C / n, n, size, {s: rate[s] / n for s in mods}


@torch.no_grad()
def spectrum(mods: dict, C: torch.Tensor, ranks) -> dict:
    """Share of each head's |W|^2 (and of the input-weighted version) in its top directions, head average."""
    out = {}
    for s, mod in mods.items():
        for name, c in (("plain", None), ("input_weighted", C)):
            vals = [energies(W, c)[0] for W in mod.W.data]
            out[f"{s}_{name}"] = {f"top{r}": float(np.mean([(v[:r].sum() / v.sum()).item() for v in vals]))
                                  for r in ranks}
    return out


def settings(mods: dict, C, size: dict, rate: dict, seed: int, rows: list, ranks=(192, 128, 96, 64),
             keeps=(224, 192, 160, 128), control_keeps=(192, 128), both=((192, 128), (192, 96))):
    """Yields (kind, neurons per head, rank or None, changed modules). ``rows`` is read for the
    combined settings, which need to know which rank approximation did better."""
    def each(f):
        return {s: f(s, mod) for s, mod in mods.items()}

    full = mods["q"].n_neurons
    yield "baseline", full, None, mods
    for r in ranks:
        yield "rank_svd", full, r, each(lambda s, m: with_rank(m, r))
        yield "rank_input", full, r, each(lambda s, m: with_rank(m, r, C))
    for n in keeps:
        yield "keep_size", n, None, each(lambda s, m: keep(m, top(size[s], n)))
    gen = torch.Generator().manual_seed(seed)
    for n in control_keeps:
        yield "keep_rate", n, None, each(lambda s, m: keep(m, top(rate[s], n)))
        yield "keep_random", n, None, each(lambda s, m: keep(m, top(torch.rand(rate[s].shape, generator=gen), n)))
    best = better_method(rows, [r for _, r in both])
    for n, r in both:
        yield "both", n, r, each(lambda s, m: with_rank(keep(m, top(size[s], n)), r,
                                                        C if best == "rank_input" else None))


def better_method(rows: list, ranks) -> str:
    """The rank approximation with the lower attention-pattern KL, summed over ``ranks``."""
    kl = {k: sum(r["kl_attn_pattern"] for r in rows if r["kind"] == k and r["rank"] in ranks)
          for k in ("rank_svd", "rank_input")}
    return min(kl, key=kl.get)


def table(rows: list) -> str:
    head = ("| kind | neurons | rank | stored params | % native | attn KL | next-token KL | NMSE | q active | "
            "k active | q max rate | k max rate |")
    lines = [head, "|" + "---|" * 12]
    for r in rows:
        lines.append(f"| {r['kind']} | {r['neurons_per_head']} | {r['rank'] or 'full'} | {r['stored_params']:,} | "
                     f"{r['pct_native']:.1f} | {r['kl_attn_pattern']:.4f} | {r['kl_next_token']:.5f} | "
                     f"{r['attn_output_nmse']:.4f} | {r['q_neurons_active_per_token']:.2f} | "
                     f"{r['k_neurons_active_per_token']:.2f} | {r['q_firing_rate_max']:.3f} | "
                     f"{r['k_firing_rate_max']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--stat-tokens", type=int, default=250_000, help="cached training tokens for C and importances")
    ap.add_argument("--seed", type=int, default=0, help="for the random choice of neurons")
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    ck = torch.load(f"{a.run}/{a.ckpt}", map_location="cpu")
    refuse_offset(ck, "compress_posthoc.py")
    refuse_hidden(ck, "compress_posthoc.py")
    refuse_experts(ck, "compress_posthoc.py")
    refuse_lateral(ck, "compress_posthoc.py")
    cfg = argparse.Namespace(**ck["args"])
    if ck["args"].get("enc_rank") is not None:
        raise SystemExit("this script is for runs with a full encoder W")
    dev = pick_device(a.device)
    model = load_model(cfg.model, getattr(torch, cfg.dtype)).to(dev).eval()
    attn, qn, kn = build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    mods = {"q": qn.requires_grad_(False), "k": kn.requires_grad_(False)}  # kept on the CPU; evaluated as copies
    native = query_weight(attn).numel() + attn.k_proj.weight.numel()

    cache = ActCache(a.cache)
    t0 = time.time()
    n_rows = min(-(-a.stat_tokens // (cache.seq_len - SKIP)), cache.n_seq)
    seqs = np.linspace(0, cache.n_seq - 1, n_rows).astype(int)  # spread over the whole cache
    chunks = (cache.read(c)[:, SKIP:].flatten(0, 1).float() for c in np.array_split(seqs, -(-n_rows // 4)))
    C, n_stat, size, rate = input_stats(chunks, mods)
    res = {"run": a.run, "ckpt": a.ckpt, "retrained": False, "native_qk_params": native,
           "stat_tokens": n_stat, "heldout_tokens": cache.heldout.numel(), "seed": a.seed,
           "spectrum": spectrum(mods, C, (128, 64)), "rows": []}
    print(f"input statistics from {n_stat} cached tokens, {time.time() - t0:.0f}s")
    print("spectrum:", json.dumps(res["spectrum"], indent=1), flush=True)

    want = json.loads((Path(a.run) / "results.json").read_text())["evals"][-1]
    for kind, n, r, changed in settings(mods, C, size, rate, a.seed, res["rows"]):
        t0 = time.time()
        q, k = (keep(changed[s], None).to(dev) for s in ("q", "k"))
        ev = evaluate(model, cfg.layer, q, k, cache.heldout)
        params = sum(stored_params(m.n_heads, n, m.head_dim, m.d_model, r) for m in (q, k))
        row = {"kind": kind, "neurons_per_head": n, "rank": r, "stored_params": params,
               "pct_native": 100 * params / native, **{m: ev[m] for m in METRICS}}
        res["rows"].append(row)
        print(f"{time.time() - t0:.0f}s", json.dumps(row), flush=True)
        if kind == "baseline":
            for m in ("kl_attn_pattern", "kl_next_token"):
                if abs(ev[m] / want[m] - 1) > 0.002:
                    raise SystemExit(f"the untouched checkpoint gives {m} {ev[m]:.5f}, the run logged {want[m]:.5f}")
        if kind == "both":
            res["both_uses"] = better_method(res["rows"], (128, 96))
        Path(a.out).write_text(json.dumps(res, indent=2))
    print("\nNo retraining in any row.\n" + table(res["rows"]))


if __name__ == "__main__":
    main()
