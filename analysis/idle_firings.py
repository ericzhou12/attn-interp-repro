"""How many query-neuron firings change nothing in the attention row they belong to?

    python analysis/idle_firings.py RUN_DIR --cache DIR [--ckpt ckpt_trimmed.pt] [--docs 8] [--device cpu] [--out FILE.json]

A query neuron reads only its own token, so it fires wherever its trigger is, whether or not an earlier token holds
anything its write direction would pick out. Such a firing still counts against the neuron's firing cap. This takes
one trained checkpoint, changes nothing in it, and for every firing of every query neuron on the held-out documents
removes that one firing, puts the query vector through the model's norm again and recomputes the whole attention row.
For each firing it records

- ``moved``: the share of the row's attention that moves (total variation between the row with and without it);
- ``benefit``: how much worse the row matches the original layer without it (rise in KL to the original row; a
  negative value means the row is closer to the original without the firing).

Removing firings one at a time overstates what is idle when neurons back each other up, so the script then removes
the least useful share of all query firings at once (10% to 50%, ranked by ``moved`` and by ``benefit``) and
re-measures the attention-pattern KL, with the same share removed at random as the control.

What it can show: how much of the query side's firing allowance the trained layer spends where it has no effect, with
no retraining. What it cannot show: that a layer could learn to tell those firings apart in advance, or what it would
gain by firing elsewhere in their place. The ranking by ``benefit`` uses the original attention row, which a gate
inside the layer would not have; the ranking by ``moved`` uses only the rebuilt layer's own keys.

Loads the model up to the layer only, so it runs on the CPU while the GPU is busy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qkn.attn import attn_forward, block_inputs, get_attn, n_query_heads, pattern_kl  # noqa: E402
from qkn.cache import ActCache  # noqa: E402
from qkn.credits import rope  # noqa: E402

SKIP = 32  # query positions below this are left out, as in qkn.metrics.evaluate
IDLE = 0.01  # a firing that moves less than this share of its row's attention is called idle
SHARES = (0.1, 0.2, 0.3, 0.5)


def keys_of(attn, zk: torch.Tensor, dk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """One key head's normed and rotated key vectors at every position, (T, head_dim), from activations (T, neurons)."""
    return rope(attn, attn.k_norm(zk @ dk)[:, None], (cos, sin))[:, 0]


def log_rows(attn, q: torch.Tensor, keys: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """Log attention rows (cells, T) of query vectors q (cells, head_dim, before the norm) sitting at positions i."""
    qr = rope(attn, attn.q_norm(q)[:, None], (cos[i], sin[i]))[:, 0]
    scores = (attn.scaling * (qr @ keys.T)).float()
    future = torch.arange(len(keys), device=q.device)[None] > i[:, None]
    return scores.masked_fill(future, float("-inf")).log_softmax(-1)


def kl_rise(logp: torch.Tensor, logr: torch.Tensor, logr_new: torch.Tensor) -> torch.Tensor:
    """KL(p || r_new) - KL(p || r) per row; the three log rows share the causal mask."""
    p = logp.exp()
    return torch.where(p > 0, p * (logr - logr_new), torch.zeros_like(p)).sum(-1)


def firing_effects(attn, zq, dq, keys, cos, sin, logp, skip: int = SKIP, chunk: int = 2048) -> dict:
    """Effect of removing each firing of one query head, one at a time.

    zq: (T, neurons) activations, dq: (neurons, head_dim) write directions, keys: ``keys_of`` the head's key head,
    logp: (T, T) the original layer's log rows. Returns ``i`` and ``a`` (position and neuron of each firing from
    position ``skip`` on), ``moved`` and ``benefit`` as described in the module docstring, and ``logr``, the rebuilt
    log rows (T, T) with nothing removed.
    """
    T = len(zq)
    q = zq @ dq
    logr = log_rows(attn, q, keys, cos, sin, torch.arange(T, device=zq.device))
    i, a = (zq[skip:] > 0).nonzero(as_tuple=True)
    i = i + skip
    moved, benefit = [], []
    for s in range(0, len(i), chunk):
        ii, aa = i[s:s + chunk], a[s:s + chunk]
        new = log_rows(attn, q[ii] - zq[ii, aa][:, None] * dq[aa], keys, cos, sin, ii)
        moved.append(0.5 * (new.exp() - logr[ii].exp()).abs().sum(-1))
        benefit.append(kl_rise(logp[ii], logr[ii], new))
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0, device=zq.device)  # noqa: E731
    return {"i": i, "a": a, "moved": cat(moved), "benefit": cat(benefit), "logr": logr}


def head_kl(attn, zq, dq, keys, cos, sin, logp, skip: int = SKIP) -> torch.Tensor:
    """Attention-pattern KL of each row from ``skip`` on, (T - skip,), for one query head with activations zq."""
    i = torch.arange(skip, len(zq), device=zq.device)
    logr = log_rows(attn, zq[i] @ dq, keys, cos, sin, i)
    return kl_rise(logp[i], logp[i], logr)


def quantiles(x: torch.Tensor, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    x = x.double().cpu().sort().values
    return {f"p{round(100 * q)}": x[min(int(q * len(x)), len(x) - 1)].item() for q in qs}


def main() -> None:
    from transformers import AutoModelForCausalLM

    from train import build_from_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", default="ckpt_trimmed.pt")
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    cache = ActCache(a.cache)
    name, layer = cache.meta["model"], cache.meta["layer"]
    toy = Path(name).exists()
    tag = "toy: " if toy else ""
    ck = torch.load(Path(a.run) / a.ckpt, map_location="cpu", weights_only=False)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1).eval().to(dev)
    attn = get_attn(model, layer)
    _, qn, kn = build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    qn, kn = qn.eval().to(dev), kn.eval().to(dev)
    if qn.out_bias or kn.out_bias:
        raise SystemExit("idle_firings.py does not support modules with a constant output vector (train.py --out-bias)")
    H, g = n_query_heads(attn), attn.num_key_value_groups
    dq, dk = qn.directions().float(), kn.directions().float()

    docs, fir = [], {k: [] for k in ("doc", "head", "i", "a", "moved", "benefit", "row_max")}
    own, ref = [], []
    for d, ids in enumerate(cache.heldout[:a.docs]):
        h, pos = block_inputs(model, layer, ids[None].to(dev))
        h, (cos, sin) = h.float(), (p[0].float() for p in pos)
        logp = attn_forward(attn, h, (cos[None], sin[None]))[1][0]
        lp_s = attn_forward(attn, h, (cos[None], sin[None]), qn, kn)[1][0]
        ref.append(pattern_kl(logp, lp_s)[:, SKIP:].double().mean().item())
        zq, zk = qn.activate(qn.last_pre)[0].float(), kn.activate(kn.last_pre)[0].float()
        keys = [keys_of(attn, zk[:, kh], dk[kh], cos, sin) for kh in range(zk.shape[1])]
        docs.append({"zq": zq, "keys": keys, "cos": cos, "sin": sin, "logp": logp})
        rows = []
        for hd in range(H):
            e = firing_effects(attn, zq[:, hd], dq[hd], keys[hd // g], cos, sin, logp[hd])
            rows.append(kl_rise(logp[hd, SKIP:], logp[hd, SKIP:], e["logr"][SKIP:]).double().mean().item())
            n = len(e["i"])
            fir["doc"].append(torch.full((n,), d)); fir["head"].append(torch.full((n,), hd))
            for k in ("i", "a", "moved", "benefit"):
                fir[k].append(e[k].cpu())
            fir["row_max"].append(logp[hd].exp().max(-1).values[e["i"]].cpu())
        own.append(sum(rows) / H)
        print(f"{tag}document {d + 1}/{min(a.docs, len(cache.heldout))}: attention-pattern KL {own[-1]:.4f} "
              f"(the layer's own forward pass: {ref[-1]:.4f})", flush=True)
    fir = {k: torch.cat(v) for k, v in fir.items()}
    base, base_ref = sum(own) / len(own), sum(ref) / len(ref)
    if abs(base - base_ref) > 1e-4 * max(1.0, base_ref):
        raise SystemExit(f"rows rebuilt head by head give KL {base:.6f}, the layer's own forward pass {base_ref:.6f}")
    n, T = len(fir["moved"]), len(cache.heldout[0])
    moved, benefit = fir["moved"], fir["benefit"]
    idle, parked = moved < IDLE, fir["row_max"] > 0.9
    pos_benefit = benefit.clamp(min=0).double()
    by_benefit = pos_benefit.sort(descending=True).values.cumsum(0) / pos_benefit.sum().clamp(min=1e-30)
    key = fir["head"] * dq.shape[1] + fir["a"]
    n_fire = torch.bincount(key, minlength=H * dq.shape[1]).double()
    n_idle = torch.bincount(key[idle], minlength=H * dq.shape[1]).double()
    per_neuron = (n_idle / n_fire.clamp(min=1))[n_fire >= 20]
    res = {"toy": toy, "model": str(name).replace(str(Path.home()), "~"), "layer": layer, "run": a.run, "ckpt": a.ckpt,
           "heldout_docs": len(docs), "kl_attn_pattern": base, "query_firings": n,
           "query_firing_per_token": n / (len(docs) * H * (T - SKIP)),
           "idle_threshold": IDLE,
           "share_moving_less_than": {str(t): (moved < t).double().mean().item() for t in (0.001, 0.01, 0.05)},
           "moved": quantiles(moved), "benefit": quantiles(benefit),
           "share_with_no_benefit": (benefit <= 0).double().mean().item(),
           "share_of_benefit_from_top_tenth": by_benefit[max(int(0.1 * n) - 1, 0)].item(),
           "share_of_benefit_from_top_half": by_benefit[max(int(0.5 * n) - 1, 0)].item(),
           "rows_parked": {"share_of_firings": parked.double().mean().item(),
                           "idle_share_in_parked_rows": idle[parked].double().mean().item() if parked.any() else None,
                           "idle_share_in_other_rows": idle[~parked].double().mean().item() if (~parked).any() else None},
           "idle_share_per_neuron": quantiles(per_neuron) if len(per_neuron) else None,
           "per_head_idle_share": [idle[fir["head"] == hd].double().mean().item() for hd in range(H)],
           "removed_at_once": []}
    print(f"{tag}{n:,} query firings on {len(docs)} documents ({res['query_firing_per_token']:.1f} per token and head); "
          f"attention-pattern KL {base:.4f}")
    print(f"{tag}moving under 0.1% / 1% / 5% of their row's attention: "
          + " / ".join(f"{100 * v:.1f}%" for v in res["share_moving_less_than"].values()) + " of firings")
    print(f"{tag}median firing moves {100 * res['moved']['p50']:.2f}% of its row; {100 * res['share_with_no_benefit']:.1f}% "
          f"of firings leave the row no worse when removed; the top tenth carries "
          f"{100 * res['share_of_benefit_from_top_tenth']:.0f}% of the benefit")

    gen = torch.Generator().manual_seed(a.seed)
    orders = {"least moved": moved.argsort(), "least benefit": benefit.argsort(), "random": torch.randperm(n, generator=gen)}
    for share in SHARES:
        for label, order in orders.items():
            drop = order[:int(share * n)]
            kls = []
            for d, doc in enumerate(docs):
                sel = drop[fir["doc"][drop] == d]
                zq = doc["zq"].clone()
                zq[fir["i"][sel].to(dev), fir["head"][sel].to(dev), fir["a"][sel].to(dev)] = 0
                kls.append(sum(head_kl(attn, zq[:, hd], dq[hd], doc["keys"][hd // g], doc["cos"], doc["sin"],
                                       doc["logp"][hd]).double().mean().item() for hd in range(H)) / H)
            kl = sum(kls) / len(kls)
            res["removed_at_once"].append({"share": share, "ranked_by": label, "kl_attn_pattern": kl, "against_as_trained": kl / base - 1})
            print(f"{tag}{100 * share:.0f}% of query firings removed, {label:13s}: attention-pattern KL {kl:.4f} "
                  f"({100 * (kl / base - 1):+.1f}%)", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
