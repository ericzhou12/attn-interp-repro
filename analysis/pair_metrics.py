"""The post's pair metrics for trained checkpoints: how many neuron pairs a strong attention link rests on, how much
they cancel, and how the credit is spread over neurons.

    python analysis/pair_metrics.py RUN_DIR[/ckpt_x.pt] ... --cache DIR [--out runs/pair_metrics.json] [--show 3]

No training: checkpoints are read, never written, and everything runs on the CPU. Everything is measured in the
rebuilt layer (neurons swapped in), on links picked from the original layer, over the cache's held-out documents.

Strong link    (query head h, query position t, key position s) where the ORIGINAL layer puts at least 30% of h's
               attention on s, with t >= 32 and 1 <= s <= t. The same links are used for every checkpoint.
Centred score  dl(t, s) = l(t, s) - mean of l(t, p) over p = 0..t, l being the rebuilt layer's pre-softmax score.
Pair credit    C[a, b] = scaling * <q_a(t), k_b(s) - mean of k_b(p) over p = 0..t>, with q_a and k_b each neuron's part
               of the query and key vector after the norm (its scalar held at the actual value) and the rotary
               embedding. A key neuron silent at s but not elsewhere still gets credit. The sum of C must equal dl.
Cancellation   sum |C| / |sum C| per link.
Neuron credit  aQ[a] = sum over b of C, aK[b] = sum over a. Per link, the positive parts of each side are scaled to sum
               to 1, then averaged over links. Heads are pooled: a query neuron is a (query head, index), a key neuron a
               (KEY head, index), and links of the query heads that share a key head add to the same key neurons. Every
               link weighs the same, so a head weighs as much as its number of strong links.
Firing rate    share of all held-out tokens (position 0 included) on which the neuron is above zero.

"Pairs for 80% of positive credit" is NOT defined in the text this was written from. Three readings are computed:
per_link       (the main one, OUR reading) the fewest pairs whose positive credits reach 80% of the link's total
               positive credit.
per_link_net   the fewest pairs whose positive credits reach 80% of the link's centred score itself. Needs dl > 0.
pooled         over all links at once: the fewest distinct (query head, a, b) that hold 80% of the positive credit,
               each link's positive credit scaled to sum to 1 first.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl  # noqa: E402
from qkn.cache import ActCache  # noqa: E402
from qkn.credits import check_credits, neuron_state, normed_parts, rope  # noqa: E402
from qkn.neurons import refuse_offset  # noqa: E402
from train import build_from_args, tilde  # noqa: E402

SKIP, MIN_ATTN = 32, 0.3   # the post's cuts for a strong link
SHARE, DENSE, TOP = 0.8, 0.2, 10
KL_TOL = 0.005             # allowed relative distance from the run's own pattern KL (it was measured on the GPU)
CHUNK = 128                # links per batch


# --- arithmetic on finished credits ---------------------------------------------------------


def strong_links(logp: torch.Tensor, min_attn: float = MIN_ATTN, skip: int = SKIP) -> torch.Tensor:
    """logp: (heads, query, key) of the original layer. Rows of (head, t, s)."""
    strong = logp.exp() >= min_attn
    strong[:, :skip] = False
    strong[:, :, 0] = False
    return strong.nonzero()


def centred(scores: torch.Tensor, links: torch.Tensor) -> torch.Tensor:
    """dl for each link. scores: (heads, query, key), -inf above the diagonal."""
    h, t, s = links.T
    rows = scores[h, t].double()
    mean = torch.where(torch.isfinite(rows), rows, 0.0).sum(-1) / (t + 1)
    return rows.gather(1, s[:, None])[:, 0] - mean


def cancellation(C: torch.Tensor) -> torch.Tensor:
    return C.abs().sum((-1, -2)) / C.sum((-1, -2)).abs()


def n_to_reach(values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per row, the fewest of the largest entries whose sum reaches ``target`` (nan if they never do)."""
    run = values.double().sort(-1, descending=True).values.cumsum(-1)
    goal = target.double()[..., None] * (1 - 1e-12)
    n = (run < goal).sum(-1) + 1
    return torch.where((run[..., -1:] >= goal)[..., 0], n.double(), torch.nan)


def positive_shares(x: torch.Tensor) -> torch.Tensor:
    """Positive parts of each row, scaled to sum to 1 (a row with none stays zero)."""
    x = x.double().clamp(min=0)
    total = x.sum(-1, keepdim=True)
    return torch.where(total > 0, x / total, 0.0)


def side_summary(p: torch.Tensor, rate: torch.Tensor) -> dict:
    """p: credit per neuron, summing to 1. rate: firing rate per neuron. Both flat over heads."""
    p, rate = p.double().flatten(), rate.double().flatten()
    fires = rate > 0
    return {"neurons": len(p), "never_fire": int((~fires).sum()),
            "median_firing_rate": rate[fires].quantile(0.5).item(),
            "credit_weighted_firing_rate": (p * rate).sum().item(),
            "credit_from_dense_neurons": p[rate >= DENSE].sum().item(),
            "top10_credit_share": p.topk(min(TOP, len(p))).values.sum().item(),
            "neurons_for_80pct": int(n_to_reach(p[None], SHARE * p.sum()[None])[0])}


def spread(x: torch.Tensor) -> dict:
    x = x[torch.isfinite(x)].double()
    return {"median": x.quantile(0.5).item(), "mean": x.mean().item(), "p10": x.quantile(0.1).item(),
            "p90": x.quantile(0.9).item(), "links": len(x)}


# --- credits from the layer -----------------------------------------------------------------


def key_parts(attn, zk: torch.Tensor, dk: torch.Tensor, pos) -> tuple[torch.Tensor, torch.Tensor]:
    """One key head over one document: each neuron's rotated part of the key at every position, and its
    running mean over positions 0..t. Both (T, neurons, head_dim), float64 so the mean stays exact."""
    k = rope(attn, normed_parts(attn.k_norm, zk, dk), pos).double()
    return k, k.cumsum(0) / torch.arange(1, len(k) + 1, dtype=k.dtype)[:, None, None]


def centred_credits(attn, zq_t: torch.Tensor, dq: torch.Tensor, pos_t, k: torch.Tensor, k_mean: torch.Tensor,
                    t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """C for links (t, s) of one query head, (links, query neurons, key neurons)."""
    q = rope(attn, normed_parts(attn.q_norm, zq_t, dq), pos_t).double()
    return attn.scaling * (q @ (k[s] - k_mean[t]).mT)


@torch.no_grad()
def measure(attn, docs: list, links: list, qn, kn, show=None) -> dict:
    """docs: (h, pos) per document; links: strong links per document. ``show(doc, h, t, s, dl, C)`` sees every link."""
    H, group = qn.n_heads, qn.n_heads // kn.n_heads
    dq, dk = qn.directions(), kn.directions()
    pq = torch.zeros(H, qn.n_neurons, dtype=torch.float64)
    pk = torch.zeros(kn.n_heads, kn.n_neurons, dtype=torch.float64)
    pooled = torch.zeros(H, qn.n_neurons, kn.n_neurons, dtype=torch.float64)
    fired_q, fired_k, tokens, kl, worst = torch.zeros_like(pq), torch.zeros_like(pk), 0, [], 0.0
    per = {x: [] for x in ("dl", "cancel", "n80", "n80_net", "silent", "active_q", "active_k")}
    has_q = has_k = 0
    for d, ((h, pos), found) in enumerate(zip(docs, links)):
        st = neuron_state(attn, h, pos, qn, kn)
        kl.append(pattern_kl(st["lp_n"], st["lp_s"])[:, :, SKIP:].mean())
        zq, zk = st["zq"][0], st["zk"][0]
        fired_q += (zq > 0).sum(0); fired_k += (zk > 0).sum(0); tokens += len(zq)
        cos, sin = (p[0] for p in pos)
        for kh in found[:, 0].div(group, rounding_mode="floor").unique().tolist():
            k, k_mean = key_parts(attn, zk[:, kh], dk[kh], (cos, sin))
            for qh in range(kh * group, (kh + 1) * group):
                for part in found[found[:, 0] == qh].split(CHUNK):
                    if not len(part):
                        continue
                    t, s = part[:, 1], part[:, 2]
                    dl = centred(st["score_s"][0], part)
                    C = centred_credits(attn, zq[t, qh], dq[qh], (cos[t], sin[t]), k, k_mean, t, s)
                    worst = max(worst, check_credits(C, dl))
                    flat = C.flatten(1).clamp(min=0)
                    total = flat.sum(-1)
                    a, b = positive_shares(C.sum(-1)), positive_shares(C.sum(-2))
                    pq[qh] += a.sum(0); pk[kh] += b.sum(0)
                    has_q += int((a.sum(-1) > 0).sum()); has_k += int((b.sum(-1) > 0).sum())
                    pooled[qh] += positive_shares(flat).sum(0).view_as(pooled[qh])
                    silent = (C.clamp(min=0).sum(-2) * (zk[s, kh] == 0)).sum(-1) / total
                    net = torch.where(dl > 0, SHARE * dl, torch.inf)  # inf: never reached, so left out
                    for name, v in (("dl", dl), ("cancel", cancellation(C)), ("n80", n_to_reach(flat, SHARE * total)),
                                    ("n80_net", n_to_reach(flat, net)), ("silent", silent),
                                    ("active_q", (zq[t, qh] > 0).sum(-1)), ("active_k", (zk[s, kh] > 0).sum(-1))):
                        per[name].append(v.double())
                    if show:
                        for c in range(len(part)):
                            show(d, qh, int(t[c]), int(s[c]), dl[c].item(), C[c])
    per = {x: torch.cat(v) for x, v in per.items()}
    n = len(per["dl"])
    pool = pooled.flatten()
    return {
        "kl_attn_pattern": torch.stack(kl).mean().item(), "strong_links": n, "pair_share_largest_error": worst,
        "centred_score": spread(per["dl"]), "links_with_centred_score_at_most_0": int((per["dl"] <= 0).sum()),
        "cancellation": spread(per["cancel"]),
        "pairs_for_80pct": {"per_link": spread(per["n80"]), "per_link_net": spread(per["n80_net"]),
                            "pooled": int(n_to_reach(pool[None], SHARE * pool.sum()[None])[0])},
        "positive_credit_on_key_neurons_silent_at_s": spread(per["silent"]),
        "active_query_neurons_at_t": spread(per["active_q"]), "active_key_neurons_at_s": spread(per["active_k"]),
        "query": side_summary(pq / has_q, fired_q / tokens) | {"links": has_q},
        "key": side_summary(pk / has_k, fired_k / tokens) | {"links": has_k}}


def run_kl(path: Path) -> float | None:
    """The pattern KL the run itself logged for this checkpoint (first or last eval), if it is one of those two."""
    at = {"ckpt_init.pt": 0, "ckpt_last.pt": -1}.get(path.name)
    res = path.with_name("results.json")
    return None if at is None or not res.exists() else json.loads(res.read_text())["evals"][at]["kl_attn_pattern"]


def printer(tok, held: torch.Tensor, every: int):
    """Prints every ``every``-th link: the two words in context and the pairs that carry it."""
    seen = [0]

    def text(d, i):
        return repr(tok.decode(held[d, max(0, i - 6):i])) + " >" + repr(tok.decode(held[d, i:i + 1])) + "<"

    def show(d, h, t, s, dl, C):
        seen[0] += 1
        if seen[0] % every:
            return
        N, order = C.shape[1], C.abs().flatten().topk(6).indices.tolist()
        pos = C.clamp(min=0)
        n80 = int(n_to_reach(pos.flatten()[None], SHARE * pos.sum()[None])[0])
        print(f"  doc {d} head {h}: query {t} {text(d, t)}  key {s} {text(d, s)}\n    dl {dl:.2f}, positive {pos.sum():.2f}, "
              f"cancellation {cancellation(C):.2f}, pairs for 80% {n80}; largest: "
              + ", ".join(f"q{x // N}*k{x % N} {C.flatten()[x]:+.2f}" for x in order), flush=True)
    return show


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+", help="run folders (their ckpt_last.pt) or checkpoint files")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sample", type=int, default=0, help="measure on this many links drawn at random (seed 0); 0: all")
    ap.add_argument("--show", type=int, default=0, help="print about this many single links per checkpoint")
    ap.add_argument("--out", default=str(ROOT / "runs" / "pair_metrics.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cache = ActCache(a.cache)
    name, layer, held = cache.meta["model"], cache.meta["layer"], cache.heldout
    toy = Path(name).exists()  # a folder on disk is one of the tests' random models
    tag = "toy: " if toy else ""
    # only the layers up to this one are needed
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, num_hidden_layers=layer + 1)
    model.eval().requires_grad_(False)
    attn = get_attn(model, layer)
    docs, links = [], []
    for doc in held:
        h, pos = block_inputs(model, layer, doc[None])
        docs.append((h.float(), tuple(p.float() for p in pos)))
        links.append(strong_links(attn_forward(attn, *docs[-1])[1][0], MIN_ATTN))
    found, per_doc = sum(map(len, links)), [len(x) for x in links]
    if not found:
        raise SystemExit(f"{tag}no strong links on these documents")
    if a.sample:
        keep = torch.zeros(found, dtype=torch.bool)
        keep[torch.randperm(found, generator=torch.Generator().manual_seed(0))[:a.sample]] = True
        links = [x[k] for x, k in zip(links, keep.split(per_doc))]
    n = sum(map(len, links))
    per_head = torch.cat(links)[:, 0].bincount(minlength=attn.o_proj.in_features // attn.head_dim).tolist()
    print(f"{tag}{n} of {found} strong links on {len(held)} held-out documents; per query head {per_head}", flush=True)
    res = {"toy": toy, "model": tilde(name), "layer": layer, "date": date.today().isoformat(),
           "heldout_docs": len(held), "seq_len": held.shape[1], "min_attention": MIN_ATTN, "min_query_position": SKIP,
           "strong_links": n, "strong_links_found": found, "strong_links_found_per_doc": per_doc,
           "strong_links_per_query_head": per_head,
           "self_links": int(sum((x[:, 1] == x[:, 2]).sum() for x in links)),
           "note": "pairs_for_80pct holds this repo's readings; the post's definition was not available", "checkpoints": {}}
    for arg in a.ckpts:
        t0 = time.time()
        path = Path(arg) if arg.endswith(".pt") else Path(arg) / "ckpt_last.pt"
        ck = torch.load(path, map_location="cpu")
        refuse_offset(ck, "pair_metrics.py")
        if (ck["args"]["model"], ck["args"]["layer"]) != (name, layer):
            raise SystemExit(f"{tilde(path)} was trained on another model or layer than the cache")
        _, qn, kn = build_from_args(model, ck["args"])
        qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
        show = None
        if a.show:
            print(f"{tag}{tilde(path)}")
            show = printer(AutoTokenizer.from_pretrained(name), held, max(1, n // a.show))
        r = measure(attn, docs, links, qn, kn, show)
        logged = run_kl(path)
        if logged is not None and abs(r["kl_attn_pattern"] / logged - 1) > KL_TOL:
            raise SystemExit(f"{tilde(path)}: pattern KL {r['kl_attn_pattern']:.4g} here, {logged:.4g} in results.json")
        r = {"rate_cap": ck["args"]["rate_cap"], "seed": ck["args"]["seed"], "kl_attn_pattern_in_results": logged} | r
        r["seconds"] = round(time.time() - t0, 1)
        try:
            key = tilde(path.resolve().relative_to(ROOT))
        except ValueError:
            key = tilde(path)
        res["checkpoints"][key] = r
        print(f"{tag}{key}", json.dumps(r, indent=1), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
