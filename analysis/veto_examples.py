"""Raw reading: which neuron cancels which in a two-pass run, and on what text?

    python analysis/veto_examples.py RUN_DIR --cache DIR [--ckpt ckpt_last.pt] [--side query] [--seqs 60]
                                     [--top 8] [--random 6]

A two-pass neuron (train.py --lateral) fires where (u + b) + (S z1) is positive: its own read against its threshold,
plus what the neurons of its head that fired in the first guess add or take away. A veto is a token where the
neuron's own read passes the threshold (u + b > 0) and the neuron is silent in the end. For each veto this finds the
sender that takes away the most, counts how often each (cancelled neuron, main sender) pair occurs, and prints for the
most frequent pairs and a few random ones: the entry of S, how alike the two neurons' readings are, the tokens each of
the two fires on most strongly, and a few places in the text where the veto happens (one per sequence).

It prints text to read, not a statistic. The "fires on" lists are each neuron's strongest firing in each sequence,
so they are a rough guide. CPU only: it reads the activation cache, the checkpoint and the tokenizer.
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from firing_rates import SKIP, pick_rows  # noqa: E402
from qkn.cache import ActCache  # noqa: E402


def passes(st: dict, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(first guess z1, own read u + b, final activation) for tokens h (tokens, d_model); each (tokens, heads, neurons)."""
    u = torch.einsum("hnd,td->thn", st["W"], h)
    z1 = torch.relu(u * st["lat_scale"] + st["lat_shift"] + st["b"])
    own = u + st["b"]
    return z1, own, torch.relu(own + torch.einsum("thm,hnm->thn", z1, st["S"]))


def find_vetoes(st: dict, h: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Every veto in h: (token, head, cancelled neuron, main sender, that sender's share of all that was taken away)."""
    z1, own, fin = passes(st, h)
    t, hh, a = ((own > 0) & (fin == 0)).nonzero(as_tuple=True)
    took = (z1[t, hh] * st["S"][hh, a]).clamp(max=0)                 # (vetoes, senders): what each sender takes away
    m = took.argmin(-1)
    share = took.gather(1, m[:, None])[:, 0] / took.sum(-1).clamp(max=-1e-30)
    return t, hh, a, m, share


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--side", default="query", choices=["query", "key"])
    ap.add_argument("--seqs", type=int, default=60, help="cached sequences to read")
    ap.add_argument("--top", type=int, default=8, help="most frequent pairs to print")
    ap.add_argument("--random", type=int, default=6, help="pairs to print from further down the list")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    ck = torch.load(Path(a.run) / a.ckpt, map_location="cpu", weights_only=False)
    st = {k: v.float() for k, v in ck["qn" if a.side == "query" else "kn"].items()}
    if "S" not in st:
        raise SystemExit("veto_examples.py needs a checkpoint trained with train.py --lateral")
    cache = ActCache(a.cache)
    tok = AutoTokenizer.from_pretrained(cache.meta["model"])
    rows, _ = pick_rows(cache.n_seq, cache.seq_len, ck["args"], a.seqs)
    H, N = st["b"].shape
    pairs, where = collections.Counter(), collections.defaultdict(list)
    strongest = collections.defaultdict(list)                        # (head, neuron) -> [(activation, row, position)]
    fired, held = torch.zeros(H, N), torch.zeros(H, N)
    for r in rows:
        h = cache.read([int(r)])[0, SKIP:].float()
        t, hh, n, m, share = find_vetoes(st, h)
        fin = passes(st, h)[2]
        fired += (fin > 0).sum(0)
        held += torch.zeros(H * N).index_add_(0, hh * N + n, torch.ones(len(t))).view(H, N)
        for ti, hi, ni, mi, si in zip(t.tolist(), hh.tolist(), n.tolist(), m.tolist(), share.tolist()):
            pairs[(hi, ni, mi)] += 1
            seen = where[(hi, ni, mi)]                               # one example per sequence, so they are not all one text
            if len(seen) < 4 and (not seen or seen[-1][0] != int(r)):
                seen.append((int(r), ti + SKIP, si))
        v, at = fin.flatten(1).max(0)
        for i in v.nonzero()[:, 0].tolist():
            strongest[divmod(i, N)].append((v[i].item(), int(r), at[i].item() + SKIP))
    text = lambda ids: tok.decode(ids).replace("\n", "\\n")
    context = lambda r, t: text(cache.ids[r][max(0, t - 6):t]) + " [[" + text(cache.ids[r][t:t + 1]) + "]]" + text(cache.ids[r][t + 1:t + 3])
    fires_on = lambda hi, ni: " | ".join(repr(tok.decode(cache.ids[r][t:t + 1])) for _, r, t in sorted(strongest[(hi, ni)], reverse=True)[:8])
    total, ranked = sum(pairs.values()), pairs.most_common()
    Wn = torch.nn.functional.normalize(st["W"], dim=-1)
    print(f"{a.side} side, {len(rows)} sequences: {total} vetoes, {len(ranked)} different (cancelled neuron, main sender) pairs; "
          f"the most frequent 1% of pairs are {100 * sum(c for _, c in ranked[:max(1, len(ranked) // 100)]) / max(total, 1):.0f}% of the vetoes")
    cut = (held / (held + fired).clamp_min(1)).flatten()             # per neuron: cancelled, of the times its own read passes
    print(f"per neuron, the share of those times it is cancelled: median {100 * cut.median().item():.0f}%, 90th percentile "
          f"{100 * cut.quantile(0.9).item():.0f}%, largest {100 * cut.max().item():.0f}%; cancelled more often than firing: "
          f"{100 * (cut > 0.5).float().mean().item():.0f}% of neurons")
    rest = ranked[200:2000]
    picks = ranked[:a.top] + random.Random(a.seed).sample(rest, min(a.random, len(rest)))
    for i, ((hi, ni, mi), c) in enumerate(picks):
        print(f"\n{'frequent' if i < a.top else 'random'}: head {hi}, neuron {ni} cancelled by neuron {mi}, {c} times; entry of S "
              f"{st['S'][hi, ni, mi]:+.2f}; cosine of their readings {(Wn[hi, ni] @ Wn[hi, mi]).item():+.2f}; "
              f"neuron {ni} fires {int(fired[hi, ni])} times and is cancelled {int(held[hi, ni])} times")
        print(f"  cancelled neuron fires on: {fires_on(hi, ni)}")
        print(f"  sender fires on:           {fires_on(hi, mi)}")
        for r, t, s in where[(hi, ni, mi)]:
            print(f"  veto at: {context(r, t)}   (this sender is {100 * s:.0f}% of what was taken away)")


if __name__ == "__main__":
    main()
