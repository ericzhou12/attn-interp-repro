"""Write docs/explainer/explorer.json for one trained run. The format is docs/explainer/SCHEMA.md.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python analysis/export_explorer.py RUN_DIR --cache CACHE_DIR

RUN_DIR holds ckpt_last.pt and results.json from train.py. With --cache, the corpus scan reads
block inputs saved by cache_acts.py; without it, the run's dataset is streamed.

Heads shown in the explorer: of the half of the query heads with the lowest first_token_mass
(native attention on position 0, where there is little to look at), the --explore-heads heads
with the lowest attention-pattern KL.

Passages: the first held-out documents whose opening reads as prose, meaning at least 80% purely
alphabetic tokens, at least 3 sentence ends and at most 2 line breaks. If too few pass, the
documents with the largest alphabetic share fill the remaining places.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qkn.attn import block_inputs, pattern_kl  # noqa: E402
from qkn.cache import ActCache  # noqa: E402
from qkn.credits import attention_without, check_credits, neuron_state, pair_credits  # noqa: E402
from qkn.data import batches, heldout_and_train  # noqa: E402
from qkn.neurons import refuse_offset  # noqa: E402
from train import build_from_args, load_model, pick_device  # noqa: E402

SKIP = 32  # query positions left out of the held-out averages, as in evaluate()
SHARE_K = [1, 2, 3, 5, 8, 12, 20, 40]
KEYS, DETAILS, PAIRS, DROP_PAIRS = 5, 2, 8, 3  # per row, per row, per detail, per detail
EXAMPLES, TOP_ACTS, TOP_TOKENS = 5, 200, 5     # per neuron
LABELS = 3                                     # tokens per neuron in the "labels" section
BEFORE, AFTER = 8, 2                           # context tokens around an example


def sig(x):
    """Plain numbers at 4 significant figures, through nested lists and arrays."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [sig(v) for v in x]
    v = float(f"{float(x):.4g}")
    return int(v) if v.is_integer() else v


# --- held-out documents: per-head numbers and pair shares --------------------------------


def cell_shares(credits: torch.Tensor):
    """(share of the positive credit in the top k pairs for k in SHARE_K, pairs needed for 90%)."""
    pos = credits.clamp(min=0).flatten(1)
    n = min(max(SHARE_K[-1], int((pos > 0).sum(-1).max())), pos.shape[1])
    top = pos.topk(n, dim=-1).values.cpu().double()
    total = top.sum(-1)
    share = top[total > 0].cumsum(-1) / total[total > 0, None]
    return share[:, [min(k, n) - 1 for k in SHARE_K]], (share < 0.9 - 1e-9).sum(-1) + 1


def same_index_share(credits: torch.Tensor) -> torch.Tensor:
    """Per cell, the share of the positive credit on pairs (a, a): query neuron a with key neuron a.
    The init lines neuron a up on both sides, so this says how much of that pairing training kept."""
    pos = credits.clamp(min=0)
    total = pos.flatten(1).sum(-1).cpu().double()
    diag = pos.diagonal(dim1=-2, dim2=-1).sum(-1).cpu().double()
    return diag[total > 0] / total[total > 0]


@torch.no_grad()
def heldout_stats(model, layer, attn, qn, kn, held, n_cells: int, seed: int):
    """The ``heads`` and ``pair_share`` sections. Cells are spread evenly over documents and heads."""
    dev, H, group = attn.k_proj.weight.device, qn.n_heads, qn.n_heads // kn.n_heads
    dq, dk = qn.directions(), kn.directions()
    gen = torch.Generator().manual_seed(seed)
    m = max(1, round(n_cells / (len(held) * H)))
    kl, first, q_act, k_act = [], [], [], []
    shares, need, same = [[] for _ in range(H)], [[] for _ in range(H)], [[] for _ in range(H)]
    worst, at_zero = 0.0, 0
    for doc in held:
        h, pos = block_inputs(model, layer, doc[None].to(dev))
        h, pos = h.float(), [p.float() for p in pos]
        st = neuron_state(attn, h, pos, qn, kn)
        cos, sin = (p[0] for p in pos)
        kl.append(pattern_kl(st["lp_n"], st["lp_s"])[0, :, SKIP:].mean(-1).cpu())
        first.append(st["lp_n"][0, :, SKIP:, 0].exp().mean(-1).cpu())
        q_act.append((st["zq"][0] > 0).float().sum(-1).mean(0).cpu())
        k_act.append((st["zk"][0] > 0).float().sum(-1).mean(0).cpu())
        for q_head in range(H):
            i = torch.randint(SKIP, len(doc), (m,), generator=gen).to(dev)
            lp = st["lp_s"][0, q_head, i].clone()
            at_zero += int((lp.argmax(-1) == 0).sum())
            lp[:, 0] = float("-inf")  # explain the top key other than the first token, see top_other_key
            j = lp.argmax(-1)
            credits = pair_credits(attn, st["zq"][0, i, q_head], st["zk"][0, j, q_head // group],
                                   dq[q_head], dk[q_head // group], (cos[i], sin[i]), (cos[j], sin[j]))
            worst = max(worst, check_credits(credits, st["score_s"][0, q_head, i, j]))
            share, n90 = cell_shares(credits)
            shares[q_head].append(share)
            need[q_head].append(n90)
            same[q_head].append(same_index_share(credits))
    kl, first, q_act, k_act = (torch.stack(x).mean(0).tolist() for x in (kl, first, q_act, k_act))
    need = [torch.cat(x).numpy() for x in need]
    same = [torch.cat(x).numpy() for x in same]
    heads = [{"head": x, "k_head": x // group, "kl": sig(kl[x]), "first_token_mass": sig(first[x]),
              "q_active": sig(q_act[x]), "k_active": sig(k_act[x // group]),
              "pairs_for_90": sig(np.median(need[x])) if len(need[x]) else None,
              "same_index_share": sig(np.median(same[x])) if len(same[x]) else None} for x in range(H)]
    share = torch.cat([s for x in shares for s in x]).numpy()
    pair_share = {"k": SHARE_K, "median": sig(np.median(share, 0)), "p10": sig(np.quantile(share, 0.1, 0)),
                  "p90": sig(np.quantile(share, 0.9, 0)), "cells": len(share)}
    drawn = m * H * len(held)
    pair_share["first_token_share"] = sig(at_zero / drawn)
    pair_share["same_index_median"] = sig(np.median(np.concatenate(same)))
    print(f"held-out: mean pattern KL {np.mean(kl):.4g} over {len(held)} docs; {drawn} cells, "
          f"{drawn - len(share)} without positive credit, {at_zero / drawn:.0%} of rows have position 0 as their overall top key; "
          f"credit-sum error at most {worst:.2g}")
    return heads, pair_share


def choose_heads(heads: list[dict], n: int) -> list[int]:
    """See the module docstring. Returned in head order."""
    half = sorted(heads, key=lambda r: r["first_token_mass"])[:max(n, len(heads) // 2)]
    return sorted(r["head"] for r in sorted(half, key=lambda r: r["kl"])[:n])


# --- wiring: each explorer head's average ledger -------------------------------------------


def pack_matrix(M: torch.Tensor) -> dict:
    """A nonnegative (query neurons x key neurons) matrix as base64 uint8, row-major. The square
    root keeps weak pairs visible: value = scale * (byte / 255) ** 2."""
    s, total = M.max().item(), M.sum().item()
    byte = (255 * (M / s).sqrt()).round().clamp(0, 255) if s > 0 else torch.zeros_like(M)
    top = torch.where(M.max(-1).values > 0, M.argmax(-1), -1)
    return {"scale": sig(s), "data": base64.b64encode(byte.to(torch.uint8).numpy().tobytes()).decode(),
            "n": len(M), "row_sum_top": top.tolist(), "diag_share": sig(M.trace() / total) if total > 0 else None}


@torch.no_grad()
def wiring(model, layer, attn, qn, kn, held, heads: list[int], n_cells: int, seed: int) -> dict:
    """The ``wiring`` section: per head, the positive credit of every neuron pair, averaged over cells.

    A cell is a query i >= SKIP and its most-attended key under the neuron model, not counting
    position 0: most heads put their single largest weight on the first token of the document, and
    that resting attention is not what the ledger is for. Up to ``n_cells`` cells are drawn at random,
    without replacement, from all docs.
    """
    dev, group = attn.k_proj.weight.device, qn.n_heads // kn.n_heads
    dq, dk = qn.directions(), kn.directions()
    gen = torch.Generator().manual_seed(seed)
    docs, cells = [], {x: [] for x in heads}  # per head: rows of (doc, i, j)
    for d, doc in enumerate(held):
        h, pos = block_inputs(model, layer, doc[None].to(dev))
        pos = [p.float() for p in pos]
        st = neuron_state(attn, h.float(), pos, qn, kn)
        i, keep = torch.arange(SKIP, len(doc)), {}
        for x in heads:
            lp = st["lp_s"][0, x, SKIP:].clone()
            lp[:, 0] = float("-inf")
            j = lp.argmax(-1)
            score = st["score_s"][0, x, SKIP:].gather(1, j[:, None])[:, 0]
            keep[x] = [t.cpu() for t in (st["zq"][0, :, x], st["zk"][0, :, x // group], score)]
            j = j.cpu()
            cells[x].append(torch.stack([torch.full_like(i, d), i, j], 1))
        docs.append(([p[0] for p in pos], keep))

    out, worst = {}, 0.0
    for x in heads:
        found = torch.cat(cells[x])
        used = found[torch.randperm(len(found), generator=gen)[:n_cells]]
        M = torch.zeros(qn.n_neurons, kn.n_neurons, dtype=torch.float64)
        for d, ((cos, sin), keep) in enumerate(docs):
            zq, zk, score = keep[x]
            for part in used[used[:, 0] == d].split(256):
                i, j = part[:, 1], part[:, 2]
                gi, gj = i.to(dev), j.to(dev)
                credits = pair_credits(attn, zq[i].to(dev), zk[j].to(dev), dq[x], dk[x // group],
                                       (cos[gi], sin[gi]), (cos[gj], sin[gj]))
                worst = max(worst, check_credits(credits, score[i - SKIP].to(dev)))
                M += credits.clamp(min=0).sum(0).cpu().double()
        out[str(x)] = {**pack_matrix(M / max(len(used), 1)), "cells": len(used)}
        print(f"wiring head {x}: {len(used)} of {len(found)} cells, "
              f"diag_share {out[str(x)]['diag_share']}")
    print(f"wiring credit-sum error at most {worst:.2g}")
    return out


# --- passages ----------------------------------------------------------------------------


def choose_passages(tok, held, n: int, length: int) -> list[tuple[int, list[str]]]:
    """(document index, decoded tokens) of the documents to show. See the module docstring."""
    good, rest = [], []
    for d, doc in enumerate(held):
        text = [tok.decode([t]) for t in doc[:length].tolist()]
        alpha = np.mean([t.strip().isalpha() for t in text])
        ends = sum(t.strip() in (".", "?", "!") for t in text)
        prose = alpha >= 0.8 and ends >= 3 and sum("\n" in t for t in text) <= 2
        (good if prose else rest).append((alpha, d, text))
    rest.sort(key=lambda r: -r[0])
    return [(d, text) for _, d, text in (good + rest)[:n]]


def top_keys(p_s: torch.Tensor, p_n: torch.Tensor) -> tuple[list[int], list[int]]:
    """(keys to list, by max of the two patterns; which of them get a detail, by the neuron pattern)."""
    keys = torch.maximum(p_s, p_n).topk(min(KEYS, len(p_s))).indices.tolist()
    return keys, sorted(keys, key=lambda j: -p_s[j].item())[:DETAILS]


def top_pairs(credits: torch.Tensor, n: int) -> list[tuple[int, int, float]]:
    """The n nonzero pairs with the largest |credit|, largest first."""
    order = credits.abs().flatten().topk(min(n, credits.numel())).indices.tolist()
    N = credits.shape[1]
    return [(x // N, x % N, credits[x // N, x % N].item()) for x in order if credits[x // N, x % N] != 0]


@torch.no_grad()
def head_rows(attn, st: dict, pos, q_head: int, k_head: int, dq, dk) -> tuple[list[dict], float, int]:
    """One head's ``rows`` for one passage, the worst credit-sum error, and in how many rows one of
    the neuron model's two top keys is missing from ``keys``."""
    p_s, p_n = st["lp_s"][0, q_head].exp().cpu(), st["lp_n"][0, q_head].exp().cpu()
    rows, cells, missed = [], [], 0
    for i in range(1, len(p_s)):
        keys, detail = top_keys(p_s[i, :i + 1], p_n[i, :i + 1])
        missed += not set(p_s[i, :i + 1].topk(min(DETAILS, i + 1)).indices.tolist()) <= set(keys)
        rows.append({"i": i, "keys": [[j, sig(p_s[i, j]), sig(p_n[i, j])] for j in keys], "detail": []})
        cells += [(i, j) for j in detail]

    dev, (cos, sin) = dq.device, (p[0] for p in pos)
    i, j = torch.tensor(cells, device=dev).T
    zq, zk = st["zq"][0, :, q_head], st["zk"][0, :, k_head]
    credits = pair_credits(attn, zq[i], zk[j], dq, dk, (cos[i], sin[i]), (cos[j], sin[j]))
    score, score_n = st["score_s"][0, q_head, i, j], st["score_n"][0, q_head, i, j]
    worst = check_credits(credits, score)
    n_pairs = ((zq[i] > 0).sum(-1) * (zk[j] > 0).sum(-1)).tolist()
    pairs = [top_pairs(c, PAIRS) for c in credits.cpu()]

    # one recomputed attention row per (cell, distinct query neuron among its top pairs)
    drops = [(c, a) for c, ps in enumerate(pairs) for a in dict.fromkeys(p[0] for p in ps[:DROP_PAIRS])]
    dropped = [[] for _ in cells]
    if drops:
        c, a = torch.tensor(drops, device=dev).T
        after = attention_without(attn, zq[i[c]], dq, zk, dk, (cos, sin), i[c], j[c], a).tolist()
        for (cell, neuron), p in zip(drops, after):
            dropped[cell].append([neuron, sig(p)])
    for c, (qi, kj) in enumerate(cells):
        rows[qi - 1]["detail"].append({
            "j": kj, "score": sig(score[c]), "score_native": sig(score_n[c]),
            "pairs": [[a, b, sig(v)] for a, b, v in pairs[c]], "n_pairs": n_pairs[c], "drop": dropped[c]})
    return rows, worst, missed


@torch.no_grad()
def export_passages(model, layer, attn, qn, kn, held, texts, heads: list[int]) -> list[dict]:
    """The ``passages`` section. Each passage is run alone, so position 0 is its first token."""
    dev, group = attn.k_proj.weight.device, qn.n_heads // kn.n_heads
    dq, dk = qn.directions(), kn.directions()
    out, worst, missed, n_rows = [], 0.0, 0, 0
    for n, (d, text) in enumerate(texts):
        h, pos = block_inputs(model, layer, held[d:d + 1, :len(text)].to(dev))
        h, pos = h.float(), [p.float() for p in pos]
        st = neuron_state(attn, h, pos, qn, kn)
        entry = {"id": f"p{n}", "tokens": text, "heads": []}
        for q_head in heads:
            rows, err, miss = head_rows(attn, st, pos, q_head, q_head // group, dq[q_head], dk[q_head // group])
            worst, missed, n_rows = max(worst, err), missed + miss, n_rows + len(rows)
            entry["heads"].append({"head": q_head, "rows": rows})
        out.append(entry)
    print(f"passages from held-out docs {[d for d, _ in texts]}: {n_rows} rows, credit-sum error at most {worst:.2g}; "
          f"in {missed} rows a top-{DETAILS} neuron-model key is not among the {KEYS} listed")
    return out


def card_neurons(passages: list[dict], group: int) -> dict[str, list[tuple[int, int]]]:
    """(head, neuron) of every query and key neuron in some detail's top pairs."""
    found = {"q": set(), "k": set()}
    for passage in passages:
        for head in passage["heads"]:
            for detail in (d for r in head["rows"] for d in r["detail"]):
                for a, b, _ in detail["pairs"][:DROP_PAIRS]:
                    found["q"].add((head["head"], a))
                    found["k"].add((head["head"] // group, b))
    return {side: sorted(s) for side, s in found.items()}


# --- corpus scan: firing rates and strongest examples --------------------------------------


class SideScan:
    """Running firing counts for one neuron module, and top activations for the chosen neurons."""

    def __init__(self, mod, chosen: list[tuple[int, int]]):
        dev = mod.b.device
        self.mod, self.chosen, self.tokens = mod, chosen, 0
        self.fired = torch.zeros(mod.n_heads, mod.n_neurons)
        self.flat = torch.tensor([h * mod.n_neurons + a for h, a in chosen], dtype=torch.long, device=dev)
        # (value, corpus position), best first: one entry per sequence, and over all tokens
        self.by_seq = self.by_tok = (torch.zeros(0, len(chosen), device=dev),
                                     torch.zeros(0, len(chosen), dtype=torch.long, device=dev))

    @staticmethod
    def _merge(old, vals, where, k: int):
        vals, where = torch.cat([old[0], vals]), torch.cat([old[1], where])
        vals, order = vals.topk(min(k, len(vals)), dim=0)
        return vals, where.gather(0, order)

    def add(self, h: torch.Tensor) -> None:
        B, T, _ = h.shape
        pre = self.mod.pre(h)
        self.fired += (pre > 0).sum((0, 1)).cpu()
        if len(self.flat):
            z = self.mod.activate(pre).flatten(-2)[..., self.flat]
            best, t = z.max(1)
            start = self.tokens + T * torch.arange(B, device=z.device)[:, None]
            self.by_seq = self._merge(self.by_seq, best, start + t, EXAMPLES)
            vals, at = z.flatten(0, 1).topk(min(TOP_ACTS, B * T), dim=0)
            self.by_tok = self._merge(self.by_tok, vals, self.tokens + at, TOP_ACTS)
        self.tokens += B * T

    def rates(self) -> torch.Tensor:
        return self.fired / self.tokens

    def common_tokens(self, ids: torch.Tensor, decode) -> dict[tuple[int, int], list[tuple[str, float]]]:
        """Per chosen neuron: the firing tokens among its top activations, most common first, with shares."""
        flat_ids, (acts, where), out = ids.flatten(), [x.cpu() for x in self.by_tok], {}
        for n, neuron in enumerate(self.chosen):
            firing = flat_ids[where[:, n][acts[:, n] > 0]].tolist()
            out[neuron] = [(t, c / len(firing)) for t, c in Counter(map(decode, firing)).most_common(TOP_TOKENS)]
        return out

    def cards(self, side: str, ids: torch.Tensor, decode, common: dict, wanted: set) -> dict:
        """Cards of the ``wanted`` neurons. ids: (sequences, seq_len), every token scanned."""
        T, rates, out = ids.shape[1], self.rates(), {}
        seq = [x.cpu() for x in self.by_seq]
        for n, (h, a) in enumerate(self.chosen):
            if (h, a) not in wanted:
                continue
            top = []
            for act, at in zip(seq[0][:, n].tolist(), seq[1][:, n].tolist()):
                if act <= 0:
                    break
                row, t = ids[at // T].tolist(), at % T
                lo = max(0, t - BEFORE)
                top.append({"tokens": [decode(x) for x in row[lo:t + 1 + AFTER]], "at": t - lo, "act": sig(act)})
            out[f"{side}:{h}:{a}"] = {"rate": sig(rates[h, a]), "top": top,
                                      "top_tokens": [[t, sig(s)] for t, s in common[h, a]]}
        return out

    def labels(self, common: dict) -> dict[str, list[list[str]]]:
        """Head -> one token list per neuron, for heads whose neurons were all chosen."""
        return {str(h): [[t for t, _ in common[h, a][:LABELS]] for a in range(self.mod.n_neurons)]
                for h in sorted({h for h, _ in self.chosen})}


@torch.no_grad()
def scan(qn, kn, chosen: dict, corpus, limit: int):
    """Run both modules over (ids, block inputs) batches until ``limit`` tokens are seen."""
    sides = {"q": SideScan(qn, chosen["q"]), "k": SideScan(kn, chosen["k"])}
    seen, t0 = [], time.time()
    for n, (ids, h) in enumerate(corpus):
        room = -(-(limit - sides["q"].tokens) // ids.shape[1])  # sequences still wanted
        ids, h = ids[:room], h[:room].float()
        for s in sides.values():
            s.add(h)
        seen.append(ids.cpu())
        if n % 20 == 0:
            done = sides["q"].tokens
            print(f"scan {done / 1e6:.2f}M / {limit / 1e6:.2f}M tokens, {done / (time.time() - t0):.0f} tok/s", flush=True)
        if sides["q"].tokens >= limit:
            break
    return sides, torch.cat(seen)


def cached_corpus(cache: ActCache, dev: str, batch: int):
    for s in range(0, cache.n_seq, batch):
        rows = range(s, min(s + batch, cache.n_seq))
        yield torch.from_numpy(cache.ids[rows.start:rows.stop].copy()).long(), cache.read(rows).to(dev)


# --- putting it together -----------------------------------------------------------------


def open_cache(path: str, cfg) -> ActCache:
    cache = ActCache(path)
    for k in ("model", "layer", "seq_len", "heldout_docs", "dataset", "dataset_name", "data_files", "split"):
        if cache.meta[k] != getattr(cfg, k):
            raise SystemExit(f"--cache was made with {k}={cache.meta[k]}, the run has {getattr(cfg, k)}")
    return cache


def run_name(run: Path) -> str:
    run = run.resolve()
    return str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", metavar="RUN_DIR")
    ap.add_argument("--cache", default=None, help="directory written by cache_acts.py for the same model and data")
    ap.add_argument("--corpus-tokens", type=float, default=1e6, help="tokens scanned for rates and examples")
    ap.add_argument("--passages", type=int, default=3)
    ap.add_argument("--passage-tokens", type=int, default=128)
    ap.add_argument("--explore-heads", type=int, default=4)
    ap.add_argument("--cells", type=int, default=20_000, help="attention cells sampled for pair_share")
    ap.add_argument("--wiring-cells", type=int, default=8000, help="cells averaged per explorer head for wiring")
    ap.add_argument("--batch", type=int, default=8, help="sequences per step of the corpus scan")
    ap.add_argument("--out", default=str(ROOT / "docs" / "explainer" / "explorer.json"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    t0, run = time.time(), Path(args.run)

    ck = torch.load(run / "ckpt_last.pt", map_location="cpu")
    refuse_offset(ck, "export_explorer.py")
    cfg = argparse.Namespace(**ck["args"])
    last = json.loads((run / "results.json").read_text())["evals"][-1]
    cache = open_cache(args.cache, cfg) if args.cache else None
    dev = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    model = load_model(cfg.model, getattr(torch, cfg.dtype)).to(dev).eval()
    model.requires_grad_(False)
    attn, qn, kn = build_from_args(model, ck["args"])
    for mod, key in ((qn, "qn"), (kn, "kn")):
        mod.load_state_dict(ck[key])
        mod.to(dev).requires_grad_(False)
    attn.float()  # the block itself runs in float32, so credits can be checked tightly

    if cache:
        held, corpus = cache.heldout, cached_corpus(cache, dev, args.batch)
    else:
        held, texts = heldout_and_train(tok, cfg.dataset, cfg.dataset_name or None, cfg.split, cfg.text_field,
                                        cfg.seq_len, cfg.heldout_docs, cfg.data_files)
        corpus = ((ids, block_inputs(model, cfg.layer, ids.to(dev))[0])
                  for ids in batches(tok, texts, cfg.seq_len, args.batch))

    heads, pair_share = heldout_stats(model, cfg.layer, attn, qn, kn, held, args.cells, seed=0)
    chosen = choose_heads(heads, args.explore_heads)
    print("explorer heads:", ", ".join(f"{h} (KL {heads[h]['kl']}, first-token mass {heads[h]['first_token_mass']})"
                                       for h in chosen))
    picked = choose_passages(tok, held, args.passages, args.passage_tokens)
    passages = export_passages(model, cfg.layer, attn, qn, kn, held, picked, chosen)
    wires = wiring(model, cfg.layer, attn, qn, kn, held, chosen, args.wiring_cells, seed=0)
    group = qn.n_heads // kn.n_heads
    with_card = card_neurons(passages, group)
    # track every neuron of the explorer heads and their key heads: all get labels, some get a card
    tracked = {"q": chosen, "k": sorted({h // group for h in chosen})}
    tracked = {side: [(h, a) for h in hs for a in range(qn.n_neurons)] for side, hs in tracked.items()}
    sides, ids = scan(qn, kn, tracked, corpus, int(args.corpus_tokens))
    neurons, labels = {}, {}
    decode = lambda t: tok.decode([t])  # noqa: E731
    for side, s in sides.items():
        common = s.common_tokens(ids, decode)
        neurons |= s.cards(side, ids, decode, common, set(with_card[side]))
        labels[side] = s.labels(common)

    data = {
        "meta": {"model": cfg.model, "layer": cfg.layer, "run": run_name(run), "toy": Path(cfg.model).exists(),
                 "train_tokens": last["train_tokens"], "rate_cap": cfg.rate_cap, "seed": cfg.seed,
                 "q_heads": qn.n_heads, "k_heads": kn.n_heads, "neurons": qn.n_neurons, "head_dim": qn.head_dim,
                 "kl_attn_pattern": sig(last["kl_attn_pattern"]), "kl_next_token": sig(last["kl_next_token"]),
                 "corpus_tokens": ids.numel(), "date": date.today().isoformat()},
        "heads": heads, "passages": passages, "neurons": neurons,
        "rates": {side: sig(s.rates().numpy()) for side, s in sides.items()},
        "pair_share": pair_share, "wiring": wires, "labels": labels,
    }
    dump = lambda x: json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False)  # noqa: E731
    out = Path(args.out)
    out.write_text(dump(data), encoding="utf-8")
    parts = ", ".join(f"{k} {len(dump(v).encode()) / 1e3:.0f}" for k, v in data.items())
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB; kB per section: {parts}), {len(neurons)} neuron cards, "
          f"{ids.numel()} corpus tokens, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
    # as in cache_acts.py: a half-read streamed dataset can make a normal interpreter exit hang
    sys.stdout.flush()
    os._exit(0)
