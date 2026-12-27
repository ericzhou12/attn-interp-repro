"""Are the neurons two seeds agree on leftovers of the shared start, or found again by training?

    python analysis/stability_origin.py RUN_A RUN_B --cache DIR [--out FILE.json]

stability.py finds that two seeds agree more before training than after it. This follows each
neuron through training: is it still the same neuron as at its own start, was it matched across
seeds at the start, and is its partner after training the one it started with? A match is a best
Pearson r above 0.7 on the held-out documents, as in stability.py. Two controls: the same metric
between different heads (a floor for the threshold), and one run's trained neurons against the
other run's untrained ones. Shares are of run A's neurons unless a key says otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qkn.cache import ActCache  # noqa: E402
from qkn.metrics import activations, pearson_matrix  # noqa: E402
from stability import R_MIN  # noqa: E402
from train import build_from_args, load_model, pick_device  # noqa: E402

CKPTS = {"init": "ckpt_init.pt", "final": "ckpt_last.pt"}
N_EXAMPLES, TOP_TOKENS = 3, 8


def ratio(num, den) -> float | None:
    """num / den for two boolean masks or counts; None when there is nothing to divide by."""
    num, den = int(num.sum()) if torch.is_tensor(num) else num, int(den.sum()) if torch.is_tensor(den) else den
    return num / den if den else None


def summary(r: torch.Tensor) -> dict:
    return {"share": (r > R_MIN).float().mean().item(), "median_r": r.median().item()}


def two_by_two(at_init: torch.Tensor, after: torch.Tensor) -> dict:
    """Counts and shares of (matched at init) x (matched after training), and the two conditional rates."""
    cells = {"both": at_init & after, "init_only": at_init & ~after,
             "final_only": ~at_init & after, "neither": ~at_init & ~after}
    counts = {k: int(v.sum()) for k, v in cells.items()}
    return {"counts": counts, "shares": {k: c / at_init.numel() for k, c in counts.items()},
            "p_final_given_init": ratio(cells["both"], at_init),
            "p_final_given_not_init": ratio(cells["final_only"], ~at_init)}


def inherited_masks(r_init: torch.Tensor, r_final: torch.Tensor, stay_a: torch.Tensor, stay_b: torch.Tensor):
    """(inherited, strict), each (heads, neurons a). Inherited: matched at init and after training, with
    the same partner index both times. Strict: also both the neuron and that partner kept their own identity.
    r_init, r_final: (heads, neurons a, neurons b); stay_a, stay_b: (heads, neurons)."""
    (v0, p0), (v1, p1) = r_init.max(-1), r_final.max(-1)
    inherited = (v0 > R_MIN) & (v1 > R_MIN) & (p0 == p1)
    return inherited, inherited & (stay_a > R_MIN) & (stay_b.gather(1, p1) > R_MIN)


def analyse(acts: dict, heads_per_group: int = 1) -> tuple[dict, dict]:
    """acts[(seed "a"/"b", "init"/"final")]: (tokens, heads, neurons). Returns the numbers for one side and
    the tensors needed to pick examples. ``heads_per_group``: query heads that share a key head also share
    an ICA start, so the wrong-head floor is split by whether the two heads are in the same group."""
    r = {k: pearson_matrix(acts["a", k], acts["b", k]) for k in CKPTS}
    stay = {s: pearson_matrix(acts[s, "init"], acts[s, "final"]).diagonal(dim1=1, dim2=2) for s in "ab"}
    best, partner = {}, {}
    for k in CKPTS:
        best[k], partner[k] = r[k].max(-1)
    m0, m1 = best["init"] > R_MIN, best["final"] > R_MIN
    inherited, strict = inherited_masks(r["init"], r["final"], stay["a"], stay["b"])
    rest = m1 & ~inherited
    n1 = int(m1.sum())
    # how alike the pairs matched after training already were at the start
    pair_r0 = r["init"].gather(-1, partner["final"][..., None])[..., 0]
    res = {
        "neurons": m0.numel(),
        "stay": {"seed_a": summary(stay["a"]), "seed_b": summary(stay["b"])},
        "cross_init": summary(best["init"]), "cross_final": summary(best["final"]),
        "table": two_by_two(m0, m1),
        "inherited": {
            "matched_after_training": n1,
            "same_partner": int(inherited.sum()), "same_partner_share": ratio(inherited, n1),
            "strict": int(strict.sum()), "strict_share": ratio(strict, n1),
            "remainder": int(rest.sum()), "remainder_share": ratio(rest, n1),
            "remainder_matched_at_init_other_partner": int((rest & m0).sum()),
            "remainder_not_matched_at_init": int((rest & ~m0).sum()),
            "median_init_r_of_final_pair_inherited": pair_r0[inherited].median().item() if inherited.any() else None,
            "median_init_r_of_final_pair_remainder": pair_r0[rest].median().item() if rest.any() else None,
            "remainder_final_pair_init_r_above_0.5": int((rest & (pair_r0 > 0.5)).sum()),
        },
        "stay_a_by_final_match": {"matched": summary(stay["a"][m1]) if n1 else None,
                                  "unmatched": summary(stay["a"][~m1]) if n1 < m1.numel() else None},
        "wrong_head": {},
        "trained_vs_other_start": {
            "a_final_vs_b_init": summary(pearson_matrix(acts["a", "final"], acts["b", "init"]).max(-1).values),
            "b_final_vs_a_init": summary(pearson_matrix(acts["b", "final"], acts["a", "init"]).max(-1).values)},
    }
    H = m0.shape[0]
    group = torch.arange(H) // heads_per_group
    same = group == group.roll(-1)
    for k in CKPTS:
        w = pearson_matrix(acts["a", k], acts["b", k].roll(-1, dims=1)).max(-1).values   # head h against head h+1
        res["wrong_head"][k] = summary(w)
        if heads_per_group > 1:
            res["wrong_head"][k]["same_key_head"] = summary(w[same])
            res["wrong_head"][k]["other_key_head"] = summary(w[~same])
    keep = {"best": best, "partner": partner, "stay": stay, "pair_r0": pair_r0,
            "masks": {"found_not_matched_at_init": m1 & ~m0, "inherited": inherited}}
    return res, keep


def top_tokens(x: torch.Tensor, ids: torch.Tensor, decode) -> list[dict]:
    """The strongest-firing tokens of one neuron, with one token of context each side. x: (tokens,)."""
    out = []
    for i in x.topk(TOP_TOKENS).indices.tolist():
        d, p = divmod(i, ids.shape[1])
        doc = ids[d].tolist()
        out.append({"doc": d, "pos": p, "before": decode(doc[p - 1:p]) if p else "", "token": decode(doc[p:p + 1]),
                    "after": decode(doc[p + 1:p + 2]), "activation": round(x[i].item(), 4)})
    return out


def pick_examples(acts: dict, kept: dict, ids: torch.Tensor, decode) -> dict:
    """For each kind, the highest-r pairs over both sides. acts[side], kept[side] as in analyse()."""
    out = {}
    for kind in ("found_not_matched_at_init", "inherited"):
        rows = [(kept[s]["best"]["final"][h, n].item(), s, h, n)
                for s in kept for h, n in kept[s]["masks"][kind].nonzero().tolist()]
        out[kind] = []
        for r, s, h, n in sorted(rows, reverse=True)[:N_EXAMPLES]:
            k, p = kept[s], kept[s]["partner"]["final"][h, n].item()
            ta, tb = (top_tokens(acts[s][seed, "final"][:, h, i], ids, decode) for seed, i in (("a", n), ("b", p)))
            shared = {(t["doc"], t["pos"]) for t in ta} & {(t["doc"], t["pos"]) for t in tb}
            out[kind].append({
                "side": s, "head": h, "neuron_a": n, "neuron_b": p, "r_final": r,
                "best_r_init": k["best"]["init"][h, n].item(), "init_partner": k["partner"]["init"][h, n].item(),
                "r_init_of_this_pair": k["pair_r0"][h, n].item(),
                "stay_a": k["stay"]["a"][h, n].item(), "stay_b": k["stay"]["b"][h, p].item(),
                "shared_top_tokens": len(shared), "top_a": ta, "top_b": tb})
    return out


def print_examples(examples: dict) -> None:
    for kind, pairs in examples.items():
        for e in pairs:
            print(f"\n{kind}: {e['side']} head {e['head']}, neurons {e['neuron_a']} / {e['neuron_b']}, "
                  f"r {e['r_final']:.3f} (this pair at init {e['r_init_of_this_pair']:.3f}, best at init "
                  f"{e['best_r_init']:.3f}), stay {e['stay_a']:.2f} / {e['stay_b']:.2f}, "
                  f"{e['shared_top_tokens']} of {TOP_TOKENS} top tokens shared")
            for name in ("top_a", "top_b"):
                print(f"  {name}: " + " | ".join(repr(t["before"] + "[" + t["token"] + "]" + t["after"])
                                                 for t in e[name]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--cache", required=True, help="take the held-out documents from this activation cache")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cks = {(s, k): torch.load(f"{run}/{f}", map_location="cpu")
           for s, run in (("a", a.run_a), ("b", a.run_b)) for k, f in CKPTS.items()}
    cfg = argparse.Namespace(**cks["a", "final"]["args"])
    dev = pick_device(a.device)
    model = load_model(cfg.model, getattr(torch, cfg.dtype)).to(dev).eval()
    held = ActCache(a.cache).heldout
    tilde = lambda s: str(s).replace(str(Path.home()), "~")  # noqa: E731
    res = {"run_a": tilde(a.run_a), "run_b": tilde(a.run_b), "cache": tilde(a.cache), "ckpts": CKPTS,
           "model": cfg.model, "layer": cfg.layer, "r_min": R_MIN, "tokens": held.numel()}
    acts, kept = {"query": {}, "key": {}}, {}
    for which, ck in cks.items():
        _, qn, kn = build_from_args(model, ck["args"])
        for side, key, mod in (("query", "qn", qn), ("key", "kn", kn)):
            mod.load_state_dict(ck[key])
            acts[side][which] = activations(model, cfg.layer, mod.to(dev), held)
    group = acts["query"]["a", "init"].shape[1] // acts["key"]["a", "init"].shape[1]
    for side in acts:
        res[side], kept[side] = analyse(acts[side], group if side == "query" else 1)
        print(side, json.dumps(res[side], indent=2))
    tok = AutoTokenizer.from_pretrained(cfg.model)
    res["examples"] = pick_examples(acts, kept, held, tok.decode)
    print_examples(res["examples"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
