"""A few numbers on how readable a run's neurons and scores are, from its explorer export.

    python analysis/explorer_stats.py EXPLORER.json [EXPLORER.json ...] [--out FILE.json]

`analysis/export_explorer.py` writes, for one run, a card for each neuron that matters in the sampled attention
scores (its strongest firings and the tokens they are on) and how each score splits into neuron pairs. This reads
one or more of those files and reports, per run:

token share     for each card, the share of the neuron's 200 strongest firings that are on its single most common
                token. The median over cards, the quartiles, and the share of cards above one half ("one-word
                neurons"). A crude stand-in for how specific a neuron is: it sees tokens, not meanings.
top-40 pairs    the median share of a score's positive credit carried by its 40 largest pairs.
pairs for 90%   the median over heads of the pairs needed for 90% of a score's positive credit.
firing          neurons firing per token, mean over heads.

It reads files only, so it needs no model. Two runs can be compared only if both exports scanned the same text.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def stats(ex: dict) -> dict:
    """The numbers above for one explorer export (the dict export_explorer.py writes)."""
    shares = sorted(c["top_tokens"][0][1] for c in ex["neurons"].values() if c.get("top_tokens"))
    q1, _, q3 = st.quantiles(shares, n=4) if len(shares) > 1 else (shares[0], shares[0], shares[0])
    ps, heads, meta = ex["pair_share"], ex["heads"], ex["meta"]
    return {"run": meta["run"], "toy": bool(meta.get("toy")), "train_tokens": meta["train_tokens"],
            "kl_attn_pattern": meta["kl_attn_pattern"], "corpus_tokens": meta["corpus_tokens"], "cards": len(shares),
            "top_token_share": {"median": st.median(shares), "q1": q1, "q3": q3,
                                "above_half": sum(s > 0.5 for s in shares) / len(shares)},
            "top40_pair_share_median": ps["median"][ps["k"].index(40)] if 40 in ps["k"] else None,
            "pairs_for_90_median_over_heads": st.median(h["pairs_for_90"] for h in heads),
            "q_active": st.mean(h["q_active"] for h in heads), "k_active": st.mean(h["k_active"] for h in heads)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [stats(json.loads(Path(f).read_text())) for f in a.files]
    for r in rows:
        t, tag = r["top_token_share"], "toy: " if r["toy"] else ""
        print(f"{tag}{r['run']}: {r['cards']} cards; most common token's share of the 200 strongest firings: median "
              f"{100 * t['median']:.1f}% (quartiles {100 * t['q1']:.1f}% and {100 * t['q3']:.1f}%), above half for "
              f"{100 * t['above_half']:.1f}% of cards; top 40 pairs carry {100 * r['top40_pair_share_median']:.0f}% of a "
              f"score's positive credit; pairs for 90%: {r['pairs_for_90_median_over_heads']:g}; firing per token "
              f"{r['q_active']:.1f} query / {r['k_active']:.1f} key")
    if a.out:
        Path(a.out).write_text(json.dumps({"runs": rows}, indent=2))


if __name__ == "__main__":
    main()
