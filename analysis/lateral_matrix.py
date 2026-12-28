"""What does the second pass do? The neuron-to-neuron matrix S of a two-pass (train.py --lateral) checkpoint.

    python analysis/lateral_matrix.py RUN_DIR --cache DIR [--ckpt ckpt_last.pt] [--seqs 40] [--out FILE.json]

A two-pass neuron fires where u + (S z1) + b is positive: u is its own read of the input, and S[a, m] is a learned
amount added to neuron a's input for every unit that neuron m of the same head fired in the first guess z1. This
reads S directly and reports, for the query side and the key side:

- its entries: how many are negative (one neuron holding another back), how large they are, and how concentrated
  (how many of the other neurons carry half of what a neuron receives on average text);
- whether neurons hold back the neurons that resemble them: the correlation of S[a, m] with the cosine between the
  two neurons' read directions and between their write directions, and the mean entry for similar, unrelated and
  opposed pairs;
- what it does on text: how much of the first guess the second pass silences, how much of the final firing was not
  in the first guess, and the size of the shift S z1 against the spread of the neuron's input;
- what the newly recruited firings are: how far under its threshold the neuron's own first read was on those tokens
  (a near miss, or nowhere near), and how much of the final activation they carry;
- the same against the neuron's own read at the second pass's threshold (u + b, with S z1 left out), which is the
  fair reference for what the other neurons do to it: the first guess has its own, stricter threshold, so "not in
  the first guess" does not mean "fired because of other neurons". How many neurons would fire on their own read,
  how many of those the other neurons hold back, and how many final firings needed a push from other neurons.

CPU only: it reads the activation cache and the checkpoint, not the model. About a minute for 40 sequences.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from firing_rates import SKIP, pick_rows  # noqa: E402
from qkn.cache import ActCache  # noqa: E402

SIMILAR, UNRELATED = 0.3, 0.1  # cosine above SIMILAR: similar pair; below -SIMILAR: opposed; within UNRELATED of 0: unrelated
MISS_BINS, MISS_MAX = 400, 4.0  # histogram of how far under the threshold a recruited neuron's first read was


def quantiles(x: torch.Tensor, qs=(0.5, 0.9, 0.99)) -> list[float]:
    """Quantiles of a possibly very long vector (torch.quantile has a size limit, so it is thinned evenly)."""
    flat = x.flatten().double()
    thin = flat[:: max(1, flat.numel() // 2_000_000)]
    return [thin.quantile(q).item() for q in qs]


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()


def cosines(v: torch.Tensor) -> torch.Tensor:
    """Cosine between every two neurons of a head: v is (heads, neurons, dim), the result (heads, neurons, neurons)."""
    v = torch.nn.functional.normalize(v.double(), dim=-1)
    return v @ v.transpose(1, 2)


def matrix_stats(state: dict) -> dict:
    """The entries of S by themselves: sign, size, and how they follow the similarity of the two neurons."""
    S = state["S"].double()
    n = S.shape[-1]
    off = ~torch.eye(n, dtype=torch.bool).expand_as(S)
    s_off, diag = S[off], S.diagonal(dim1=1, dim2=2)
    med, p90, p99 = quantiles(s_off.abs())
    res = {"neurons_per_head": n, "heads": S.shape[0],
           "share_negative": (s_off < 0).double().mean().item(), "mean": s_off.mean().item(),
           "abs_median": med, "abs_p90": p90, "abs_p99": p99, "abs_max": s_off.abs().max().item(),
           "diagonal_mean": diag.mean().item(), "diagonal_share_negative": (diag < 0).double().mean().item(),
           "by_similarity": {}}
    for name, vec in (("read", state["W"]), ("write", state["D"])):
        c = cosines(vec)[off]
        groups = {"similar": c > SIMILAR, "unrelated": c.abs() < UNRELATED, "opposed": c < -SIMILAR}
        res["by_similarity"][name] = {
            "correlation": corr(s_off, c),
            **{g: {"pairs": int(m.sum()), "mean_entry": s_off[m].mean().item() if m.any() else None,
                   "share_negative": (s_off[m] < 0).double().mean().item() if m.any() else None} for g, m in groups.items()}}
    return res


@torch.no_grad()
def text_stats(state: dict, chunks) -> dict:
    """What the second pass changes on text. ``chunks`` yields x (tokens, d_model)."""
    st = {k: v.float() for k, v in state.items()}
    S, shape = st["S"], st["b"].shape
    zero = lambda: torch.zeros(shape, dtype=torch.float64)
    n, z1_sum, first, final, both, shift_sum, shift_abs, v_sum, v_sq = 0, zero(), zero(), zero(), zero(), zero(), zero(), zero(), zero()
    p1_sum, p1_sq, act_all, act_new, miss = zero(), zero(), 0.0, 0.0, torch.zeros(MISS_BINS, dtype=torch.float64)
    own, own_final, own_new = 0.0, 0.0, 0.0             # firings on the neuron's own read at the second threshold
    for x in chunks:
        u = torch.einsum("td,hnd->thn", x.float(), st["W"])
        p1 = u * st["lat_scale"] + st["lat_shift"] + st["b"]    # the first pass's value: it fires where this is positive
        z1 = torch.relu(p1)
        shift = torch.einsum("thm,hnm->thn", z1, S)
        v = u + shift                                   # the second pass's read; the neuron fires where v + b > 0
        f1, f2 = z1 > 0, v + st["b"] > 0
        f0 = u + st["b"] > 0                            # would fire on its own read, with S z1 left out
        own += f0.sum().item()
        own_final += (f0 & f2).sum().item()
        own_new += (f0 & f2 & ~f1).sum().item()
        n += len(x)
        z1_sum += z1.sum(0)
        first += f1.sum(0)
        final += f2.sum(0)
        both += (f1 & f2).sum(0)
        shift_sum += shift.sum(0)
        shift_abs += shift.abs().sum(0)
        v_sum += v.sum(0)
        v_sq += v.double().pow(2).sum(0)
        p1_sum += p1.sum(0)
        p1_sq += p1.double().pow(2).sum(0)
        z, new = torch.relu(v + st["b"]), f2 & ~f1
        act_all += z.sum().item()
        act_new += z[new].sum().item()
        miss += torch.histc((-p1[new]).clamp(max=MISS_MAX - 1e-6), bins=MISS_BINS, min=0, max=MISS_MAX).double()
    per_head = shape[-1]
    spread = (v_sq / n - (v_sum / n) ** 2).clamp_min(0).sqrt()        # of each neuron's second read, over tokens
    spread1 = (p1_sq / n - (p1_sum / n) ** 2).clamp_min(0).sqrt().median().item()   # of the first pass's value
    cum = miss.cumsum(0) / miss.sum().clamp_min(1)
    under = lambda q: (int((cum < q).sum()) + 0.5) * MISS_MAX / MISS_BINS   # how far under the threshold, at this quantile
    # what neuron a receives from neuron m on average text: S[a, m] * mean first-guess activation of m
    recv = (S.double() * (z1_sum / n)[:, None, :]).abs()
    recv = recv.masked_fill(torch.eye(per_head, dtype=torch.bool), 0).sort(dim=-1, descending=True).values
    share = recv.cumsum(-1) / recv.sum(-1, keepdim=True).clamp_min(1e-30)
    need = lambda frac: ((share < frac).sum(-1) + 1).double()         # senders that carry this share of what a neuron receives
    return {"tokens": n,
            "first_guess_firing_per_token": first.sum().item() / n / shape[0],
            "final_firing_per_token": final.sum().item() / n / shape[0],
            "share_of_first_guess_silenced": 1 - both.sum().item() / max(first.sum().item(), 1),
            "share_of_final_firing_new": 1 - both.sum().item() / max(final.sum().item(), 1),
            "mean_shift": (shift_sum / n).mean().item(), "mean_abs_shift": (shift_abs / n).mean().item(),
            "spread_of_second_read_median": spread.median().item(),
            "senders_for_half_median": need(0.5).median().item(), "senders_for_80pct_median": need(0.8).median().item(),
            # the recruited firings (final pass only): their share of all final activation, and how far under its
            # threshold the neuron's first-pass value was there (same units as spread_of_first_pass_median)
            "share_of_final_activation_new": act_new / max(act_all, 1e-30), "spread_of_first_pass_median": spread1,
            "recruited_under_threshold": {"median": under(0.5), "p90": under(0.9)} if miss.sum() > 0 else None,
            # against the neuron's own read at the second pass's threshold (u + b > 0, with S z1 left out)
            "own_read_firing_per_token": own / n / shape[0],
            "share_of_own_read_held_back": 1 - own_final / max(own, 1),          # above threshold alone, silent in the end
            "share_of_final_firing_pushed_up": 1 - own_final / max(final.sum().item(), 1),   # fires only with the others' help
            "share_of_new_with_own_read_above": own_new / max(final.sum().item() - both.sum().item(), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--seqs", type=int, default=40, help="cached sequences to read")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ck = torch.load(Path(a.run) / a.ckpt, map_location="cpu", weights_only=False)
    if "S" not in ck["qn"]:
        raise SystemExit("lateral_matrix.py needs a checkpoint trained with train.py --lateral")
    cache = ActCache(a.cache)
    rows, unseen = pick_rows(cache.n_seq, cache.seq_len, ck["args"], a.seqs)
    res = {"run": a.run, "ckpt": a.ckpt, "sequences": len(rows), "unseen": unseen}
    for side, name in (("qn", "query"), ("kn", "key")):
        chunks = (cache.read(rows[i:i + 2])[:, SKIP:].float().flatten(0, 1) for i in range(0, len(rows), 2))
        m, t = matrix_stats(ck[side]), text_stats(ck[side], chunks)
        res[name] = {"matrix": m, "text": t}
        rd, wr = m["by_similarity"]["read"], m["by_similarity"]["write"]
        print(f"{name}: {100 * m['share_negative']:.0f}% of the entries between different neurons are negative; size median "
              f"{m['abs_median']:.3f}, 99th percentile {m['abs_p99']:.3f}, largest {m['abs_max']:.2f} (in spreads of the "
              f"neuron's input: {t['spread_of_second_read_median']:.2f})")
        for label, g in (("read", rd), ("write", wr)):
            sim, unr, opp = g["similar"], g["unrelated"], g["opposed"]
            fmt = lambda x: "none" if x["mean_entry"] is None else f"{x['mean_entry']:+.3f} ({x['pairs']} pairs)"
            print(f"  by {label} direction: correlation {g['correlation']:+.2f}; mean entry for similar pairs {fmt(sim)}, "
                  f"unrelated {fmt(unr)}, opposed {fmt(opp)}")
        print(f"  on text: first guess {t['first_guess_firing_per_token']:.1f} firing per token, final "
              f"{t['final_firing_per_token']:.1f}; the second pass silences {100 * t['share_of_first_guess_silenced']:.0f}% of "
              f"the first guess, and {100 * t['share_of_final_firing_new']:.0f}% of the final firing was not in it; mean shift "
              f"{t['mean_shift']:+.2f}, mean size {t['mean_abs_shift']:.2f}; half of what a neuron receives comes from "
              f"{t['senders_for_half_median']:.0f} of the other {m['neurons_per_head'] - 1} neurons (80%: {t['senders_for_80pct_median']:.0f})")
        r = t["recruited_under_threshold"]
        if r:
            print(f"  recruited firings carry {100 * t['share_of_final_activation_new']:.0f}% of the final activation; the neuron's own "
                  f"first value was under its threshold by {r['median']:.2f} at the median and {r['p90']:.2f} at the 90th percentile "
                  f"(that value's spread over text: {t['spread_of_first_pass_median']:.2f})")
        print(f"  against its own read at the second threshold: {t['own_read_firing_per_token']:.1f} would fire per token; the other "
              f"neurons hold back {100 * t['share_of_own_read_held_back']:.0f}% of those, and {100 * t['share_of_final_firing_pushed_up']:.1f}% "
              f"of the final firing needed their push; of the firings not in the first guess, "
              f"{100 * t['share_of_new_with_own_read_above']:.0f}% were above the second threshold on their own read")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
