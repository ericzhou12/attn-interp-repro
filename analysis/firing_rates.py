"""How often does each trained neuron fire, on cached text its run never trained on?

    python analysis/firing_rates.py RUN_DIR [RUN_DIR ...] --cache DIR [--seqs 200] [--out FILE.json]

The firing cap is a rule for every single neuron: fire on at most 7% of tokens (or whatever --rate-cap
the run had; key neurons are judged against --rate-cap-k when the run set one). Training enforces it only through a penalty on a per-batch estimate, and the usual
evaluation reports the mean and the largest rate over 24 held-out documents, which is too few tokens to
judge one neuron. This counts each neuron's firing on many cached sequences and reports how the rates
are spread: how many neurons are over the cap, by how much, and how many neurons would fire per token
if every neuron over the cap were cut back to it. The last number is the fair one to compare between
two runs when one of them keeps its neurons closer to the cap.

A run shorter than one pass over the cache has not seen the end of its shuffled order, so those
sequences are used (the ones the starting biases were set on are left out too). A longer run has seen
every cached sequence; then the first --seqs of its order are used and the output says "seen".

--batch-noise adds the reason neurons end up under the cap: training measures each neuron's rate on one
batch, and that measurement moves from batch to batch. It reports how much (the standard deviation of
one neuron's rate over batches of --batch sequences) and how far under the cap the neurons sit in those
units, for the neurons as saved and again with each neuron's input re-standardised on every batch, which
is what --pin does during training.

--trim NAME writes RUN_DIR/NAME, a copy of the checkpoint in which every neuron that fires above the cap
has its bias lowered until it fires on exactly the cap's share of the counted tokens, so that the 7% rule
holds for each neuron and not only on average. The rates are then counted again on other sequences. The
trimmed checkpoint is evaluated like any other (for example with analysis/seen_vs_unseen.py --ckpt NAME).
For neurons that fire in two passes (--lateral) a neuron's bias also moves the others, so the cut is repeated
until no neuron is over the cap on the counted tokens.

Needs the cache and the checkpoint only, not the model, so it runs on the CPU while the GPU trains.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qkn.cache import ActCache  # noqa: E402
from qkn.neurons import key_cap, refuse_experts  # noqa: E402

SKIP = 32  # positions left out, as in the evaluation


def pick_rows(n_seq: int, seq_len: int, cfg: dict, want: int) -> tuple[np.ndarray, bool]:
    """(rows, unseen). Replays ActCache.shuffled's first epoch to find what a short run never read."""
    batch = cfg["batch"]
    order = np.random.default_rng(cfg["seed"]).permutation(n_seq)
    read = int(cfg["tokens"] // (batch * seq_len)) * batch
    if read >= n_seq:
        return np.sort(order[:want]), False
    calib = -(-int(cfg.get("calib_tokens", 0)) // (seq_len - 16)) + batch  # sequences the starting biases saw
    rest = order[read:]
    rest = rest[rest >= calib]
    return np.sort(rest[:want]), True


def signal(state: dict, x: torch.Tensor) -> torch.Tensor:
    """Each neuron's value before its bias, (tokens, n_heads, n_neurons), for x (tokens, d_model)."""
    if "W" in state:
        u = torch.einsum("td,hnd->thn", x, state["W"])
    else:  # factored reader: U (P x)
        u = torch.einsum("thr,hnr->thn", torch.einsum("td,hrd->thr", x, state["P"]), state["U"])
    if "W2" in state:  # hidden encoder layer (train.py --enc-hidden): + W2 gelu(V x + v0)
        hid = torch.nn.functional.gelu(x @ state["V"].T + state["v0"])
        u = u + torch.einsum("tk,hnk->thn", hid, state["W2"])
    if "S" in state:  # two passes (train.py --lateral): the second read adds S z1, z1 the first pass's activations
        z1 = torch.relu(u * state["lat_scale"] + state["lat_shift"] + state["b"])
        u = u + torch.einsum("thm,hnm->thn", z1, state["S"])
    return u + state["u_shift"] if "u_shift" in state else u


def fires(state: dict, x: torch.Tensor) -> torch.Tensor:
    """(tokens, n_heads, n_neurons) bool: which neurons fire on each row of x (tokens, d_model)."""
    u = signal(state, x)
    if "u_shift" in state:  # jump activation: fires where u clears the threshold -b, and u itself is positive
        return (u + state["b"] > 0) & (u > 0)
    return u + state["b"] > 0


@torch.no_grad()
def rates(state: dict, cache, rows, skip: int = SKIP, chunk: int = 4) -> tuple[torch.Tensor, int]:
    """Each neuron's firing rate (n_heads, n_neurons) over positions >= skip of the given sequences."""
    state = {k: v.float() for k, v in state.items()}
    count, n = torch.zeros_like(state["b"], dtype=torch.float64), 0
    for i in range(0, len(rows), chunk):
        x = cache.read(rows[i:i + chunk])[:, skip:].float().flatten(0, 1)
        count += fires(state, x).sum(0)
        n += len(x)
    return (count / n).float(), n


@torch.no_grad()
def trimmed_bias(state: dict, cache, rows, rate: torch.Tensor, cap: float, skip: int = SKIP, chunk: int = 4) -> torch.Tensor:
    """The bias with every neuron whose ``rate`` is over ``cap`` lowered so that it fires on at most ``cap`` of
    the tokens at positions >= skip of the given sequences. Full-reader relu neurons only, with or without a
    hidden encoder layer (the bias is added after the whole read, so lowering it works the same way)."""
    if "W" not in state or "u_shift" in state:
        raise SystemExit("--trim supports full-reader relu checkpoints only")
    if "S" in state:  # a neuron's bias also sets its first pass, which moves the other neurons' second read
        return trimmed_bias_coupled(state, cache, rows, cap, skip, chunk)
    W, b = state["W"].float(), state["b"].float().clone()
    over = (rate > cap).nonzero()                               # (k, 2): head, neuron
    if len(over) == 0:
        return b
    rows_w = W[over[:, 0], over[:, 1]]                          # (k, d_model)
    hidden = "W2" in state                                      # train.py --enc-hidden: + W2 gelu(V x + v0)
    if hidden:
        V, v0 = state["V"].float(), state["v0"].float()
        rows_w2 = state["W2"].float()[over[:, 0], over[:, 1]]   # (k, H)

    def read(x: torch.Tensor) -> torch.Tensor:                  # the over-cap neurons' value before the bias
        u = x @ rows_w.T
        return u + torch.nn.functional.gelu(x @ V.T + v0) @ rows_w2.T if hidden else u

    u = torch.cat([read(cache.read(rows[i:i + chunk])[:, skip:].float().flatten(0, 1))
                   for i in range(0, len(rows), chunk)])        # (tokens, k)
    allowed = int(cap * len(u))                                 # tokens the neuron may fire on
    cut = u.kthvalue(len(u) - allowed, dim=0).values            # fires where u > cut: exactly `allowed` tokens
    b[over[:, 0], over[:, 1]] = torch.minimum(b[over[:, 0], over[:, 1]], -cut)
    return b


@torch.no_grad()
def trimmed_bias_coupled(state: dict, cache, rows, cap: float, skip: int = SKIP, chunk: int = 4,
                         max_rounds: int = 40, step: float = 0.5) -> torch.Tensor:
    """trimmed_bias for neurons that fire in more than one pass (train.py --lateral). There a neuron's bias also
    sets its first guess, which moves the other neurons' final read, so one cut is not enough: each round lowers the
    bias of every neuron still over ``cap`` by ``step`` of what would bring its final value to the cap if nothing
    else moved (the whole of it once that is tiny), then counts again. Taking part of the cut keeps neurons that
    pull on each other from being cut far below the cap. It stops when no neuron is over the cap on these
    sequences, or after ``max_rounds``."""
    state = {k: v.float() for k, v in state.items()}
    b = state["b"].clone()
    for _ in range(max_rounds):
        cur = {**state, "b": b}
        rate, n = rates(cur, cache, rows, skip, chunk)
        over = (rate > cap).nonzero()                           # (k, 2): head, neuron
        if len(over) == 0:
            break
        pre = torch.cat([signal(cur, cache.read(rows[i:i + chunk])[:, skip:].float().flatten(0, 1))[:, over[:, 0], over[:, 1]]
                         for i in range(0, len(rows), chunk)]) + b[over[:, 0], over[:, 1]]   # (tokens, k), final value
        cut = pre.kthvalue(len(pre) - int(cap * len(pre)), dim=0).values   # fires where pre > cut: the allowed count
        cut = cut.clamp(min=0)
        b[over[:, 0], over[:, 1]] -= torch.where(cut > 1e-4, step * cut, cut)
    return b


def spread(per_batch: torch.Tensor, cap: float) -> dict:
    """per_batch: (batches, n_heads, n_neurons) rates. How much one neuron's rate moves between batches."""
    mean, sd = per_batch.mean(0), per_batch.std(0)
    room = (cap - mean) / sd.clamp_min(1e-9)
    return {"rate_mean": mean.mean().item(), "sd_median": sd.median().item(), "sd_p10": sd.quantile(0.1).item(),
            "sd_p90": sd.quantile(0.9).item(), "room_under_cap_in_sd_median": room.median().item(),
            "share_of_neuron_batches_over_cap": (per_batch > cap).float().mean().item()}


@torch.no_grad()
def batch_noise(state: dict, cache, rows, batch: int, cap: float) -> dict:
    """Per-batch firing rates of each neuron over all positions but the first (as in training), two ways:
    ``as_saved``, and ``restandardised``, where u is given zero mean and unit spread on each batch and the
    threshold is the saved one expressed on that scale (from all the batches together)."""
    state = {k: v.float() for k, v in state.items()}
    groups = [rows[i:i + batch] for i in range(0, len(rows) - batch + 1, batch)]

    def each():
        for g in groups:
            yield signal(state, cache.read(g)[:, 1:].float().flatten(0, 1))

    saved, stats = [], []
    for u in each():
        saved.append((u + state["b"] > 0).float().mean(0))
        stats.append((u.mean(0), u.var(0, unbiased=False)))
    mean = torch.stack([m for m, _ in stats]).mean(0)
    std = torch.stack([v for _, v in stats]).mean(0).sqrt().clamp_min(1e-9)
    threshold = -(state["b"] + mean) / std
    again = [(((u - m) / v.sqrt().clamp_min(1e-9)) > threshold).float().mean(0) for u, (m, v) in zip(each(), stats)]
    return {"batches": len(groups), "batch": batch, "as_saved": spread(torch.stack(saved), cap),
            "restandardised": spread(torch.stack(again), cap)}


HIST_STEP, HIST_BINS = 0.05, 30   # bins a twentieth of the cap wide, up to one and a half times the cap


def histogram(rate: torch.Tensor, cap: float) -> dict:
    """Neurons per bin of firing rate, in units of the cap. The last bin also holds every neuron above it."""
    idx = (rate.flatten() / (cap * HIST_STEP)).floor().long().clamp(0, HIST_BINS - 1)
    return {"bin_width_of_cap": HIST_STEP, "counts": torch.bincount(idx, minlength=HIST_BINS).tolist()}


def summary(rate: torch.Tensor, cap: float) -> dict:
    """Spread of per-neuron rates (n_heads, n_neurons) against the cap."""
    r = rate.flatten()
    per_head = rate.shape[1]
    return {
        "histogram": histogram(rate, cap),
        "neurons_firing_per_token": r.mean().item() * per_head,
        "neurons_firing_per_token_cut_to_cap": r.clamp(max=cap).mean().item() * per_head,
        "allowed_by_cap": cap * per_head,
        "rate_mean": r.mean().item(),
        "rate_median": r.median().item(),
        "rate_p90": r.quantile(0.9).item(),
        "rate_p99": r.quantile(0.99).item(),
        "rate_max": r.max().item(),
        "share_over_cap": (r > cap).float().mean().item(),
        "share_over_1.1x_cap": (r > 1.1 * cap).float().mean().item(),
        "share_over_1.25x_cap": (r > 1.25 * cap).float().mean().item(),
        "share_of_firing_above_cap": ((r - cap).clamp(min=0).sum() / r.sum().clamp(min=1e-12)).item(),
        "share_never_firing": (r == 0).float().mean().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seqs", type=int, default=200, help="cached sequences to count on")
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--batch-noise", action="store_true", help="also report how each neuron's rate moves between batches")
    ap.add_argument("--batch", type=int, default=8, help="sequences per batch for --batch-noise")
    ap.add_argument("--trim", default=None, metavar="NAME",
                    help="write RUN_DIR/NAME with every neuron over the cap cut back to it (e.g. ckpt_trimmed.pt)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cache = ActCache(a.cache)
    res = []
    for run in a.runs:
        ck = torch.load(Path(run) / a.ckpt, map_location="cpu", weights_only=False)
        refuse_experts(ck, "firing_rates.py")
        cfg = ck["args"]
        rows, unseen = pick_rows(cache.n_seq, cache.seq_len, cfg, a.seqs * (2 if a.trim else 1))
        rows, check_rows = (rows[0::2], rows[1::2]) if a.trim else (rows, None)  # trim on one half, check on the other
        caps = {"qn": cfg["rate_cap"], "kn": key_cap(cfg)}  # each side is judged against its own cap
        entry = {"run": run, "ckpt": a.ckpt, "rate_cap": caps["qn"], "rate_cap_k": caps["kn"], "sequences": len(rows),
                 "unseen": unseen}
        print(f"{run}: cap {100 * caps['qn']:g}%"
              + (f" (key neurons {100 * caps['kn']:g}%)" if caps["kn"] != caps["qn"] else "")
              + f", {len(rows)} cached sequences the run "
              + ("never trained on" if unseen else "has SEEN (it trained on every cached sequence)"))
        for side in ("qn", "kn"):
            cap = caps[side]
            rate, n = rates(ck[side], cache, rows)
            entry["tokens"] = n
            s = entry[side] = summary(rate, cap)
            print(f"  {side[0].upper()}: {s['neurons_firing_per_token']:.2f} firing per token "
                  f"({s['neurons_firing_per_token_cut_to_cap']:.2f} with every neuron cut back to the cap, "
                  f"{s['allowed_by_cap']:.2f} allowed); rate median {100 * s['rate_median']:.2f}%, "
                  f"p99 {100 * s['rate_p99']:.2f}%, max {100 * s['rate_max']:.2f}%; over the cap "
                  f"{100 * s['share_over_cap']:.1f}% of neurons, over 1.1x {100 * s['share_over_1.1x_cap']:.1f}%, "
                  f"over 1.25x {100 * s['share_over_1.25x_cap']:.1f}%; firing above the cap "
                  f"{100 * s['share_of_firing_above_cap']:.2f}% of all firing")
            if a.batch_noise and "u_shift" not in ck[side]:
                bn = s["batch_noise"] = batch_noise(ck[side], cache, rows, a.batch, cap)
                for name, label in (("as_saved", "as saved"), ("restandardised", "re-standardised on each batch")):
                    v = bn[name]
                    print(f"     {label}: one neuron's rate moves by {100 * v['sd_median']:.2f} points (sd, median neuron) "
                          f"between batches of {a.batch}; the neurons sit {v['room_under_cap_in_sd_median']:.2f} sd under "
                          f"the cap; {100 * v['share_of_neuron_batches_over_cap']:.1f}% of (neuron, batch) are over it")
        if a.trim:
            for side in ("qn", "kn"):
                cap = caps[side]
                rate, _ = rates(ck[side], cache, rows)
                ck[side]["b"] = trimmed_bias(ck[side], cache, rows, rate, cap).to(ck[side]["b"].dtype)
                after, _ = rates(ck[side], cache, check_rows)
                t = entry[side]["trimmed_on_other_sequences"] = summary(after, cap)
                print(f"  {side[0].upper()} trimmed ({int((rate > cap).sum())} neurons), counted on {len(check_rows)} other "
                      f"sequences: {t['neurons_firing_per_token']:.2f} firing per token, max {100 * t['rate_max']:.2f}%, "
                      f"over the cap {100 * t['share_over_cap']:.1f}% of neurons, over 1.1x {100 * t['share_over_1.1x_cap']:.1f}%")
            torch.save(ck, Path(run) / a.trim)
            entry["trimmed_ckpt"] = a.trim
        res.append(entry)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
