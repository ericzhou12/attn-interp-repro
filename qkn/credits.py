"""Split attention scores into credits of (query neuron, key neuron) pairs.

The score of query i on key j is ``scaling * <rope_i(norm(q_i)), rope_j(norm(k_j))>``. With each
norm's scalar held at its actual value, both sides are sums over the neurons that fired, so the
score is a sum of one credit per (active query neuron, active key neuron) pair.
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from .attn import attn_forward

CREDIT_TOL = 1e-4  # allowed |sum of credits - score|; float32 gives about 1e-5 on Qwen3-1.7B


class _CatchScores(TorchFunctionMode):
    """Keeps what ``attn_forward`` hands to its softmax: the masked pre-softmax scores."""

    def __init__(self):
        super().__init__()
        self.scores = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.log_softmax:
            self.scores = args[0]
        return func(*args, **(kwargs or {}))


def forward_with_scores(attn, h, pos, q_fn=None, k_fn=None):
    """``attn_forward``'s (scores, log pattern), both (batch, heads, query position, key position)."""
    with _CatchScores() as box:
        _, logp = attn_forward(attn, h, pos, q_fn, k_fn)
    if box.scores is None:
        raise RuntimeError("attn_forward no longer calls torch.log_softmax; cannot read its scores")
    return box.scores, logp


def rope(attn, x: torch.Tensor, pos) -> torch.Tensor:
    """The model's rotary embedding on x (cells, n, head_dim); pos is (cos, sin), one row per cell."""
    return sys.modules[type(attn).__module__].apply_rotary_pos_emb(x, x, *pos)[0]


def normed_parts(norm, z: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Each neuron's share of ``norm(z @ d)``, shape (cells, neurons, head_dim).

    The norm maps x to s(x) * w * x with a fixed weight w. Both are read off the module itself,
    because models store w differently (Qwen3.5 keeps w - 1).
    """
    w = norm(torch.ones_like(d[0]))
    x = z @ d
    wx = w * x
    s = (norm(x) * wx).sum(-1) / wx.pow(2).sum(-1).clamp(min=1e-20)
    return (z * s[:, None])[..., None] * (w * d)


def pair_credits(attn, zq, zk, dq, dk, pos_i, pos_j) -> torch.Tensor:
    """Credit of every neuron pair, shape (cells, query neurons, key neurons).

    zq, zk: activations at each cell's query and key position, (cells, neurons).
    dq, dk: the two heads' write directions, (neurons, head_dim).
    """
    q = rope(attn, normed_parts(attn.q_norm, zq, dq), pos_i)
    k = rope(attn, normed_parts(attn.k_norm, zk, dk), pos_j)
    return attn.scaling * (q @ k.transpose(-1, -2))


def check_credits(credits: torch.Tensor, scores: torch.Tensor, tol: float = CREDIT_TOL) -> float:
    """Largest |sum of a cell's credits - its real score|. Raises if it is above ``tol``."""
    err = (credits.sum((-1, -2)) - scores).abs()
    worst = err.max().item()
    if not worst <= tol:  # also catches NaN
        n = int((~(err <= tol)).sum())
        raise AssertionError(f"credits do not sum to the score in {n} of {len(err)} cells (worst error {worst:.3g})")
    return worst


def attention_without(attn, zq, dq, zk_all, dk, pos, i, j, drop) -> torch.Tensor:
    """Attention of query i[c] on key j[c] after zeroing query neuron drop[c], for each cell c.

    The query vector goes through the real norm again and the whole row is recomputed.
    zq: (cells, neurons) at the query positions. zk_all: (T, neurons), the key head at every position.
    """
    z = zq.clone()
    z[torch.arange(len(z), device=z.device), drop] = 0
    cos, sin = pos
    q = rope(attn, attn.q_norm(z @ dq)[:, None], (cos[i], sin[i]))[:, 0]
    k = rope(attn, attn.k_norm(zk_all @ dk)[:, None], (cos, sin))[:, 0]
    scores = attn.scaling * (q @ k.T)
    future = torch.arange(len(k), device=z.device)[None] > i[:, None]
    p = scores.masked_fill(future, float("-inf")).softmax(-1)
    return p.gather(1, j[:, None])[:, 0]


def neuron_state(attn, h, pos, qn, kn) -> dict:
    """Everything the export needs about a batch: native and neuron scores and log patterns,
    and both sides' activations (batch, position, heads, neurons)."""
    score_n, lp_n = forward_with_scores(attn, h, pos)
    score_s, lp_s = forward_with_scores(attn, h, pos, qn, kn)
    return {"score_n": score_n, "lp_n": lp_n, "score_s": score_s, "lp_s": lp_s,
            "zq": F.relu(qn.last_pre), "zk": F.relu(kn.last_pre)}
