"""Run one softmax-attention block by hand so the attention pattern is available and the
query/key projections can be swapped for neurons.

Works for Qwen3 (plain attention) and Qwen3.5 (gated attention: q_proj also emits a
per-head output gate, which is left native; partial rotary embedding).
"""
from __future__ import annotations

import sys
from typing import Callable

import torch
import torch.nn as nn


class _Stop(Exception):
    pass


def decoder_layers(model) -> nn.ModuleList:
    """The text decoder's layer list, wherever the wrapper class keeps it."""
    best = None
    for mod in model.modules():
        if isinstance(mod, nn.ModuleList) and len(mod) and hasattr(mod[0], "input_layernorm"):
            if best is None or len(mod) > len(best):
                best = mod
    if best is None:
        raise ValueError("could not find decoder layers")
    return best


def full_attention_layers(model) -> list[int]:
    return [i for i, layer in enumerate(decoder_layers(model)) if hasattr(layer, "self_attn")]


def get_attn(model, layer: int):
    lyr = decoder_layers(model)[layer]
    if not hasattr(lyr, "self_attn"):
        raise ValueError(f"layer {layer} is not a softmax-attention layer; choose from {full_attention_layers(model)}")
    return lyr.self_attn


def is_gated(attn) -> bool:
    return attn.q_proj.out_features == 2 * attn.o_proj.in_features


def n_query_heads(attn) -> int:
    return attn.o_proj.in_features // attn.head_dim


def query_weight(attn) -> torch.Tensor:
    """Rows of q_proj that produce queries (without the gate rows), (heads * head_dim, d_model)."""
    w = attn.q_proj.weight
    if not is_gated(attn):
        return w
    H, hd = n_query_heads(attn), attn.head_dim
    return w.view(H, 2 * hd, -1)[:, :hd].reshape(H * hd, -1)


def _native_q(attn, h: torch.Tensor):
    """Native queries (..., heads * head_dim) and the output gate (or None)."""
    out = attn.q_proj(h)
    if not is_gated(attn):
        return out, None
    q, gate = out.unflatten(-1, (-1, 2 * attn.head_dim)).chunk(2, dim=-1)
    return q.flatten(-2), gate.flatten(-2)


@torch.no_grad()
def block_inputs(model, layer: int, ids: torch.Tensor):
    """Inputs the attention block of ``layer`` receives for ``ids``: the normed residual
    stream and the rotary embeddings. Stops the forward pass at that layer."""
    box = {}

    def hook(mod, args, kwargs):
        box["h"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        box["pos"] = kwargs["position_embeddings"]
        raise _Stop

    handle = get_attn(model, layer).register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(input_ids=ids)
    except _Stop:
        pass
    finally:
        handle.remove()
    return box["h"], box["pos"]


def attn_forward(attn, h: torch.Tensor, pos, q_fn: Callable | None = None, k_fn: Callable | None = None):
    """Causal attention for one block. Returns (block output, log attention pattern).

    The log pattern has shape (batch, heads, query position, key position). ``q_fn`` and
    ``k_fn`` replace the native query and key projections when given. Everything after
    the projection (per-head RMS norm, rotary embedding, softmax, values, output gate,
    output map) is the model's own.
    """
    B, T, _ = h.shape
    hd = attn.head_dim
    q, gate = _native_q(attn, h)
    if q_fn is not None:
        q = q_fn(h)
    q = q.view(B, T, -1, hd)
    k = (k_fn or attn.k_proj)(h).view(B, T, -1, hd)
    v = attn.v_proj(h).view(B, T, -1, hd).transpose(1, 2)
    q = attn.q_norm(q).transpose(1, 2)
    k = attn.k_norm(k).transpose(1, 2)
    cos, sin = pos
    q, k = sys.modules[type(attn).__module__].apply_rotary_pos_emb(q, k, cos, sin)
    g = attn.num_key_value_groups
    k = k.repeat_interleave(g, dim=1)
    v = v.repeat_interleave(g, dim=1)
    scores = (q @ k.transpose(-1, -2)) * attn.scaling
    future = torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1)
    scores = scores.float().masked_fill(future, float("-inf"))
    logp = torch.log_softmax(scores, dim=-1)
    out = (logp.exp().to(v.dtype) @ v).transpose(1, 2).reshape(B, T, -1)
    if gate is not None:
        out = out * torch.sigmoid(gate)
    return attn.o_proj(out), logp


def pattern_kl(logp_native: torch.Tensor, logp_other: torch.Tensor) -> torch.Tensor:
    """KL(native || other) per attention row, shape (batch, heads, query position)."""
    p = logp_native.exp()
    diff = torch.where(p > 0, logp_native - logp_other, torch.zeros_like(p))
    return (p * diff).sum(-1)


class _QWithGate(nn.Module):
    """q_proj stand-in for gated attention: neuron queries, native gate, in q_proj's layout."""

    def __init__(self, attn, qn):
        super().__init__()
        self.attn, self.qn, self.native = [attn], qn, attn.q_proj  # list: do not register attn as a child

    def forward(self, h):
        hd = self.attn[0].head_dim
        gate = self.native(h).unflatten(-1, (-1, 2 * hd))[..., hd:]
        q = self.qn(h).unflatten(-1, (-1, hd))
        return torch.cat([q, gate], dim=-1).flatten(-2)


class swapped:
    """Context manager: put neuron modules in place of q_proj / k_proj inside the model."""

    def __init__(self, attn, qn, kn):
        self.attn, self.qn, self.kn = attn, qn, kn

    def __enter__(self):
        self.q0, self.k0 = self.attn.q_proj, self.attn.k_proj
        q_new = _QWithGate(self.attn, self.qn) if is_gated(self.attn) else self.qn
        self.attn.q_proj, self.attn.k_proj = q_new, self.kn

    def __exit__(self, *exc):
        self.attn.q_proj, self.attn.k_proj = self.q0, self.k0
