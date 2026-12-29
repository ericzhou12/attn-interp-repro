"""End-to-end pieces: run the model from one layer onward, with that layer's query/key projections native or
replaced by neurons, and the loss that compares the two next-token distributions.

The cached block input of a layer is the *normed* residual stream: RMSNorm divides each token by its own size, so
the residual stream itself cannot be rebuilt from it, and the layer's skip connection and every later layer need
it. So the run from layer L onward starts from the residual stream entering layer L (``layer_inputs``), which the
frozen layers before L compute from the token ids without a gradient. Its normed form is the block input.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attn import _Stop, attn_forward, decoder_layers, pattern_kl


@torch.no_grad()
def layer_inputs(model, layer: int, ids: torch.Tensor):
    """(residual stream entering decoder layer ``layer``, the keyword arguments the model passes that layer:
    attention mask, rotary embeddings, positions). Stops the forward pass there."""
    box = {}

    def hook(mod, args, kwargs):
        box["x"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        box["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _Stop

    handle = decoder_layers(model)[layer].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(input_ids=ids, use_cache=False)
    except _Stop:
        pass
    finally:
        handle.remove()
    return box["x"], box["kw"]


class _Tap(nn.Module):
    """Stand-in for one layer's self_attn: the hand-written attention pass (``attn_forward``), with neuron query
    and key projections when given, keeping the block output and log pattern for the local loss terms."""

    def __init__(self, attn, q_fn: Callable | None, k_fn: Callable | None):
        super().__init__()
        self.fns = [attn, q_fn, k_fn]  # a list: do not register them as children
        self.out = self.logp = None

    def forward(self, hidden_states, position_embeddings=None, **kwargs):
        attn, q_fn, k_fn = self.fns
        self.out, self.logp = attn_forward(attn, hidden_states, position_embeddings, q_fn, k_fn)
        return self.out, None


def _check_layer_types(model, layer: int) -> None:
    """The keyword arguments of layer ``layer`` (its attention mask) are reused for every later layer, which is
    right only if they are all of the same kind."""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    types = getattr(cfg, "layer_types", None)
    n = len(decoder_layers(model))
    if types and any(types[i] != types[layer] for i in range(layer, n)):
        raise ValueError(f"layers {layer}..{n - 1} are not all {types[layer]}; running them from layer {layer} "
                         "with one attention mask is not supported")


def run_from(model, layer: int, x: torch.Tensor, kw: dict, q_fn: Callable | None = None,
             k_fn: Callable | None = None, positions: torch.Tensor | None = None):
    """Decoder layers ``layer``..last, the final norm and the unembedding, from the residual stream ``x``.

    Layer ``layer``'s attention is ``attn_forward`` (native, or with ``q_fn`` / ``k_fn`` as its query / key
    projections); everything else is the model's own modules. positions: (batch, k) long, the positions whose
    logits are computed (default: all). Returns (logits, that layer's block output, its log attention pattern)."""
    _check_layer_types(model, layer)
    layers = decoder_layers(model)
    lyr = layers[layer]
    tap, native = _Tap(lyr.self_attn, q_fn, k_fn), lyr.self_attn
    lyr.self_attn = tap
    try:
        for i in range(layer, len(layers)):
            x = layers[i](x, **kw)
    finally:
        lyr.self_attn = native
    x = model.get_decoder().norm(x)
    if positions is not None:
        x = x.gather(1, positions[..., None].expand(-1, -1, x.shape[-1]))
    return model.get_output_embeddings()(x), tap.out, tap.logp


def kl_positions(batch: int, seq_len: int, n: int, skip: int = 32, generator: torch.Generator | None = None):
    """(batch, k) sorted random positions in [skip, seq_len), drawn without replacement per sequence;
    k = min(n, seq_len - skip)."""
    k = min(n, seq_len - skip)
    if k <= 0:
        raise ValueError(f"sequences of {seq_len} tokens have no positions at or after {skip}")
    pick = torch.stack([torch.randperm(seq_len - skip, generator=generator)[:k] for _ in range(batch)])
    return (pick + skip).sort(-1).values


def next_token_kl(logits_ref: torch.Tensor, logits_other: torch.Tensor) -> torch.Tensor:
    """KL(ref || other) of the next-token distributions, averaged over every position given."""
    lr, lo = F.log_softmax(logits_ref.float(), -1), F.log_softmax(logits_other.float(), -1)
    return (lr.exp() * (lr - lo)).sum(-1).mean()


def e2e_losses(model, layer: int, qn, kn, ids: torch.Tensor, positions: torch.Tensor) -> dict:
    """The three fit terms of one end-to-end step on token ids (batch, seq_len):

    e2e   KL(original || patched) of the next-token distributions at ``positions``
    attn  attention-pattern KL at ``layer``, averaged over every query position (as in train.py)
    out   the layer's block-output NMSE (as in train.py)

    The reference pass runs without a gradient; the patched pass lets gradients reach the neurons through the
    frozen later layers. After the call ``qn.last_pre`` / ``kn.last_pre`` hold the patched pass's pre-activations,
    for the rate penalty."""
    x, kw = layer_inputs(model, layer, ids)
    with torch.no_grad():
        ref, out_n, lp_n = run_from(model, layer, x, kw, positions=positions)
    pat, out_s, lp_s = run_from(model, layer, x, kw, qn, kn, positions=positions)
    return {"e2e": next_token_kl(ref, pat),
            "attn": pattern_kl(lp_n, lp_s).mean(),
            "out": F.mse_loss(out_s.float(), out_n.float()) / out_n.float().var()}


def trainable(mod, which: str, bias: bool = True) -> list[nn.Parameter]:
    """The parameters of one neuron module that ``--train`` trains, with requires_grad set to match.

    dec: the output side only (D, g, and c if there is one); the encoder and the biases are frozen, so which
         neurons fire on which tokens cannot change.
    all: every parameter that trains in train.py (a frozen shared projection P stays frozen), the router of
         ``--experts`` included (without train.py's balance term). With ``bias=False`` the biases are left out and
         frozen to the gradient, for ``--cap-mode control``, where a CapController moves them instead."""
    if which not in ("dec", "all"):
        raise ValueError(f"--train must be dec or all, got {which}")
    out = [mod.D, mod.g] + ([mod.c] if mod.out_bias else [])
    if which == "all":
        out = mod.encoder_params() + ([mod.b] if bias else []) + out + mod.router_params()
    keep = {id(p) for p in out}
    for p in mod.parameters():
        p.requires_grad_(id(p) in keep)
    return out
