"""Evaluation of a trained (or freshly initialised) pair of query/key neuron modules."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .attn import attn_forward, block_inputs, get_attn, pattern_kl, swapped


@torch.no_grad()
def evaluate(model, layer: int, qn, kn, ids: torch.Tensor, batch: int = 2, skip: int = 32,
             next_token: bool = True) -> dict:
    """ids: (n_docs, seq_len) held-out tokens. Query positions before ``skip`` are left
    out of the attention-pattern KL, as in the post's evaluation."""
    attn = get_attn(model, layer)
    dev = next(model.parameters()).device
    akl, nkl, out_err, n_tok = 0.0, 0.0, 0.0, 0
    q_act = torch.zeros(qn.n_heads, qn.n_neurons)
    k_act = torch.zeros(kn.n_heads, kn.n_neurons)
    routed = [m for m in (qn, kn) if getattr(m, "experts", None)]  # --experts: token shares per head and block
    shares = [torch.zeros(m.n_heads, m.experts) for m in routed]
    for chunk in ids.split(batch):
        chunk = chunk.to(dev)
        h, pos = block_inputs(model, layer, chunk)
        out_n, lp_n = attn_forward(attn, h, pos)
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        akl += pattern_kl(lp_n, lp_s)[:, :, skip:].mean().item() * chunk.numel()
        out_err += (F.mse_loss(out_s.float(), out_n.float()) / out_n.float().var()).item() * chunk.numel()
        q_act += (qn.last_pre > 0).float().mean(dim=(0, 1)).cpu() * chunk.numel()
        k_act += (kn.last_pre > 0).float().mean(dim=(0, 1)).cpu() * chunk.numel()
        for m, sh in zip(routed, shares):
            sh += m.last_route.detach().float().mean(dim=(0, 1)).cpu() * chunk.numel()
        if next_token:
            ln = F.log_softmax(model(input_ids=chunk).logits.float(), -1)
            with swapped(attn, qn, kn):
                ls = F.log_softmax(model(input_ids=chunk).logits.float(), -1)
            nkl += (ln.exp() * (ln - ls)).sum(-1).mean().item() * chunk.numel()
        n_tok += chunk.numel()
    q_rate, k_rate = q_act / n_tok, k_act / n_tok
    res = {
        "tokens": n_tok,
        "kl_attn_pattern": akl / n_tok,
        "attn_output_nmse": out_err / n_tok,
        "q_firing_rate_mean": q_rate.mean().item(),
        "k_firing_rate_mean": k_rate.mean().item(),
        "q_neurons_active_per_token": q_rate.sum(-1).mean().item(),
        "k_neurons_active_per_token": k_rate.sum(-1).mean().item(),
        "q_firing_rate_max": q_rate.max().item(),
        "k_firing_rate_max": k_rate.max().item(),
        "q_dead_fraction": (q_rate == 0).float().mean().item(),
        "k_dead_fraction": (k_rate == 0).float().mean().item(),
    }
    if next_token:
        res["kl_next_token"] = nkl / n_tok
    for m, sh in zip(routed, shares):
        side, sh = "q" if m is qn else "k", sh / n_tok
        res[f"{side}_block_share"] = sh.mean(0).tolist()   # averaged over heads
        res[f"{side}_block_share_min"] = sh.min().item()   # of any one head's block
    return res


@torch.no_grad()
def activations(model, layer: int, mod, ids: torch.Tensor, batch: int = 2) -> torch.Tensor:
    """Activations z of one neuron module on ids (ReLU, or the module's jump), shape (tokens, heads, neurons)."""
    dev = next(model.parameters()).device
    acts = []
    for chunk in ids.split(batch):
        h, _ = block_inputs(model, layer, chunk.to(dev))
        acts.append(mod.activate(mod.pre(h)).flatten(0, 1).float().cpu())
    return torch.cat(acts)


def pearson_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson r of every neuron of a with every same-head neuron of b, shape (heads, neurons a, neurons b).
    a, b: (tokens, heads, neurons). A neuron that never fires gets 0."""
    def z(x):
        x = x - x.mean(0, keepdim=True)
        return x / (x.norm(dim=0, keepdim=True) + 1e-8)
    az, bz = z(a), z(b)
    return torch.einsum("thn,thm->hnm", az, bz)


def best_match(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """For each seed-A neuron, its highest Pearson r with any neuron of the same head in seed B.
    a, b: (tokens, heads, neurons). Returns (heads, neurons). A neuron that never fires gets 0."""
    return pearson_matrix(a, b).max(-1).values


def two_seed_stability(a: torch.Tensor, b: torch.Tensor, r_min: float = 0.7) -> float:
    """Fraction of seed-A neurons whose best Pearson match among the same head's seed-B
    neurons exceeds r_min. a, b: (tokens, heads, neurons). Greedy (best match, with
    replacement); the post does not say which matching it used."""
    return (best_match(a, b) > r_min).float().mean().item()
