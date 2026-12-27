"""Sparse ReLU neurons that stand in for an attention layer's query or key projection.

A bias-free ``nn.Linear(d_model, n_heads * head_dim)`` is replaced by, per head,

    z = ReLU(W x + b)            # n_neurons activations
    out = sum_a z_a * (g * D_a)  # D_a unit-norm write direction, g a per-head gain

There is no decoder bias and no linear skip path, so every query or key vector is a
sum of the write directions of the neurons that fired.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HeadNeurons(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, n_neurons: int,
                 gain_min: float = 0.8, gain_max: float = 2.5):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim, self.n_neurons = d_model, n_heads, head_dim, n_neurons
        self.gain_min, self.gain_max = gain_min, gain_max
        self.W = nn.Parameter(torch.randn(n_heads, n_neurons, d_model) / d_model ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_heads, n_neurons))
        self.D = nn.Parameter(torch.randn(n_heads, n_neurons, head_dim))
        self.g = nn.Parameter(torch.ones(n_heads, head_dim))
        self.last_pre: torch.Tensor | None = None  # (..., n_heads, n_neurons), kept for the rate penalty

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        # neurons stay in their own dtype (float32) even if the frozen model runs in half precision
        w = self.W.reshape(self.n_heads * self.n_neurons, self.d_model)
        return F.linear(x.to(w.dtype), w, self.b.reshape(-1)).unflatten(-1, (self.n_heads, self.n_neurons))

    def directions(self) -> torch.Tensor:
        """Write directions d_a = g * D_a, shape (n_heads, n_neurons, head_dim)."""
        g = self.g.clamp(self.gain_min, self.gain_max)
        return F.normalize(self.D, dim=-1) * g[:, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.pre(x)
        self.last_pre = pre
        out = torch.einsum("...hn,hnk->...hk", F.relu(pre), self.directions())
        return out.flatten(-2).to(x.dtype)


def firing_rate_st(pre: torch.Tensor) -> torch.Tensor:
    """Per-neuron firing rate over the batch, shape (n_heads, n_neurons).

    The forward value is the true rate (fraction of tokens with pre > 0). The gradient
    is that of a sigmoid whose width follows each neuron's own pre-activation spread
    (straight-through), so the rate cap can push pre-activations down.
    """
    flat = pre.reshape(-1, *pre.shape[-2:])
    hard = (flat > 0).to(flat.dtype)
    scale = flat.detach().std(dim=0, keepdim=True) + 1e-6
    soft = torch.sigmoid(4.0 * flat / scale)
    return (soft + (hard - soft).detach()).mean(dim=0)


def rate_cap_penalty(pre: torch.Tensor, cap: float) -> torch.Tensor:
    """sum over neurons of ReLU(rate - cap)^2, averaged over heads."""
    r = firing_rate_st(pre)
    return F.relu(r - cap).pow(2).sum(-1).mean()


@torch.no_grad()
def init_split_sign_ica(qn: HeadNeurons, kn: HeadNeurons, q_weight: torch.Tensor, k_weight: torch.Tensor,
                        x_calib: torch.Tensor, rate: float | None = 0.07, seed: int = 0,
                        max_iter: int = 400) -> None:
    """Split-sign ICA initialisation.

    For each key head, FastICA on the native key vectors gives an unmixing matrix U
    (u = U k) with mixing matrix A = U^-1. Each ICA axis becomes two ReLU neurons, one
    for +u and one for -u, writing +A[:, a] and -A[:, a]; since ReLU(u) - ReLU(-u) = u
    the native keys are reproduced exactly while biases are zero. Query heads that read
    this key head are moved to the same basis (v = A^T q, written back with U^T), so
    q . k = v . u and query neuron a lines up with key neuron a.

    If ``rate`` is given, each bias is then set so the neuron fires on that fraction of
    the calibration tokens (this is where exactness ends and training begins).
    ``x_calib`` is (n_tokens, d_model): inputs to the attention block.
    """
    from sklearn.decomposition import FastICA

    hd, group = kn.head_dim, qn.n_heads // kn.n_heads
    assert qn.n_neurons == 2 * hd and kn.n_neurons == 2 * hd, "split-sign init needs n_neurons == 2 * head_dim"
    x64 = x_calib.double().cpu()
    q_weight, k_weight = q_weight.double().cpu(), k_weight.double().cpu()

    def write(mod: HeadNeurons, h: int, enc: torch.Tensor, dec: torch.Tensor) -> None:
        # enc: (hd, d_model) rows read one axis; dec: (hd, hd) rows are write directions
        norm = dec.norm(dim=-1, keepdim=True)
        enc, dec = enc * norm, dec / norm
        mod.W[h].copy_(torch.cat([enc, -enc]).to(mod.W))
        mod.D[h].copy_(torch.cat([dec, -dec]).to(mod.D))
        mod.g[h].fill_(1.0)
        mod.b[h].zero_()

    for j in range(kn.n_heads):
        Pk = k_weight[j * hd:(j + 1) * hd]
        keys = (x64 @ Pk.T).numpy()
        ica = FastICA(n_components=hd, whiten="unit-variance", random_state=seed + j, max_iter=max_iter, tol=1e-3)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ica.fit(keys)
        U = torch.from_numpy(np.asarray(ica.components_, dtype=np.float64))
        A = torch.linalg.inv(U)
        write(kn, j, U @ Pk, A.T)
        for i in range(j * group, (j + 1) * group):
            Pq = q_weight[i * hd:(i + 1) * hd]
            write(qn, i, A.T @ Pq, U)

    if rate is not None:
        xc = x_calib.to(qn.W)
        for mod in (qn, kn):
            pre = torch.cat([mod.pre(c) for c in xc.split(4096)])
            thr = torch.quantile(pre.float().cpu(), 1.0 - rate, dim=0)
            mod.b.copy_((-thr).to(mod.b))


def n_params(*mods: nn.Module) -> int:
    return sum(p.numel() for m in mods for p in m.parameters())
