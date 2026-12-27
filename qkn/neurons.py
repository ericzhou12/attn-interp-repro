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
    """Unfactored neurons: each head has its own full encoder ``W`` (n_neurons x d_model).
    ``FactoredHeadNeurons`` is the low-rank variant; ``make_neurons`` picks between them."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, n_neurons: int,
                 gain_min: float = 0.8, gain_max: float = 2.5, enc_rank: int | None = None,
                 freeze_proj: bool = False):
        super().__init__()
        self.d_model, self.n_heads, self.head_dim, self.n_neurons = d_model, n_heads, head_dim, n_neurons
        self.gain_min, self.gain_max = gain_min, gain_max
        self.enc_rank, self.freeze_proj = enc_rank, freeze_proj
        self._make_encoder()
        self.b = nn.Parameter(torch.zeros(n_heads, n_neurons))
        self.D = nn.Parameter(torch.randn(n_heads, n_neurons, head_dim))
        self.g = nn.Parameter(torch.ones(n_heads, head_dim))
        self.last_pre: torch.Tensor | None = None  # (..., n_heads, n_neurons), kept for the rate penalty

    def _make_encoder(self) -> None:
        if self.freeze_proj:
            raise ValueError("freeze_proj needs a factored encoder (enc_rank)")
        self.W = nn.Parameter(torch.randn(self.n_heads, self.n_neurons, self.d_model) / self.d_model ** 0.5)

    def encoder_params(self) -> list[nn.Parameter]:
        """Encoder parameters that are trained."""
        return [self.W]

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


class FactoredHeadNeurons(HeadNeurons):
    """Neurons with a low-rank encoder: ``pre = U (P x) + b`` per head.

    ``P`` (n_heads, enc_rank, d_model) projects the residual stream to a small per-head
    space and ``U`` (n_heads, n_neurons, enc_rank) reads the neurons from it. With
    ``freeze_proj`` the projection ``P`` keeps its initial value (it is still stored and
    counted). ``W`` is available read-only as the effective encoder ``U @ P``.
    """

    def _make_encoder(self) -> None:
        R = self.enc_rank
        if not 0 < R <= self.head_dim:
            raise ValueError(f"enc_rank must be in 1..head_dim={self.head_dim}, got {R}")
        self.P = nn.Parameter(torch.randn(self.n_heads, R, self.d_model) / self.d_model ** 0.5,
                              requires_grad=not self.freeze_proj)
        self.U = nn.Parameter(torch.randn(self.n_heads, self.n_neurons, R) / R ** 0.5)

    @property
    def W(self) -> torch.Tensor:
        return torch.einsum("hnr,hrd->hnd", self.U, self.P)

    def encoder_params(self) -> list[nn.Parameter]:
        return [self.U] if self.freeze_proj else [self.U, self.P]

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        R = self.enc_rank
        p = F.linear(x.to(self.P.dtype), self.P.reshape(self.n_heads * R, self.d_model)).unflatten(-1, (self.n_heads, R))
        return torch.einsum("...hr,hnr->...hn", p, self.U) + self.b


def make_neurons(d_model: int, n_heads: int, head_dim: int, n_neurons: int, enc_rank: int | None = None,
                 freeze_proj: bool = False) -> HeadNeurons:
    """HeadNeurons, or FactoredHeadNeurons when ``enc_rank`` is given."""
    if enc_rank is None:
        if freeze_proj:
            raise ValueError("freeze_proj needs a factored encoder (enc_rank)")
        return HeadNeurons(d_model, n_heads, head_dim, n_neurons)
    return FactoredHeadNeurons(d_model, n_heads, head_dim, n_neurons, enc_rank=enc_rank, freeze_proj=freeze_proj)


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
                        max_iter: int = 400, same_basis_cos: float = 0.9) -> dict:
    """Split-sign ICA initialisation.

    For each key head, FastICA on the native key vectors gives an unmixing matrix U
    (u = U k) with mixing matrix A = U^-1. Each ICA axis becomes two ReLU neurons, one
    for +u and one for -u, writing +A[:, a] and -A[:, a]; since ReLU(u) - ReLU(-u) = u
    the native keys are reproduced exactly while biases are zero. Query heads that read
    this key head are moved to the same basis (v = A^T q, written back with U^T), so
    q . k = v . u and query neuron a lines up with key neuron a. Neuron a and neuron
    a + n_neurons/2 are the +/- pair of the same axis.

    Fewer neurons (n_neurons = N < 2 * head_dim, N even): ICA is still run with all
    head_dim components, then only the N/2 axes that carry the most of the key head's
    variance are kept, scored by ||A[:, a]||^2 * Var(u_a) on the calibration keys (the
    variance of the key vector contributed by axis a, since k - mean = sum_a A[:, a] u_a).
    Ties are broken by axis index and kept axes stay in ICA order. Query heads use the
    same kept axes. The kept neurons then give keys A_S u_S and queries U_S^T v_S, so the
    zero-bias init is no longer exact.

    More neurons (N = 2 * head_dim * m, integer m >= 2): m complete split-sign bases per
    key head. Neurons [2*hd*b, 2*hd*(b+1)) are basis b, its + neurons then its - neurons,
    so the first 2 * head_dim neurons have the default layout. Basis 0 is the ICA fit
    above. Basis b >= 1 is a FastICA fit on the same calibration keys with
    fun = ("exp", "cube", "logcosh")[(b - 1) % 3] and random_state = seed + 1000 * b + j
    (j = key head). Its similarity to the earlier bases is measured in whitened space
    (axis a of a fit is the unit vector Sigma^(1/2) U[a], Sigma the key covariance): for
    each axis of basis b, the largest |cosine| with any axis of any earlier basis; if
    the median over axes exceeds ``same_basis_cos`` the fit is replaced by basis 0
    rotated in whitened space, U_b = Q U_0, A_b = A_0 Q^T, with Q a random orthogonal
    matrix (QR of a Gaussian, signs fixed by diag(R) > 0, generator seed
    seed + 1000 * b + j). Queries are moved to each basis as above. Every basis
    reproduces the native vectors on its own, so each basis gets weight 1/m: its encoder
    rows (W, or U for a factored encoder) are multiplied by 1/m (ReLU is positively
    homogeneous, so this scales the basis's output by 1/m while D stays unit norm and
    g stays 1). The sum over bases is then exact at zero bias. With m = 1 no factor is
    applied and nothing changes.

    Factored encoder (``FactoredHeadNeurons``, pre = U (P x) + b): per head, let Pn be
    the native projection rows (head_dim x d_model) and M the head-space encoder (rows
    of U_ica for a key head, rows of A^T for a query head, restricted to the kept axes
    and scaled like the unfactored rows). With enc_rank == head_dim, P = Pn and
    U = [M; -M], which computes the same pre-activations as W = [M; -M] Pn. With
    enc_rank R < head_dim, V (head_dim x R) holds the top-R eigenvectors of the
    uncentred second moment E[v v^T] of that head's native vectors v = Pn x on the
    calibration tokens (its own queries for a query head, keys for a key head); then
    P = V^T Pn and U = [M V; -M V], i.e. the native vector is first projected onto its
    top-R subspace. Not exact at zero bias. With m bases, P is shared and each basis
    fills its own rows of U.

    If ``rate`` is given, each bias is then set so the neuron fires on that fraction of
    the calibration tokens (this is where exactness ends and training begins).
    ``x_calib`` is (n_tokens, d_model): inputs to the attention block.

    Returns {"n_bases": m, "basis_similarity": per basis b >= 1, the per-key-head median
    largest |cosine| of the fit before any fallback, "rotated_fallback": per basis b >= 1,
    the key heads that fell back to a rotation}.
    """
    from sklearn.decomposition import FastICA
    import warnings

    hd, group = kn.head_dim, qn.n_heads // kn.n_heads
    N = kn.n_neurons
    assert qn.n_neurons == N, "query and key modules need the same number of neurons per head"
    assert N % 2 == 0 and 0 < N, "split-sign init needs an even n_neurons"
    assert N <= 2 * hd or N % (2 * hd) == 0, "n_neurons above 2 * head_dim must be a multiple of 2 * head_dim"
    n_bases = max(1, N // (2 * hd))
    m = min(N // 2, hd)  # axes per basis
    x64 = x_calib.cpu().double()
    q_weight, k_weight = q_weight.cpu().double(), k_weight.cpu().double()
    info = {"n_bases": n_bases, "basis_similarity": {}, "rotated_fallback": {}}

    def subspace(mod: HeadNeurons, Pn: torch.Tensor) -> torch.Tensor | None:
        """Top-R eigenvectors (hd x R) of the head's uncentred second moment, or None for no projection."""
        R = getattr(mod, "enc_rank", None)
        if R is None or R == hd:
            return None
        v = x64 @ Pn.T
        evals, evecs = torch.linalg.eigh(v.T @ v / len(v))
        return evecs[:, evals.argsort(descending=True)[:R]]

    def write(mod: HeadNeurons, h: int, M: torch.Tensor, dec: torch.Tensor, Pn: torch.Tensor,
              basis: int = 0) -> None:
        # M: (m, hd) rows read one axis of the head space; dec: (m, hd) rows are write directions;
        # Pn: (hd, d_model) the head's native projection rows; basis b fills neurons [2*m*b, 2*m*(b+1))
        rows = slice(2 * m * basis, 2 * m * (basis + 1))
        norm = dec.norm(dim=-1, keepdim=True)
        dec = dec / norm
        if isinstance(mod, FactoredHeadNeurons):
            V = subspace(mod, Pn)
            if V is None:
                mod.P[h].copy_(Pn.to(mod.P))
            else:
                mod.P[h].copy_((V.T @ Pn).to(mod.P))
                M = M @ V
            M = M * norm
            if n_bases > 1:
                M = M / n_bases
            mod.U[h, rows].copy_(torch.cat([M, -M]).to(mod.U))
        else:
            enc = (M @ Pn) * norm
            if n_bases > 1:
                enc = enc / n_bases
            mod.W[h, rows].copy_(torch.cat([enc, -enc]).to(mod.W))
        mod.D[h, rows].copy_(torch.cat([dec, -dec]).to(mod.D))
        mod.g[h].fill_(1.0)
        mod.b[h, rows].zero_()

    def fit(keys: np.ndarray, fun: str, random_state: int) -> torch.Tensor:
        ica = FastICA(n_components=hd, whiten="unit-variance", random_state=random_state, max_iter=max_iter,
                      tol=1e-3, **({} if fun == "logcosh" else {"fun": fun}))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ica.fit(keys)
        return torch.from_numpy(np.asarray(ica.components_, dtype=np.float64))

    for j in range(kn.n_heads):
        Pk = k_weight[j * hd:(j + 1) * hd]
        keys = (x64 @ Pk.T).numpy()
        U = fit(keys, "logcosh", seed + j)
        A = torch.linalg.inv(U)
        if m < hd:
            u = torch.from_numpy(keys) @ U.T
            score = A.pow(2).sum(0) * u.var(0)
            keep = torch.from_numpy(np.sort(np.argsort(-score.numpy(), kind="stable")[:m]))
        else:
            keep = torch.arange(hd)
        bases = [(U, A)]
        if n_bases > 1:
            kc = torch.from_numpy(keys)
            evals, evecs = torch.linalg.eigh(torch.cov(kc.T))
            sqrt_cov = evecs @ torch.diag(evals.clamp_min(0).sqrt()) @ evecs.T
            white = lambda Ub: F.normalize(Ub @ sqrt_cov, dim=-1)  # rows: axes in whitened space
        for b in range(1, n_bases):
            rs = seed + 1000 * b + j
            Ub = fit(keys, ("exp", "cube", "logcosh")[(b - 1) % 3], rs)
            earlier = torch.cat([white(Ue) for Ue, _ in bases])
            sim = (white(Ub) @ earlier.T).abs().max(-1).values.median().item()
            info["basis_similarity"].setdefault(b, []).append(sim)
            if sim > same_basis_cos or not torch.isfinite(Ub).all():
                gen = torch.Generator().manual_seed(rs)
                Q, R = torch.linalg.qr(torch.randn(hd, hd, generator=gen, dtype=torch.float64))
                Q = Q * torch.sign(torch.diagonal(R))[None]
                Ub = Q @ U
                info["rotated_fallback"].setdefault(b, []).append(j)
            bases.append((Ub, torch.linalg.inv(Ub)))
        for b, (Ub, Ab) in enumerate(bases):
            write(kn, j, Ub[keep], Ab.T[keep], Pk, b)
            for i in range(j * group, (j + 1) * group):
                Pq = q_weight[i * hd:(i + 1) * hd]
                write(qn, i, Ab.T[keep], Ub[keep], Pq, b)

    if rate is not None:
        xc = x_calib.to(qn.b)
        for mod in (qn, kn):
            pre = torch.cat([mod.pre(c) for c in xc.split(4096)])
            thr = torch.quantile(pre.float().cpu(), 1.0 - rate, dim=0)
            mod.b.copy_((-thr).to(mod.b))
    return info


def n_params(*mods: nn.Module) -> int:
    return sum(p.numel() for m in mods for p in m.parameters())
