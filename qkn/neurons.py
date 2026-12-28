"""Sparse ReLU neurons that stand in for an attention layer's query or key projection.

A bias-free ``nn.Linear(d_model, n_heads * head_dim)`` is replaced by, per head,

    z = ReLU(W x + b)            # n_neurons activations
    out = sum_a z_a * (g * D_a)  # D_a unit-norm write direction, g a per-head gain

By default there is no decoder bias, and there is never a linear skip path, so every query
or key vector is a sum of the write directions of the neurons that fired.

Three optional training features, all off by default:

pin    each neuron's ``W x`` is standardised (mean 0, variance 1 over tokens) before its bias.
       ``HeadNeurons.folded`` turns the result into plain neurons, and that is what gets saved.
jump   the activation is ``z = ReLU(u) * [u > theta]`` with ``u`` the pre-bias value and ``theta = -b``,
       so a neuron that is on passes all of ``u`` instead of ``u - theta``.
out_bias  a trained constant vector ``c`` per head is added: ``out = sum_a z_a * (g * D_a) + c``. The gain does
       not scale it. With it on, a query or key vector is no longer a sum over neurons alone.
enc_hidden  H: one hidden layer per side, shared by its heads, gives every neuron a second read:
       ``u = W x + W2 gelu(V x + v0)``, with ``W2`` (n_heads, n_neurons, H) starting at zero. A neuron's input
       side is then no longer one linear read; its output side is unchanged. Full encoder and ReLU only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PIN_EPS, PIN_MOMENTUM = 1e-5, 0.05
# Default width of the window around the threshold in which a token gives the threshold a gradient, in units
# of each neuron's own spread (standard deviation of u over the calibration tokens). Chosen by argument, not
# tuned: for a Gaussian u at a 7% firing rate a window of 0.1 holds 1.3% of tokens, about 110 of an 8 x 1,024
# batch, while the firing rate changes by only 0.7 points either way across it.
JUMP_EPS = 0.1


class JumpReLU(torch.autograd.Function):
    """z = ReLU(u) * H(u - theta), with the threshold pseudo-gradient of JumpReLU SAEs (Rajamanoharan et al. 2024):

        dz/du = 1 where the neuron is on, dz/dtheta = -(theta / eps) * [|u - theta| < eps / 2]

    theta / eps is the jump's height over the window's width. Below zero the ReLU leaves no jump, so a
    negative theta gets no gradient (the formula alone would give it one of the wrong sign).
    u: (..., heads, neurons); theta, eps: (heads, neurons).
    """

    @staticmethod
    def forward(ctx, u, theta, eps):
        gap = u - theta
        on = (gap > 0) & (u > 0)
        ctx.save_for_backward(on, gap.abs() < eps / 2, theta, eps)
        return torch.where(on, u, torch.zeros_like(u))

    @staticmethod
    def backward(ctx, grad):
        on, near, theta, eps = ctx.saved_tensors
        return grad * on, (grad * near).sum_to_size(theta.shape) * -(F.relu(theta) / eps), None


class HeadNeurons(nn.Module):
    """Unfactored neurons: each head has its own full encoder ``W`` (n_neurons x d_model).
    ``FactoredHeadNeurons`` is the low-rank variant; ``make_neurons`` picks between them."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, n_neurons: int,
                 gain_min: float = 0.8, gain_max: float = 2.5, enc_rank: int | None = None,
                 freeze_proj: bool = False, pin: bool = False, act: str = "relu", jump_eps: float | None = None,
                 out_bias: bool = False, enc_hidden: int | None = None):
        super().__init__()
        if act not in ("relu", "jump"):
            raise ValueError(f"act must be relu or jump, got {act}")
        if enc_hidden is not None and (enc_rank is not None or act == "jump" or not enc_hidden > 0):
            raise ValueError(f"enc_hidden must be positive and needs the full encoder and act relu, got enc_hidden "
                             f"{enc_hidden}, enc_rank {enc_rank}, act {act}")
        if jump_eps is not None and not jump_eps > 0:
            raise ValueError(f"jump_eps must be positive, got {jump_eps}")
        self.d_model, self.n_heads, self.head_dim, self.n_neurons = d_model, n_heads, head_dim, n_neurons
        self.gain_min, self.gain_max = gain_min, gain_max
        self.enc_rank, self.freeze_proj = enc_rank, freeze_proj
        self._make_encoder()
        self.b = nn.Parameter(torch.zeros(n_heads, n_neurons))
        self.D = nn.Parameter(torch.randn(n_heads, n_neurons, head_dim))
        self.g = nn.Parameter(torch.ones(n_heads, head_dim))
        self.out_bias = out_bias
        if out_bias:
            self.c = nn.Parameter(torch.zeros(n_heads, head_dim))
        self.last_pre: torch.Tensor | None = None  # (..., n_heads, n_neurons), kept for the rate penalty
        self.pin, self.act = pin, act
        if pin:  # running statistics of W x, used in eval mode
            self.register_buffer("pin_mean", torch.zeros(n_heads, n_neurons))
            self.register_buffer("pin_var", torch.ones(n_heads, n_neurons))
        if act == "jump":
            self.jump_eps = JUMP_EPS if jump_eps is None else jump_eps  # in spreads of u; jump_width is in units of u
            self.register_buffer("jump_width", torch.full((n_heads, n_neurons), float(self.jump_eps)))
            # u = W x + u_shift. Zero, except in a folded pinned module: there u has its mean taken off, which the
            # bias cannot absorb because a jump neuron outputs u itself.
            self.register_buffer("u_shift", torch.zeros(n_heads, n_neurons))
        self.enc_hidden = enc_hidden
        if enc_hidden is not None:  # drawn last, so every other tensor starts as it would without the option
            self.V = nn.Parameter(torch.randn(enc_hidden, d_model) / d_model ** 0.5)
            self.v0 = nn.Parameter(torch.zeros(enc_hidden))
            self.W2 = nn.Parameter(torch.zeros(n_heads, n_neurons, enc_hidden))

    encoder_name = "W"  # the parameter whose rows are the neurons' read weights

    def _make_encoder(self) -> None:
        if self.freeze_proj:
            raise ValueError("freeze_proj needs a factored encoder (enc_rank)")
        self.W = nn.Parameter(torch.randn(self.n_heads, self.n_neurons, self.d_model) / self.d_model ** 0.5)

    def encoder_params(self) -> list[nn.Parameter]:
        """Encoder parameters that are trained (with enc_hidden also V, W2 and the hidden bias v0)."""
        return [self.W] + ([self.V, self.W2, self.v0] if self.enc_hidden is not None else [])

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """The shared hidden layer gelu(V x + v0), (..., enc_hidden)."""
        return F.gelu(F.linear(x.to(self.V.dtype), self.V, self.v0))

    @torch.no_grad()
    def scale_hidden(self, x: torch.Tensor) -> None:
        """Rescale V's rows so that each hidden unit's pre-activation V x has standard deviation 1 on the
        calibration tokens x (n_tokens, d_model). Changes no output while W2 is zero."""
        if self.enc_hidden is None:
            raise ValueError("scale_hidden needs a module made with enc_hidden")
        s1 = torch.zeros(self.enc_hidden, dtype=torch.float64)  # on the CPU: MPS has no float64
        s2 = torch.zeros_like(s1)
        for chunk in x.split(4096):
            a = F.linear(chunk.to(self.V), self.V).cpu().double()
            s1 += a.sum(0); s2 += a.pow(2).sum(0)
        var = (s2 / len(x) - (s1 / len(x)).pow(2)).clamp_min(0)
        self.V.mul_((1 / var.sqrt().clamp_min(1e-6)).to(self.V)[:, None])

    def _linear(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        """W x, or W x + b."""
        # neurons stay in their own dtype (float32) even if the frozen model runs in half precision
        w = self.W.reshape(self.n_heads * self.n_neurons, self.d_model)
        b = None if b is None else b.reshape(-1)
        if self.enc_hidden is not None:  # plus W2 gelu(V x + v0)
            x = x.to(w.dtype)
            u = F.linear(x, w) + F.linear(self.hidden(x), self.W2.reshape(-1, self.enc_hidden))
            return (u if b is None else u + b).unflatten(-1, (self.n_heads, self.n_neurons))
        return F.linear(x.to(w.dtype), w, b).unflatten(-1, (self.n_heads, self.n_neurons))

    def signal(self, x: torch.Tensor) -> torch.Tensor:
        """The pre-bias value u: W x, standardised per neuron when pinning is on.

        In training mode a pinned module uses this batch's statistics over every token except position 0 of each
        sequence (an outlier), lets gradients through them, and updates the running ones. Eval mode uses those.
        """
        u = self._linear(x)
        if self.pin:
            mean, var = self.pin_mean, self.pin_var
            if self.training:
                if u.dim() != 4 or u.shape[1] < 2:
                    raise ValueError("pinned neurons in training mode need (batch, sequence, d_model) inputs, so that "
                                     "position 0 can be left out; call .eval() to use the running statistics")
                rest = u[:, 1:]
                mean, var = rest.mean((0, 1)), rest.var((0, 1), unbiased=False)
                with torch.no_grad():
                    self.pin_mean.lerp_(mean, PIN_MOMENTUM)
                    self.pin_var.lerp_(var, PIN_MOMENTUM)
            return (u - mean) / (var + PIN_EPS).sqrt()
        return u + self.u_shift if self.act == "jump" else u

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        """u + b: the neuron fires where this is positive."""
        if self.pin or self.act == "jump":
            return self.signal(x) + self.b
        return self._linear(x, self.b)

    def activate(self, pre: torch.Tensor) -> torch.Tensor:
        """Activations z from a ``pre()`` or ``last_pre`` value, for analysis (gives a jump threshold no gradient)."""
        z = F.relu(pre)
        return z if self.act == "relu" else torch.where(pre > 0, F.relu(pre - self.b), z)

    def directions(self) -> torch.Tensor:
        """Write directions d_a = g * D_a, shape (n_heads, n_neurons, head_dim)."""
        g = self.g.clamp(self.gain_min, self.gain_max)
        return F.normalize(self.D, dim=-1) * g[:, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act == "jump":
            u = self.signal(x)
            pre, z = u + self.b, JumpReLU.apply(u, -self.b, self.jump_width)
        else:
            pre = self.pre(x)
            z = F.relu(pre)
        self.last_pre = pre
        out = torch.einsum("...hn,hnk->...hk", z, self.directions())
        if self.out_bias:
            out = out + self.c
        return out.flatten(-2).to(x.dtype)

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor, rate: float) -> None:
        """Set each bias so the neuron fires on ``rate`` of the calibration tokens x (n_tokens, d_model). A pinned
        module's running statistics, and a jump module's window widths, are set from the same tokens first.
        x should hold no document-first tokens (train.py skips the first 16 positions)."""
        def over_tokens(f):  # on the CPU, because the result is large
            return torch.cat([f(c.to(self.b)).cpu() for c in x.split(4096)])

        was_training = self.training
        self.eval()
        self.b.zero_()
        if self.pin:
            u = over_tokens(self._linear)
            self.pin_mean.copy_(u.mean(0))
            self.pin_var.copy_(u.var(0, unbiased=False))
            del u
        u = over_tokens(self.pre)
        if self.act == "jump":
            self.jump_width.copy_(self.jump_eps * u.std(0, unbiased=False).clamp_min(1e-6))
        self.b.copy_((-torch.quantile(u.float(), 1.0 - rate, dim=0)).to(self.b))
        self.train(was_training)

    @torch.no_grad()
    def set_offset(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        """Set the output offset c to the per-head mean, over the calibration tokens x (n_tokens, d_model), of the
        native vector minus this module's own eval-mode output without c. weight: the native projection rows of
        this side, (n_heads * head_dim, d_model). Call it after ``calibrate``: the output depends on the biases."""
        if not self.out_bias:
            raise ValueError("set_offset needs a module made with out_bias=True")
        was_training, last_pre = self.training, self.last_pre
        self.eval()
        self.c.zero_()
        weight = weight.to(self.b)
        total = torch.zeros(self.n_heads * self.head_dim, dtype=torch.float64)  # on the CPU: MPS has no float64
        for chunk in x.split(4096):
            chunk = chunk.to(self.b)
            total += (F.linear(chunk, weight) - self(chunk)).mean(0).cpu().double() * len(chunk)
        self.c.copy_((total / len(x)).to(self.c.dtype).view_as(self.c))
        self.last_pre = last_pre
        self.train(was_training)

    @torch.no_grad()
    def folded(self) -> "HeadNeurons":
        """The same eval-mode function without pinning: a new plain module, or this one if it is not pinned.

        W <- W / std (and W2 <- W2 / std), and b <- b - mean / std. With the jump activation the threshold stays as it is and
        -mean / std goes into ``u_shift`` instead."""
        if not self.pin:
            return self
        with torch.device("meta"):  # no random numbers drawn
            new = type(self)(self.d_model, self.n_heads, self.head_dim, self.n_neurons, self.gain_min, self.gain_max,
                             self.enc_rank, self.freeze_proj, act=self.act, jump_eps=getattr(self, "jump_eps", None),
                             out_bias=self.out_bias, enc_hidden=self.enc_hidden)
        new = new.to(self.b.dtype).to_empty(device=self.b.device)
        std = (self.pin_var + PIN_EPS).sqrt()
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("pin_")}
        state[self.encoder_name] = state[self.encoder_name] / std[..., None]
        if self.enc_hidden is not None:
            state["W2"] = state["W2"] / std[..., None]
        offset = "u_shift" if self.act == "jump" else "b"
        state[offset] = state[offset] - self.pin_mean / std
        new.load_state_dict(state)
        return new.train(self.training)


class FactoredHeadNeurons(HeadNeurons):
    """Neurons with a low-rank encoder: ``pre = U (P x) + b`` per head.

    ``P`` (n_heads, enc_rank, d_model) projects the residual stream to a small per-head
    space and ``U`` (n_heads, n_neurons, enc_rank) reads the neurons from it. With
    ``freeze_proj`` the projection ``P`` keeps its initial value (it is still stored and
    counted). ``W`` is available read-only as the effective encoder ``U @ P``.
    """

    encoder_name = "U"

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

    def _linear(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        R = self.enc_rank
        p = F.linear(x.to(self.P.dtype), self.P.reshape(self.n_heads * R, self.d_model)).unflatten(-1, (self.n_heads, R))
        u = torch.einsum("...hr,hnr->...hn", p, self.U)
        return u if b is None else u + b


def make_neurons(d_model: int, n_heads: int, head_dim: int, n_neurons: int, enc_rank: int | None = None,
                 freeze_proj: bool = False, pin: bool = False, act: str = "relu",
                 jump_eps: float | None = None, out_bias: bool = False, enc_hidden: int | None = None) -> HeadNeurons:
    """HeadNeurons, or FactoredHeadNeurons when ``enc_rank`` is given."""
    extra = dict(pin=pin, act=act, jump_eps=jump_eps, out_bias=out_bias)
    if enc_hidden is not None:  # only the full encoder has it; a factored one is refused by the constructor
        extra["enc_hidden"] = enc_hidden
    if enc_rank is None:
        if freeze_proj:
            raise ValueError("freeze_proj needs a factored encoder (enc_rank)")
        return HeadNeurons(d_model, n_heads, head_dim, n_neurons, **extra)
    return FactoredHeadNeurons(d_model, n_heads, head_dim, n_neurons, enc_rank=enc_rank, freeze_proj=freeze_proj,
                               **extra)


def refuse_offset(ckpt: dict, script: str) -> None:
    """Stop a script that writes the output as a sum over neurons alone if a checkpoint has an output offset."""
    if any("c" in ckpt[side] for side in ("qn", "kn")):
        raise SystemExit(f"{script} does not support checkpoints with an output offset (train.py --out-bias)")


def refuse_hidden(ckpt: dict, script: str) -> None:
    """Stop a script that reads a neuron's input as ``W x`` alone if a checkpoint has a hidden encoder layer."""
    if any("W2" in ckpt[side] for side in ("qn", "kn")):
        raise SystemExit(f"{script} does not support checkpoints with a hidden encoder layer (train.py --enc-hidden)")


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
    the calibration tokens (this is where exactness ends and training begins); see
    ``HeadNeurons.calibrate``, which also fills a pinned module's running statistics.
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
        for mod in (qn, kn):
            mod.calibrate(x_calib, rate)
    return info


def n_params(*mods: nn.Module) -> int:
    return sum(p.numel() for m in mods for p in m.parameters())


# --cap-mode control: the controller's default gain, the share of the estimated bias error corrected per step.
# Chosen from a toy check (tests/test_cap_control.py): a neuron started at half or twice the cap comes within a tenth
# of it in under 200 steps without overshoot, while batch noise in the bias is averaged over about 1 / gain steps.
CAP_GAIN = 0.02


class CapController:
    """Hold each neuron of one module at the firing-rate cap on average, by moving its bias after every step:

        b <- b - gain * (rate_batch - cap) / s

    rate_batch is the share of the batch's tokens (position 0 of each sequence left out, as pinning does) on which the
    neuron fired, read from ``last_pre``, the pre-activation the forward pass used. s turns a rate error into bias
    units: the slope of the firing rate in the bias at the cap, phi(Phi^-1(cap)) / spread, for a Gaussian pre-bias
    signal u of that spread. With gain 1 this is one Newton step on the batch's rate.

    Pinned neurons are standardised, so their spread is 1, s is fixed and the rule above is all there is. For unpinned
    ones the bias is kept in units of the neuron's running spread, measured from the running mean of u (both are
    averages over batches, momentum PIN_MOMENTUM, of each neuron's own values over the batch's tokens): the rule acts
    on beta = (b + mean) / spread, and b follows the running mean and spread as they move. Without that, the encoder
    can raise a neuron's firing by moving u's mean faster than an integral step at a low gain takes it back, and the
    rate then sits above the cap for as long as the encoder keeps moving (tests/test_cap_control.py).

    The controller holds no checkpoint state: the controlled bias is just the bias. The jump activation is refused,
    because a jump neuron with a negative threshold fires wherever u > 0 whatever its bias.
    """

    def __init__(self, mod: HeadNeurons, cap: float, gain: float = CAP_GAIN):
        from statistics import NormalDist
        if mod.act != "relu":
            raise ValueError("--cap-mode control does not support --act jump")
        if not 0 < cap < 1 or not gain > 0:
            raise ValueError(f"need 0 < cap < 1 and gain > 0, got cap {cap}, gain {gain}")
        self.mod, self.cap, self.gain = mod, cap, gain
        self.slope = NormalDist().pdf(NormalDist().inv_cdf(cap))  # d rate / d b for a unit-spread Gaussian signal
        self.spread: torch.Tensor | None = None  # unpinned only: running spread and mean of u
        self.mean: torch.Tensor | None = None

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        """Move the biases from the last forward pass's firing; returns that batch's rate (n_heads, n_neurons)."""
        pre = self.mod.last_pre.detach()
        tokens = (pre[:, 1:] if pre.dim() == 4 else pre).reshape(-1, *pre.shape[-2:])
        rate = (tokens > 0).float().mean(0)
        b = self.mod.b
        if self.mod.pin:
            b.sub_((self.gain * (rate - self.cap) / self.slope).to(b.dtype))
            return rate
        sd, mean = tokens.float().std(0, unbiased=False), tokens.float().mean(0) - b  # spread and mean of u
        if self.spread is None:
            self.spread, self.mean = sd, mean
        beta = (b + self.mean) / self.spread.clamp_min(1e-6)  # the bias in units of spread, from the mean of u
        self.spread.lerp_(sd, PIN_MOMENTUM); self.mean.lerp_(mean, PIN_MOMENTUM)
        beta = beta - self.gain * (rate - self.cap) / self.slope
        b.copy_((beta * self.spread.clamp_min(1e-6) - self.mean).to(b.dtype))
        return rate
