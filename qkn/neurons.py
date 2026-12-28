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

A fourth, ``experts=E``, splits each head's neurons into E equal blocks and lets only one block act on a token: the
one with the largest logit of a trained router ``R x + r0`` (the idea of Switch sparse autoencoders).

A fifth, ``lateral``, makes the neurons fire in two passes over the same read ``u`` (one step of learned iterative
sparse coding, LISTA): ``z1 = ReLU(std1(u) + b)``, then ``pre = std2(u + S z1) + b`` and ``z = ReLU(pre)``, with a
trained (n_heads, n_neurons, n_neurons) matrix ``S`` that starts at zero: neuron b's first-pass activity adds
``S[h, a, b] z1_b`` to neuron a's read. ``std1`` and ``std2`` are the standardising of ``pin`` (each with its own
statistics), the identity without it. Only the second pass is the layer's output and its ``last_pre``.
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
# With experts and pinning, a block that a training batch sends fewer tokens than this is standardised with the
# running statistics instead of the batch's: a variance over a handful of tokens can be near zero.
EXPERT_MIN_TOKENS = 16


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
                 out_bias: bool = False, enc_hidden: int | None = None, experts: int | None = None,
                 lateral: bool = False):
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
        self.experts = experts
        self.last_route: torch.Tensor | None = None  # (..., n_heads, experts), one-hot, kept for the balance term
        if experts is not None:
            if experts < 2 or n_neurons % experts:
                raise ValueError(f"experts must be at least 2 and divide the {n_neurons} neurons per head, got {experts}")
            if enc_rank is not None or act != "relu":
                raise ValueError("experts works with the full encoder and the relu activation only")
            if enc_hidden is not None:
                raise ValueError("experts does not combine with enc_hidden (calibration reads W x alone)")
            self.R = nn.Parameter(torch.zeros(n_heads, experts, d_model))  # set by init_router
            self.r0 = nn.Parameter(torch.zeros(n_heads, experts))
        self.lateral = lateral
        if lateral:  # zeros and ones only: no random numbers drawn, so the rest starts as it would without the option
            if enc_rank is not None or act != "relu" or experts is not None:
                raise ValueError("lateral works with the full encoder and the relu activation only, not with enc_rank, "
                                 "act jump or experts")
            self.S = nn.Parameter(torch.zeros(n_heads, n_neurons, n_neurons))
            # the first pass's read is lat_scale * u + lat_shift (+ b): the identity, except in a folded pinned module,
            # where the two passes' different statistics cannot both go into W and b
            self.register_buffer("lat_scale", torch.ones(n_heads, n_neurons))
            self.register_buffer("lat_shift", torch.zeros(n_heads, n_neurons))
            if pin:  # running statistics of the first pass's u; pin_mean and pin_var are the second pass's
                self.register_buffer("pin1_mean", torch.zeros(n_heads, n_neurons))
                self.register_buffer("pin1_var", torch.ones(n_heads, n_neurons))

    encoder_name = "W"  # the parameter whose rows are the neurons' read weights

    def _make_encoder(self) -> None:
        if self.freeze_proj:
            raise ValueError("freeze_proj needs a factored encoder (enc_rank)")
        self.W = nn.Parameter(torch.randn(self.n_heads, self.n_neurons, self.d_model) / self.d_model ** 0.5)

    def encoder_params(self) -> list[nn.Parameter]:
        """Encoder parameters that are trained (with enc_hidden also V, W2 and the hidden bias v0; with lateral S)."""
        return [self.W] + ([self.V, self.W2, self.v0] if self.enc_hidden is not None else []) + (
            [self.S] if getattr(self, "lateral", False) else [])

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

    def router_params(self) -> list[nn.Parameter]:
        return [] if self.experts is None else [self.R, self.r0]

    def route(self, x: torch.Tensor) -> torch.Tensor:
        """One-hot choice of block per token and head, (..., n_heads, experts): the largest logit of R x + r0. Its
        gradient is that of the softmax of the logits (straight-through)."""
        logits = F.linear(x.to(self.R.dtype), self.R.flatten(0, 1), self.r0.flatten())
        soft = logits.unflatten(-1, (self.n_heads, self.experts)).softmax(-1)
        hard = torch.zeros_like(soft).scatter_(-1, soft.argmax(-1, keepdim=True), 1.0)
        return hard + (soft - soft.detach())

    def _per_block(self, a: torch.Tensor, route: torch.Tensor) -> torch.Tensor:
        """a (..., n_heads, n_neurons) times the routing weight of each neuron's block."""
        return (a.unflatten(-1, (self.experts, -1)) * route[..., None]).flatten(-2)

    def _routed_stats(self, u: torch.Tensor, route: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and variance of each neuron's u over this batch's tokens that go to its block (position 0 left out),
        and an update of the running ones. A block with under EXPERT_MIN_TOKENS tokens keeps its running ones."""
        w = route.detach()[:, 1:]
        n = w.sum((0, 1))[..., None]                                                 # (n_heads, experts, 1)
        enough = (n >= EXPERT_MIN_TOKENS).expand(-1, -1, self.n_neurons // self.experts).flatten(1)
        avg = lambda a: (self._per_block(a, w).sum((0, 1)).unflatten(-1, (self.experts, -1)) / n.clamp_min(1)).flatten(1)  # noqa: E731
        rest = u[:, 1:]
        mean = torch.where(enough, avg(rest), self.pin_mean)
        var = torch.where(enough, avg((rest - mean).square()), self.pin_var)
        with torch.no_grad():  # a block kept on its running statistics moves by nothing
            self.pin_mean.lerp_(mean, PIN_MOMENTUM)
            self.pin_var.lerp_(var, PIN_MOMENTUM)
        return mean, var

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

    def signal(self, x: torch.Tensor, route: torch.Tensor | None = None) -> torch.Tensor:
        """The pre-bias value u: W x, standardised per neuron when pinning is on.

        In training mode a pinned module uses this batch's statistics over every token except position 0 of each
        sequence (an outlier), lets gradients through them, and updates the running ones. Eval mode uses those.
        With experts the statistics are over the tokens routed to the neuron's block (``route``: x's routing, if known).
        """
        if getattr(self, "lateral", False):
            return self._lateral_signal(x)
        u = self._linear(x)
        if self.pin:
            mean, var = self.pin_mean, self.pin_var
            if self.training:
                if u.dim() != 4 or u.shape[1] < 2:
                    raise ValueError("pinned neurons in training mode need (batch, sequence, d_model) inputs, so that "
                                     "position 0 can be left out; call .eval() to use the running statistics")
                if self.experts:
                    # the running statistics are updated in place, so the ones in use are taken as a copy
                    mean, var = self._routed_stats(u, self.route(x) if route is None else route)
                    return (u - mean) / (var + PIN_EPS).sqrt()
                rest = u[:, 1:]
                mean, var = rest.mean((0, 1)), rest.var((0, 1), unbiased=False)
                with torch.no_grad():
                    self.pin_mean.lerp_(mean, PIN_MOMENTUM)
                    self.pin_var.lerp_(var, PIN_MOMENTUM)
            return (u - mean) / (var + PIN_EPS).sqrt()
        return u + self.u_shift if self.act == "jump" else u

    def _standardise(self, u: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        """(u - mean) / sqrt(var + eps) with the running statistics (mean, var) in eval mode; in training mode with
        this batch's (position 0 left out, gradients through them), which also update the running ones in place."""
        if self.training:
            if u.dim() != 4 or u.shape[1] < 2:
                raise ValueError("pinned neurons in training mode need (batch, sequence, d_model) inputs, so that "
                                 "position 0 can be left out; call .eval() to use the running statistics")
            rest = u[:, 1:]
            batch_mean, batch_var = rest.mean((0, 1)), rest.var((0, 1), unbiased=False)
            with torch.no_grad():
                mean.lerp_(batch_mean, PIN_MOMENTUM)
                var.lerp_(batch_var, PIN_MOMENTUM)
            mean, var = batch_mean, batch_var
        return (u - mean) / (var + PIN_EPS).sqrt()

    def _first_pass(self, u: torch.Tensor) -> torch.Tensor:
        """z1 = ReLU(std1(u) + b): each neuron's first guess (lateral only), from the read u = ``_linear(x)``."""
        if self.pin:
            u = self._standardise(u, self.pin1_mean, self.pin1_var)
        return F.relu(u * self.lat_scale + self.lat_shift + self.b)

    def _second_read(self, u: torch.Tensor) -> torch.Tensor:
        """u + S z1, the second pass's read before its standardising (lateral only)."""
        return u + torch.einsum("...hm,hnm->...hn", self._first_pass(u), self.S)

    def _lateral_signal(self, x: torch.Tensor) -> torch.Tensor:
        """std2(u + S z1): the pre-bias value of the second pass, the one that decides the output."""
        v = self._second_read(self._linear(x))
        return self._standardise(v, self.pin_mean, self.pin_var) if self.pin else v

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        """u + b: the neuron fires where this is positive. With experts it is 0 where the token goes to another block."""
        if self.experts:
            route = self.route(x)
            return self._per_block(self.signal(x, route) + self.b, route.detach())
        if self.pin or self.act == "jump" or getattr(self, "lateral", False):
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
        elif self.experts:
            self.last_route = route = self.route(x)
            pre = self.signal(x, route) + self.b
            # the straight-through weight also tells the router what the blocks it did not pick would have written
            z, pre = self._per_block(F.relu(pre), route), self._per_block(pre, route.detach())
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
        x should hold no document-first tokens (train.py skips the first 16 positions).
        With experts, a neuron's statistics and bias come from the tokens routed to its block; ``rate`` stays its
        share of ALL tokens, so it fires on about experts x rate of its block's tokens (at most on all of them)."""
        if self.experts:
            return self._calibrate_experts(x, rate)
        if getattr(self, "lateral", False):
            return self._calibrate_lateral(x, rate)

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
    def _calibrate_lateral(self, x: torch.Tensor, rate: float, max_rounds: int = 50, tol: float = 1e-3) -> None:
        """calibrate() with two passes. The first pass's statistics come from u alone; the second pass's read
        u + S z1 depends on the bias through z1, so the bias and the second pass's statistics are found together by
        a fixed-point loop: set the statistics from the read under the current bias, measure every neuron's final
        firing rate, and move each bias towards the quantile of the final standardised read. Each neuron has its own
        step, starting at the whole way: it grows by half while the neuron's rate error keeps its sign (a strong S
        makes plain steps converge slowly) and halves when the sign flips (or they swing). The loop stops when the
        largest rate error is at most ``tol``, or after ``max_rounds``; the bias with the smallest largest error is
        kept, and the statistics are set again for it if needed. With S = 0 the read does not depend on the bias and
        the second round stops. On toy modules with a large random S this ends within a few tokens of the rate."""
        def over_tokens(f):  # on the CPU, because the result is large
            return torch.cat([f(c.to(self.b)).cpu() for c in x.split(4096)])

        def final_read() -> torch.Tensor:  # std2(u + S z1) under the current bias; sets the second pass's statistics
            v = over_tokens(lambda c: self._second_read(self._linear(c)))
            if not self.pin:
                return v
            self.pin_mean.copy_(v.mean(0))
            self.pin_var.copy_(v.var(0, unbiased=False))
            return (v - self.pin_mean.cpu()) / (self.pin_var.cpu() + PIN_EPS).sqrt()

        was_training = self.training
        self.eval()
        self.b.zero_()
        if self.pin:
            u = over_tokens(self._linear)
            self.pin1_mean.copy_(u.mean(0))
            self.pin1_var.copy_(u.var(0, unbiased=False))
            del u
        best, best_b = float("inf"), self.b.clone()
        step, last = torch.ones_like(self.b), torch.zeros_like(self.b)
        for i in range(max_rounds):
            v = final_read()
            e = ((v + self.b.cpu() > 0).float().mean(0) - rate).to(self.b)
            if e.abs().max().item() < best:
                best, best_b = e.abs().max().item(), self.b.clone()
            if best <= tol:
                break
            if i > 0:
                step = torch.where(e * last < 0, step * 0.5, torch.where(e * last > 0, (step * 1.5).clamp(max=4.0), step))
            last = e
            target = (-torch.quantile(v.float(), 1.0 - rate, dim=0)).to(self.b)
            self.b.add_(step * (target - self.b))
            del v
        if not torch.equal(self.b, best_b):
            self.b.copy_(best_b)
            final_read()
        self.train(was_training)

    @torch.no_grad()
    def _calibrate_experts(self, x: torch.Tensor, rate: float) -> None:
        block = torch.cat([self.route(c.to(self.b)).argmax(-1).cpu() for c in x.split(4096)])  # (n_tokens, n_heads)
        m = self.n_neurons // self.experts
        self.b.zero_()
        for h in range(self.n_heads):
            for e in range(self.experts):
                mine, rows = x[block[:, h] == e], slice(m * e, m * (e + 1))
                if len(mine) < 2:
                    continue  # nothing to go by: zero bias, and the starting statistics
                u = torch.cat([F.linear(c.to(self.b), self.W[h, rows]).cpu() for c in mine.split(4096)]).float()
                if self.pin:
                    mean, var = u.mean(0), u.var(0, unbiased=False)
                    self.pin_mean[h, rows], self.pin_var[h, rows] = mean.to(self.b), var.to(self.b)
                    u = (u - mean) / (var + PIN_EPS).sqrt()
                keep = max(0.0, 1.0 - rate * len(x) / len(mine))
                self.b[h, rows] = (-torch.quantile(u, keep, dim=0)).to(self.b)

    @torch.no_grad()
    def init_router(self, x: torch.Tensor, weight: torch.Tensor, seed: int = 0, max_fit: int = 20_000) -> None:
        """Start the router from k-means on each head's own native vectors v = (weight of the head) x.

        The logit of block e is v . c_e - |c_e|^2 / 2 for the centred v and centroid c_e, whose largest value is the
        nearest centroid, so R_e = c_e^T (weight of the head). Then only the offsets r0 are moved, until every block
        gets the same share of the tokens x (n_tokens, d_model). Last, the logits are scaled so that the winning one
        leads the runner-up by 1 on average, which leaves the choices alone and the softmax neither flat nor
        saturated. k-means is fitted on at most ``max_fit`` tokens, spread evenly over x."""
        from sklearn.cluster import KMeans

        E, x = self.experts, x.cpu().float()
        weight = weight.cpu().float().unflatten(0, (self.n_heads, self.head_dim))
        for h in range(self.n_heads):
            v = x @ weight[h].T
            mean = v.mean(0)
            v = v - mean
            fit = v[torch.linspace(0, len(v) - 1, min(len(v), max_fit)).long()]
            km = KMeans(E, n_init=3, random_state=seed + h).fit(fit.numpy())
            c = torch.from_numpy(km.cluster_centers_).float()
            logits = v @ c.T
            r = balanced_offsets(logits, -c.pow(2).sum(-1) / 2)
            top2 = (logits + r).topk(2, dim=-1).values
            scale = 1.0 / (top2[:, 0] - top2[:, 1]).mean().clamp_min(1e-12)
            self.R[h] = (scale * c @ weight[h]).to(self.R)
            self.r0[h] = (scale * (r - c @ mean)).to(self.r0)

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
        -mean / std goes into ``u_shift`` instead.

        With lateral, the second pass's statistics (mean2, std2) are folded as above, S <- S / std2 too (row by row),
        and the first pass, which reads the new W x = u / std2, gets lat_scale = std2 / std1 and
        lat_shift = mean2 / std2 - mean1 / std1, so that lat_scale * (W x) + lat_shift + b equals (u - mean1) / std1 plus
        the old b."""
        if not self.pin:
            return self
        with torch.device("meta"):  # no random numbers drawn
            new = type(self)(self.d_model, self.n_heads, self.head_dim, self.n_neurons, self.gain_min, self.gain_max,
                             self.enc_rank, self.freeze_proj, act=self.act, jump_eps=getattr(self, "jump_eps", None),
                             out_bias=self.out_bias, enc_hidden=self.enc_hidden, experts=self.experts,
                             lateral=getattr(self, "lateral", False))
        new = new.to(self.b.dtype).to_empty(device=self.b.device)
        std = (self.pin_var + PIN_EPS).sqrt()
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("pin_")}
        state[self.encoder_name] = state[self.encoder_name] / std[..., None]
        if self.enc_hidden is not None:
            state["W2"] = state["W2"] / std[..., None]
        offset = "u_shift" if self.act == "jump" else "b"
        state[offset] = state[offset] - self.pin_mean / std
        if getattr(self, "lateral", False):
            std1 = (self.pin1_var + PIN_EPS).sqrt()
            state["S"] = state["S"] / std[..., None]
            scale = state["lat_scale"] / std1  # the first pass read (u - mean1) / std1 * lat_scale + lat_shift
            state["lat_scale"] = scale * std
            state["lat_shift"] = state["lat_shift"] - self.pin1_mean * scale + self.pin_mean / std
            del state["pin1_mean"], state["pin1_var"]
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
                 jump_eps: float | None = None, out_bias: bool = False, enc_hidden: int | None = None,
                 experts: int | None = None, lateral: bool = False) -> HeadNeurons:
    """HeadNeurons, or FactoredHeadNeurons when ``enc_rank`` is given."""
    extra = dict(pin=pin, act=act, jump_eps=jump_eps, out_bias=out_bias)
    if lateral:  # only the full encoder has it; a factored one is refused by the constructor
        extra["lateral"] = lateral
    if enc_hidden is not None:  # only the full encoder has it; a factored one is refused by the constructor
        extra["enc_hidden"] = enc_hidden
    if experts is not None:
        extra["experts"] = experts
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


def refuse_experts(ckpt: dict, script: str) -> None:
    """Stop a script that works out firing from W and b alone if a checkpoint routes tokens to blocks of neurons."""
    if any("R" in ckpt[side] for side in ("qn", "kn")):
        raise SystemExit(f"{script} does not support checkpoints with routed blocks of neurons (train.py --experts)")


def refuse_lateral(ckpt: dict, script: str) -> None:
    """Stop a script that works out firing from W and b alone if a checkpoint's neurons fire in two passes."""
    if any("S" in ckpt[side] for side in ("qn", "kn")):
        raise SystemExit(f"{script} does not support checkpoints whose neurons fire in two passes (train.py --lateral)")


def balanced_offsets(logits: torch.Tensor, r: torch.Tensor, tol: float = 0.002, sweeps: int = 200) -> torch.Tensor:
    """Offsets r, started from the ones given, for which the largest of ``logits + r`` (n_tokens, E) falls on every
    column equally often, to within ``tol`` of all tokens. Each sweep sets one offset at a time so that its column
    wins exactly 1/E of the tokens against the others as they stand."""
    n, E = logits.shape
    r = r.clone()
    for _ in range(sweeps):
        share = torch.bincount((logits + r).argmax(-1), minlength=E) / n
        if (share - 1 / E).abs().max() <= tol:
            break
        for e in range(E):
            others = (logits + r).index_fill(1, torch.tensor([e]), -torch.inf).max(-1).values
            r[e] = (others - logits[:, e]).quantile(1 / E)
    return r - r.mean()


def balance_penalty(route: torch.Tensor) -> torch.Tensor:
    """KL from the batch's share of tokens per block to equal shares, averaged over heads. route: ``last_route``,
    (..., n_heads, experts). The value uses the shares of the hard choice; the gradient is the softmax's."""
    share = route.flatten(0, -3).mean(0)
    return (share * (share.clamp_min(1e-4) * share.shape[-1]).log()).sum(-1).mean()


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


def key_cap(cfg) -> float:
    """The key neurons' firing-rate cap from a run's args (a dict or Namespace): rate_cap_k when it was given (train.py
    --rate-cap-k), else rate_cap, which is always the query neurons' cap. Args saved before the option lack the field."""
    get = cfg.get if isinstance(cfg, dict) else lambda k, d=None: getattr(cfg, k, d)
    k = get("rate_cap_k")
    return get("rate_cap") if k is None else k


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

    Experts (modules made with ``experts=E``): block e must stand on its own, because it is the only one that acts on
    its tokens. So each block gets its own basis (or n_neurons / E / (2 * head_dim) of them, each weighted by one over
    that number), fitted like the bases b above; blocks of fewer than 2 * head_dim neurons keep the highest-variance
    axes of their own basis. The routers are then set by ``HeadNeurons.init_router`` from the native vectors.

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
    share = n_bases  # bases that act on the same token, each weighted by one over their number
    if kn.experts:
        block = N // kn.experts
        assert qn.experts == kn.experts, "query and key modules need the same number of experts"
        assert block % 2 == 0 and (block <= 2 * hd or block % (2 * hd) == 0), \
            "each expert needs an even number of neurons, at most 2 * head_dim or a multiple of it"
        share, m = max(1, block // (2 * hd)), min(block // 2, hd)
        n_bases = kn.experts * share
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
            if share > 1:
                M = M / share
            mod.U[h, rows].copy_(torch.cat([M, -M]).to(mod.U))
        else:
            enc = (M @ Pn) * norm
            if share > 1:
                enc = enc / share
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
        def kept_axes(U, A):
            if m < hd:
                u = torch.from_numpy(keys) @ U.T
                score = A.pow(2).sum(0) * u.var(0)
                return torch.from_numpy(np.sort(np.argsort(-score.numpy(), kind="stable")[:m]))
            return torch.arange(hd)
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
            keep = kept_axes(Ub, Ab)
            write(kn, j, Ub[keep], Ab.T[keep], Pk, b)
            for i in range(j * group, (j + 1) * group):
                Pq = q_weight[i * hd:(i + 1) * hd]
                write(qn, i, Ab.T[keep], Ub[keep], Pq, b)

    if kn.experts:
        for mod, weight in ((qn, q_weight), (kn, k_weight)):
            mod.init_router(x_calib, weight, seed)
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

    With ``experts`` the rate is still over ALL tokens (a neuron outside its token's block has pre 0, so it counts as
    silent), while an unpinned neuron's spread and mean are taken over the tokens routed to its block, the only ones on
    which its u is seen. The slope is then the flat one: at E = 4 and a 1.75% cap the true slope, share x
    phi(Phi^-1(E x cap)), is about 0.86 of it, so each step is slightly larger than intended.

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
        if getattr(self.mod, "experts", None):  # --experts: spread and mean of u over the tokens routed to the block
            route = self.mod.last_route.detach()
            route = (route[:, 1:] if route.dim() == 4 else route).reshape(-1, *route.shape[-2:])
            w = route.repeat_interleave(self.mod.n_neurons // self.mod.experts, dim=-1).float()
            n = w.sum(0).clamp_min(1)
            u = (tokens.float() - b) * w                                # a routed token's u; 0 elsewhere
            mean = u.sum(0) / n
            sd = (((tokens.float() - b - mean) * w).square().sum(0) / n).sqrt()
        else:
            sd, mean = tokens.float().std(0, unbiased=False), tokens.float().mean(0) - b  # spread and mean of u
        if self.spread is None:
            self.spread, self.mean = sd, mean
        beta = (b + self.mean) / self.spread.clamp_min(1e-6)  # the bias in units of spread, from the mean of u
        self.spread.lerp_(sd, PIN_MOMENTUM); self.mean.lerp_(mean, PIN_MOMENTUM)
        beta = beta - self.gain * (rate - self.cap) / self.slope
        b.copy_((beta * self.spread.clamp_min(1e-6) - self.mean).to(b.dtype))
        return rate
