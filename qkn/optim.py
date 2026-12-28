"""Optimizers for the neuron tensors: AdamW (the default) or per-head Muon for the weight matrices.

The weight matrices (encoder ``W``, or ``U`` and ``P`` of a factored encoder, and the
write directions ``D``) are stored as 3-D tensors with a leading head dimension. Muon
orthogonalises a 2-D update, so ``HeadMuon`` applies the rule to each head's 2-D slice on
its own: one head's update never depends on another head's gradient.

``HeadMuon`` reimplements ``torch.optim.Muon`` (``torch/optim/_muon.py`` in PyTorch 2.16)
step for step, batched over heads:

    B <- B.lerp(G, 1 - momentum)                       # momentum buffer
    M <- G.lerp(B, momentum) if nesterov else B
    O <- NS(M)                                         # 5 quintic Newton-Schulz steps per head
    theta <- theta * (1 - lr * weight_decay) - adjust(lr, slice shape) * O

with the library's own defaults (momentum 0.95, Nesterov on, its NS coefficients, steps and
eps, imported from the library so they cannot drift). Two deliberate differences:

- ``adjust_lr_fn`` uses the shape of one head's slice (n_neurons x d_in), not the 3-D shape.
- Newton-Schulz runs in ``ns_dtype`` (default float32); the library casts to bfloat16.
  With ``ns_dtype=torch.bfloat16`` the numbers agree with ``torch.optim.Muon`` on a 2-D matrix
  (tests/test_optim.py). Everything here is float32 or bfloat16 (never float64), and uses only
  lerp, norm, transpose, bmm/baddbmm and in-place arithmetic, which MPS supports.
"""
from __future__ import annotations

import time

import torch
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, DEFAULT_NS_STEPS, EPS, _adjust_lr

ADJUST_LR_FNS = ("original", "match_rms_adamw", "spectral_unclamped")


def newton_schulz_heads(G: torch.Tensor, ns_coefficients=(DEFAULT_A, DEFAULT_B, DEFAULT_C),
                        ns_steps: int = DEFAULT_NS_STEPS, eps: float = EPS,
                        dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The library's ``_zeropower_via_newtonschulz`` applied to each G[h] (G: heads x rows x cols)."""
    a, b, c = ns_coefficients
    X = G.to(dtype=dtype, copy=True)
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.transpose(-2, -1)
    X = X / torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True).clamp(min=eps)  # per-head Frobenius norm
    for _ in range(ns_steps):
        gram = X @ X.transpose(-2, -1)
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        X = torch.baddbmm(X, gram_update, X, beta=a)
    return X.transpose(-2, -1) if tall else X


class HeadMuon(torch.optim.Optimizer):
    """Muon applied per head to 3-D parameters (heads x rows x cols); a 2-D parameter is one head."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.0, momentum: float = 0.95,
                 nesterov: bool = True, ns_coefficients=(DEFAULT_A, DEFAULT_B, DEFAULT_C), eps: float = EPS,
                 ns_steps: int = DEFAULT_NS_STEPS, adjust_lr_fn: str | None = None,
                 ns_dtype: torch.dtype = torch.float32):
        if adjust_lr_fn is not None and adjust_lr_fn not in ADJUST_LR_FNS:
            raise ValueError(f"adjust_lr_fn must be one of {ADJUST_LR_FNS}, got {adjust_lr_fn}")
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn,
                        ns_dtype=ns_dtype)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 3):
                    raise ValueError(f"HeadMuon needs 2-D or 3-D parameters, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mom = float(group["lr"]), group["momentum"]
            for p in group["params"]:
                if p.grad is None:  # frozen tensors (requires_grad False) have no gradient
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - mom)
                update = p.grad.lerp(buf, mom) if group["nesterov"] else buf
                heads = update if update.ndim == 3 else update[None]
                O = newton_schulz_heads(heads, group["ns_coefficients"], group["ns_steps"], group["eps"],
                                        group["ns_dtype"]).reshape(p.shape)
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(O.to(p.dtype), alpha=-_adjust_lr(lr, group["adjust_lr_fn"], p.shape[-2:]))
        return loss


class HeadNormFix:
    """Hold each head's Frobenius norm of each tensor at the value it had when this was made."""

    def __init__(self, params):
        self.params = [p for p in params if p.requires_grad]
        with torch.no_grad():
            self.norms = [self._norms(p) for p in self.params]

    @staticmethod
    def _norms(p: torch.Tensor) -> torch.Tensor:
        heads = p if p.ndim == 3 else p[None]
        return torch.linalg.vector_norm(heads, dim=(-2, -1), keepdim=True)

    @torch.no_grad()
    def __call__(self) -> None:
        for p, n0 in zip(self.params, self.norms):
            heads = p if p.ndim == 3 else p[None]
            heads.mul_(n0 / self._norms(p).clamp(min=1e-12))


class NeuronOptimizer:
    """One or two torch optimizers stepped together, plus the optional norm fix after each step.

    ``param_groups`` lists every group; each carries ``base_lr``, so the schedule sets
    ``lr = base_lr * lr_factor`` for all of them.
    """

    def __init__(self, optimizers, norm_fix: HeadNormFix | None = None):
        self.optimizers, self.norm_fix = optimizers, norm_fix
        self.param_groups = [g for o in optimizers for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for o in self.optimizers:
            o.step()
        if self.norm_fix is not None:
            self.norm_fix()


def make_optimizer(kind: str, mats, others, lr: float, lr_mat: float | None = None, fix_norm: bool = False,
                   adjust_lr_fn: str | None = None) -> NeuronOptimizer:
    """``mats``: the 3-D weight matrices; ``others``: biases, gains and any output offsets (always AdamW at ``lr``).

    ``kind="adamw"`` builds exactly the single two-group AdamW train.py has always used.
    ``kind="muon"`` puts ``mats`` on HeadMuon (weight decay 0) and ``others`` on that AdamW's second group.
    Parameters with requires_grad False (a frozen projection) should not be passed; if they are,
    they get no gradient and are not stepped.
    """
    lr_mat = lr if lr_mat is None else lr_mat
    mats, others = list(mats), list(others)
    if kind == "adamw":
        opts = [torch.optim.AdamW([
            {"params": mats, "lr": lr_mat, "base_lr": lr_mat},
            {"params": others, "lr": lr, "base_lr": lr},
        ], betas=(0.9, 0.95), weight_decay=0.0)]
    elif kind == "muon":
        opts = [HeadMuon([{"params": mats, "lr": lr_mat, "base_lr": lr_mat}], weight_decay=0.0,
                         adjust_lr_fn=adjust_lr_fn),
                torch.optim.AdamW([{"params": others, "lr": lr, "base_lr": lr}], betas=(0.9, 0.95), weight_decay=0.0)]
    else:
        raise ValueError(f"unknown optimizer {kind}")
    return NeuronOptimizer(opts, HeadNormFix(mats) if fix_norm else None)


def _benchmark(reps: int = 5) -> None:
    """CPU time per step at the real shapes (Qwen3-1.7B layer 12, full encoder), random gradients."""
    torch.manual_seed(0)
    shapes = [(16, 256, 2048), (8, 256, 2048), (16, 256, 128), (8, 256, 128)]
    print(f"CPU, {torch.get_num_threads()} threads, tensors {shapes} (+ biases/gains on AdamW in both)")

    def bench(kind, fn):
        mats = [torch.nn.Parameter(torch.randn(s) / s[-1] ** 0.5) for s in shapes]
        others = [torch.nn.Parameter(torch.zeros(h, n)) for h, n, _ in shapes[:2]] + \
                 [torch.nn.Parameter(torch.ones(h, 128)) for h, _, _ in shapes[:2]]
        opt = make_optimizer(kind, mats, others, lr=1e-3, adjust_lr_fn=fn)
        for p in mats + others:
            p.grad = torch.randn_like(p)
        opt.step()  # warm up and create state
        t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            opt.step()
            t.append(time.perf_counter() - t0)
        return sorted(t)[len(t) // 2]

    ta = bench("adamw", None)
    tm = bench("muon", None)
    print(f"toy benchmark (random gradients): AdamW step {1e3 * ta:.1f} ms, Muon step {1e3 * tm:.1f} ms, "
          f"overhead {1e3 * (tm - ta):+.1f} ms/step (median of {reps})")
    # how big one Muon update is, before the learning rate
    for s in [(1, 256, 2048), (1, 256, 128)]:
        O = newton_schulz_heads(torch.randn(s))[0]
        sv = torch.linalg.svdvals(O)
        print(f"toy NS output for a random {s[1]}x{s[2]} gradient: RMS {O.pow(2).mean().sqrt():.4f} "
              f"(1/sqrt(max dim) = {max(s[1:]) ** -0.5:.4f}), Frobenius {O.norm():.2f}, singular values "
              f"{sv.min():.2f}..{sv.max():.2f}; lr multipliers: "
              + ", ".join(f"{f} x{_adjust_lr(1.0, f, torch.Size(s[1:])):.3f}" for f in ADJUST_LR_FNS))


if __name__ == "__main__":
    _benchmark()
