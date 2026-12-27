"""Per-head Muon, --fix-norm and the default AdamW path (toy models and made-up tensors only)."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qkn.attn import attn_forward, block_inputs, pattern_kl
from qkn.neurons import rate_cap_penalty
from qkn.optim import ADJUST_LR_FNS, HeadMuon, HeadNormFix, make_optimizer, newton_schulz_heads
from test_smoke import HD, SEQ, fresh_variant, on_disk, run_script, setup  # noqa: F401 (fixtures)


def mats_and_others(qn, kn):
    return qn.encoder_params() + [qn.D] + kn.encoder_params() + [kn.D], [qn.b, kn.b, qn.g, kn.g]


def toy_loss(attn, h, pos, qn, kn, out_n, lp_n, cap=0.2):
    out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
    fit = pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var()
    pen = rate_cap_penalty(qn.last_pre, cap) + rate_cap_penalty(kn.last_pre, cap)
    return fit, fit + 100 * pen


def train_toy(setup, opt_fn, steps, rank=None, freeze=False):
    """A short local-loss run with train.py's schedule rule (lr = base_lr * factor)."""
    from train import lr_factor
    model, attn, ids, calib, layer = setup
    qn, kn = fresh_variant(attn, calib, rate=0.2, rank=rank, freeze=freeze)
    opt = opt_fn(qn, kn)
    h, pos = block_inputs(model, layer, ids)
    out_n, lp_n = attn_forward(attn, h, pos)
    hist = []
    for step in range(steps):
        fit, loss = toy_loss(attn, h, pos, qn, kn, out_n, lp_n)
        for gp in opt.param_groups:
            gp["lr"] = gp.get("base_lr", 2e-3) * lr_factor(step, steps)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        hist.append(fit.item())
    return hist, qn, kn


def test_default_adamw_is_unchanged(setup):
    """make_optimizer("adamw") with no new options gives bit-identical losses and tensors to the
    AdamW train.py built before the option existed."""
    def old(qn, kn):
        m, o = mats_and_others(qn, kn)
        return torch.optim.AdamW([{"params": m, "lr": 2e-3}, {"params": o, "lr": 2e-3}],
                                 betas=(0.9, 0.95), weight_decay=0.0)

    def new(qn, kn):
        return make_optimizer("adamw", *mats_and_others(qn, kn), lr=2e-3)

    for rank, freeze in [(None, False), (8, True)]:
        ha, qa, ka = train_toy(setup, old, 30, rank, freeze)
        hb, qb, kb = train_toy(setup, new, 30, rank, freeze)
        assert ha == hb
        for a, b in [(qa, qb), (ka, kb)]:
            assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_newton_schulz_is_per_head():
    """Changing one head's gradient leaves every other head's update bit-for-bit the same."""
    torch.manual_seed(0)
    for shape in [(4, 32, 64), (4, 32, 16)]:   # wide and tall slices
        G = torch.randn(shape)
        G2 = G.clone(); G2[1] = 100 * torch.randn(shape[1:])
        a, b = newton_schulz_heads(G), newton_schulz_heads(G2)
        keep = [0, 2, 3]
        assert torch.equal(a[keep], b[keep]) and not torch.allclose(a[1], b[1])
        # and each head equals the slice run on its own
        for hh in range(shape[0]):
            assert torch.allclose(a[hh], newton_schulz_heads(G[hh:hh + 1])[0], atol=1e-5)


def test_head_muon_steps_are_per_head():
    """Over several steps (so momentum matters), head 0's trajectory does not see head 1's gradients."""
    runs = []
    for scale in (1.0, 50.0):
        p = torch.nn.Parameter(torch.randn(3, 32, 64, generator=torch.Generator().manual_seed(0)) * 0.1)
        opt = HeadMuon([p], lr=0.02)
        g = torch.Generator().manual_seed(1)
        for _ in range(4):
            grad = torch.randn(p.shape, generator=g)
            grad[1] *= scale
            p.grad = grad
            opt.step()
        runs.append(p.detach().clone())
    assert torch.equal(runs[0][[0, 2]], runs[1][[0, 2]]) and not torch.equal(runs[0][1], runs[1][1])


@pytest.mark.parametrize("shape", [(32, 64), (64, 16)])
@pytest.mark.parametrize("fn", [None, *ADJUST_LR_FNS])
def test_head_muon_matches_library_muon(shape, fn):
    """On one 2-D matrix (and on each slice of a 3-D one), HeadMuon with the library's bfloat16
    Newton-Schulz gives the library's numbers; with float32 NS (the default) it agrees to bfloat16 precision."""
    torch.manual_seed(0)
    init = torch.randn(shape) * 0.1
    grads = [torch.randn(shape) for _ in range(5)]

    def run(make, p):
        opt = make([p])
        for g in grads:
            p.grad = g.clone().reshape(p.shape)
            opt.step()
        return p.detach().reshape(shape)

    lib = run(lambda ps: torch.optim.Muon(ps, lr=0.02, weight_decay=0.0, adjust_lr_fn=fn),
              torch.nn.Parameter(init.clone()))
    bf16 = run(lambda ps: HeadMuon(ps, lr=0.02, adjust_lr_fn=fn, ns_dtype=torch.bfloat16),
               torch.nn.Parameter(init.clone()))
    f32 = run(lambda ps: HeadMuon(ps, lr=0.02, adjust_lr_fn=fn), torch.nn.Parameter(init.clone()))
    as3d = run(lambda ps: HeadMuon(ps, lr=0.02, adjust_lr_fn=fn, ns_dtype=torch.bfloat16),
               torch.nn.Parameter(init.clone()[None]))
    moved = (lib - init).abs().max()
    assert moved > 1e-3
    assert (bf16 - lib).abs().max() <= 1e-6 + 1e-3 * moved
    assert (as3d - lib).abs().max() <= 1e-6 + 1e-3 * moved
    assert (f32 - lib).abs().max() <= 0.05 * moved     # bfloat16 vs float32 NS


def test_library_defaults_are_used():
    lib = torch.optim.Muon([torch.nn.Parameter(torch.zeros(2, 2))]).defaults
    ours = HeadMuon([torch.nn.Parameter(torch.zeros(1, 2, 2))]).defaults
    for k in ("momentum", "nesterov", "ns_coefficients", "ns_steps", "eps", "adjust_lr_fn"):
        assert ours[k] == lib[k], k
    assert ours["weight_decay"] == 0.0 and ours["ns_dtype"] == torch.float32


@pytest.mark.parametrize("kind", ["adamw", "muon"])
def test_fix_norm_keeps_each_heads_norm(setup, kind):
    def opt_fn(qn, kn):
        return make_optimizer(kind, *mats_and_others(qn, kn), lr=2e-3, lr_mat=0.005 if kind == "muon" else 2e-3,
                              fix_norm=True)
    model, attn, ids, calib, _ = setup
    q0, k0 = fresh_variant(attn, calib, rate=0.2)
    before = [p.detach().norm(dim=(-2, -1)) for p in mats_and_others(q0, k0)[0]]
    hist, qn, kn = train_toy(setup, opt_fn, 20)
    D0 = q0.D.detach().clone()
    for p, n0 in zip(mats_and_others(qn, kn)[0], before):
        assert torch.allclose(p.detach().norm(dim=(-2, -1)), n0, rtol=1e-5)
    assert not torch.equal(qn.D, D0) and np.isfinite(hist).all()
    # D rows are unit at init (so each head's norm is sqrt(n_neurons)) and the forward pass normalises rows
    assert torch.allclose(before[1], torch.full_like(before[1], (2 * HD) ** 0.5), rtol=1e-5)


def test_fix_norm_skips_frozen_tensors():
    p, f = torch.nn.Parameter(torch.ones(2, 3, 4)), torch.nn.Parameter(torch.ones(2, 3, 4), requires_grad=False)
    fix = HeadNormFix([p, f])
    assert fix.params == [p]


@pytest.mark.parametrize("kind", ["adamw", "muon"])
def test_frozen_projection_does_not_move(setup, kind):
    def opt_fn(qn, kn):
        return make_optimizer(kind, *mats_and_others(qn, kn), lr=2e-3, lr_mat=0.005 if kind == "muon" else None,
                              fix_norm=True)
    model, attn, ids, calib, _ = setup
    q0, k0 = fresh_variant(attn, calib, rate=0.2, rank=8, freeze=True)
    _, qn, kn = train_toy(setup, opt_fn, 10, rank=8, freeze=True)
    assert torch.equal(qn.P, q0.P) and torch.equal(kn.P, k0.P)
    assert not torch.equal(qn.U, q0.U)
    # a frozen tensor handed to HeadMuon directly is skipped too (no gradient)
    frozen = torch.nn.Parameter(torch.ones(2, 3, 4), requires_grad=False)
    HeadMuon([frozen], lr=1.0).step()
    assert torch.equal(frozen, torch.ones(2, 3, 4))


@pytest.mark.parametrize("rank,freeze", [(None, False), (8, False), (8, True)])
def test_muon_training_lowers_loss(setup, rank, freeze):
    def opt_fn(qn, kn):
        return make_optimizer("muon", *mats_and_others(qn, kn), lr=2e-3, lr_mat=0.005)
    hist, _, _ = train_toy(setup, opt_fn, 150, rank, freeze)
    assert np.isfinite(hist).all() and hist[-1] < 0.8 * hist[0]


@pytest.mark.parametrize("extra", [["--opt", "muon", "--lr-mat", "0.005"],
                                   ["--opt", "muon", "--lr-mat", "0.01", "--muon-adjust-lr", "spectral_unclamped",
                                    "--fix-norm", "--enc-rank", "8", "--freeze-proj"],
                                   ["--fix-norm"]],
                         ids=["muon", "muon_factored_frozen_fixnorm", "adamw_fixnorm"])
def test_train_with_new_flags_end_to_end(on_disk, tmp_path, monkeypatch, extra):
    import train
    root, _, data = on_disk
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "LOG.md").touch()
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    keep = data[data.index("--model"):]
    run_script("train", keep + extra + ["--cache", str(root / "cache"), "--tokens", str(48 * SEQ), "--batch", "4",
                                        "--calib-tokens", "300", "--eval-every", "1e9", "--out", str(tmp_path / "run")])
    res = json.loads((tmp_path / "run" / "results.json").read_text())
    assert res["args"]["opt"] == ("muon" if "muon" in extra else "adamw")
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    init = torch.load(tmp_path / "run" / "ckpt_init.pt")
    last = torch.load(tmp_path / "run" / "ckpt_last.pt")
    for side in ("qn", "kn"):
        if "--fix-norm" in extra:
            names = ["U", "D"] if "--enc-rank" in extra else ["W", "D"]
            for n in names:
                assert torch.allclose(last[side][n].norm(dim=(-2, -1)), init[side][n].norm(dim=(-2, -1)), rtol=1e-5)
        if "--freeze-proj" in extra:
            assert torch.equal(last[side]["P"], init[side]["P"])
        assert not torch.equal(last[side]["D"], init[side]["D"])
