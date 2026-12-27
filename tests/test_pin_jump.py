"""--pin (standardised pre-activations, folded away for saving) and --act jump (JumpReLU), plus the
analysis code's handling of jump modules. Tiny random models and made-up tensors only: every number
here is toy and says nothing about real models."""
import hashlib
import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import qkn.neurons as N
from qkn.attn import attn_forward, block_inputs, pattern_kl, query_weight
from qkn.cache import ActCache
from qkn.metrics import evaluate
from qkn.neurons import init_split_sign_ica, make_neurons, rate_cap_penalty
from test_smoke import HD, SEQ, on_disk, run_script, setup, tiny  # noqa: F401 (fixtures)


# --- helpers -------------------------------------------------------------------------------------


def fresh_pj(attn, calib, rate, pin_q=False, pin_k=False, act="relu", rank=None, freeze=False, jump_eps=None):
    """Split-sign ICA neurons with the new options (rate None: zero biases)."""
    qn = make_neurons(64, 4, HD, 2 * HD, rank, freeze, pin=pin_q, act=act, jump_eps=jump_eps)
    kn = make_neurons(64, 2, HD, 2 * HD, rank, freeze, pin=pin_k, act=act, jump_eps=jump_eps)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=rate)
    return qn, kn


def expected_z(mod, x):
    """The jump activation written out: u where u + b > 0 and u > 0, else 0 (u: the pre-bias value)."""
    with torch.no_grad():
        u = mod.signal(x)
        return torch.where((u + mod.b > 0) & (u > 0), u, torch.zeros_like(u))


def assert_same_function(a, b, x, atol=1e-4):
    """Modules a and b compute the same thing up to float rounding. Under the jump a token within rounding of a
    threshold can flip on or off, which changes z by the threshold's whole size (calibration puts one calibration
    token of each neuron exactly at its threshold). So z is compared away from thresholds, and outputs at the
    positions where no neuron is that close; most positions must qualify."""
    pa, pb = a.pre(x), b.pre(x)
    assert torch.allclose(pa, pb, atol=atol)
    za, zb = a.activate(pa), b.activate(pb)
    near = pa.abs() < 1e-5
    assert torch.allclose(za[~near], zb[~near], atol=atol)
    ok = ~near.flatten(-2).any(-1)
    assert ok.float().mean() > 0.5
    assert torch.allclose(a(x)[ok], b(x)[ok], atol=atol)


def toy_train(setup, qn, kn, steps, cap=0.2, lr=2e-3):
    """test_smoke's local-loss loop: returns the fit term at each step."""
    model, attn, ids, _, layer = setup
    opt = torch.optim.AdamW(list(qn.parameters()) + list(kn.parameters()), lr=lr)
    h, pos = block_inputs(model, layer, ids)
    out_n, lp_n = attn_forward(attn, h, pos)
    hist = []
    for _ in range(steps):
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        fit = pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var()
        pen = rate_cap_penalty(qn.last_pre, cap) + rate_cap_penalty(kn.last_pre, cap)
        opt.zero_grad(); (fit + 100 * pen).backward(); opt.step()
        hist.append(fit.item())
    return hist


def train_main(on_disk, tmp_path, monkeypatch, extra, tokens=24 * SEQ, out="run"):  # noqa: F811
    """train.py's main on the toy cache; the docs/LOG.md entry goes to tmp_path. Returns (results, run dir)."""
    import train
    root, _, data = on_disk
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "LOG.md").touch()
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    keep = data[data.index("--model"):]
    argv = keep + extra + ["--cache", str(root / "cache"), "--tokens", str(tokens), "--batch", "4",
                           "--calib-tokens", "300", "--eval-every", "1e9"]
    if out is not None:
        argv += ["--out", str(tmp_path / out)]
    run_script("train", argv)
    run = tmp_path / out if out is not None else None
    return (json.loads((run / "results.json").read_text()) if run else None), run


def reload_and_eval(on_disk, run, name="ckpt_last.pt"):  # noqa: F811
    """A checkpoint rebuilt through build_from_args + load_state_dict, and its evaluate numbers on the
    held-out tokens train.py evaluates on."""
    import train
    from transformers import AutoModelForCausalLM
    root, layer, _ = on_disk
    ck = torch.load(run / name, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    _, qn, kn = train.build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    return qn, kn, evaluate(model, layer, qn, kn, ActCache(root / "cache").heldout, skip=32)


EVAL_KEYS = ("kl_attn_pattern", "kl_next_token", "attn_output_nmse", "q_firing_rate_mean", "k_firing_rate_mean")


def same_evals(a, b, rel=1e-5):
    for k in EVAL_KEYS:
        assert a[k] == pytest.approx(b[k], rel=rel, abs=1e-9), k


# --- defaults unchanged --------------------------------------------------------------------------

# Fingerprints of train.py's main at commit 3e6a8fa (before --pin, --act and --opt existed), on the toy cache
# of test_smoke.on_disk, keyed by the toy model's layer (2: Qwen3, 3: Qwen3.5). Made by copying this file into
# `git archive 3e6a8fa` and running `QKN_PRINT_REFERENCE=1 pytest -s -k defaults tests/test_pin_jump.py` there;
# the code after the change gave the same values bit for bit (2026-12-27, CPU, torch on macOS). The values are
# exact floating-point results, so a different torch version or CPU may change them without any code change:
# if this test fails, recompute the reference from 3e6a8fa the same way before suspecting the code.
DEFAULT_VARIANTS = {"baseline": [], "r8_frozenP": ["--enc-rank", "8", "--freeze-proj"]}
REFERENCE = {
    "2": {
        "baseline": {
            "ckpt_init": "b5622b67d2496d5d0bfe8f109864289f8369a558b9e6069f591ab9e6f710690f",
            "ckpt_last": "36a5bb962619805d2351dca5973bb26ea0a8a623db0ac1ec1ff2c859723f0812",
            "evals": "6d7e3f5e205ce6c3e2870cbdd5c697e6cfdf598b64eb6ad2ea1dc1e3fc30b50b",
            "kl_attn_pattern": 0.4746125638484955,
            "kl_next_token": 0.0005036385991843417,
        },
        "r8_frozenP": {
            "ckpt_init": "228c849e75316d916b8d5f258b40879e6ed71b3701a3662d8dc7e7d190466a37",
            "ckpt_last": "f3835543a86604eba3ef4c606a0e5106cd97e61a5ce6eb97187943943bcf6c61",
            "evals": "0023b41dcaf1b228cb7d8befc33dcffb5559a70f6f99387963821107ed1a78cd",
            "kl_attn_pattern": 0.5041758716106415,
            "kl_next_token": 0.0004983057879144326,
        },
    },
    "3": {
        "baseline": {
            "ckpt_init": "30f1cdd0c3f66e7cd6e52e69c273c33c04cc071f20bd441cfdf248d4d88691af",
            "ckpt_last": "8b33bffde8d26c4ed55e0313a4dcecae7243274a1c0c37d6d7e831777410a9b6",
            "evals": "0006034b6d90db98d1fd517ef4a2e483ad8a3198f20d2a380d473c899c63960a",
            "kl_attn_pattern": 0.4890102297067642,
            "kl_next_token": 0.00034669322485569865,
        },
        "r8_frozenP": {
            "ckpt_init": "3883686a59c8d7175230fc802e3d08d545d4ef05fe9f4dc81acc6b97d042613b",
            "ckpt_last": "feb237f05e59fcaca163bb09cd5d37e2d035e6deffcb0245cd8e51cfa2d4eec0",
            "evals": "5184b5a3cd461f3567008cb2cd7db394e475a7bd09548b6dcab5edea9d08668c",
            "kl_attn_pattern": 0.4880467355251312,
            "kl_next_token": 0.0003526106011122465,
        },
    },
}


def sd_hash(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fingerprint(on_disk, tmp_path, monkeypatch):  # noqa: F811
    fp = {}
    for name, extra in DEFAULT_VARIANTS.items():
        res, run = train_main(on_disk, tmp_path, monkeypatch, extra, tokens=24 * SEQ, out=name)
        cks = {f: torch.load(run / f, map_location="cpu") for f in ("ckpt_init.pt", "ckpt_last.pt")}
        evals = [res["init_zero_bias"]] + res["evals"]
        fp[name] = {"ckpt_init": sd_hash({**{"q." + k: v for k, v in cks["ckpt_init.pt"]["qn"].items()},
                                          **{"k." + k: v for k, v in cks["ckpt_init.pt"]["kn"].items()}}),
                    "ckpt_last": sd_hash({**{"q." + k: v for k, v in cks["ckpt_last.pt"]["qn"].items()},
                                          **{"k." + k: v for k, v in cks["ckpt_last.pt"]["kn"].items()}}),
                    "evals": hashlib.sha256(json.dumps(evals, sort_keys=True).encode()).hexdigest(),
                    "kl_attn_pattern": res["evals"][-1]["kl_attn_pattern"],
                    "kl_next_token": res["evals"][-1]["kl_next_token"]}
    return fp


def test_defaults_unchanged_against_3e6a8fa(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """With no new flags, a short toy train.py run gives bit-identical checkpoints and eval numbers to the
    code before the flags existed (the full encoder and a factored, frozen-projection variant)."""
    fp = fingerprint(on_disk, tmp_path, monkeypatch)
    layer = str(on_disk[1])
    if os.environ.get("QKN_PRINT_REFERENCE"):
        print("REFERENCE", layer, json.dumps(fp))
        pytest.skip("printed the reference")
    assert fp == REFERENCE[layer]


# --- pinning -------------------------------------------------------------------------------------


def test_pin_leaves_out_position_0_and_needs_sequences():
    """Batch statistics come from positions >= 1 of each sequence; running ones move by the momentum."""
    torch.manual_seed(0)
    mod = make_neurons(8, 2, 4, 6, pin=True)
    x = torch.randn(3, 10, 8)
    x2 = x.clone()
    x2[:, 0] = 1e3 * torch.randn(3, 8)                   # a huge outlier at position 0
    with torch.no_grad():
        u = mod._linear(x)[:, 1:]
    mean, var = u.mean((0, 1)), u.var((0, 1), unbiased=False)
    mod.train()
    s, s2 = mod.signal(x), mod.signal(x2)
    assert torch.allclose(s[:, 1:], s2[:, 1:])           # position 0 changed nothing else
    assert torch.allclose(s[:, 1:], (u - mean) / (var + N.PIN_EPS).sqrt(), atol=1e-6)
    # the running statistics: two updates from (0, 1) with the same batch statistics
    m = N.PIN_MOMENTUM
    assert torch.allclose(mod.pin_mean, mean * (1 - (1 - m) ** 2), atol=1e-6)
    assert torch.allclose(mod.pin_var, 1 + (var - 1) * (1 - (1 - m) ** 2), atol=1e-6)
    # eval mode uses the running statistics and does not change them
    before = mod.pin_mean.clone()
    mod.eval()
    assert torch.allclose(mod.signal(x), (mod._linear(x) - before) / (mod.pin_var + N.PIN_EPS).sqrt())
    assert torch.equal(mod.pin_mean, before)
    mod.train()
    with pytest.raises(ValueError, match="position 0"):
        mod.signal(x.flatten(0, 1))


@pytest.mark.parametrize("act", ["relu", "jump"])
@pytest.mark.parametrize("rank", [None, 8])
def test_pin_calibrate_hits_the_cap_and_folds_exactly(setup, act, rank):
    model, attn, ids, calib, layer = setup
    qn, kn = fresh_pj(attn, calib, rate=0.07, pin_q=True, pin_k=True, act=act, rank=rank)
    h, _ = block_inputs(model, layer, ids[:4])
    for mod in (qn, kn):
        with torch.no_grad():
            u = mod._linear(calib)
        assert torch.allclose(mod.pin_mean, u.mean(0), atol=1e-5)
        assert torch.allclose(mod.pin_var, u.var(0, unbiased=False), rtol=1e-4, atol=1e-6)
        mod.eval()
        with torch.no_grad():
            rate = (mod.pre(calib) > 0).float().mean(0)
            assert torch.allclose(rate, torch.full_like(rate, 0.07), atol=0.01)
            f = mod.folded()
            assert type(f) is type(mod) and not f.pin and f.act == act and f.enc_rank == rank
            assert not any(k.startswith("pin_") for k in f.state_dict())
            assert_same_function(f, mod, h)
            if act == "jump":
                assert f.u_shift.abs().max() > 0 and torch.equal(f.b, mod.b)   # the threshold stays put
                assert torch.allclose(f.activate(f.pre(h)), mod.activate(mod.pre(h)), atol=1e-4)
        mod.train()
    # an unpinned module is its own folded form
    plain = make_neurons(64, 2, HD, 2 * HD)
    assert plain.folded() is plain


def test_pin_training_lowers_loss_and_stays_foldable(setup):
    model, attn, ids, calib, layer = setup
    qn, kn = fresh_pj(attn, calib, rate=0.2, pin_q=True, pin_k=True)
    hist = toy_train(setup, qn, kn, 150)
    print(f"toy pinned training: fit {hist[0]:.4f} -> {hist[-1]:.4f}")
    assert np.isfinite(hist).all() and hist[-1] < 0.8 * hist[0]
    h, _ = block_inputs(model, layer, ids[:4])
    with torch.no_grad():
        for mod in (qn, kn):
            mod.eval()
            assert_same_function(mod.folded(), mod, h)
            mod.train()


def test_pin_checkpoint_from_memory_reloads(setup, tmp_path):
    """save_ckpt's folded weights rebuild through build_from_args and give the in-memory folded numbers."""
    import train
    from argparse import Namespace
    model, attn, ids, calib, layer = setup
    _, qn, kn = train.build(model, layer, None, pin="k")
    assert kn.pin and not qn.pin
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=0.2)
    toy_train(setup, qn, kn, 10)
    args = Namespace(layer=layer, neurons_per_head=None, enc_rank=None, freeze_proj=False, pin="k", act="relu",
                     jump_eps=None)
    train.save_ckpt(qn, kn, args, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt")
    assert ck["args"]["pin"] == "k" and not any(k.startswith("pin_") for k in ck["kn"])
    _, q2, k2 = train.build_from_args(model, ck["args"])
    q2.load_state_dict(ck["qn"]); k2.load_state_dict(ck["kn"])
    assert not k2.pin
    a = evaluate(model, layer, qn.folded(), kn.folded(), ids[:4], skip=8)
    b = evaluate(model, layer, q2, k2, ids[:4], skip=8)
    same_evals(a, b)


def test_pin_train_end_to_end_and_reload(on_disk, tmp_path, monkeypatch):  # noqa: F811
    res, run = train_main(on_disk, tmp_path, monkeypatch, ["--pin", "qk"])
    assert res["args"]["pin"] == "qk" and res["args"]["variant"] == "pinqk"
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    for name, ev in (("ckpt_init.pt", res["evals"][0]), ("ckpt_last.pt", res["evals"][-1])):
        qn, kn, again = reload_and_eval(on_disk, run, name)
        assert not qn.pin and qn.act == "relu"
        same_evals(again, ev, rel=1e-4)


# --- jump ----------------------------------------------------------------------------------------


def test_jump_forward_by_hand():
    u = torch.tensor([[-1.0, 0.3, 0.5, 2.0], [-1.0, -0.3, 0.2, 0.0]])      # (heads=2, neurons=4) at one token
    theta = torch.tensor([[0.4] * 4, [-0.5] * 4])
    eps = torch.full((2, 4), 0.2)
    z = N.JumpReLU.apply(u, theta, eps)
    # theta 0.4: on above 0.4, passing all of u; theta -0.5: the ReLU still needs u > 0
    assert torch.equal(z, torch.tensor([[0.0, 0.0, 0.5, 2.0], [0.0, 0.0, 0.2, 0.0]]))
    # the same through a module: W = identity per head (d_model 4, one neuron per input), b = -theta
    mod = make_neurons(4, 2, 2, 4, act="jump")
    with torch.no_grad():
        mod.W.copy_(torch.eye(4).expand(2, 4, 4)); mod.b.copy_(-theta)
    x = torch.stack([u[0], u[1]])[:, None]                                  # head h sees u[h] at token h
    z_mod = mod.activate(mod.pre(x))
    assert torch.allclose(z_mod[0, 0, 0], z[0]) and torch.allclose(z_mod[1, 0, 1], z[1])
    out = mod(x)
    want = torch.einsum("thn,hnk->thk", z_mod[:, 0], mod.directions()).flatten(-2)
    assert torch.allclose(out[:, 0], want, atol=1e-6)


def test_jump_threshold_pseudo_gradient_by_hand():
    # theta 0.4, window 0.2: tokens within 0.1 of the threshold count, on or off
    u = torch.tensor([0.35, 0.45, 0.8, 0.0, 0.2]).reshape(5, 1, 1)
    theta = torch.tensor([[0.4]], requires_grad=True)
    u.requires_grad_(True)
    eps = torch.tensor([[0.2]])
    N.JumpReLU.apply(u, theta, eps).sum().backward()
    assert torch.equal(u.grad.flatten(), torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0]))
    # two tokens inside (0.35 and 0.45), each -(theta / eps) = -2
    assert theta.grad.item() == pytest.approx(-4.0)
    # the upstream gradient weights each token
    theta.grad = None
    w = torch.tensor([1.0, 3.0, 5.0, 7.0, 11.0]).reshape(5, 1, 1)
    (N.JumpReLU.apply(u, theta, eps) * w).sum().backward()
    assert theta.grad.item() == pytest.approx(-2.0 * (1 + 3))
    # nobody in the window: no gradient
    theta2 = torch.tensor([[1.5]], requires_grad=True)
    N.JumpReLU.apply(u.detach(), theta2, eps).sum().backward()
    assert theta2.grad.item() == 0.0
    # a negative threshold gets none either, even with tokens inside its window
    theta3 = torch.tensor([[-0.3]], requires_grad=True)
    N.JumpReLU.apply(torch.tensor([-0.35, -0.25, 0.5]).reshape(3, 1, 1), theta3, eps).sum().backward()
    assert theta3.grad.item() == 0.0
    # through a module the bias (theta = -b) gets the opposite sign
    mod = make_neurons(1, 1, 1, 1, act="jump")
    with torch.no_grad():
        mod.W.fill_(1.0); mod.b.fill_(-0.4); mod.D.fill_(1.0); mod.jump_width.fill_(0.2)
    mod(torch.tensor([0.35, 0.45, 0.8, 0.0]).reshape(4, 1)).sum().backward()
    assert mod.b.grad.item() == pytest.approx(4.0 * mod.directions().item())


@pytest.mark.parametrize("rank", [None, HD])
def test_jump_zero_bias_init_is_exact(setup, rank):
    model, attn, ids, calib, layer = setup
    qj, kj = fresh_pj(attn, calib, rate=None, act="jump", rank=rank)
    qr, kr = fresh_pj(attn, calib, rate=None, act="relu", rank=rank)
    h, _ = block_inputs(model, layer, ids[:4])
    with torch.no_grad():
        assert torch.allclose(qj(h), F.linear(h, query_weight(attn)), atol=1e-4)
        assert torch.allclose(kj(h), attn.k_proj(h), atol=1e-4)
        assert torch.equal(qj(h), qr(h)) and torch.equal(kj(h), kr(h))
    res = evaluate(model, layer, qj, kj, ids[:8], skip=8)
    assert res["kl_attn_pattern"] < 1e-6 and res["kl_next_token"] < 1e-6


def test_jump_calibrate_sets_widths_and_rate(setup):
    model, attn, ids, calib, layer = setup
    qn, kn = fresh_pj(attn, calib, rate=0.07, act="jump", jump_eps=0.2)
    for mod in (qn, kn):
        with torch.no_grad():
            u = mod.signal(calib)
            assert torch.allclose(mod.jump_width, 0.2 * u.std(0, unbiased=False), rtol=1e-4)
            rate = (mod.pre(calib) > 0).float().mean(0)
        assert torch.allclose(rate, torch.full_like(rate, 0.07), atol=0.01)


def test_jump_pair_credits_sum_to_the_score(setup):
    from qkn.credits import check_credits, neuron_state, pair_credits
    model, attn, ids, calib, layer = setup
    qn, kn = fresh_pj(attn, calib, rate=0.2, act="jump")
    h, pos = block_inputs(model, layer, ids[:1])
    with torch.no_grad():
        st = neuron_state(attn, h, pos, qn, kn)
        # the jump matters here: z differs from ReLU(pre) wherever a neuron fires
        assert not torch.allclose(st["zq"], F.relu(qn.last_pre), atol=1e-3)
        assert torch.allclose(st["zq"], expected_z(qn, h), atol=1e-5)
        cos, sin = (p[0] for p in pos)
        i, j, head = torch.tensor([20, 40, 63, 10]), torch.tensor([3, 40, 0, 10]), 3
        k_head = head // (qn.n_heads // kn.n_heads)
        zq, zk = st["zq"][0, :, head], st["zk"][0, :, k_head]
        credits = pair_credits(attn, zq[i], zk[j], qn.directions()[head], kn.directions()[k_head],
                               (cos[i], sin[i]), (cos[j], sin[j]))
        score = st["score_s"][0, head, i, j]
        assert check_credits(credits, score) < 1e-4 and score.abs().max() > 0.01


def test_jump_training_steps_run(setup):
    """Steps run and move the thresholds. Toy finding, 2026-12-27: at test_smoke's lr 2e-3 with the rate cap at
    weight 100 the jump's fit term rises over 150 steps (Qwen3 toy: 0.193 -> 0.264; ReLU falls 0.315 -> 0.171),
    while with the cap off, or at lr 5e-4, it falls. So the loss is only required to fall at lr 5e-4 here."""
    model, attn, ids, calib, layer = setup
    qn, kn = fresh_pj(attn, calib, rate=0.2, act="jump")
    b0 = qn.b.detach().clone()
    hist = toy_train(setup, qn, kn, 150, lr=5e-4)
    print(f"toy jump training (lr 5e-4): fit {hist[0]:.4f} -> {hist[-1]:.4f}")
    assert np.isfinite(hist).all() and hist[-1] < hist[0]
    assert not torch.equal(qn.b, b0)


def test_jump_threshold_gradient_matches_finite_differences():
    """On a toy fit loss, the bias pseudo-gradient has the sign and roughly the size of a central difference
    (bias moved by 0.1 of the neuron's spread) for the neurons with the largest gradients."""
    torch.manual_seed(0)
    model, layer = tiny("qwen3")
    model.eval().requires_grad_(False)
    from qkn.attn import get_attn
    attn = get_attn(model, layer)
    h, pos = block_inputs(model, layer, torch.randint(0, 300, (64, 64)))
    qn, kn = fresh_pj(attn, h.flatten(0, 1), 0.2, act="jump", jump_eps=0.3)
    out_n, lp_n = attn_forward(attn, h, pos)

    def fit():
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        return pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var()

    fit().backward()
    g = kn.b.grad.flatten()
    spread = (kn.jump_width / kn.jump_eps).flatten()
    pseudo, fd = [], []
    for i in g.abs().topk(8).indices.tolist():
        d = 0.1 * spread[i].item()
        with torch.no_grad():
            kn.b.view(-1)[i] += d; up = fit().item()
            kn.b.view(-1)[i] -= 2 * d; down = fit().item()
            kn.b.view(-1)[i] += d
        pseudo.append(g[i].item()); fd.append((up - down) / (2 * d))
    pseudo, fd = np.array(pseudo), np.array(fd)
    print("toy pseudo-gradient vs finite difference:", np.round(pseudo, 4), np.round(fd, 4))
    assert (np.sign(pseudo) == np.sign(fd)).all()
    assert np.median(np.abs(pseudo - fd) / np.abs(fd)) < 0.3


def test_jump_train_end_to_end_and_reload(on_disk, tmp_path, monkeypatch):  # noqa: F811
    res, run = train_main(on_disk, tmp_path, monkeypatch, ["--act", "jump", "--jump-eps", "0.2"])
    assert res["args"]["act"] == "jump" and res["args"]["jump_eps"] == 0.2
    assert res["args"]["variant"] == "jump_eps0.2"
    for name, ev in (("ckpt_init.pt", res["evals"][0]), ("ckpt_last.pt", res["evals"][-1])):
        qn, kn, again = reload_and_eval(on_disk, run, name)
        assert qn.act == kn.act == "jump" and qn.jump_eps == 0.2
        ck = torch.load(run / name)
        assert torch.equal(qn.jump_width, ck["qn"]["jump_width"]) and qn.jump_width.ne(0.2).any()
        same_evals(again, ev, rel=1e-4)
    # the default window is recorded when --jump-eps is not given
    res2, _ = train_main(on_disk, tmp_path, monkeypatch, ["--act", "jump"], out="run2")
    assert res2["args"]["jump_eps"] == N.JUMP_EPS and res2["args"]["variant"] == "jump"


# --- both together -------------------------------------------------------------------------------


def test_pin_and_jump_together(setup, tmp_path):
    import train
    from argparse import Namespace
    model, attn, ids, calib, layer = setup
    _, qn, kn = train.build(model, layer, None, pin="qk", act="jump")
    assert qn.pin and kn.pin and qn.act == kn.act == "jump"
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=0.2)
    h, _ = block_inputs(model, layer, ids[:4])
    with torch.no_grad():
        for mod in (qn, kn):
            mod.eval()
            assert_same_function(mod.folded(), mod, h)
            mod.train()
    hist = toy_train(setup, qn, kn, 40)
    assert np.isfinite(hist).all() and hist[-1] < hist[0]
    args = Namespace(layer=layer, neurons_per_head=None, enc_rank=None, freeze_proj=False, pin="qk", act="jump",
                     jump_eps=qn.jump_eps)
    train.save_ckpt(qn, kn, args, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt")
    _, q2, k2 = train.build_from_args(model, ck["args"])
    q2.load_state_dict(ck["qn"]); k2.load_state_dict(ck["kn"])
    assert not q2.pin and q2.act == "jump" and q2.u_shift.abs().max() > 0
    a = evaluate(model, layer, qn.folded(), kn.folded(), ids[:4], skip=8)
    b = evaluate(model, layer, q2, k2, ids[:4], skip=8)
    same_evals(a, b)


def test_pin_and_jump_train_end_to_end_and_reload(on_disk, tmp_path, monkeypatch):  # noqa: F811
    res, run = train_main(on_disk, tmp_path, monkeypatch, ["--pin", "k", "--act", "jump", "--enc-rank", "8"])
    assert res["args"]["variant"] == "r8_pink_jump"
    qn, kn, again = reload_and_eval(on_disk, run)
    assert kn.act == "jump" and not kn.pin and kn.u_shift.abs().max() > 0 and not qn.u_shift.any()
    same_evals(again, res["evals"][-1], rel=1e-4)


# --- with the optimizer change -------------------------------------------------------------------


def test_variant_suffix_names_the_optimizer():
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(None, None, False, 128, opt="adamw") == ""
    assert train.variant_suffix(None, None, False, 128, "k", "jump", None, "muon") == "_pink_jump_muon"
    assert train.variant_suffix(192, 128, True, 128, "qk", "relu", None, "muon") == "_n192_r128_frozenP_pinqk_muon"


def test_muon_pin_jump_end_to_end(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """--opt muon --pin k --act jump through train.py's main, into the default run folder (cwd: tmp_path)."""
    monkeypatch.chdir(tmp_path)
    layer = on_disk[1]
    train_main(on_disk, tmp_path, monkeypatch, ["--opt", "muon", "--lr-mat", "0.005", "--pin", "k", "--act", "jump"],
               tokens=48 * SEQ, out=None)
    run = tmp_path / "runs" / f"model_L{layer}_cap0.07_seed0_pink_jump_muon"
    res = json.loads((run / "results.json").read_text())
    assert res["args"]["opt"] == "muon" and res["args"]["variant"] == "pink_jump_muon"
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    init, last = (torch.load(run / f) for f in ("ckpt_init.pt", "ckpt_last.pt"))
    for side in ("qn", "kn"):
        assert not torch.equal(last[side]["D"], init[side]["D"])
    qn, kn, again = reload_and_eval(on_disk, run)
    assert kn.act == "jump"
    same_evals(again, res["evals"][-1], rel=1e-4)


# --- analysis code on jump modules ---------------------------------------------------------------


@pytest.fixture
def jump_mods(setup):
    """A folded pinned jump module (so u_shift is non-zero) and a plain relu one, both calibrated."""
    model, attn, ids, calib, layer = setup
    qj, kj = fresh_pj(attn, calib, rate=0.2, pin_q=True, pin_k=True, act="jump")
    qr, _ = fresh_pj(attn, calib, rate=0.2)
    return qj.folded(), kj.folded(), qr


def test_metrics_activations_jump_and_relu(setup, jump_mods):
    from qkn.metrics import activations
    model, attn, ids, calib, layer = setup
    qj, _, qr = jump_mods
    h, _ = block_inputs(model, layer, ids[:4])
    got = activations(model, layer, qj, ids[:4])
    want = expected_z(qj, h).flatten(0, 1)
    assert torch.allclose(got, want, atol=1e-5)
    assert not torch.allclose(got, F.relu(qj.pre(h)).flatten(0, 1).detach(), atol=1e-3)
    with torch.no_grad():
        assert torch.equal(activations(model, layer, qr, ids[:4]), F.relu(qr.pre(h)).flatten(0, 1))


def test_export_side_scan_jump(setup, jump_mods):
    from analysis.export_explorer import TOP_ACTS, SideScan
    model, attn, ids, calib, layer = setup
    _, kj, _ = jump_mods
    chosen = [(0, 1), (1, 5)]
    scan = SideScan(kj, chosen)
    h, _ = block_inputs(model, layer, ids[:4])
    with torch.no_grad():
        scan.add(h)
    z = expected_z(kj, h).flatten(0, 1)
    for c, (hh, a) in enumerate(chosen):
        top = z[:, hh, a].topk(min(TOP_ACTS, len(z))).values
        assert torch.allclose(scan.by_tok[0][:, c], top, atol=1e-5)


def test_compress_posthoc_jump(setup, jump_mods):
    from analysis.compress_posthoc import input_stats, keep, top
    model, attn, ids, calib, layer = setup
    qj, _, qr = jump_mods
    x = calib[:500]
    z = expected_z(qj, x)
    _, n, size, rate = input_stats(x.split(100), {"q": qj})
    assert torch.allclose(size["q"].float(), (z.mean(0) * qj.directions().norm(dim=-1)).detach(), rtol=1e-4,
                          atol=1e-6)
    assert torch.allclose(rate["q"].float(), (z > 0).float().mean(0))
    with torch.no_grad():
        same = keep(qj, None)
        assert same.act == "jump" and torch.equal(same.u_shift, qj.u_shift)
        assert torch.equal(same(x), qj(x))
        idx = top(torch.rand(qj.n_heads, qj.n_neurons), 10)
        part = keep(qj, idx)
        heads = torch.arange(qj.n_heads)[:, None]
        assert torch.equal(part.jump_width, qj.jump_width[heads, idx])
        assert torch.allclose(part.activate(part.pre(x)), z[:, heads, idx], atol=1e-5)
        # relu: bit-identical to the plain recipe
        r = keep(qr, None)
        assert r.act == "relu" and torch.equal(r(x), qr(x))


def test_reader_health_folded_jump(setup):
    from analysis.reader_health import folded
    model, attn, ids, calib, layer = setup
    qj, _ = fresh_pj(attn, calib, rate=0.2, pin_q=True, act="jump", rank=8)
    qj = qj.folded()
    full = folded(qj)
    x = calib[:300]
    with torch.no_grad():
        assert full.act == "jump" and full.enc_rank is None
        assert torch.equal(full.u_shift, qj.u_shift) and torch.equal(full.jump_width, qj.jump_width)
        assert_same_function(full, qj, x, atol=1e-5)
        z, want = full.activate(full.pre(x)), expected_z(qj, x)
        far = qj.pre(x).abs() > 1e-5
        assert torch.allclose(z[far], want[far], atol=1e-5)
    qr, _ = fresh_pj(attn, calib, rate=0.2, rank=8)
    with torch.no_grad():
        assert folded(qr).act == "relu" and torch.allclose(folded(qr)(x), qr(x), atol=1e-5)
