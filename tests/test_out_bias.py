"""--out-bias: a trained constant vector per head added to the neurons' output. Tiny random models and made-up
tensors only: every number here is toy and says nothing about real models."""
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl, query_weight
from qkn.cache import ActCache
from qkn.metrics import evaluate
from qkn.neurons import init_split_sign_ica, make_neurons, n_params
from test_export import run  # noqa: F401 (fixture)
from test_pin_jump import assert_same_function, reload_and_eval, same_evals, train_main
from test_smoke import HD, SEQ, on_disk, setup  # noqa: F401 (fixtures)

# (pin queries, pin keys, activation, encoder rank)
VARIANTS = {"plain": (False, False, "relu", None), "factored": (False, False, "relu", 8),
            "jump": (False, False, "jump", None), "pin_k": (False, True, "relu", None),
            "pin_qk": (True, True, "relu", None), "pin_qk_jump_factored": (True, True, "jump", 8)}
variants = pytest.mark.parametrize("variant", VARIANTS.values(), ids=VARIANTS)


def toy_pair(attn, calib, variant, out_bias=True, rate=0.2):
    """Calibrated (query, key) modules and each side's native weight; c is still zero."""
    pin_q, pin_k, act, rank = variant
    qn = make_neurons(64, 4, HD, 2 * HD, rank, pin=pin_q, act=act, out_bias=out_bias)
    kn = make_neurons(64, 2, HD, 2 * HD, rank, pin=pin_k, act=act, out_bias=out_bias)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=rate)
    return (qn, query_weight(attn)), (kn, attn.k_proj.weight)


# --- the module ----------------------------------------------------------------------------------


@variants
def test_default_module_has_no_offset_toy(variant):
    pin, _, act, rank = variant
    torch.manual_seed(0)
    off = make_neurons(8, 2, 4, 6, 3 if rank else None, pin=pin, act=act)
    torch.manual_seed(0)
    on = make_neurons(8, 2, 4, 6, 3 if rank else None, pin=pin, act=act, out_bias=True)
    want = {"b", "D", "g"} | ({"U", "P"} if rank else {"W"}) | ({"pin_mean", "pin_var"} if pin else set()) | (
        {"jump_width", "u_shift"} if act == "jump" else set())
    assert set(off.state_dict()) == want and not hasattr(off, "c")
    assert set(on.state_dict()) == want | {"c"}
    assert on.c.shape == (2, 4) and not on.c.any() and on.c.requires_grad
    # the option draws no random numbers, so everything else starts the same
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items())
    assert n_params(on) == n_params(off) + 2 * 4
    with pytest.raises(ValueError, match="out_bias"):
        off.set_offset(torch.zeros(5, 8), torch.zeros(8, 8))


@variants
def test_forward_adds_c_toy(setup, variant):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    for (on, _), (off, _) in zip(toy_pair(attn, calib, variant), toy_pair(attn, calib, variant, out_bias=False)):
        with torch.no_grad():
            on.c.normal_()
            on.g.fill_(1.7); off.g.fill_(1.7)                      # the gain must not scale c
            for training in (True, False):
                on.train(training); off.train(training)
                assert torch.equal(on(h), (off(h).unflatten(-1, (-1, HD)) + on.c).flatten(-2))
                assert torch.equal(on.last_pre, off.last_pre)      # firing is untouched


@variants
def test_folded_keeps_c_toy(setup, variant):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    for mod, weight in toy_pair(attn, calib, variant):
        mod.set_offset(calib, weight)
        mod.eval()
        f = mod.folded()
        assert (f is mod) == (not mod.pin) and not f.pin and f.out_bias
        assert isinstance(f.c, torch.nn.Parameter) and torch.equal(f.c, mod.c) and f.c.abs().max() > 0
        with torch.no_grad():
            assert_same_function(f, mod, h)


@variants
def test_set_offset_matches_the_native_mean_toy(setup, variant):  # noqa: F811
    model, attn, ids, calib, layer = setup
    for mod, weight in toy_pair(attn, calib, variant):
        before = {k: v.clone() for k, v in mod.state_dict().items() if k != "c"}
        marker = mod.last_pre = torch.zeros(1)
        with torch.no_grad():
            mod.c.fill_(3.0)                                       # an old value must not leak into the new one
        mod.set_offset(calib, weight)
        assert mod.training and mod.last_pre is marker             # leaves the module's state alone
        assert all(torch.equal(v, mod.state_dict()[k]) for k, v in before.items())
        mod.eval()
        with torch.no_grad():
            native = F.linear(calib, weight).mean(0).view(-1, HD)
            assert torch.allclose(mod(calib).mean(0).view(-1, HD), native, atol=1e-5)
            c = mod.c.clone()
            mod.c.zero_()
            assert not torch.allclose(mod(calib).mean(0).view(-1, HD), native, atol=1e-3)
        assert torch.allclose(c, native - mod(calib).detach().mean(0).view(-1, HD), atol=1e-5)


def test_set_offset_weighs_uneven_chunks_by_tokens_toy(setup):  # noqa: F811
    """More tokens than one chunk of 4,096 holds, with a short last chunk that has a different mean."""
    _, attn, _, calib, _ = setup
    x = torch.cat([calib, calib, calib[:1100], calib[:100] + 5.0])
    assert 4096 < len(x) < 8192
    for mod, weight in toy_pair(attn, calib, VARIANTS["plain"]):
        mod.set_offset(x, weight)
        with torch.no_grad():
            assert torch.allclose(mod(x).mean(0), F.linear(x, weight).mean(0), atol=1e-5)


def test_c_gets_the_gradient_of_the_loss_toy(setup):  # noqa: F811
    """The gradient on c agrees with a finite difference of the attention-pattern KL."""
    model, attn, ids, calib, layer = setup
    h, pos = block_inputs(model, layer, ids[:4])
    (qn, qw), (kn, kw) = toy_pair(attn, calib, VARIANTS["plain"])
    qn.set_offset(calib, qw); kn.set_offset(calib, kw)
    _, lp_n = attn_forward(attn, h, pos)
    kl = lambda: pattern_kl(lp_n.double(), attn_forward(attn, h, pos, qn, kn)[1].double()).mean()  # noqa: E731
    kl().backward()
    for mod in (qn, kn):
        step = 1e-2 * mod.c.grad / mod.c.grad.norm()
        with torch.no_grad():
            mod.c += step; up = kl().item()
            mod.c -= 2 * step; down = kl().item()
            mod.c += step
        assert (up - down) / 2e-2 == pytest.approx(mod.c.grad.norm().item(), rel=0.05)


# --- train.py ------------------------------------------------------------------------------------


def test_variant_suffix_and_description_toy():
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(None, None, False, 128, out_bias=True) == "_obias"
    assert train.variant_suffix(None, 64, True, 128, "qk", "jump", None, "muon", True) == \
        "_r64_frozenP_pinqk_jump_muon_obias"
    assert "offset" not in train.describe_variant(make_neurons(64, 2, HD, 2 * HD))
    assert "output offset" in train.describe_variant(make_neurons(64, 2, HD, 2 * HD, out_bias=True))


@variants
def test_checkpoint_round_trip_toy(setup, tmp_path, variant):  # noqa: F811
    import train
    model, attn, ids, calib, layer = setup
    pin_q, pin_k, act, rank = variant
    (qn, qw), (kn, kw) = toy_pair(attn, calib, variant)
    qn.set_offset(calib, qw); kn.set_offset(calib, kw)
    args = Namespace(layer=layer, neurons_per_head=None, enc_rank=rank, freeze_proj=False, act=act, jump_eps=None,
                     pin="qk" if pin_q else "k" if pin_k else "none", out_bias=True)
    train.save_ckpt(qn, kn, args, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt")
    _, q2, k2 = train.build_from_args(model, ck["args"])
    q2.load_state_dict(ck["qn"]); k2.load_state_dict(ck["kn"])
    h, _ = block_inputs(model, layer, ids[:4])
    with torch.no_grad():
        for a, b in ((qn, q2), (kn, k2)):
            assert torch.equal(a.c, b.c) and torch.equal(a.folded()(h), b(h))
    same_evals(evaluate(model, layer, qn.folded(), kn.folded(), ids[:4], skip=8),
               evaluate(model, layer, q2, k2, ids[:4], skip=8))
    # args saved before the option existed build a module without c
    _, q3, k3 = train.build_from_args(model, {k: v for k, v in ck["args"].items() if k != "out_bias"})
    assert not hasattr(q3, "c") and not hasattr(k3, "c")


@pytest.mark.parametrize("extra", [[], ["--enc-rank", "8", "--freeze-proj"],
                                   ["--opt", "muon", "--lr-mat", "0.005", "--fix-norm", "--pin", "qk"]],
                         ids=["adamw", "factored_frozen", "muon_fixnorm_pin_qk"])
def test_two_step_training_run_toy(on_disk, tmp_path, monkeypatch, extra):  # noqa: F811
    """train.py's main: c starts at the mean gap of its own side, sits in the biases' group, moves, is counted, and
    survives the checkpoint."""
    import train
    seen, build, make = {}, train.build, train.make_optimizer

    def spy_build(*a, **k):
        built = build(*a, **k)
        seen["mods"] = built[1:]
        return built

    def spy_make(*a, **k):
        seen["opt"] = make(*a, **k)
        return seen["opt"]

    monkeypatch.setattr(train, "build", spy_build)
    monkeypatch.setattr(train, "make_optimizer", spy_make)
    res, out = train_main(on_disk, tmp_path, monkeypatch, ["--out-bias", *extra], tokens=8 * SEQ)
    monkeypatch.setattr(train, "build", build)
    qn, kn = seen["mods"]

    # optimizer: the group of the biases and gains holds c, and no other group does
    has = lambda g, p: any(p is x for x in g["params"])  # noqa: E731
    mats, others = seen["opt"].param_groups
    for mod in (qn, kn):
        assert has(others, mod.c) and has(others, mod.b) and has(others, mod.g) and not has(mats, mod.c)
    assert len(others["params"]) == 6 and all(p.ndim == 3 for p in mats["params"])
    assert others["weight_decay"] == 0
    if "muon" in extra:
        assert not any(p is m.c for p in seen["opt"].norm_fix.params for m in (qn, kn))

    # it starts at the mean of (native - neurons) on the calibration tokens, each side against its own weight
    init, last = (torch.load(out / f) for f in ("ckpt_init.pt", "ckpt_last.pt"))
    q0, k0, again = reload_and_eval(on_disk, out, "ckpt_init.pt")
    same_evals(again, res["evals"][0], rel=1e-4)
    attn = get_attn(train.load_model(str(on_disk[0] / "model"), torch.float32), on_disk[1])
    x = ActCache(on_disk[0] / "cache").read(range(12))[:, 16:].flatten(0, 1).float()[:300]
    with torch.no_grad():
        for mod, weight in ((q0, query_weight(attn)), (k0, attn.k_proj.weight)):
            assert torch.allclose(mod(x).mean(0), F.linear(x, weight).mean(0), atol=1e-4)

    # it moves, and the last checkpoint gives the run's own numbers
    for side in ("qn", "kn"):
        assert init[side]["c"].any() and not torch.equal(init[side]["c"], last[side]["c"])
    _, _, again = reload_and_eval(on_disk, out)
    same_evals(again, res["evals"][-1], rel=1e-4)
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])

    # counts and names
    counts = res["param_counts"]
    assert counts["q.c"] == 4 * HD and counts["k.c"] == 2 * HD
    assert res["total_params"] == counts["total"] == sum(v for k, v in counts.items() if "." in k)
    frozen = counts["q.P"] + counts["k.P"] if "--freeze-proj" in extra else 0
    assert res["trainable_params"] == counts["total"] - frozen
    assert res["param_budget"] == pytest.approx(counts["total"] / res["native_qk_params"])
    assert res["args"]["out_bias"] is True and res["args"]["variant"].endswith("obias")


# --- analysis scripts ----------------------------------------------------------------------------


@pytest.mark.parametrize("script", ["pair_metrics", "export_explorer", "compress_posthoc"])
def test_scripts_that_split_the_output_refuse_an_offset_toy(run, tmp_path, monkeypatch, script):  # noqa: F811
    from importlib import import_module
    ck = torch.load(run.path / "ckpt_last.pt")
    for side, heads in (("qn", 4), ("kn", 2)):
        ck[side]["c"] = torch.ones(heads, HD)
    ck["args"]["out_bias"] = True
    torch.save(ck, tmp_path / "ckpt_last.pt")
    mod = import_module(f"analysis.{script}")
    if script == "pair_metrics":
        monkeypatch.setattr(mod, "MIN_ATTN", 0.05)
        monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [script, str(tmp_path), "--cache", str(run.root / "cache"), "--out", str(out)])
    with pytest.raises(SystemExit, match=f"{script}.py does not support checkpoints with an output offset"):
        mod.main()
    assert not out.exists()


@pytest.mark.parametrize("act", ["relu", "jump"])
def test_reader_health_folded_keeps_c_toy(setup, act):  # noqa: F811
    from analysis.reader_health import folded
    _, attn, _, calib, _ = setup
    for mod, weight in toy_pair(attn, calib, (False, False, act, 8)):
        mod.set_offset(calib, weight)
        full = folded(mod)
        with torch.no_grad():
            assert full.enc_rank is None and torch.equal(full.c, mod.c)
            assert_same_function(full, mod, calib[:300])
