"""--enc-hidden H: a hidden layer per side, shared by its heads, gives every neuron a second read,
u = W x + W2 gelu(V x + v0), with W2 starting at zero. Tiny random models and made-up tensors only: every number
here is toy and says nothing about real models."""
import json
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qkn.attn import attn_forward, block_inputs, pattern_kl, query_weight
from qkn.cache import ActCache
from qkn.metrics import evaluate
from qkn.neurons import init_split_sign_ica, make_neurons, n_params, rate_cap_penalty
from test_finetune_e2e import finetune, load
from test_pin_jump import assert_same_function, reload_and_eval, same_evals, toy_train, train_main
from test_smoke import HD, SEQ, on_disk, setup  # noqa: F401 (fixtures)

H = 8  # hidden width of the toy modules


def toy_pair(attn, calib, pin=False, enc_hidden=H, rate=0.2, seed=0):
    """Split-sign ICA (query, key) modules, calibrated; with the option on, V is scaled and W2 is still zero."""
    torch.manual_seed(seed)
    qn = make_neurons(64, 4, HD, 2 * HD, pin=pin, enc_hidden=enc_hidden)
    kn = make_neurons(64, 2, HD, 2 * HD, pin=pin, enc_hidden=enc_hidden)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=None)
    for mod in (qn, kn):
        if enc_hidden is not None:
            mod.scale_hidden(calib)
        mod.calibrate(calib, rate)
    return qn, kn


def randomise_w2(*mods, scale=0.3):
    with torch.no_grad():
        for mod in mods:
            mod.W2.normal_(0, scale / mod.enc_hidden ** 0.5)
            mod.v0.normal_(0, 0.3)


# --- the module ----------------------------------------------------------------------------------


@pytest.mark.parametrize("pin", [False, True])
def test_option_off_keeps_keys_and_draws_toy(pin):
    torch.manual_seed(0)
    off = make_neurons(8, 2, 4, 6, pin=pin)
    torch.manual_seed(0)
    on = make_neurons(8, 2, 4, 6, pin=pin, enc_hidden=5)
    want = {"W", "b", "D", "g"} | ({"pin_mean", "pin_var"} if pin else set())
    assert set(off.state_dict()) == want and off.enc_hidden is None and not hasattr(off, "W2")
    assert set(on.state_dict()) == want | {"V", "v0", "W2"}
    assert on.V.shape == (5, 8) and on.v0.shape == (5,) and on.W2.shape == (2, 6, 5)
    assert not on.W2.any() and not on.v0.any() and on.V.abs().max() > 0
    # V is drawn after everything else, so the rest starts exactly as without the option
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items())
    assert n_params(on) == n_params(off) + 5 * 8 + 5 + 2 * 6 * 5
    assert off.encoder_params() == [off.W]
    assert [p is q for p, q in zip(on.encoder_params(), [on.W, on.V, on.W2, on.v0])] == [True] * 4
    with pytest.raises(ValueError, match="enc_hidden"):
        off.scale_hidden(torch.zeros(3, 8))


def test_refused_module_combinations_toy():
    for kw in (dict(enc_rank=3), dict(act="jump"), dict(enc_hidden=0)):
        with pytest.raises(ValueError, match="enc_hidden"):
            make_neurons(8, 2, 4, 6, **{"enc_hidden": 5, **kw})


@pytest.mark.parametrize("pin", [False, True])
def test_zero_w2_equals_option_off_toy(setup, pin):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    on, off = toy_pair(attn, calib, pin), toy_pair(attn, calib, pin, enc_hidden=None)
    for a, b in zip(on, off):
        for k, v in b.state_dict().items():
            assert torch.allclose(a.state_dict()[k], v, atol=1e-6), k   # same init, calibration and statistics
        for training in (True, False):
            a.train(training); b.train(training)
            with torch.no_grad():
                assert torch.allclose(a(h), b(h), atol=1e-5)
                assert torch.allclose(a.last_pre, b.last_pre, atol=1e-5)
    # and the zero-bias ICA init is still exact with the option on
    qn, kn = toy_pair(attn, calib, pin)
    for mod in (qn, kn):
        mod.b.data.zero_()
        if pin:
            mod.pin = False   # exactness holds for the raw read
    with torch.no_grad():
        assert torch.allclose(qn(h), F.linear(h, query_weight(attn)), atol=1e-4)
        assert torch.allclose(kn(h), attn.k_proj(h), atol=1e-4)


def test_nonzero_w2_changes_the_read_by_hand_toy():
    torch.manual_seed(0)
    mod = make_neurons(8, 2, 4, 6, enc_hidden=5)
    randomise_w2(mod, scale=1.0)
    x = torch.randn(7, 8)
    with torch.no_grad():
        hid = F.gelu(x @ mod.V.T + mod.v0)
        u = torch.einsum("td,hnd->thn", x, mod.W) + torch.einsum("tk,hnk->thn", hid, mod.W2)
        assert torch.allclose(mod.pre(x), u + mod.b, atol=1e-5)
        assert torch.allclose(mod.signal(x), u, atol=1e-5)
        z = F.relu(u + mod.b)
        assert torch.allclose(mod(x), torch.einsum("thn,hnk->thk", z, mod.directions()).flatten(-2), atol=1e-5)


def test_scale_hidden_gives_unit_spread_toy(setup):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, _ = toy_pair(attn, calib)
    with torch.no_grad():
        assert torch.allclose(F.linear(calib, qn.V).std(0, unbiased=False), torch.ones(H), atol=1e-4)
    assert not qn.v0.any() and not qn.W2.any()


def test_gradients_reach_v_w2_and_v0_toy(setup):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, pos = block_inputs(model, layer, ids[:4])
    _, lp_n = attn_forward(attn, h, pos)

    def loss(qn, kn):
        return pattern_kl(lp_n.double(), attn_forward(attn, h, pos, qn, kn)[1].double()).mean()

    # at the start W2 = 0, so W2 gets a gradient and V and v0 get exactly none
    qn, kn = toy_pair(attn, calib)
    loss(qn, kn).backward()
    for mod in (qn, kn):
        assert mod.W2.grad.abs().max() > 0 and not mod.V.grad.any() and not mod.v0.grad.any()
    # once W2 has moved, all three do; the gradient on W2 and on V agrees with a finite difference
    qn, kn = toy_pair(attn, calib)
    randomise_w2(qn, kn)
    loss(qn, kn).backward()
    for mod in (qn, kn):
        for p in (mod.V, mod.W2, mod.v0):
            assert p.grad.abs().max() > 0
        for p in (mod.W2, mod.V):
            step = 1e-3 * p.grad / p.grad.norm()
            with torch.no_grad():
                p += step; up = loss(qn, kn).item()
                p -= 2 * step; down = loss(qn, kn).item()
                p += step
            assert (up - down) / 2e-3 == pytest.approx(p.grad.norm().item(), rel=0.05)


@pytest.mark.parametrize("pin", [False, True])
def test_calibrate_hits_the_rate_with_the_hidden_read_on_toy(setup, pin):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, kn = toy_pair(attn, calib, pin)
    for mod in (qn, kn):
        randomise_w2(mod, scale=1.0)
        mod.calibrate(calib, 0.07)
        mod.eval()
        with torch.no_grad():
            rate = (mod.pre(calib) > 0).float().mean(0)
            if pin:  # the running statistics cover the whole read, hidden part included
                u = mod._linear(calib)
                assert torch.allclose(mod.pin_mean, u.mean(0), atol=1e-5)
        assert torch.allclose(rate, torch.full_like(rate, 0.07), atol=0.01)


def test_pinned_module_folds_exactly_toy(setup):  # noqa: F811
    model, attn, ids, calib, layer = setup
    qn, kn = toy_pair(attn, calib, pin=True)
    randomise_w2(qn, kn)
    hist = toy_train(setup, qn, kn, 20)         # so that the running statistics are not the calibration ones
    assert np.isfinite(hist).all()
    h, _ = block_inputs(model, layer, ids[:4])
    for mod in (qn, kn):
        mod.eval()
        f = mod.folded()
        assert type(f) is type(mod) and not f.pin and f.enc_hidden == H
        assert set(f.state_dict()) == {"W", "b", "D", "g", "V", "v0", "W2"}
        assert torch.equal(f.V, mod.V) and torch.equal(f.v0, mod.v0) and not torch.equal(f.W2, mod.W2)
        with torch.no_grad():
            assert_same_function(f, mod, h)
    unpinned, _ = toy_pair(attn, calib)
    assert unpinned.folded() is unpinned


def test_training_lowers_loss_and_moves_the_hidden_layer_toy(setup):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, kn = toy_pair(attn, calib, pin=True)
    V0 = qn.V.detach().clone()
    hist = toy_train(setup, qn, kn, 150)
    print(f"toy training with a hidden encoder layer: fit {hist[0]:.4f} -> {hist[-1]:.4f}")
    assert np.isfinite(hist).all() and hist[-1] < 0.8 * hist[0]
    assert qn.W2.abs().max() > 0 and not torch.equal(qn.V, V0) and qn.v0.abs().max() > 0


@pytest.mark.parametrize("pin", ["none", "qk"])
def test_checkpoint_round_trip_toy(setup, tmp_path, pin):  # noqa: F811
    import train
    model, attn, ids, calib, layer = setup
    qn, kn = toy_pair(attn, calib, pin == "qk")
    randomise_w2(qn, kn)
    if pin == "qk":
        toy_train(setup, qn, kn, 5)
    args = Namespace(layer=layer, neurons_per_head=None, enc_rank=None, freeze_proj=False, act="relu", jump_eps=None,
                     pin=pin, out_bias=False, enc_hidden=H)
    train.save_ckpt(qn, kn, args, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt")
    assert {"V", "v0", "W2"} <= set(ck["qn"]) and ck["args"]["enc_hidden"] == H
    _, q2, k2 = train.build_from_args(model, ck["args"])
    q2.load_state_dict(ck["qn"]); k2.load_state_dict(ck["kn"])
    assert q2.enc_hidden == k2.enc_hidden == H and not q2.pin
    same_evals(evaluate(model, layer, qn.folded(), kn.folded(), ids[:4], skip=8),
               evaluate(model, layer, q2, k2, ids[:4], skip=8))
    # args saved before the option existed build modules without it
    _, q3, k3 = train.build_from_args(model, {k: v for k, v in ck["args"].items() if k != "enc_hidden"})
    assert q3.enc_hidden is None and not hasattr(k3, "W2")


# --- train.py ------------------------------------------------------------------------------------


def test_variant_suffix_and_description_toy():
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(None, None, False, 128, "qk", enc_hidden=1024) == "_pinqk_ench1024"
    assert train.variant_suffix(None, None, False, 128, "qk", "relu", None, "muon", True, 64) == \
        "_pinqk_muon_obias_ench64"
    assert "hidden" not in train.describe_variant(make_neurons(64, 2, HD, 2 * HD))
    assert "hidden encoder layer of 8" in train.describe_variant(make_neurons(64, 2, HD, 2 * HD, enc_hidden=8))


def spy_train(on_disk, tmp_path, monkeypatch, extra, out="run", tokens=24 * SEQ):  # noqa: F811
    """train_main, also returning the modules train.py built and the optimizer it made."""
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
    res, run = train_main(on_disk, tmp_path, monkeypatch, extra, tokens=tokens, out=out)
    monkeypatch.setattr(train, "build", build)
    monkeypatch.setattr(train, "make_optimizer", make)
    return res, run, seen


def local_loss(on_disk, run, name, w_rate=100.0):  # noqa: F811
    """train.py's training loss (pattern KL + block-output NMSE + w_rate x the rate-cap penalty) of a checkpoint
    on 8 cached training sequences."""
    import train
    from transformers import AutoModelForCausalLM
    from qkn.attn import get_attn
    root, layer, _ = on_disk
    ck = torch.load(run / name, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    attn, qn, kn = train.build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    cache = ActCache(root / "cache")
    h, pos = cache.read(range(4, 12)).float(), tuple(p.float() for p in cache.pos)
    with torch.no_grad():
        out_n, lp_n = attn_forward(get_attn(model, layer), h, pos)
        out_s, lp_s = attn_forward(attn, h, pos, qn.eval(), kn.eval())
    pen = rate_cap_penalty(qn.last_pre, ck["args"]["rate_cap"]) + rate_cap_penalty(kn.last_pre, ck["args"]["rate_cap"])
    return (pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var() + w_rate * pen).item()


@pytest.mark.parametrize("pin", [[], ["--pin", "qk"]], ids=["plain", "pin_qk"])
def test_train_py_run_toy(on_disk, tmp_path, monkeypatch, pin):  # noqa: F811
    """train.py's main with --enc-hidden: groups, counts, suffix, a falling loss, and the checkpoints reload."""
    res, run, seen = spy_train(on_disk, tmp_path, monkeypatch,
                               ["--enc-hidden", str(H), "--rate-cap", "0.2", *pin], tokens=48 * SEQ)
    qn, kn = seen["mods"]
    assert qn.enc_hidden == kn.enc_hidden == H and qn.pin == bool(pin)

    # optimizer: V and W2 with the weight matrices (--lr-mat), v0 with the biases
    has = lambda g, p: any(p is x for x in g["params"])  # noqa: E731
    mats, others = seen["opt"].param_groups
    for mod in (qn, kn):
        assert has(mats, mod.V) and has(mats, mod.W2) and has(mats, mod.W) and not has(mats, mod.v0)
        assert has(others, mod.v0) and has(others, mod.b)
    assert len(others["params"]) == 6 and all(p.ndim > 1 for p in mats["params"])

    # counts, suffix and args
    counts = res["param_counts"]
    for side, heads in (("q", 4), ("k", 2)):
        assert counts[f"{side}.V"] == H * 64 and counts[f"{side}.v0"] == H and counts[f"{side}.W2"] == heads * 2 * HD * H
    assert res["total_params"] == counts["total"] == sum(v for k, v in counts.items() if "." in k)
    assert res["param_budget"] == pytest.approx(counts["total"] / res["native_qk_params"])
    assert res["args"]["enc_hidden"] == H and res["args"]["variant"].endswith(f"ench{H}")

    # W2 starts at zero, so the zero-bias check is still exact; training moves all three
    assert res["init_zero_bias"]["kl_attn_pattern"] < 1e-6
    init, last = load(run / "ckpt_init.pt"), load(run / "ckpt_last.pt")
    for side in ("qn", "kn"):
        assert not init[side]["W2"].any() and last[side]["W2"].abs().max() > 0
        assert not torch.equal(init[side]["V"], last[side]["V"]) and last[side]["v0"].abs().max() > 0
        # V was scaled on the calibration tokens and saved that way
        x = ActCache(on_disk[0] / "cache").read(range(12))[:, 16:].flatten(0, 1).float()[:300]
        assert torch.allclose((x @ init[side]["V"].T).std(0), torch.ones(H), atol=0.2)

    # the training loss falls, and both checkpoints give the run's own numbers when rebuilt
    before, after = local_loss(on_disk, run, "ckpt_init.pt"), local_loss(on_disk, run, "ckpt_last.pt")
    print(f"toy train.py --enc-hidden {H} {' '.join(pin)}: training loss on training sequences {before:.4f} -> {after:.4f}")
    assert after < before
    for name, ev in (("ckpt_init.pt", res["evals"][0]), ("ckpt_last.pt", res["evals"][-1])):
        q2, _, again = reload_and_eval(on_disk, run, name)
        assert q2.enc_hidden == H and not q2.pin
        same_evals(again, ev, rel=1e-4)

    # seen_vs_unseen.py loads it and reproduces the held-out numbers
    from analysis import seen_vs_unseen
    out = tmp_path / "svu.json"
    monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(run), "--cache", str(on_disk[0] / "cache"), "--groups",
                                      "1", "--device", "cpu", "--out", str(out)])
    seen_vs_unseen.main()
    unseen = json.loads(out.read_text())["unseen"]
    for k in ("kl_attn_pattern", "kl_next_token", "attn_output_nmse"):
        assert unseen[k] == pytest.approx(res["evals"][-1][k], rel=1e-5), k


@pytest.mark.parametrize("extra", [["--enc-rank", "8"], ["--act", "jump"], ["--fix-norm"], []],
                         ids=["enc_rank", "jump", "fix_norm", "zero"])
def test_train_py_refuses_combinations_toy(on_disk, tmp_path, monkeypatch, extra):  # noqa: F811
    width = "0" if not extra else str(H)
    with pytest.raises(SystemExit, match="--enc-hidden needs a positive width and does not combine"):
        train_main(on_disk, tmp_path, monkeypatch, ["--enc-hidden", width, *extra])


# --- analysis scripts and the fine-tune ----------------------------------------------------------


@pytest.fixture
def hidden_run(on_disk, tmp_path, monkeypatch):  # noqa: F811
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--enc-hidden", str(H), "--rate-cap", "0.2", "--pin", "qk"])
    return run


def test_firing_rates_counts_the_hidden_read_toy(on_disk, hidden_run, tmp_path, monkeypatch):  # noqa: F811
    from analysis import firing_rates
    root = on_disk[0]
    ck = load(hidden_run / "ckpt_last.pt")
    q, _, _ = reload_and_eval(on_disk, hidden_run)
    x = ActCache(root / "cache").read(range(4))[:, 16:].flatten(0, 1).float()
    with torch.no_grad():
        assert torch.allclose(firing_rates.signal({k: v.float() for k, v in ck["qn"].items()}, x), q.signal(x),
                              atol=1e-5)
        assert torch.equal(firing_rates.fires(ck["qn"], x), q.pre(x) > 0)
    out = tmp_path / "fr.json"
    monkeypatch.setattr(sys, "argv", ["firing_rates.py", str(hidden_run), "--cache", str(root / "cache"), "--seqs", "4",
                                      "--batch-noise", "--batch", "2", "--out", str(out)])
    firing_rates.main()
    fr, = json.loads(out.read_text())
    assert fr["qn"]["neurons_firing_per_token"] > 0
    # --trim works with a hidden layer: the bias comes after the whole read, so lowering it cuts a neuron to the cap
    state = {k: v.float() for k, v in ck["qn"].items()}
    cache, rows = ActCache(root / "cache"), list(range(4))
    rate, n = firing_rates.rates(state, cache, rows, skip=16)
    cap = float(rate.median())                                   # toy: a cap that about half the neurons exceed
    b = firing_rates.trimmed_bias(state, cache, rows, rate, cap, skip=16)
    after, _ = firing_rates.rates({**state, "b": b}, cache, rows, skip=16)
    over = rate > cap
    assert over.any() and (after <= cap + 1e-6).all()
    assert torch.equal(b[~over], state["b"][~over])              # neurons under the cap keep their bias
    assert (after[over] >= cap - 1.5 / n).all()                  # cut back to the cap, not below it


def test_forward_based_scripts_run_toy(on_disk, hidden_run, tmp_path, monkeypatch):  # noqa: F811
    """per_head_kl, pair_metrics, export_explorer and constant_part call the module's own forward."""
    from analysis import constant_part, export_explorer, pair_metrics, per_head_kl
    root = on_disk[0]
    last = json.loads((hidden_run / "results.json").read_text())["evals"][-1]
    threads = torch.get_num_threads()

    out = tmp_path / "phk.json"
    monkeypatch.setattr(sys, "argv", ["per_head_kl.py", str(hidden_run), "--cache", str(root / "cache"), "--out", str(out)])
    per_head_kl.main()
    torch.set_grad_enabled(True)
    assert np.isfinite(json.loads(out.read_text())["runs"][0]["mean"])

    out = tmp_path / "pm.json"
    monkeypatch.setattr(pair_metrics, "MIN_ATTN", 0.05)  # toy attention is flat; KL_TOL stays: results.json is real
    monkeypatch.setattr(sys, "argv", ["pair_metrics.py", str(hidden_run), "--cache", str(root / "cache"), "--out", str(out)])
    pair_metrics.main()
    r, = json.loads(out.read_text())["checkpoints"].values()
    assert r["kl_attn_pattern_in_results"] == pytest.approx(last["kl_attn_pattern"]) and r["pair_share_largest_error"] < 1e-4

    out = tmp_path / "e.json"
    monkeypatch.setattr(sys, "argv", ["export_explorer.py", str(hidden_run), "--out", str(out), "--device", "cpu",
                                      "--cache", str(root / "cache"), "--passages", "2", "--passage-tokens", "24",
                                      "--explore-heads", "2", "--cells", "160", "--wiring-cells", "40",
                                      "--corpus-tokens", str(10 * SEQ)])
    export_explorer.main()
    assert json.loads(out.read_text())["meta"]["toy"] is True

    out = tmp_path / "cp.json"
    monkeypatch.setattr(sys, "argv", ["constant_part.py", "--cache", str(root / "cache"), "--runs", str(hidden_run),
                                      "--docs", "2", "--seqs", "4", "--out", str(out)])
    constant_part.main()
    torch.set_grad_enabled(True)
    torch.set_num_threads(threads)
    assert np.isfinite(json.loads(out.read_text())["runs"][0]["kl_attn_pattern"]["as_saved"])


@pytest.mark.parametrize("script", ["reader_health", "compress_posthoc", "reading_path"])
def test_scripts_that_read_w_alone_refuse_toy(on_disk, hidden_run, tmp_path, monkeypatch, script):  # noqa: F811
    from importlib import import_module
    mod = import_module(f"analysis.{script}")
    cache, out = str(on_disk[0] / "cache"), tmp_path / "out.json"
    argv = {"reader_health": [str(hidden_run), "--cache", cache, "--out", str(out)],
            "compress_posthoc": [str(hidden_run), "--cache", cache, "--out", str(out)],
            "reading_path": ["--cache", cache, "--full", str(hidden_run), "--out", str(out)]}[script]
    monkeypatch.setattr(sys, "argv", [script, *argv])
    with pytest.raises(SystemExit, match=f"{script}.py does not support checkpoints with a hidden encoder layer"):
        mod.main()
    assert not out.exists()


def test_finetune_trains_the_hidden_layer_only_with_all_toy(on_disk, hidden_run, tmp_path, monkeypatch):  # noqa: F811
    a = load(hidden_run / "ckpt_last.pt")
    res, ft = finetune(on_disk, tmp_path, monkeypatch, hidden_run)                       # --train dec
    b = load(ft / "ckpt_last.pt")
    for k in ("V", "v0", "W2", "W", "b"):
        assert torch.equal(a["qn"][k], b["qn"][k]), k
    assert not torch.equal(a["qn"]["D"], b["qn"]["D"])
    same_evals(res["evals"][0], json.loads((hidden_run / "results.json").read_text())["evals"][-1])
    _, ft = finetune(on_disk, tmp_path, monkeypatch, hidden_run, ["--train", "all"], out="ft_all")
    c = load(ft / "ckpt_last.pt")
    for k in ("V", "v0", "W2"):
        assert not torch.equal(a["qn"][k], c["qn"][k]), k
