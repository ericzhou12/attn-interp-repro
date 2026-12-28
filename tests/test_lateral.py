"""--lateral: the neurons fire in two passes over the same read u, z1 = relu(std1(u) + b), then
pre = std2(u + S z1) + b, with a per-head neuron-to-neuron matrix S that starts at zero (one step of learned iterative
sparse coding). Tiny random models and made-up tensors only: every number here is toy and says nothing about real
models."""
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
from qkn.neurons import CapController, PIN_EPS, init_split_sign_ica, make_neurons, n_params
from test_enc_hidden import local_loss, spy_train
from test_finetune_e2e import finetune, load
from test_pin_jump import assert_same_function, reload_and_eval, same_evals, toy_train, train_main
from test_smoke import HD, SEQ, on_disk, setup  # noqa: F401 (fixtures)

LAT = ["--lateral"]


def toy_pair(attn, calib, pin=False, lateral=True, rate=0.2, enc_hidden=None, out_bias=False, seed=0):
    """Split-sign ICA (query, key) modules, calibrated; S is still zero."""
    torch.manual_seed(seed)
    kw = dict(pin=pin, lateral=lateral, enc_hidden=enc_hidden, out_bias=out_bias)
    qn, kn = make_neurons(64, 4, HD, 2 * HD, **kw), make_neurons(64, 2, HD, 2 * HD, **kw)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=None)
    for mod in (qn, kn):
        if enc_hidden is not None:
            mod.scale_hidden(calib)
        mod.calibrate(calib, rate)
    return qn, kn


def randomise_s(*mods, scale=0.3, seed=1):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in mods:
            mod.S.copy_(torch.randn(mod.S.shape, generator=gen) * scale / mod.n_neurons ** 0.5)


def by_hand(mod, x):
    """The two passes written out from the module's tensors, eval mode: (z1, final pre)."""
    u = torch.einsum("...d,hnd->...hn", x, mod.W)
    if mod.enc_hidden is not None:
        u = u + torch.einsum("...k,hnk->...hn", F.gelu(x @ mod.V.T + mod.v0), mod.W2)
    s1 = (u - mod.pin1_mean) / (mod.pin1_var + PIN_EPS).sqrt() if mod.pin else u
    z1 = F.relu(s1 * mod.lat_scale + mod.lat_shift + mod.b)
    v = u + torch.einsum("...hm,hnm->...hn", z1, mod.S)
    s2 = (v - mod.pin_mean) / (mod.pin_var + PIN_EPS).sqrt() if mod.pin else v
    return z1, s2 + mod.b


# --- the module ----------------------------------------------------------------------------------


@pytest.mark.parametrize("pin", [False, True])
def test_option_off_keeps_keys_and_draws_toy(pin):
    torch.manual_seed(0)
    off = make_neurons(8, 2, 4, 6, pin=pin)
    torch.manual_seed(0)
    on = make_neurons(8, 2, 4, 6, pin=pin, lateral=True)
    want = {"W", "b", "D", "g"} | ({"pin_mean", "pin_var"} if pin else set())
    assert set(off.state_dict()) == want and not off.lateral and not hasattr(off, "S")
    assert set(on.state_dict()) == want | {"S", "lat_scale", "lat_shift"} | ({"pin1_mean", "pin1_var"} if pin else set())
    assert on.S.shape == (2, 6, 6) and not on.S.any()
    assert torch.equal(on.lat_scale, torch.ones(2, 6)) and not on.lat_shift.any()
    # S draws no random numbers, so the rest starts exactly as without the option
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items())
    assert n_params(on) == n_params(off) + 2 * 6 * 6       # the buffers are not parameters
    assert off.encoder_params() == [off.W]
    assert [p is q for p, q in zip(on.encoder_params(), [on.W, on.S])] == [True, True]
    assert len(on.encoder_params()) == 2
    both = make_neurons(8, 2, 4, 6, enc_hidden=5, lateral=True)
    assert [p is q for p, q in zip(both.encoder_params(), [both.W, both.V, both.W2, both.v0, both.S])] == [True] * 5


def test_refused_module_combinations_toy():
    for kw in (dict(enc_rank=3), dict(act="jump"), dict(experts=2)):
        with pytest.raises(ValueError, match="lateral works with the full encoder"):
            make_neurons(8, 2, 4, 6, lateral=True, **kw)


@pytest.mark.parametrize("pin", [False, True])
def test_zero_s_equals_option_off_toy(setup, pin):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    on, off = toy_pair(attn, calib, pin), toy_pair(attn, calib, pin, lateral=False)
    for a, b in zip(on, off):
        for k, v in b.state_dict().items():
            assert torch.allclose(a.state_dict()[k], v, atol=1e-6), k   # same init, calibration and statistics
        if pin:  # with S = 0 both passes read the same u, so their statistics agree
            assert torch.allclose(a.pin1_mean, a.pin_mean) and torch.allclose(a.pin1_var, a.pin_var)
        for training in (True, False):
            a.train(training); b.train(training)
            with torch.no_grad():
                assert torch.allclose(a(h), b(h), atol=1e-5)
                assert torch.allclose(a.last_pre, b.last_pre, atol=1e-5)
    # and the zero-bias ICA init is still exact with the option on
    qn, kn = toy_pair(attn, calib)
    for mod in (qn, kn):
        mod.b.data.zero_()
    with torch.no_grad():
        assert torch.allclose(qn(h), F.linear(h, query_weight(attn)), atol=1e-4)
        assert torch.allclose(kn(h), attn.k_proj(h), atol=1e-4)


def test_hand_set_s_switches_neurons_off_and_on_toy():
    """Neuron 0 reads x0. Neuron 1 reads x1 and is inhibited by neuron 0; neuron 2 reads -x1 and is excited by it."""
    mod = make_neurons(2, 1, 2, 3, lateral=True)
    with torch.no_grad():
        mod.W.copy_(torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]]))
        mod.b.fill_(-0.5)
        mod.S.zero_()
        mod.S[0, 1, 0] = -10.0
        mod.S[0, 2, 0] = 10.0
        mod.D.copy_(torch.eye(3, 2)[None])
    x = torch.tensor([[1.0, 1.0], [0.0, 1.0]])   # token 0: neuron 0 fires in pass 1; token 1: it does not
    with torch.no_grad():
        out = mod(x)
        z1 = mod._first_pass(mod._linear(x))
    assert torch.equal(z1[:, 0, 0] > 0, torch.tensor([True, False]))
    assert torch.equal(z1[:, 0, 1] > 0, torch.tensor([True, True]))      # neuron 1's own first guess: on both times
    assert torch.equal(z1[:, 0, 2] > 0, torch.tensor([False, False]))    # neuron 2's: off both times
    fired = mod.last_pre > 0
    assert torch.equal(fired[:, 0, 1], torch.tensor([False, True]))   # switched off where neuron 0 fired
    assert torch.equal(fired[:, 0, 2], torch.tensor([True, False]))   # switched on where neuron 0 fired
    # last_pre is the final pass's: 1 - 10 * 0.5 - 0.5 and -1 + 10 * 0.5 - 0.5 on token 0
    assert torch.allclose(mod.last_pre[0, 0], torch.tensor([0.5, -4.5, 3.5]))
    assert torch.allclose(mod.last_pre[1, 0], torch.tensor([-0.5, 0.5, -1.5]))
    assert torch.allclose(mod.pre(x), mod.last_pre) and torch.allclose(mod.signal(x) + mod.b, mod.last_pre)
    z = F.relu(mod.last_pre)
    assert torch.allclose(out, torch.einsum("thn,hnk->thk", z, mod.directions()).flatten(-2))


@pytest.mark.parametrize("pin", [False, True])
def test_two_passes_match_by_hand_toy(setup, pin):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    for enc_hidden in (None, 8):
        qn, _ = toy_pair(attn, calib, pin, enc_hidden=enc_hidden)
        randomise_s(qn, scale=1.0)
        with torch.no_grad():
            if enc_hidden:
                qn.W2.normal_(0, 0.1)
            qn.eval()
            z1, pre = by_hand(qn, h)
            assert torch.allclose(qn.pre(h), pre, atol=1e-5)
            qn(h)
            assert torch.allclose(qn.last_pre, pre, atol=1e-5)
            # the second pass changes which neurons fire
            assert ((z1 > 0) != (pre > 0)).any()


def test_gradients_reach_s_toy(setup):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, pos = block_inputs(model, layer, ids[:4])
    _, lp_n = attn_forward(attn, h, pos)

    def loss(qn, kn):
        return pattern_kl(lp_n.double(), attn_forward(attn, h, pos, qn, kn)[1].double()).mean()

    # at the start S = 0, and it still gets a gradient (the first pass's z1 is not zero)
    qn, kn = toy_pair(attn, calib)
    loss(qn, kn).backward()
    for mod in (qn, kn):
        assert mod.S.grad.abs().max() > 0
    # once S has moved too; the gradient agrees with a finite difference
    qn, kn = toy_pair(attn, calib)
    randomise_s(qn, kn)
    loss(qn, kn).backward()
    for mod in (qn, kn):
        p = mod.S
        assert p.grad.abs().max() > 0 and mod.W.grad.abs().max() > 0
        step = 1e-3 * p.grad / p.grad.norm()
        with torch.no_grad():
            p += step; up = loss(qn, kn).item()
            p -= 2 * step; down = loss(qn, kn).item()
            p += step
        assert (up - down) / 2e-3 == pytest.approx(p.grad.norm().item(), rel=0.05)


@pytest.mark.parametrize("pin", [False, True])
def test_calibrate_hits_the_final_rate_with_nonzero_s_toy(setup, pin):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, kn = toy_pair(attn, calib, pin)
    for mod in (qn, kn):
        randomise_s(mod, scale=2.0)
        mod.eval()
        with torch.no_grad():
            before = (mod.pre(calib) > 0).float().mean(0)
        mod.calibrate(calib, 0.07)
        with torch.no_grad():
            rate = (mod.pre(calib) > 0).float().mean(0)
            if pin:  # pass 1's statistics are those of u, pass 2's those of u + S z1 under the kept bias
                u = mod._linear(calib)
                assert torch.allclose(mod.pin1_mean, u.mean(0), atol=1e-5)
                v = mod._second_read(u)
                assert torch.allclose(mod.pin_mean, v.mean(0), atol=1e-5)
                assert torch.allclose(mod.pin_var, v.var(0, unbiased=False), rtol=1e-4, atol=1e-6)
        print(f"toy calibrate with S random: final rate {before.mean():.3f} -> mean {rate.mean():.4f}, "
              f"max error {(rate - 0.07).abs().max():.4f}")
        assert (before - 0.07).abs().max() > 0.01            # the random S had moved the rates off the target
        # every neuron within 6 of the 1,536 tokens: one neuron's flip moves the others, so the rates are coupled and
        # need not all be hit to the token
        assert torch.allclose(rate, torch.full_like(rate, 0.07), atol=0.004)
        assert abs(rate.mean().item() - 0.07) < 0.001


@pytest.mark.parametrize("enc_hidden", [None, 8])
def test_pinned_module_folds_exactly_toy(setup, enc_hidden):  # noqa: F811
    model, attn, ids, calib, layer = setup
    qn, kn = toy_pair(attn, calib, pin=True, enc_hidden=enc_hidden, out_bias=True)
    randomise_s(qn, kn, scale=1.0)
    hist = toy_train(setup, qn, kn, 20)          # so that the running statistics are not the calibration ones
    assert np.isfinite(hist).all()
    h, _ = block_inputs(model, layer, ids[:4])
    for mod in (qn, kn):
        mod.eval()
        assert not torch.allclose(mod.pin1_mean, mod.pin_mean, atol=1e-3)   # the two passes' statistics differ
        f = mod.folded()
        assert type(f) is type(mod) and not f.pin and f.lateral
        assert set(f.state_dict()) == {"W", "b", "D", "g", "c", "S", "lat_scale", "lat_shift"} | (
            {"V", "v0", "W2"} if enc_hidden else set())
        assert not torch.equal(f.S, mod.S) and not torch.allclose(f.lat_scale, torch.ones_like(f.lat_scale))
        with torch.no_grad():
            assert_same_function(f, mod, h)
            assert torch.allclose(f._first_pass(f._linear(h)), mod._first_pass(mod._linear(h)), atol=1e-4)
        assert f.folded() is f
    unpinned, _ = toy_pair(attn, calib)
    assert unpinned.folded() is unpinned


def test_training_lowers_loss_and_moves_s_toy(setup):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, kn = toy_pair(attn, calib, pin=True)
    hist = toy_train(setup, qn, kn, 150)
    print(f"toy training with lateral weights: fit {hist[0]:.4f} -> {hist[-1]:.4f}")
    assert np.isfinite(hist).all() and hist[-1] < 0.8 * hist[0]
    assert qn.S.abs().max() > 0 and kn.S.abs().max() > 0


@pytest.mark.parametrize("pin", [False, True])
def test_cap_controller_holds_the_final_rate_toy(setup, pin):  # noqa: F811
    """The controller reads last_pre, which is the second pass's: with a large S, the rate it holds is the final one."""
    model, attn, ids, calib, layer = setup
    qn, _ = toy_pair(attn, calib, pin)
    randomise_s(qn, scale=2.0)
    h, _ = block_inputs(model, layer, ids)
    ctl = CapController(qn, 0.2, gain=0.2)
    qn.train()
    with torch.no_grad():
        for _ in range(150):
            qn(h)
            ctl.step()
        qn.eval()
        rate = (qn.pre(h[:, 1:].flatten(0, 1)) > 0).float().mean(0)
    print(f"toy controller with S random: final rate mean {rate.mean():.4f}, median abs error "
          f"{(rate - 0.2).abs().median():.4f}")
    assert abs(rate.mean().item() - 0.2) < 0.02 and (rate - 0.2).abs().median() < 0.03


@pytest.mark.parametrize("pin", ["none", "qk"])
def test_checkpoint_round_trip_toy(setup, tmp_path, pin):  # noqa: F811
    import train
    model, attn, ids, calib, layer = setup
    qn, kn = toy_pair(attn, calib, pin == "qk")
    randomise_s(qn, kn)
    if pin == "qk":
        toy_train(setup, qn, kn, 5)
    args = Namespace(layer=layer, neurons_per_head=None, enc_rank=None, freeze_proj=False, act="relu", jump_eps=None,
                     pin=pin, out_bias=False, enc_hidden=None, lateral=True)
    train.save_ckpt(qn, kn, args, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt")
    assert {"S", "lat_scale", "lat_shift"} <= set(ck["qn"]) and ck["args"]["lateral"] is True
    assert not any(k.startswith("pin") for k in ck["qn"])
    _, q2, k2 = train.build_from_args(model, ck["args"])
    q2.load_state_dict(ck["qn"]); k2.load_state_dict(ck["kn"])
    assert q2.lateral and k2.lateral and not q2.pin
    same_evals(evaluate(model, layer, qn.folded(), kn.folded(), ids[:4], skip=8),
               evaluate(model, layer, q2, k2, ids[:4], skip=8))
    # args saved before the option existed build modules without it
    _, q3, k3 = train.build_from_args(model, {k: v for k, v in ck["args"].items() if k != "lateral"})
    assert not q3.lateral and not hasattr(k3, "S")


# --- train.py ------------------------------------------------------------------------------------


def test_variant_suffix_and_description_toy():
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(None, None, False, 128, "qk", lateral=True) == "_pinqk_lat"
    assert train.variant_suffix(None, None, False, 128, "qk", enc_hidden=1024, cap_mode="control", rate_cap_k=0.05,
                                lateral=True) == "_pinqk_ench1024_capctl_capk0.05_lat"
    assert "two passes" not in train.describe_variant(make_neurons(64, 2, HD, 2 * HD))
    assert "two passes" in train.describe_variant(make_neurons(64, 2, HD, 2 * HD, lateral=True))


TRAIN_RUNS = {"plain": [], "pin_qk": ["--pin", "qk"],
              "hidden_control": ["--pin", "qk", "--enc-hidden", "8", "--cap-mode", "control"]}


@pytest.mark.parametrize("extra", list(TRAIN_RUNS.values()), ids=list(TRAIN_RUNS))
def test_train_py_run_toy(on_disk, tmp_path, monkeypatch, extra):  # noqa: F811
    """train.py's main with --lateral: groups, counts, suffix, a falling loss, and the checkpoints reload."""
    res, run, seen = spy_train(on_disk, tmp_path, monkeypatch, [*LAT, "--rate-cap", "0.2", *extra], tokens=48 * SEQ)
    qn, kn = seen["mods"]
    assert qn.lateral and kn.lateral and qn.pin == ("--pin" in extra)
    hidden, control = "--enc-hidden" in extra, "control" in extra

    # optimizer: S with the weight matrices
    has = lambda g, p: any(p is x for x in g["params"])  # noqa: E731
    mats, others = seen["opt"].param_groups
    for mod in (qn, kn):
        assert has(mats, mod.S) and has(mats, mod.W) and not has(others, mod.S)
    assert all(p.ndim > 1 for p in mats["params"])
    assert len(mats["params"]) == 2 * (3 + 2 * hidden)

    # counts, suffix and args
    counts = res["param_counts"]
    for side, heads in (("q", 4), ("k", 2)):
        assert counts[f"{side}.S"] == heads * (2 * HD) ** 2
    assert res["total_params"] == counts["total"] == sum(v for k, v in counts.items() if "." in k)
    assert res["args"]["lateral"] is True and res["args"]["variant"].endswith("lat")

    # S starts at zero, so the zero-bias check is still exact; training moves it
    assert res["init_zero_bias"]["kl_attn_pattern"] < 1e-6
    init, last = load(run / "ckpt_init.pt"), load(run / "ckpt_last.pt")
    for side in ("qn", "kn"):
        assert not init[side]["S"].any() and last[side]["S"].abs().max() > 0
        assert not any(k.startswith("pin") for k in last[side])

    # the training loss falls (with the controller, the loss has no rate term), and the checkpoints give the run's
    # own numbers when rebuilt
    w_rate = 0.0 if control else 100.0
    before, after = (local_loss(on_disk, run, n, w_rate) for n in ("ckpt_init.pt", "ckpt_last.pt"))
    print(f"toy train.py --lateral {' '.join(extra)}: training loss on training sequences {before:.4f} -> {after:.4f}")
    assert after < before
    for name, ev in (("ckpt_init.pt", res["evals"][0]), ("ckpt_last.pt", res["evals"][-1])):
        q2, _, again = reload_and_eval(on_disk, run, name)
        assert q2.lateral and not q2.pin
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


def test_train_py_other_combinations_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """--pin k, --out-bias, fewer neurons and a separate key cap, all with --lateral."""
    n = HD
    res, run = train_main(on_disk, tmp_path, monkeypatch, [*LAT, "--pin", "k", "--out-bias", "--neurons-per-head",
                                                           str(n), "--rate-cap", "0.2", "--rate-cap-k", "0.15"])
    assert res["args"]["variant"] == f"n{n}_pink_obias_capk0.15_lat"
    assert res["param_counts"]["k.S"] == 2 * n * n and np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    assert res["evals"][0]["k_firing_rate_mean"] == pytest.approx(0.15, abs=0.03)
    q2, k2, again = reload_and_eval(on_disk, run)
    assert q2.lateral and q2.out_bias and q2.n_neurons == n and not k2.pin
    same_evals(again, res["evals"][-1], rel=1e-4)


@pytest.mark.parametrize("extra", [["--enc-rank", "8"], ["--act", "jump"], ["--fix-norm"], ["--experts", "2"]],
                         ids=["enc_rank", "jump", "fix_norm", "experts"])
def test_train_py_refuses_combinations_toy(on_disk, tmp_path, monkeypatch, extra):  # noqa: F811
    with pytest.raises(SystemExit, match="--lateral works with the full encoder and --act relu only"):
        train_main(on_disk, tmp_path, monkeypatch, [*LAT, *extra])


# --- analysis scripts and the fine-tune ----------------------------------------------------------


@pytest.fixture
def lateral_run(on_disk, tmp_path, monkeypatch):  # noqa: F811
    _, run = train_main(on_disk, tmp_path, monkeypatch, [*LAT, "--rate-cap", "0.2", "--pin", "qk"], tokens=48 * SEQ)
    return run


def test_firing_rates_counts_the_second_pass_toy(on_disk, lateral_run, tmp_path, monkeypatch):  # noqa: F811
    from analysis import firing_rates
    root = on_disk[0]
    ck = load(lateral_run / "ckpt_last.pt")
    q, _, _ = reload_and_eval(on_disk, lateral_run)
    x = ActCache(root / "cache").read(range(4))[:, 16:].flatten(0, 1).float()
    with torch.no_grad():
        assert torch.allclose(firing_rates.signal({k: v.float() for k, v in ck["qn"].items()}, x), q.signal(x),
                              atol=1e-5)
        assert torch.equal(firing_rates.fires(ck["qn"], x), q.pre(x) > 0)
        # and differs from what W x alone would say
        plain = {k: v for k, v in ck["qn"].items() if k not in ("S", "lat_scale", "lat_shift")}
        assert not torch.equal(firing_rates.fires(plain, x), q.pre(x) > 0)
    out = tmp_path / "fr.json"
    monkeypatch.setattr(sys, "argv", ["firing_rates.py", str(lateral_run), "--cache", str(root / "cache"), "--seqs", "4",
                                      "--batch-noise", "--batch", "2", "--out", str(out)])
    firing_rates.main()
    fr, = json.loads(out.read_text())
    assert fr["qn"]["neurons_firing_per_token"] > 0
    # --trim works with two passes: it repeats the cut until no neuron is over the cap on the counted sequences
    state = {k: v.float() for k, v in ck["qn"].items()}
    cache, rows = ActCache(root / "cache"), list(range(4))
    rate, n = firing_rates.rates(state, cache, rows, skip=16)
    cap = float(rate.median())                                   # toy: a cap that about half the neurons exceed
    b = firing_rates.trimmed_bias(state, cache, rows, rate, cap, skip=16)
    after, _ = firing_rates.rates({**state, "b": b}, cache, rows, skip=16)
    assert (rate > cap).any() and (after <= cap + 1e-6).all()
    assert (b <= state["b"]).all()


def test_forward_based_scripts_run_toy(on_disk, lateral_run, tmp_path, monkeypatch):  # noqa: F811
    """per_head_kl, pair_metrics, export_explorer and constant_part call the module's own forward."""
    from analysis import constant_part, export_explorer, pair_metrics, per_head_kl
    root = on_disk[0]
    last = json.loads((lateral_run / "results.json").read_text())["evals"][-1]
    threads = torch.get_num_threads()

    out = tmp_path / "phk.json"
    monkeypatch.setattr(sys, "argv", ["per_head_kl.py", str(lateral_run), "--cache", str(root / "cache"), "--out", str(out)])
    per_head_kl.main()
    torch.set_grad_enabled(True)
    assert np.isfinite(json.loads(out.read_text())["runs"][0]["mean"])

    out = tmp_path / "pm.json"
    monkeypatch.setattr(pair_metrics, "MIN_ATTN", 0.05)  # toy attention is flat; KL_TOL stays: results.json is real
    monkeypatch.setattr(sys, "argv", ["pair_metrics.py", str(lateral_run), "--cache", str(root / "cache"), "--out", str(out)])
    pair_metrics.main()
    r, = json.loads(out.read_text())["checkpoints"].values()
    assert r["kl_attn_pattern_in_results"] == pytest.approx(last["kl_attn_pattern"]) and r["pair_share_largest_error"] < 1e-4

    out = tmp_path / "e.json"
    monkeypatch.setattr(sys, "argv", ["export_explorer.py", str(lateral_run), "--out", str(out), "--device", "cpu",
                                      "--cache", str(root / "cache"), "--passages", "2", "--passage-tokens", "24",
                                      "--explore-heads", "2", "--cells", "160", "--wiring-cells", "40",
                                      "--corpus-tokens", str(10 * SEQ)])
    export_explorer.main()
    assert json.loads(out.read_text())["meta"]["toy"] is True

    out = tmp_path / "cp.json"
    monkeypatch.setattr(sys, "argv", ["constant_part.py", "--cache", str(root / "cache"), "--runs", str(lateral_run),
                                      "--docs", "2", "--seqs", "4", "--out", str(out)])
    constant_part.main()
    torch.set_grad_enabled(True)
    torch.set_num_threads(threads)
    assert np.isfinite(json.loads(out.read_text())["runs"][0]["kl_attn_pattern"]["as_saved"])


@pytest.mark.parametrize("script", ["reader_health", "compress_posthoc", "reading_path"])
def test_scripts_that_read_w_alone_refuse_toy(on_disk, lateral_run, tmp_path, monkeypatch, script):  # noqa: F811
    from importlib import import_module
    mod = import_module(f"analysis.{script}")
    cache, out = str(on_disk[0] / "cache"), tmp_path / "out.json"
    argv = {"reader_health": [str(lateral_run), "--cache", cache, "--out", str(out)],
            "compress_posthoc": [str(lateral_run), "--cache", cache, "--out", str(out)],
            "reading_path": ["--cache", cache, "--full", str(lateral_run), "--out", str(out)]}[script]
    name = "reading_path.py --full" if script == "reading_path" else f"{script}.py"
    monkeypatch.setattr(sys, "argv", [script, *argv])
    with pytest.raises(SystemExit, match=f"{name} does not support checkpoints whose neurons fire in two passes"):
        mod.main()
    assert not out.exists()


def test_finetune_trains_s_only_with_all_toy(on_disk, lateral_run, tmp_path, monkeypatch):  # noqa: F811
    a = load(lateral_run / "ckpt_last.pt")
    res, ft = finetune(on_disk, tmp_path, monkeypatch, lateral_run)                       # --train dec
    b = load(ft / "ckpt_last.pt")
    for k in ("S", "W", "b", "lat_scale", "lat_shift"):
        assert torch.equal(a["qn"][k], b["qn"][k]), k
    assert not torch.equal(a["qn"]["D"], b["qn"]["D"])
    same_evals(res["evals"][0], json.loads((lateral_run / "results.json").read_text())["evals"][-1])
    _, ft = finetune(on_disk, tmp_path, monkeypatch, lateral_run, ["--train", "all"], out="ft_all")
    c = load(ft / "ckpt_last.pt")
    assert not torch.equal(a["qn"]["S"], c["qn"]["S"]) and not torch.equal(a["kn"]["S"], c["kn"]["S"])
    assert torch.equal(a["qn"]["lat_scale"], c["qn"]["lat_scale"])   # buffers: fixed in the plain form
