"""--experts: each head's neurons split into blocks, a trained router sends each token to one of them. Tiny random
models and made-up tensors only: every number here is toy and says nothing about real models."""
import json
import re
import sys
from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

import qkn.neurons as N
from qkn.attn import attn_forward, block_inputs, pattern_kl, query_weight
from qkn.cache import ActCache
from qkn.metrics import evaluate
from qkn.neurons import balance_penalty, init_split_sign_ica, make_neurons, rate_cap_penalty
from test_pin_jump import reload_and_eval as reload_heldout, same_evals, train_main
from test_smoke import HD, SEQ, on_disk, setup  # noqa: F401 (fixtures)

E = 4
FULL = E * 2 * HD  # one complete split-sign basis per block


def reload_and_eval(on_disk, run, name, ids):  # noqa: F811
    """A checkpoint rebuilt through build_from_args, and its evaluate numbers on ids."""
    import train
    from transformers import AutoModelForCausalLM
    root, layer, _ = on_disk
    ck = torch.load(run / name, map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    _, qn, kn = train.build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    return qn, kn, evaluate(model, layer, qn, kn, ids, skip=8)


def toy_pair(attn, calib, pin=False, rate=0.05, n=FULL, experts=E):
    qn = make_neurons(64, 4, HD, n, pin=pin, experts=experts)
    kn = make_neurons(64, 2, HD, n, pin=pin, experts=experts)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=rate)
    return (qn, query_weight(attn)), (kn, attn.k_proj.weight)


def block_of(mod, x):
    """The routed block per (token, head)."""
    with torch.no_grad():
        return mod.route(x).argmax(-1)


def neuron_block(mod):
    return torch.arange(mod.n_neurons) // (mod.n_neurons // mod.experts)


# --- the module ----------------------------------------------------------------------------------


@pytest.mark.parametrize("pin", [False, True])
def test_option_off_leaves_the_module_alone_toy(pin):
    torch.manual_seed(0)
    old = make_neurons(8, 2, 4, 16, pin=pin)
    torch.manual_seed(0)
    off = make_neurons(8, 2, 4, 16, pin=pin, experts=None)
    torch.manual_seed(0)
    on = make_neurons(8, 2, 4, 16, pin=pin, experts=4)
    assert set(off.state_dict()) == set(old.state_dict()) and not hasattr(off, "R")
    assert all(torch.equal(v, off.state_dict()[k]) for k, v in old.state_dict().items())
    assert set(on.state_dict()) == set(off.state_dict()) | {"R", "r0"}
    # the router draws no random numbers, so everything else starts the same
    assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items())
    assert on.R.shape == (2, 4, 8) and on.r0.shape == (2, 4) and off.router_params() == []
    x = torch.randn(3, 5, 8)
    for training in (True, False):
        old.train(training); off.train(training)
        assert torch.equal(old(x), off(x)) and torch.equal(old.last_pre, off.last_pre)


def test_bad_settings_are_refused_toy():
    for bad, match in (({"experts": 1}, "experts"), ({"experts": 3}, "divide"),
                       ({"experts": 2, "enc_rank": 2}, "full encoder"), ({"experts": 2, "act": "jump"}, "relu"),
                       ({"experts": 2, "enc_hidden": 8}, "enc_hidden")):
        with pytest.raises(ValueError, match=match):
            make_neurons(8, 2, 4, 16, **bad)


def test_each_block_alone_reproduces_the_head_toy(setup):  # noqa: F811
    """1 basis per block and zero biases: whichever block the router picks, the output is the native vector."""
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    for mod, weight in toy_pair(attn, calib, rate=None):
        native = F.linear(h, weight)
        with torch.no_grad():
            assert torch.allclose(mod(h), native, atol=1e-4)            # the router's own choice
            assert len(block_of(mod, h).unique()) == E                  # which does use every block
            R, r0 = mod.R.clone(), mod.r0.clone()
            for e in range(E):
                mod.R.zero_(); mod.r0.zero_(); mod.r0[:, e] = 1.0       # every token to block e
                assert torch.allclose(mod(h), native, atol=1e-4), e
                assert (mod.last_pre[..., neuron_block(mod) != e] == 0).all()
            mod.R.copy_(R); mod.r0.copy_(r0)
    # zero-bias attention is exact too
    (qn, _), (kn, _) = toy_pair(attn, calib, rate=None)
    res = evaluate(model, layer, qn, kn, ids[:8], skip=8)
    assert res["kl_attn_pattern"] < 1e-6 and res["kl_next_token"] < 1e-6


@pytest.mark.parametrize("pin", [False, True])
def test_only_the_routed_block_fires_toy(setup, pin):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    for mod, _ in toy_pair(attn, calib, pin=pin, rate=0.3):
        for training in (True, False):
            mod.train(training)
            with torch.no_grad():
                out = mod(h)
                mine = block_of(mod, h)[..., None] == neuron_block(mod)  # (..., heads, neurons)
                assert (mod.last_pre[~mine] <= 0).all() and (mod.last_pre[mine] > 0).any()
                z = F.relu(mod.last_pre)
                assert torch.allclose(out, torch.einsum("...hn,hnk->...hk", z, mod.directions()).flatten(-2))
                # pre() agrees with the forward pass (it reads the same routing and statistics)
                assert torch.allclose(mod.pre(h), mod.last_pre, atol=1e-5)
                assert mod.last_route.sum(-1).eq(1).all()


@pytest.mark.parametrize("pin", [False, True])
def test_calibrate_hits_the_cap_over_all_tokens_with_equal_shares_toy(setup, pin):  # noqa: F811
    model, attn, ids, calib, layer = setup
    cap = 0.05
    for mod, _ in toy_pair(attn, calib, pin=pin, rate=cap):
        mod.eval()
        with torch.no_grad():
            share = F.one_hot(block_of(mod, calib), E).float().mean(0)   # (heads, E)
            assert (share - 1 / E).abs().max() < 0.01, share
            rate = (mod.pre(calib) > 0).float().mean(0)
            assert torch.allclose(rate, torch.full_like(rate, cap), atol=0.005)
            # about E x cap of its own block's tokens
            print(f"toy: firing per head per token {(mod.pre(calib) > 0).float().sum(-1).mean():.2f}, "
                  f"cap x neurons {cap * mod.n_neurons:.2f}")
            if pin:  # running statistics over the tokens routed to the neuron's block only
                u, blk = mod._linear(calib), block_of(mod, calib)
                for hh in range(mod.n_heads):
                    for e in range(E):
                        rows = neuron_block(mod) == e
                        sel = u[blk[:, hh] == e, hh][:, rows]
                        assert torch.allclose(mod.pin_mean[hh, rows], sel.mean(0), atol=1e-5)
                        assert torch.allclose(mod.pin_var[hh, rows], sel.var(0, unbiased=False), rtol=1e-4,
                                              atol=1e-6)


def test_smaller_blocks_and_fewer_neurons_toy(setup):  # noqa: F811
    """Blocks of fewer than 2 x head_dim neurons keep each block's highest-variance axes; still calibrated."""
    model, attn, ids, calib, layer = setup
    for mod, _ in toy_pair(attn, calib, rate=0.1, n=2 * HD):
        with torch.no_grad():
            rate = (mod.pre(calib) > 0).float().mean(0)
        assert torch.allclose(rate, torch.full_like(rate, 0.1), atol=0.01)


def test_pinned_batch_statistics_use_the_routed_tokens_toy(setup):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:8])
    (mod, _), _ = toy_pair(attn, calib, pin=True, rate=0.1)
    mod.train()
    with torch.no_grad():
        u = mod._linear(h)[:, 1:]
        blk = block_of(mod, h)[:, 1:]
        s = mod.signal(h)[:, 1:]
    hh, e = 1, 2
    rows = neuron_block(mod) == e
    sel = blk[..., hh] == e
    v = u[..., hh, :][..., rows][sel]
    want = (v - v.mean(0)) / (v.var(0, unbiased=False) + N.PIN_EPS).sqrt()
    assert torch.allclose(s[..., hh, :][..., rows][sel], want, atol=1e-5)


def test_a_block_with_few_tokens_keeps_its_running_statistics_toy():
    torch.manual_seed(0)
    mod = make_neurons(8, 1, 4, 16, pin=True, experts=2)
    with torch.no_grad():
        mod.r0[0, 1] = 50.0                                   # every token to block 1, block 0 gets none
        mod.pin_mean.fill_(0.3); mod.pin_var.fill_(2.0)
    mod.train()
    mod(torch.randn(2, 20, 8))
    assert torch.allclose(mod.pin_mean[0, :8], torch.full((8,), 0.3))
    assert torch.allclose(mod.pin_var[0, :8], torch.full((8,), 2.0))
    assert not torch.allclose(mod.pin_mean[0, 8:], torch.full((8,), 0.3))


def test_gradients_reach_the_router_and_only_the_routed_block_toy(setup):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, pos = block_inputs(model, layer, ids[:4])
    (qn, _), (kn, _) = toy_pair(attn, calib, rate=0.2)
    _, lp_n = attn_forward(attn, h, pos)
    _, lp_s = attn_forward(attn, h, pos, qn, kn)
    pattern_kl(lp_n, lp_s).mean().backward()
    for mod in (qn, kn):
        assert mod.R.grad.abs().sum() > 0 and mod.r0.grad.abs().sum() > 0
    # one token: the encoder rows of the blocks it was not sent to get no gradient
    mod = qn
    mod.zero_grad()
    x = h[:1, 5:6]
    mod(x).pow(2).sum().backward()
    blk = block_of(mod, x)[0, 0]                                      # (heads,)
    other = neuron_block(mod)[None, :] != blk[:, None]                # (heads, neurons)
    assert (mod.W.grad[other] == 0).all() and mod.W.grad[~other].abs().sum() > 0
    assert mod.R.grad.abs().sum() > 0


def test_balance_penalty_toy():
    even = F.one_hot(torch.arange(8) % 4, 4).float()[:, None]        # (tokens, heads, E)
    assert balance_penalty(even).item() == pytest.approx(0, abs=1e-7)
    skew = F.one_hot(torch.tensor([0, 0, 0, 1, 2, 3, 0, 0]), 4).float()[:, None]
    share = torch.tensor([5, 1, 1, 1]) / 8
    assert balance_penalty(skew).item() == pytest.approx((share * (4 * share).log()).sum().item(), rel=1e-5)
    # its gradient through the router's softmax lowers the over-used block's logit
    torch.manual_seed(0)
    mod = make_neurons(8, 1, 4, 16, experts=4)
    with torch.no_grad():
        mod.r0[0, 0] = 2.0
    mod(torch.randn(50, 8))
    balance_penalty(mod.last_route).backward()
    assert mod.r0.grad[0, 0] > 0 and (mod.r0.grad[0, 1:] < 0).all()


def test_folded_equals_the_pinned_module_in_eval_mode_toy(setup):  # noqa: F811
    model, attn, ids, calib, layer = setup
    h, pos = block_inputs(model, layer, ids)
    (qn, _), (kn, _) = toy_pair(attn, calib, pin=True, rate=0.2)
    opt = torch.optim.AdamW(list(qn.parameters()) + list(kn.parameters()), lr=3e-3)
    out_n, lp_n = attn_forward(attn, h, pos)
    for _ in range(5):  # move the running statistics and the router away from their calibrated values
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        loss = pattern_kl(lp_n, lp_s).mean() + balance_penalty(qn.last_route) + balance_penalty(kn.last_route)
        opt.zero_grad(); loss.backward(); opt.step()
    for mod in (qn, kn):
        mod.eval()
        f = mod.folded()
        assert not f.pin and f.experts == E and torch.equal(f.R, mod.R) and torch.equal(f.r0, mod.r0)
        assert isinstance(f.R, torch.nn.Parameter)
        with torch.no_grad():  # ReLU is continuous, so no threshold needs leaving out (as assert_same_function does)
            x = h[:4]
            assert torch.equal(block_of(f, x), block_of(mod, x))
            assert torch.allclose(f.pre(x), mod.pre(x), atol=1e-4) and torch.allclose(f(x), mod(x), atol=1e-4)


# --- train.py ------------------------------------------------------------------------------------


def test_variant_suffix_and_description_toy():
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(1024, None, False, 128, "qk", experts=4) == "_n1024_pinqk_exp4"
    assert "routed" not in train.describe_variant(make_neurons(64, 2, HD, 2 * HD))
    assert "4 routed blocks of 8" in train.describe_variant(make_neurons(64, 2, HD, 2 * HD, experts=4))


@pytest.mark.parametrize("pin", [False, True])
def test_checkpoint_round_trip_toy(setup, tmp_path, pin):  # noqa: F811
    import train
    model, attn, ids, calib, layer = setup
    (qn, _), (kn, _) = toy_pair(attn, calib, pin=pin, rate=0.2)
    args = Namespace(layer=layer, neurons_per_head=FULL, enc_rank=None, freeze_proj=False, act="relu", jump_eps=None,
                     pin="qk" if pin else "none", out_bias=False, experts=E)
    train.save_ckpt(qn, kn, args, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt")
    assert {"R", "r0"} <= set(ck["qn"]) and ck["args"]["experts"] == E
    _, q2, k2 = train.build_from_args(model, ck["args"])
    q2.load_state_dict(ck["qn"]); k2.load_state_dict(ck["kn"])
    h, _ = block_inputs(model, layer, ids[:4])
    qn.eval(); kn.eval()
    with torch.no_grad():
        for a, b in ((qn, q2), (kn, k2)):
            assert torch.equal(a.folded()(h), b(h))
    same_evals(evaluate(model, layer, qn.folded(), kn.folded(), ids[:4], skip=8),
               evaluate(model, layer, q2, k2, ids[:4], skip=8))
    # args saved before the option existed build a module without a router
    _, q3, _ = train.build_from_args(model, {k: v for k, v in ck["args"].items() if k != "experts"} |
                                     {"neurons_per_head": None})
    assert q3.experts is None and not hasattr(q3, "R")


@pytest.fixture(scope="module", params=[[], ["--pin", "qk"]], ids=["plain", "pin_qk"])
def expert_run(request, on_disk, tmp_path_factory):  # noqa: F811
    """A short train.py run with --experts on the toy cache: (results, run dir, stdout)."""
    import io
    from contextlib import redirect_stdout
    tmp = tmp_path_factory.mktemp("experts")
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, redirect_stdout(buf):
        res, run = train_main(on_disk, tmp, mp, ["--neurons-per-head", str(FULL), "--experts", str(E),
                                                 "--rate-cap", "0.1", "--lr", "1.2e-3", *request.param],
                              tokens=100 * 4 * SEQ)
    return res, run, buf.getvalue()


def test_training_run_toy(expert_run, on_disk):  # noqa: F811
    res, run, out = expert_run
    import train
    # the training loss goes down: attention KL on the cached training sequences, start against end (a step's own
    # loss is on a different batch each time, too noisy to compare)
    root, layer, _ = on_disk
    ids = torch.from_numpy(ActCache(root / "cache").ids[:8].astype("int64"))
    (_, _, before), (_, _, after) = (reload_and_eval(on_disk, run, f, ids) for f in ("ckpt_init.pt", "ckpt_last.pt"))
    print(f"toy: training-sequence attention KL {before['kl_attn_pattern']:.4f} -> {after['kl_attn_pattern']:.4f}")
    assert after["kl_attn_pattern"] < 0.95 * before["kl_attn_pattern"]
    assert len(re.findall(r"attn_kl (\S+)", out)) == 5
    shares = re.findall(r"block shares Q (.*?) \(min (\S+)\)", out)
    assert len(shares) == 5 and all(float(m) > 0 for _, m in shares)
    last = res["evals"][-1]
    for side in ("q", "k"):  # every block stays in use, on every head
        assert len(last[f"{side}_block_share"]) == E and last[f"{side}_block_share_min"] > 0.05
    print(f"toy: firing per head per token Q {last['q_neurons_active_per_token']:.2f} "
          f"K {last['k_neurons_active_per_token']:.2f} (cap x neurons {0.1 * FULL:.2f}); highest neuron rate Q "
          f"{last['q_firing_rate_max']:.3f} K {last['k_firing_rate_max']:.3f} against a cap of 0.1; "
          f"smallest block share Q {last['q_block_share_min']:.3f} K {last['k_block_share_min']:.3f}")
    # counts, args, optimizer group and saved router
    counts = res["param_counts"]
    assert counts["q.R"] == 4 * E * 64 and counts["k.r0"] == 2 * E
    assert res["total_params"] == counts["total"] == sum(v for k, v in counts.items() if "." in k)
    assert res["args"]["experts"] == E and res["args"]["variant"].endswith("exp4")
    init, ck = (torch.load(run / f) for f in ("ckpt_init.pt", "ckpt_last.pt"))
    assert not torch.equal(init["qn"]["R"], ck["qn"]["R"]) and not torch.equal(init["kn"]["r0"], ck["kn"]["r0"])
    _, _, again = reload_heldout(on_disk, run)
    same_evals(again, last, rel=1e-4)
    assert train.variant_suffix(FULL, None, False, HD, res["args"]["pin"], experts=E).endswith("_exp4")


def test_router_trains_in_the_others_group_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    import train
    seen, make = {}, train.make_optimizer

    def spy_make(*a, **k):
        seen["opt"] = make(*a, **k)
        return seen["opt"]

    monkeypatch.setattr(train, "make_optimizer", spy_make)
    train_main(on_disk, tmp_path, monkeypatch, ["--experts", "2", "--rate-cap", "0.1"], tokens=4 * SEQ)
    mats, others = seen["opt"].param_groups
    assert len(others["params"]) == 8 and all(p.ndim == 3 for p in mats["params"])
    assert sum(p.shape == (4, 2, 64) for p in others["params"]) == 1  # q.R
    assert others["lr"] == mats["lr"]


def test_seen_vs_unseen_and_the_other_forward_scripts_load_it_toy(expert_run, on_disk, tmp_path,  # noqa: F811
                                                                  monkeypatch):
    from analysis import constant_part, export_explorer, pair_metrics, per_head_kl, seen_vs_unseen
    res, run, _ = expert_run
    root = on_disk[0]
    cache = str(root / "cache")
    last = res["evals"][-1]
    out = tmp_path / "svu.json"
    monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(run), "--cache", cache, "--groups", "1",
                                      "--device", "cpu", "--out", str(out)])
    seen_vs_unseen.main()
    unseen = json.loads(out.read_text())["unseen"]
    for k in ("kl_attn_pattern", "kl_next_token", "attn_output_nmse"):
        assert unseen[k] == pytest.approx(last[k], rel=1e-4), k

    threads = torch.get_num_threads()
    out = tmp_path / "phk.json"
    monkeypatch.setattr(sys, "argv", ["per_head_kl.py", str(run), "--cache", cache, "--out", str(out)])
    per_head_kl.main()
    assert json.loads(out.read_text())["runs"][0]["mean"] == pytest.approx(last["kl_attn_pattern"], rel=1e-3)

    out = tmp_path / "cp.json"
    monkeypatch.setattr(sys, "argv", ["constant_part.py", "--cache", cache, "--runs", str(run), "--seqs", "8",
                                      "--out", str(out)])
    constant_part.main()
    assert json.loads(out.read_text())["runs"][0]["kl_attn_pattern"]["as_saved"] == pytest.approx(
        last["kl_attn_pattern"], rel=1e-3)

    out = tmp_path / "pm.json"
    monkeypatch.setattr(pair_metrics, "MIN_ATTN", 0.05)
    monkeypatch.setattr(sys, "argv", ["pair_metrics.py", str(run), "--cache", cache, "--out", str(out)])
    pair_metrics.main()
    r, = json.loads(out.read_text())["checkpoints"].values()
    assert r["kl_attn_pattern_in_results"] == pytest.approx(last["kl_attn_pattern"])
    assert r["pair_share_largest_error"] < 1e-4

    out = tmp_path / "ex.json"
    monkeypatch.setattr(sys, "argv", ["export_explorer.py", str(run), "--cache", cache, "--device", "cpu",
                                      "--out", str(out)])
    export_explorer.main()
    assert out.exists()
    torch.set_num_threads(threads)
    torch.set_grad_enabled(True)  # some scripts switch it off for the process


def test_finetune_e2e_trains_the_router_with_train_all_toy(expert_run, on_disk, tmp_path, monkeypatch):  # noqa: F811
    import finetune_e2e
    _, run, _ = expert_run
    root = on_disk[0]
    monkeypatch.setattr(finetune_e2e, "__file__", str(tmp_path / "finetune_e2e.py"))
    finetune_e2e.main([str(run), "--cache", str(root / "cache"), "--out", str(tmp_path / "ft"), "--device", "cpu",
                       "--tokens", str(8 * SEQ), "--eval-every", str(8 * SEQ), "--lr", "3e-3", "--kl-positions", "8",
                       "--train", "all"])
    a, b = (torch.load(p, map_location="cpu") for p in (run / "ckpt_last.pt", tmp_path / "ft" / "ckpt_last.pt"))
    assert not torch.equal(a["qn"]["R"], b["qn"]["R"])


@pytest.mark.parametrize("extra, match", [
    (["--enc-rank", "8"], "--experts works with the full encoder"),
    (["--act", "jump"], "--experts works with the full encoder"),
    (["--neurons-per-head", "18"], "divide"),
    (["--enc-hidden", "8"], "--experts works with the full encoder"),
], ids=["enc_rank", "jump", "not_divisible", "enc_hidden"])
def test_train_refuses_unnatural_combinations_toy(on_disk, tmp_path, monkeypatch, extra, match):  # noqa: F811
    with pytest.raises(SystemExit, match=match):
        train_main(on_disk, tmp_path, monkeypatch, ["--experts", "4", *extra], tokens=4 * SEQ)


@pytest.mark.parametrize("script", ["firing_rates", "reader_health", "compress_posthoc", "reading_path"])
def test_scripts_that_read_firing_from_the_encoder_refuse_it_toy(expert_run, on_disk, tmp_path, monkeypatch,
                                                                  script):  # noqa: F811
    from importlib import import_module
    _, run, _ = expert_run
    cache = str(on_disk[0] / "cache")
    out = tmp_path / "out.json"
    argv = {"firing_rates": [str(run), "--cache", cache, "--out", str(out)],
            "reader_health": [str(run), "--cache", cache, "--out", str(out)],
            "compress_posthoc": [str(run), "--cache", cache, "--out", str(out)],
            "reading_path": ["--cache", cache, "--full", str(run), "--out", str(out)]}[script]
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *argv])
    name = script + ".py" + (" --full" if script == "reading_path" else "")
    with pytest.raises(SystemExit, match=re.escape(f"{name} does not support checkpoints with routed blocks")):
        import_module(f"analysis.{script}").main()
    assert not out.exists()


def test_rate_penalty_still_reads_the_firing_toy(setup):  # noqa: F811
    """Neurons outside the routed block count as silent for the rate penalty, and get no gradient from it."""
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    (mod, _), _ = toy_pair(attn, calib, rate=0.05)
    mod(h)
    rate = (mod.last_pre > 0).float().flatten(0, 1).mean(0)
    assert torch.allclose(N.firing_rate_st(mod.last_pre), rate)
    rate_cap_penalty(mod.last_pre, 0.0).backward()
    assert mod.W.grad.abs().sum() > 0


# --- with --cap-mode control ----------------------------------------------------------------------


@pytest.mark.parametrize("pin", [False, True])
def test_cap_controller_holds_the_rate_over_all_tokens_toy(setup, pin):  # noqa: F811
    """The controller reads firing from last_pre, where a neuron outside its token's block is 0 (silent): its rate is
    over ALL tokens. Started at 3 x the cap, it brings every neuron back to the cap on a fixed batch."""
    model, attn, ids, calib, layer = setup
    h, _ = block_inputs(model, layer, ids[:8])
    cap = 0.05
    (mod, _), _ = toy_pair(attn, calib, pin=pin, rate=3 * cap)
    ctl = N.CapController(mod, cap, gain=0.3)
    mod.train()
    for _ in range(200):
        with torch.no_grad():
            mod(h)
        ctl.step()
    with torch.no_grad():
        mod(h)
    final = (mod.last_pre[:, 1:] > 0).float().flatten(0, 1).mean(0)
    print(f"toy: controller rate over all tokens mean {final.mean():.4f} max {final.max():.4f}, cap {cap}")
    assert abs(final.mean().item() - cap) < 0.005 and (final - cap).abs().max() < 0.03


def test_training_run_with_cap_control_toy(on_disk, tmp_path, monkeypatch, capsys):  # noqa: F811
    res, run = train_main(on_disk, tmp_path, monkeypatch, ["--neurons-per-head", str(FULL), "--experts", str(E),
                                                          "--rate-cap", "0.1", "--lr", "1.2e-3", "--pin", "qk",
                                                          "--cap-mode", "control"], tokens=60 * 4 * SEQ)
    out = capsys.readouterr().out
    assert res["args"]["variant"].endswith("capctl_exp4")
    rates = [float(x) for x in re.findall(r"batch rate mean/max Q (\S+)/", out)]
    print(f"toy: batch rate mean Q at logged steps {rates} (cap 0.1)")
    assert len(rates) == 3 and abs(rates[-1] - 0.1) < 0.03
    last = res["evals"][-1]
    assert last["q_block_share_min"] > 0.05 and last["k_block_share_min"] > 0.05
