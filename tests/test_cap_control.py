"""--cap-mode control: every bias is moved by an integral controller on its neuron's firing rate, with no rate penalty.
Tiny random models and made-up tensors only: every number here is toy and says nothing about real models."""
import json
import sys

import pytest
import torch

import qkn.neurons as N
import test_pin_jump
from qkn.attn import block_inputs
from qkn.cache import ActCache
from qkn.neurons import CAP_GAIN, CapController, make_neurons
from test_pin_jump import REFERENCE, fingerprint, reload_and_eval, same_evals, train_main
from test_smoke import SEQ, on_disk, setup  # noqa: F401 (fixtures)

CAP = 0.07


def correlated_batches(g, n_seq, seq=128, d=16):
    """Toy inputs whose rate moves from batch to batch more than independent tokens would: each sequence has its own
    shift, as real text has its own topic."""
    return torch.randn(n_seq, seq, d, generator=g) + 0.5 * torch.randn(n_seq, 1, d, generator=g)


# --- the controller on its own -----------------------------------------------------------------------


@pytest.mark.parametrize("pin", [False, True], ids=["plain", "pin"])
def test_neurons_started_at_half_and_twice_the_cap_converge_to_it_toy(pin):
    """Frozen weights, only the controller acting: from half and from twice the cap to within a tenth of it in a few
    hundred steps, without overshooting, and then held there."""
    torch.manual_seed(0)
    mod = make_neurons(16, 2, 4, 32, pin=pin)
    g = torch.Generator().manual_seed(1)
    held = correlated_batches(g, 512)[:, 1:].flatten(0, 1)
    mod.calibrate(held, CAP)
    with torch.no_grad():  # neurons 0-15 of each head start at half the cap, 16-31 at twice it
        u = mod.eval().signal(held)
        start = torch.tensor([CAP / 2] * 16 + [2 * CAP] * 16)
        mod.b.copy_(-torch.stack([torch.stack([u[:, h, n].quantile(1 - start[n]) for n in range(32)])
                                  for h in range(2)]))
    ctl = CapController(mod, CAP)
    assert ctl.gain == CAP_GAIN

    def held_rate():
        with torch.no_grad():
            return (mod.eval().pre(held) > 0).float().mean(0)

    r0, hist = held_rate(), []
    assert torch.allclose(r0[:, :16].mean(), torch.tensor(CAP / 2), atol=0.002)
    assert torch.allclose(r0[:, 16:].mean(), torch.tensor(2 * CAP), atol=0.002)
    for _ in range(400):
        mod.train()(correlated_batches(g, 8))
        ctl.step()
        hist.append(held_rate())
    hist = torch.stack(hist)
    low, high = hist[..., :16].mean((-1, -2)), hist[..., 16:].mean((-1, -2))
    # pinned toy neurons settle a little above the cap on held-out tokens: the controller holds the rate under each
    # batch's own standardisation, and in eval mode the running statistics see these sequence shifts as extra spread
    tol = 0.1 * CAP
    reached = [int(((x - CAP).abs() < tol).nonzero()[0]) for x in (low, high)]
    print(f"toy, pin={pin}: steps to within a tenth of the cap from half / twice it: {reached}; held-out rate "
          f"after 400 steps {100 * hist[-1].mean():.2f}% (per-neuron sd {100 * hist[-1].std():.2f} points)")
    assert max(reached) < 300
    assert ((low[reached[0]:] - CAP).abs() < tol).all() and ((high[reached[1]:] - CAP).abs() < tol).all()
    assert low.max() < CAP * 1.1 and high.min() > CAP * 0.9           # no overshoot past the tenth
    assert ((hist[-1] - CAP).abs() < 0.3 * CAP).float().mean() > 0.95  # nearly every neuron, not just the mean


def test_rate_comes_from_last_pre_without_position_0_and_moves_only_the_bias_toy():
    torch.manual_seed(0)
    mod = make_neurons(8, 2, 4, 6, out_bias=True)
    x = torch.randn(3, 10, 8)
    x[:, 0] = 100 * x[:, 0].sign()                    # position 0 fires most neurons; it must not count
    mod.train()(x)
    before = {k: v.clone() for k, v in mod.state_dict().items()}
    ctl = CapController(mod, 0.25, gain=0.5)
    rate = ctl.step()
    want = (mod.last_pre[:, 1:] > 0).float().mean((0, 1))
    assert torch.equal(rate, want)
    sd = mod.last_pre[:, 1:].flatten(0, 1).std(0, unbiased=False)
    assert torch.allclose(ctl.spread, sd)
    assert torch.allclose(mod.b, before["b"] - 0.5 * (want - 0.25) * sd / ctl.slope)
    assert ctl.slope == pytest.approx(0.3177, abs=1e-4)  # normal density at its 25% quantile
    assert all(torch.equal(v, before[k]) for k, v in mod.state_dict().items() if k != "b")
    # pinned: the signal is standardised, so the spread is 1 and s is fixed
    pinned = make_neurons(8, 2, 4, 6, pin=True)
    pinned.train()(x)
    b0, c = pinned.b.clone(), CapController(pinned, 0.25, gain=0.5)
    r = c.step()
    assert c.spread is None and torch.allclose(pinned.b, b0 - 0.5 * (r - 0.25) / c.slope)


def test_jump_is_refused_toy(setup):  # noqa: F811
    import train
    with pytest.raises(ValueError, match="does not support --act jump"):
        CapController(make_neurons(8, 2, 4, 6, act="jump"), CAP)
    with pytest.raises(ValueError, match="does not support --act jump"):
        train.build(setup[0], setup[4], None, act="jump", cap_mode="control")
    with pytest.raises(ValueError, match="cap_mode"):
        train.build(setup[0], setup[4], None, cap_mode="pid")


def test_variant_suffix_toy():
    import train
    assert train.variant_suffix(None, None, False, 128, cap_mode="penalty") == ""
    assert train.variant_suffix(None, None, False, 128, "qk", out_bias=True, cap_mode="control") == "_pinqk_obias_capctl"


# --- train.py ----------------------------------------------------------------------------------------


def test_default_mode_matches_the_untouched_code_path_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """`--cap-mode penalty` given explicitly gives the same bits as the code before any option existed (the reference
    fingerprints of tests/test_pin_jump.py, made at commit 3e6a8fa)."""
    monkeypatch.setattr(test_pin_jump, "DEFAULT_VARIANTS",
                        {k: v + ["--cap-mode", "penalty"] for k, v in test_pin_jump.DEFAULT_VARIANTS.items()})
    assert fingerprint(on_disk, tmp_path, monkeypatch) == REFERENCE[str(on_disk[1])]


def spy_run(on_disk, tmp_path, monkeypatch, extra, tokens, out="run"):  # noqa: F811
    """train.py's main with the modules, the optimizer and every bias change recorded."""
    import train
    seen = {"opt_moves_b": False, "ctl_steps": 0, "ctl_moves_b": 0}
    build, make, ctl_step = train.build, train.make_optimizer, CapController.step

    def spy_build(*a, **k):
        built = build(*a, **k)
        seen["mods"] = built[1:]
        return built

    def spy_make(*a, **k):
        opt = seen["opt"] = make(*a, **k)
        step = opt.step

        def checked_step():
            b0 = [m.b.clone() for m in seen["mods"]]
            step()
            seen["opt_moves_b"] |= any(not torch.equal(b, m.b) for b, m in zip(b0, seen["mods"]))
        opt.step = checked_step
        return opt

    def spy_ctl(self):
        b0 = self.mod.b.clone()
        r = ctl_step(self)
        seen["ctl_steps"] += 1
        seen["ctl_moves_b"] += not torch.equal(b0, self.mod.b)
        return r

    monkeypatch.setattr(train, "build", spy_build)
    monkeypatch.setattr(train, "make_optimizer", spy_make)
    monkeypatch.setattr(CapController, "step", spy_ctl)
    res, run = train_main(on_disk, tmp_path, monkeypatch, extra, tokens=tokens, out=out)
    monkeypatch.setattr(train, "build", build)
    monkeypatch.setattr(train, "make_optimizer", make)
    monkeypatch.setattr(CapController, "step", ctl_step)
    return res, run, seen


COMBOS = {"plain": [], "pin_qk_obias": ["--pin", "qk", "--out-bias"], "pin_k_n16_r8": ["--pin", "k",
          "--neurons-per-head", "16", "--enc-rank", "8"], "muon_fixnorm": ["--opt", "muon", "--lr-mat", "0.005",
          "--fix-norm"]}


@pytest.mark.parametrize("extra", COMBOS.values(), ids=COMBOS)
def test_biases_are_out_of_the_optimizer_and_move_only_through_the_controller_toy(on_disk, tmp_path, monkeypatch,
                                                                                    extra):  # noqa: F811
    res, run, seen = spy_run(on_disk, tmp_path, monkeypatch, ["--cap-mode", "control", *extra], tokens=8 * SEQ)
    qn, kn = seen["mods"]
    params = [p for g in seen["opt"].param_groups for p in g["params"]]
    for mod in (qn, kn):
        assert not any(p is mod.b for p in params) and not mod.b.requires_grad and mod.b.grad is None
        assert any(p is mod.g for p in params) and all(any(p is e for p in params) for e in mod.encoder_params())
    assert not seen["opt_moves_b"]
    assert seen["ctl_steps"] == 2 * 2 and seen["ctl_moves_b"] == 4   # 2 steps x 2 modules, each one moved its biases
    init, last = (torch.load(run / f) for f in ("ckpt_init.pt", "ckpt_last.pt"))
    assert not torch.equal(init["qn"]["b"], last["qn"]["b"]) and set(init["qn"]) == set(last["qn"])
    assert res["args"]["cap_mode"] == "control" and res["args"]["cap_gain"] == CAP_GAIN
    assert res["args"]["variant"].endswith("capctl")
    assert res["trainable_params"] == res["total_params"] - (8 * 2 * 4 * 2 if "--freeze-proj" in extra else 0)


def test_loss_has_no_penalty_term_toy(on_disk, tmp_path, monkeypatch, capsys):  # noqa: F811
    """With the controller, the rate-penalty weight changes nothing, while the penalty's value is still printed."""
    a, ra = train_main(on_disk, tmp_path, monkeypatch, ["--cap-mode", "control", "--rate-cap", "0.02"], out="a")
    b, rb = train_main(on_disk, tmp_path, monkeypatch, ["--cap-mode", "control", "--rate-cap", "0.02",
                                                        "--w-rate", "1e6"], out="b")
    printed = capsys.readouterr().out
    for f in ("ckpt_init.pt", "ckpt_last.pt"):
        sa, sb = (torch.load(r / f) for r in (ra, rb))
        assert all(torch.equal(sa[s][k], sb[s][k]) for s in ("qn", "kn") for k in sa[s])
    assert a["evals"] == b["evals"]
    pens = [float(line.split("rate_pen ")[1].split()[0]) for line in printed.splitlines() if " rate_pen " in line]
    assert pens and max(pens) > 0 and "batch rate mean/max Q" in printed
    # and in penalty mode it does change the result
    c, _ = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.02", "--w-rate", "1e6"], out="c")
    assert c["evals"][-1] != a["evals"][-1]


@pytest.fixture(scope="module")
def big_cache(tmp_path_factory):
    """Like test_smoke.on_disk (Qwen3 only), with 1,200 training sequences, so a 300-step run of 4 sequences reads each
    once: on test_smoke's 24 sequences the toy neurons learn their training text and fire less on new text."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from test_smoke import run_script, tiny
    import numpy as np
    root = tmp_path_factory.mktemp("big")
    model, layer = tiny("qwen3")
    model.save_pretrained(root / "model")
    raw = Tokenizer(models.WordLevel({f"w{i}": i for i in range(300)}, unk_token="w0"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="w0").save_pretrained(root / "model")
    rng = np.random.default_rng(0)
    (root / "docs.txt").write_text("\n".join(
        " ".join(f"w{i}" for i in rng.integers(0, 300, 3 * SEQ + 5)) for _ in range(420)))
    data = ["--dataset", "text", "--dataset-name", "", "--data-files", str(root / "docs.txt"),
            "--model", str(root / "model"), "--layer", str(layer), "--seq-len", str(SEQ), "--heldout-docs", "4",
            "--device", "cpu"]
    run_script("cache_acts", data + ["--tokens", str(1200 * SEQ), "--batch", "4", "--out", str(root / "cache")])
    return root, layer, data


@pytest.mark.parametrize("pin", ["none", "qk"])
def test_short_run_ends_at_the_cap_on_held_out_tokens_toy(big_cache, tmp_path, monkeypatch, pin):
    """300 steps, one pass over the toy cache: the mean per-neuron rate on new toy text (positions >= 1) ends within a
    tenth of the cap. The spread of per-neuron rates is printed.

    Pinned neurons are counted two ways. In training mode (each batch of 4 new sequences standardised by its own
    statistics) is what the controller holds. Folded, as saved and evaluated, they use the running statistics, whose
    variance is an average of within-batch variances; toy sequences share a per-sequence part, so that average is a few
    percent below the variance over all tokens, the standardised signal is a little wider than in training, and more of
    it crosses the threshold. That is a property of --pin, not of the controller, and is checked more loosely."""
    from transformers import AutoModelForCausalLM
    res, run, seen = spy_run(big_cache, tmp_path, monkeypatch, ["--cap-mode", "control", "--pin", pin],
                             tokens=300 * 4 * SEQ)
    q2, k2, ev = reload_and_eval(big_cache, run)
    assert ev["kl_attn_pattern"] == pytest.approx(res["evals"][-1]["kl_attn_pattern"], rel=1e-4)
    model = AutoModelForCausalLM.from_pretrained(big_cache[0] / "model").eval().requires_grad_(False)
    # the toy documents are uniform random words, so uniform random ids are new text from the same source
    ids = torch.randint(0, 300, (64, SEQ), generator=torch.Generator().manual_seed(7))
    new, _ = block_inputs(model, big_cache[1], ids)
    with torch.no_grad():
        for name, mod, saved in (("Q", seen["mods"][0], q2), ("K", seen["mods"][1], k2)):
            r = (saved.eval().pre(new[:, 1:]) > 0).float().mean((0, 1))
            stats = (mod.pin_mean.clone(), mod.pin_var.clone()) if mod.pin else None
            r_train = torch.stack([(mod.train().pre(new[i:i + 4])[:, 1:] > 0).float().mean((0, 1))
                                   for i in range(0, 64, 4)]).mean(0)
            if stats:
                mod.pin_mean.copy_(stats[0]); mod.pin_var.copy_(stats[1])
            print(f"toy, pin {pin}, {name}: rate on {new[:, 1:].shape[:2].numel()} new tokens as saved: mean "
                  f"{100 * r.mean():.2f}%, per-neuron sd {100 * r.std():.2f} points, 10th to 90th percentile "
                  f"{100 * r.quantile(0.1):.2f}% to {100 * r.quantile(0.9):.2f}%, range {100 * r.min():.2f}% to "
                  f"{100 * r.max():.2f}%; in training mode: mean {100 * r_train.mean():.2f}%, sd "
                  f"{100 * r_train.std():.2f} points")
            assert abs(r_train.mean().item() - CAP) < 0.1 * CAP and (r > 0).all()
            assert abs(r.mean().item() - CAP) < (0.2 if mod.pin else 0.1) * CAP


# --- checkpoints and the scripts that read them --------------------------------------------------------


def test_checkpoint_round_trips_and_loads_in_the_analysis_scripts_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    import train
    from test_finetune_e2e import finetune
    from analysis import firing_rates, seen_vs_unseen
    root = on_disk[0]
    res, run = train_main(on_disk, tmp_path, monkeypatch, ["--cap-mode", "control", "--pin", "qk"], tokens=8 * SEQ)
    ck = torch.load(run / "ckpt_last.pt")
    assert ck["args"]["cap_mode"] == "control" and set(ck["qn"]) == {"W", "b", "D", "g"}  # no new state
    _, _, again = reload_and_eval(on_disk, run)
    same_evals(again, res["evals"][-1], rel=1e-4)
    # args saved before the option existed still build
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    _, q_old, _ = train.build_from_args(model, {k: v for k, v in ck["args"].items() if k != "cap_mode"})
    q_old.load_state_dict(ck["qn"])

    out = tmp_path / "svu.json"
    monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(run), "--cache", str(root / "cache"), "--groups", "1",
                                      "--device", "cpu", "--out", str(out)])
    seen_vs_unseen.main()
    assert json.loads(out.read_text())["unseen"]["kl_attn_pattern"] == pytest.approx(
        res["evals"][-1]["kl_attn_pattern"], rel=1e-5)
    out = tmp_path / "fr.json"
    monkeypatch.setattr(sys, "argv", ["firing_rates.py", str(run), "--cache", str(root / "cache"), "--seqs", "4",
                                      "--out", str(out)])
    firing_rates.main()
    fr, = json.loads(out.read_text())
    assert fr["rate_cap"] == CAP and fr["qn"]["neurons_firing_per_token"] > 0
    # finetune_e2e --train all (which trains the biases with the rate penalty) runs on it
    ft_res, ft = finetune(on_disk, tmp_path, monkeypatch, run, ["--train", "all"])
    assert torch.load(ft / "ckpt_last.pt")["args"]["cap_mode"] == "control"
    assert all(e["kl_next_token"] == e["kl_next_token"] for e in ft_res["evals"])  # not NaN


def test_train_py_refuses_jump_and_a_stray_gain_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    with pytest.raises(SystemExit, match="does not support --act jump"):
        train_main(on_disk, tmp_path, monkeypatch, ["--cap-mode", "control", "--act", "jump"], tokens=4 * SEQ)
    with pytest.raises(SystemExit, match="--cap-gain needs --cap-mode control"):
        train_main(on_disk, tmp_path, monkeypatch, ["--cap-gain", "0.1"], tokens=4 * SEQ)
    assert N.CAP_GAIN == CAP_GAIN
