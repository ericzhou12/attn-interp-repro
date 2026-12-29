"""finetune_e2e.py --train all --cap-mode control on a best-design checkpoint (--pin qk --lateral --cap-mode control):
every neuron parameter trains on the next-token KL while train.py's controller holds the firing cap. Tiny random models
only: every number here is toy and says nothing about real models."""
import json
import sys

import numpy as np
import pytest
import torch

import finetune_e2e
from qkn.attn import block_inputs
from qkn.cache import ActCache
from qkn.e2e import trainable
from qkn.neurons import CAP_GAIN, CapController
from test_finetune_e2e import finetune, load
from test_pin_jump import same_evals, train_main
from test_smoke import SEQ, fresh, on_disk, setup  # noqa: F401 (fixtures)

CAP = 0.2  # the toy runs' cap, as in tests/test_lateral.py
BEST = ["--pin", "qk", "--lateral", "--cap-mode", "control", "--rate-cap", str(CAP)]
CTL = ["--train", "all", "--cap-mode", "control"]
TRAINED = ("W", "S", "D", "g")  # what the gradient moves; b is the controller's


@pytest.fixture
def best_run(on_disk, tmp_path, monkeypatch):  # noqa: F811
    res, run = train_main(on_disk, tmp_path, monkeypatch, BEST, tokens=48 * SEQ)
    return res, run


def modules(on_disk, ck):  # noqa: F811
    """(model, query neurons, key neurons) rebuilt from a checkpoint the way the analysis scripts do it."""
    import train
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(on_disk[0] / "model").eval().requires_grad_(False)
    _, qn, kn = train.build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    return model, qn.eval(), kn.eval()


@torch.no_grad()
def cache_rates(on_disk, ck):  # noqa: F811
    """Each neuron's firing rate on every cached training sequence (positions >= 1), (q rates, k rates)."""
    model, qn, kn = modules(on_disk, ck)
    cache = ActCache(on_disk[0] / "cache")
    h = cache.read(range(cache.n_seq))[:, 1:].float()
    return [(m.pre(h) > 0).float().mean((0, 1)) for m in (qn, kn)]


# --- arguments ---------------------------------------------------------------------------------------


def test_refuses_control_without_train_all_and_a_stray_gain_toy(tmp_path):
    base = ["run", "--cache", "c", "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        finetune_e2e.parse(base + ["--cap-mode", "control"])                 # --train dec
    with pytest.raises(SystemExit):
        finetune_e2e.parse(base + ["--train", "all", "--cap-gain", "0.1"])  # penalty
    a = finetune_e2e.parse(base + CTL)
    assert a.cap_gain == CAP_GAIN and a.warmup is None
    assert finetune_e2e.parse(base + CTL + ["--cap-gain", "0.05"]).cap_gain == 0.05
    assert finetune_e2e.parse(base).cap_mode == "penalty"


def test_trainable_without_the_bias_toy(setup):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, _ = fresh(attn, calib, rate=0.2)
    got = {id(p) for p in trainable(qn, "all", bias=False)}
    assert id(qn.b) not in got and {id(qn.W), id(qn.D), id(qn.g)} <= got
    assert not qn.b.requires_grad and qn.W.requires_grad
    assert id(qn.b) in {id(p) for p in trainable(qn, "all")} and qn.b.requires_grad


def test_warmup_in_tokens_then_cosine_to_zero_toy():
    a = finetune_e2e.parse(["r", "--cache", "c", "--out", "o", "--warmup", "1000"])
    w = finetune_e2e.warmup_share(a, 100, 100)                   # 1,000 of 10,000 tokens: 10 steps
    f = [finetune_e2e.schedule(s, 100, w) for s in range(100)]
    assert w == pytest.approx(0.1) and f[0] == 0 and f[5] == pytest.approx(0.5) and f[10] == pytest.approx(1.0)
    assert all(x >= y for x, y in zip(f[10:], f[11:])) and f[99] < 1e-3
    a.warmup = 0
    assert finetune_e2e.schedule(0, 100, finetune_e2e.warmup_share(a, 100, 100)) == 1.0   # straight to the peak
    a.warmup = None
    assert finetune_e2e.warmup_share(a, 100, 100) == 0.05     # the old default
    a.warmup = 1e9
    assert finetune_e2e.warmup_share(a, 100, 100) == 0.5      # at most half the run


# --- the fine-tune on a best-design checkpoint -----------------------------------------------------------


def test_every_parameter_trains_and_only_the_controller_moves_the_biases_toy(on_disk, best_run, tmp_path,
                                                                              monkeypatch, capsys):  # noqa: F811
    _, run = best_run
    seen = {"opt_params": [], "biases": [], "caps": [], "opt_moves_b": 0, "ctl_steps": 0, "ctl_moves_b": 0}
    adamw, ctl_init, ctl_step = torch.optim.AdamW, CapController.__init__, CapController.step

    class SpyAdamW(adamw):
        def __init__(self, groups, **kw):
            super().__init__(groups, **kw)
            seen["opt_params"] = [p for g in self.param_groups for p in g["params"]]

        def step(self, closure=None):
            b0 = [b.clone() for b in seen["biases"]]
            out = super().step(closure)
            seen["opt_moves_b"] += sum(not torch.equal(x, y) for x, y in zip(b0, seen["biases"]))
            return out

    def spy_init(self, mod, cap, gain=CAP_GAIN):
        ctl_init(self, mod, cap, gain)
        seen["biases"].append(mod.b)
        seen["caps"].append((cap, gain))

    def spy_step(self):
        b0 = self.mod.b.clone()
        r = ctl_step(self)
        seen["ctl_steps"] += 1
        seen["ctl_moves_b"] += not torch.equal(b0, self.mod.b)
        return r

    monkeypatch.setattr(torch.optim, "AdamW", SpyAdamW)
    monkeypatch.setattr(CapController, "__init__", spy_init)
    monkeypatch.setattr(CapController, "step", spy_step)
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run, CTL)
    for obj, name, val in ((torch.optim, "AdamW", adamw), (CapController, "__init__", ctl_init),
                           (CapController, "step", ctl_step)):
        monkeypatch.setattr(obj, name, val)
    printed = capsys.readouterr().out
    steps = 12 // 2                                           # 12 x SEQ tokens, batch 2
    assert seen["caps"] == [(CAP, CAP_GAIN), (CAP, CAP_GAIN)]
    assert len(seen["biases"]) == 2 and not any(p is b for p in seen["opt_params"] for b in seen["biases"])
    assert seen["opt_moves_b"] == 0 and seen["ctl_steps"] == 2 * steps and seen["ctl_moves_b"] == 2 * steps
    a, b = load(run / "ckpt_last.pt"), load(ft / "ckpt_last.pt")
    for side in ("qn", "kn"):
        assert set(a[side]) == set(b[side]) == {"W", "b", "D", "g", "S", "lat_scale", "lat_shift"}
        for k in TRAINED + ("b",):
            assert not torch.equal(a[side][k], b[side][k]), (side, k)
        for k in ("lat_scale", "lat_shift"):                  # fixed buffers of the folded form
            assert torch.equal(a[side][k], b[side][k]), (side, k)
    # the run's own args stay (pin, lateral, cap mode), the fine-tune's go under their own key
    assert b["args"]["pin"] == "qk" and b["args"]["lateral"] and b["args"]["cap_mode"] == "control"
    assert b["args"]["finetune_e2e"]["cap_mode"] == "control" and b["args"]["finetune_e2e"]["cap_gain"] == CAP_GAIN
    assert res["variant"].endswith("+e2e_all_capctl")
    assert res["trainable_params"] == sum(a[s][k].numel() for s in ("qn", "kn") for k in TRAINED)
    assert "batch rate mean/max Q" in printed and " rate " in printed
    entry = (tmp_path / "docs" / "LOG.md").read_text().split("end-to-end fine-tune")[-1]
    assert "held by the controller, gain 0.02" in entry and "x rate cap" not in entry


def test_firing_stays_at_the_cap_while_the_weights_move_toy(on_disk, best_run, tmp_path, monkeypatch):  # noqa: F811
    """120 steps at a high learning rate: the encoder moves by about a tenth and S by more than itself (it is small in
    a short toy run), and the rates the controller holds (on the training sequences) stay at the cap, neuron by neuron.
    The same run with the penalty instead ends far under the cap. At lr 1e-2 (W moved by 75%) the controller, with
    its time constant of about 1 / gain = 50 steps, lags: rates rose to 0.26-0.31 while the weights moved fast and
    ended at 0.176 after the learning rate fell."""
    _, run = best_run
    long = ["--tokens", str(240 * SEQ), "--eval-every", str(120 * SEQ), "--lr", "1e-3", "--warmup", str(10 * SEQ)]
    a = load(run / "ckpt_last.pt")
    r0 = cache_rates(on_disk, a)
    out = {}
    for mode in ("control", "penalty"):
        res, ft = finetune(on_disk, tmp_path, monkeypatch, run, ["--train", "all", "--cap-mode", mode, *long],
                           out=f"ft_{mode}")
        b = load(ft / "ckpt_last.pt")
        moved = {k: ((b["qn"][k] - a["qn"][k]).norm() / a["qn"][k].norm()).item() for k in ("W", "S", "D")}
        out[mode] = (cache_rates(on_disk, b), moved, res)
        rq, rk = out[mode][0]
        print(f"toy, {mode}: relative change W {moved['W']:.3f} S {moved['S']:.3f} D {moved['D']:.3f}; rate on the "
              f"cached sequences Q mean {100 * rq.mean():.2f}% (sd {100 * rq.std():.2f}), K mean {100 * rk.mean():.2f}% "
              f"(sd {100 * rk.std():.2f}); held-out next-token KL {res['evals'][0]['kl_next_token']:.3g} -> "
              f"{res['evals'][-1]['kl_next_token']:.3g}")
    print(f"toy, start: rate Q mean {100 * r0[0].mean():.2f}% K {100 * r0[1].mean():.2f}%")
    rates, moved, res = out["control"]
    assert moved["W"] > 0.02 and moved["S"] > 0.02          # the weights really moved
    for r in rates:
        assert abs(r.mean().item() - CAP) < 0.05 * CAP         # the mean at the cap
        assert ((r - CAP).abs() < 0.3 * CAP).float().mean() > 0.9   # and nearly every neuron near it
    assert all(np.isfinite(e["kl_next_token"]) for e in res["evals"])
    # the per-batch penalty at 2 sequences per step leaves the neurons well under the cap (report part 2)
    pen = out["penalty"][0]
    assert all(abs(p.mean() - CAP) > 2 * abs(r.mean() - CAP) for p, r in zip(pen, rates))


# --- zero learning rate ----------------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [["--train", "dec"], ["--train", "all"]], ids=["dec", "all_penalty"])
def test_zero_learning_rate_reproduces_the_run_toy(on_disk, best_run, tmp_path, monkeypatch, extra):  # noqa: F811
    res0, run = best_run
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run, [*extra, "--lr", "0"])
    for e in res["evals"]:
        same_evals(e, res0["evals"][-1])
    assert set(res["zero_lr_check"]) >= {"kl_next_token", "kl_attn_pattern", "q_firing_rate_mean"}
    assert all(abs(v) < 1e-5 for v in res["zero_lr_check"].values())
    a, b = load(run / "ckpt_last.pt"), load(ft / "ckpt_last.pt")
    assert all(torch.equal(a[s][k], b[s][k]) for s in ("qn", "kn") for k in a[s])
    assert "zero learning rate" in (tmp_path / "docs" / "LOG.md").read_text().split("end-to-end fine-tune")[-1]


def test_zero_learning_rate_with_the_controller_moves_only_the_biases_toy(on_disk, best_run, tmp_path,
                                                                          monkeypatch):  # noqa: F811
    res0, run = best_run
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run, [*CTL, "--lr", "0"])
    same_evals(res["evals"][0], res0["evals"][-1])
    a, b = load(run / "ckpt_last.pt"), load(ft / "ckpt_last.pt")
    for s in ("qn", "kn"):
        assert all(torch.equal(a[s][k], b[s][k]) for k in a[s] if k != "b")
        assert not torch.equal(a[s]["b"], b[s]["b"])
    gap = res["zero_lr_check"]
    print("toy, --lr 0 with the controller, final against the run's last evaluation:", json.dumps(gap))
    assert abs(gap["q_firing_rate_mean"]) < 0.05 and abs(gap["k_firing_rate_mean"]) < 0.05


def test_zero_learning_rate_that_does_not_reproduce_fails_toy(on_disk, best_run, tmp_path, monkeypatch):  # noqa: F811
    _, run = best_run
    calls = {"n": 0}
    real = finetune_e2e.evaluate

    def drifting(*a, **k):                                   # the last evaluation comes out 5% worse
        ev = real(*a, **k)
        calls["n"] += 1
        if calls["n"] == 3:
            ev["kl_next_token"] *= 1.05
        return ev

    monkeypatch.setattr(finetune_e2e, "evaluate", drifting)
    with pytest.raises(SystemExit, match="with --lr 0 nothing trains"):
        finetune(on_disk, tmp_path, monkeypatch, run, ["--train", "all", "--lr", "0"])


# --- the saved checkpoint in the analysis scripts ---------------------------------------------------------


def test_result_trims_and_scores_like_a_train_py_checkpoint_toy(on_disk, best_run, tmp_path, monkeypatch):  # noqa: F811
    from analysis import firing_rates, seen_vs_unseen
    root = on_disk[0]
    _, run = best_run
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run, CTL)
    last = res["evals"][-1]

    def svu(ckpt, name):
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(ft), "--cache", str(root / "cache"), "--groups",
                                          "1", "--ckpt", ckpt, "--device", "cpu", "--out", str(out)])
        seen_vs_unseen.main()
        return json.loads(out.read_text())

    unseen = svu("ckpt_last.pt", "svu.json")["unseen"]
    for k in ("kl_attn_pattern", "kl_next_token", "attn_output_nmse"):
        assert unseen[k] == pytest.approx(last[k], rel=1e-5), k

    out = tmp_path / "fr.json"
    monkeypatch.setattr(sys, "argv", ["firing_rates.py", str(ft), "--cache", str(root / "cache"), "--seqs", "8",
                                      "--trim", "ckpt_trimmed.pt", "--out", str(out)])
    firing_rates.main()
    fr, = json.loads(out.read_text())
    assert fr["rate_cap"] == CAP and fr["trimmed_ckpt"] == "ckpt_trimmed.pt"
    a, t = load(ft / "ckpt_last.pt"), load(ft / "ckpt_trimmed.pt")
    assert t["args"] == a["args"]
    for s in ("qn", "kn"):
        assert all(torch.equal(a[s][k], t[s][k]) for k in a[s] if k != "b")
        assert (t[s]["b"] <= a[s]["b"]).all()                 # trimming only lowers biases
    trimmed = svu("ckpt_trimmed.pt", "svu_trim.json")["unseen"]
    assert all(np.isfinite(v) for v in trimmed.values())
