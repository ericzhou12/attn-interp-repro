"""--rate-cap-k: the key neurons get their own firing-rate cap, and --rate-cap then caps the query neurons only.
Tiny random models and made-up tensors only: every number here is toy and says nothing about real models."""
import json
import sys

import pytest
import torch

import finetune_e2e
import qkn.neurons as N
from qkn.cache import ActCache
from qkn.neurons import CapController, key_cap, rate_cap_penalty
from test_cap_control import big_cache, spy_run  # noqa: F401 (fixture)
from test_pin_jump import REFERENCE, fingerprint, reload_and_eval, same_evals, train_main
from test_smoke import SEQ, on_disk, setup  # noqa: F401 (fixtures)

Q_CAP, K_CAP = 0.2, 0.05


def load(path):
    return torch.load(path, map_location="cpu")


def calib_tokens(root, n=300, batch=4):
    """The tokens train.py --cache sets the starting biases on (--calib-tokens 300, as train_main passes)."""
    cache = ActCache(root / "cache")
    rows = range(0, -(-n // (SEQ - 16) // batch) * batch)
    return cache.read(rows)[:, 16:].flatten(0, 1).float()[:n]


# --- not given: nothing changes ----------------------------------------------------------------------


def test_not_given_matches_the_untouched_code_path_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """Without the flag a short toy run gives the bits of the code before any option existed (tests/test_pin_jump.py's
    reference fingerprints), and records rate_cap_k as None with an unchanged variant name."""
    assert fingerprint(on_disk, tmp_path, monkeypatch) == REFERENCE[str(on_disk[1])]
    res = json.loads((tmp_path / "baseline" / "results.json").read_text())
    assert res["args"]["rate_cap_k"] is None and res["args"]["variant"] == "baseline"
    assert load(tmp_path / "baseline" / "ckpt_last.pt")["args"]["rate_cap_k"] is None
    assert "key cap" not in (tmp_path / "docs" / "LOG.md").read_text()


def test_given_equal_to_the_cap_changes_only_the_name_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    a, ra = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.07"], tokens=8 * SEQ, out="a")
    b, rb = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.07", "--rate-cap-k", "0.07"], tokens=8 * SEQ,
                       out="b")
    for f in ("ckpt_init.pt", "ckpt_last.pt"):
        sa, sb = load(ra / f), load(rb / f)
        assert all(torch.equal(sa[s][k], sb[s][k]) for s in ("qn", "kn") for k in sa[s])
    assert a["evals"] == b["evals"] and b["args"]["variant"] == "capk0.07"


def test_variant_suffix_and_range_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(None, None, False, 128, "qk", cap_mode="control", rate_cap_k=0.042) == "_pinqk_capctl_capk0.042"
    for bad in ("0", "1", "-0.1"):
        with pytest.raises(SystemExit, match="--rate-cap-k must be between 0 and 1"):
            train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap-k", bad], tokens=4 * SEQ)


# --- given: calibration, penalty, controller -----------------------------------------------------------


def test_biases_are_calibrated_to_each_sides_cap_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """The key biases start where a run with --rate-cap K_CAP puts them and the query biases where one with --rate-cap
    Q_CAP does, bit for bit (the ICA init does not depend on the cap), and each side fires on its cap's share of the
    calibration tokens."""
    import train
    from transformers import AutoModelForCausalLM
    root = on_disk[0]
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(Q_CAP), "--rate-cap-k", str(K_CAP)],
                        tokens=4 * SEQ, out="both")
    _, rq = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(Q_CAP)], tokens=4 * SEQ, out="q")
    _, rk = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(K_CAP)], tokens=4 * SEQ, out="k")
    init, iq, ik = (load(r / "ckpt_init.pt") for r in (run, rq, rk))
    assert all(torch.equal(init["qn"][k], iq["qn"][k]) for k in init["qn"])
    assert all(torch.equal(init["kn"][k], ik["kn"][k]) for k in init["kn"])
    assert not torch.equal(init["qn"]["b"], ik["qn"]["b"]) and not torch.equal(init["kn"]["b"], iq["kn"]["b"])
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    _, qn, kn = train.build_from_args(model, init["args"])
    qn.load_state_dict(init["qn"]); kn.load_state_dict(init["kn"])
    x = calib_tokens(root)
    with torch.no_grad():
        rq_, rk_ = ((m.eval().pre(x) > 0).float().mean(0) for m in (qn, kn))
    print(f"toy: rate on the 300 calibration tokens, Q mean {100 * rq_.mean():.2f}% (cap {100 * Q_CAP:g}%), "
          f"K mean {100 * rk_.mean():.2f}% (cap {100 * K_CAP:g}%)")
    assert (rq_ - Q_CAP).abs().max() <= 2 / len(x) and (rk_ - K_CAP).abs().max() <= 2 / len(x)


def test_penalty_uses_the_key_cap_on_the_key_side_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """Every penalty train.py computes on the key neurons uses the key cap, and on those very pre-activations it is
    zero when each key neuron fires just below the key cap and positive just above it."""
    import train
    calls = []

    def spy(pre, cap):
        out = rate_cap_penalty(pre, cap)
        calls.append((pre.detach().clone(), cap, out.detach().clone()))
        return out
    monkeypatch.setattr(train, "rate_cap_penalty", spy)
    q_cap, k_cap = 0.02, 0.3   # the key cap far from the query cap, so that using the wrong one would show
    train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(q_cap), "--rate-cap-k", str(k_cap)], tokens=8 * SEQ)
    q_heads = calls[0][0].shape[-2]
    k_calls = [c for c in calls if c[0].shape[-2] != q_heads]
    assert len(calls) == 4 and len(k_calls) == 2                       # 2 steps x (query, key)
    assert all(c[1] == q_cap for c in calls if c[0].shape[-2] == q_heads) and all(c[1] == k_cap for c in k_calls)
    pre = k_calls[-1][0]
    flat = pre.reshape(-1, *pre.shape[-2:])
    n = flat.shape[0]
    for share, want_zero in ((k_cap - 2 / n, True), (k_cap + 4 / n, False)):
        # shift each key neuron so that it fires on `share` of the batch's tokens
        thr = torch.quantile(flat, 1 - share, dim=0)
        shifted = flat - thr + 1e-6 * flat.abs().max()
        r = (shifted > 0).float().mean(0)
        pen = rate_cap_penalty(shifted, k_cap)
        print(f"toy: key neurons at {100 * r.mean():.2f}% against the key cap {100 * k_cap:g}%: penalty {pen.item():.3g}")
        assert (pen.item() == 0) == want_zero
        assert ((r <= k_cap).all() if want_zero else (r > k_cap).all())
    # with the query cap the below-key-cap firing would have been penalised: the cap given is the one that counts
    assert rate_cap_penalty(flat - torch.quantile(flat, 1 - (k_cap - 2 / n), dim=0), q_cap).item() > 0


def test_controller_holds_the_key_side_at_the_key_cap_toy(big_cache, tmp_path, monkeypatch):  # noqa: F811
    """--cap-mode control: the controllers get their side's cap, and over a short run the key neurons' training-batch
    rate settles at the key cap and the query neurons' at --rate-cap."""
    q_cap, k_cap = 0.07, 0.14
    rates, made = [], []
    init, step = CapController.__init__, CapController.step

    def spy_init(self, mod, cap, gain=N.CAP_GAIN):
        init(self, mod, cap, gain)
        made.append(self)

    def spy_step(self):
        r = step(self)
        rates.append((self.cap, r.mean().item()))
        return r
    monkeypatch.setattr(CapController, "__init__", spy_init)
    monkeypatch.setattr(CapController, "step", spy_step)
    res, _ = train_main(big_cache, tmp_path, monkeypatch, ["--cap-mode", "control", "--rate-cap", str(q_cap),
                                                           "--rate-cap-k", str(k_cap)], tokens=200 * 4 * SEQ)
    assert [c.cap for c in made] == [q_cap, k_cap] and made[0].mod.n_heads > made[1].mod.n_heads
    q = torch.tensor([r for c, r in rates if c == q_cap])
    k = torch.tensor([r for c, r in rates if c == k_cap])
    print(f"toy: training-batch rate over the last 100 of 200 steps, Q {100 * q[-100:].mean():.2f}% (cap "
          f"{100 * q_cap:g}%), K {100 * k[-100:].mean():.2f}% (cap {100 * k_cap:g}%); held-out K "
          f"{100 * res['evals'][-1]['k_firing_rate_mean']:.2f}%")
    assert len(q) == len(k) == 200
    assert abs(k[-100:].mean().item() - k_cap) < 0.05 * k_cap and abs(q[-100:].mean().item() - q_cap) < 0.05 * q_cap
    assert res["args"]["variant"] == "capctl_capk0.14"


# --- checkpoints and the scripts that read them --------------------------------------------------------


def test_round_trip_run_folder_and_old_args_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    import train
    from transformers import AutoModelForCausalLM
    root = on_disk[0]
    monkeypatch.chdir(tmp_path)  # the default run folder is relative: keep it out of the repo
    res, _ = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(Q_CAP), "--rate-cap-k", str(K_CAP)],
                        tokens=4 * SEQ, out=None)
    run = tmp_path / "runs" / f"model_L{on_disk[1]}_cap{Q_CAP:g}_seed0_capk{K_CAP:g}"
    res = json.loads((run / "results.json").read_text())
    ck = load(run / "ckpt_last.pt")
    assert res["args"]["rate_cap_k"] == ck["args"]["rate_cap_k"] == K_CAP and ck["args"]["rate_cap"] == Q_CAP
    assert key_cap(ck["args"]) == K_CAP and set(ck["qn"]) == {"W", "b", "D", "g"}
    _, _, again = reload_and_eval(on_disk, run)
    same_evals(again, res["evals"][-1], rel=1e-4)
    assert f"cap {Q_CAP:g}, key cap {K_CAP:g}, seed 0" in (tmp_path / "docs" / "LOG.md").read_text()
    # args saved before the option existed still build, and their key cap is --rate-cap
    old = {k: v for k, v in ck["args"].items() if k != "rate_cap_k"}
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    _, q_old, k_old = train.build_from_args(model, old)
    q_old.load_state_dict(ck["qn"]); k_old.load_state_dict(ck["kn"])
    assert key_cap(old) == Q_CAP and key_cap(argparse_ns(old)) == Q_CAP and key_cap(argparse_ns(ck["args"])) == K_CAP


def argparse_ns(d):
    import argparse
    return argparse.Namespace(**d)


def test_finetune_all_uses_the_key_cap_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    from test_finetune_e2e import finetune
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(Q_CAP), "--rate-cap-k", str(K_CAP)],
                        tokens=4 * SEQ)
    caps = []

    def spy(pre, cap):
        caps.append((pre.shape[-2], cap))
        return rate_cap_penalty(pre, cap)
    monkeypatch.setattr(finetune_e2e, "rate_cap_penalty", spy)
    ft_res, ft = finetune(on_disk, tmp_path, monkeypatch, run, ["--train", "all"])
    q_heads = caps[0][0]
    assert caps and all(c == (Q_CAP if h == q_heads else K_CAP) for h, c in caps)
    assert {c for _, c in caps} == {Q_CAP, K_CAP}
    assert load(ft / "ckpt_last.pt")["args"]["rate_cap_k"] == K_CAP
    assert f"rate cap {Q_CAP:g} (keys {K_CAP:g})" in (tmp_path / "docs" / "LOG.md").read_text()
    assert all(e["kl_next_token"] == e["kl_next_token"] for e in ft_res["evals"])  # not NaN


def test_firing_rates_judges_key_neurons_against_the_key_cap_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    from analysis import firing_rates
    root = on_disk[0]
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(Q_CAP), "--rate-cap-k", str(K_CAP)],
                        tokens=4 * SEQ, out="both")
    _, plain = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", str(Q_CAP)], tokens=4 * SEQ, out="plain")
    out = tmp_path / "fr.json"
    monkeypatch.setattr(sys, "argv", ["firing_rates.py", str(run), str(plain), "--cache", str(root / "cache"),
                                      "--seqs", "4", "--trim", "ckpt_trimmed.pt", "--out", str(out)])
    firing_rates.main()
    fr, fp = json.loads(out.read_text())
    n = load(run / "ckpt_last.pt")["qn"]["b"].shape[-1]
    assert (fr["rate_cap"], fr["rate_cap_k"]) == (Q_CAP, K_CAP) and (fp["rate_cap"], fp["rate_cap_k"]) == (Q_CAP, Q_CAP)
    assert fr["qn"]["allowed_by_cap"] == pytest.approx(Q_CAP * n) and fr["kn"]["allowed_by_cap"] == pytest.approx(K_CAP * n)
    assert fp["kn"]["allowed_by_cap"] == pytest.approx(Q_CAP * n)
    # the trimmed key neurons are cut back to the key cap (counted on other sequences, so loosely)
    print(f"toy: key neurons firing per token {fr['kn']['neurons_firing_per_token']:.2f} (key cap allows "
          f"{fr['kn']['allowed_by_cap']:.2f}), trimmed {fr['kn']['trimmed_on_other_sequences']['neurons_firing_per_token']:.2f}")
    assert fr["kn"]["trimmed_on_other_sequences"]["rate_max"] < 3 * K_CAP < Q_CAP


# --- with --experts ----------------------------------------------------------------------------------------


def test_with_experts_each_side_uses_its_cap_in_calibration_and_control_toy(big_cache, tmp_path, monkeypatch):  # noqa: F811
    """--experts 2: the routed calibration of the key side uses the key cap (its biases are those of a --rate-cap K run,
    bit for bit, and the query side's those of a --rate-cap Q run), and under --cap-mode control the routed controller
    holds the key side's training-batch rate (over all tokens) at the key cap."""
    q_cap, k_cap = 0.07, 0.14
    ex = ["--experts", "2"]
    _, run = train_main(big_cache, tmp_path, monkeypatch, ex + ["--rate-cap", str(q_cap), "--rate-cap-k", str(k_cap)],
                        tokens=4 * SEQ, out="both")
    _, rq = train_main(big_cache, tmp_path, monkeypatch, ex + ["--rate-cap", str(q_cap)], tokens=4 * SEQ, out="q")
    _, rk = train_main(big_cache, tmp_path, monkeypatch, ex + ["--rate-cap", str(k_cap)], tokens=4 * SEQ, out="k")
    init, iq, ik = (load(r / "ckpt_init.pt") for r in (run, rq, rk))
    assert "R" in init["kn"] and init["args"]["experts"] == 2
    assert all(torch.equal(init["qn"][k], iq["qn"][k]) for k in init["qn"])
    assert all(torch.equal(init["kn"][k], ik["kn"][k]) for k in init["kn"])
    assert not torch.equal(init["kn"]["b"], iq["kn"]["b"])

    rates, made = [], []
    c_init, c_step = CapController.__init__, CapController.step

    def spy_init(self, mod, cap, gain=N.CAP_GAIN):
        c_init(self, mod, cap, gain)
        made.append(self)

    def spy_step(self):
        r = c_step(self)
        rates.append((self.cap, r.mean().item()))
        return r
    monkeypatch.setattr(CapController, "__init__", spy_init)
    monkeypatch.setattr(CapController, "step", spy_step)
    res, _ = train_main(big_cache, tmp_path, monkeypatch, ex + ["--cap-mode", "control", "--rate-cap", str(q_cap),
                                                                "--rate-cap-k", str(k_cap)], tokens=200 * 4 * SEQ,
                        out="ctl")
    assert [c.cap for c in made] == [q_cap, k_cap] and all(c.mod.experts == 2 for c in made)
    q = torch.tensor([r for c, r in rates if c == q_cap])
    k = torch.tensor([r for c, r in rates if c == k_cap])
    print(f"toy, --experts 2: training-batch rate over the last 100 of 200 steps, Q {100 * q[-100:].mean():.2f}% "
          f"(cap {100 * q_cap:g}%), K {100 * k[-100:].mean():.2f}% (cap {100 * k_cap:g}%)")
    assert abs(k[-100:].mean().item() - k_cap) < 0.05 * k_cap and abs(q[-100:].mean().item() - q_cap) < 0.05 * q_cap
    assert res["args"]["variant"] == "capctl_exp2_capk0.14"
