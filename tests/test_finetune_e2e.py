"""finetune_e2e.py and qkn/e2e.py on tiny randomly initialised models. Every number here is toy and says nothing
about real models."""
import json
import sys

import numpy as np
import pytest
import torch

import finetune_e2e
from qkn.attn import attn_forward, block_inputs, decoder_layers, get_attn
from qkn.cache import ActCache
from qkn.e2e import e2e_losses, kl_positions, layer_inputs, next_token_kl, run_from, trainable
from test_pin_jump import same_evals, train_main
from test_smoke import SEQ, fresh, on_disk, setup  # noqa: F401 (fixtures)


# --- running the model from one layer onward -------------------------------------------------------


def test_running_from_a_layer_equals_the_full_forward_pass_toy(setup):  # noqa: F811
    model, attn, ids, _, layer = setup
    starts = [0, layer] if layer == 2 else [layer]  # Qwen3.5's toy has only one softmax layer, the last
    full = model(input_ids=ids[:4]).logits
    for start in starts:
        x, kw = layer_inputs(model, start, ids[:4])
        logits, out, logp = run_from(model, start, x, kw)
        assert torch.allclose(logits, full, atol=1e-5, rtol=1e-5), start
        # the normed residual stream is the block input that the cache stores
        h, pos = block_inputs(model, start, ids[:4])
        assert torch.allclose(decoder_layers(model)[start].input_layernorm(x), h, atol=1e-6)
        out_ref, logp_ref = attn_forward(get_attn(model, start), h, pos)
        assert torch.allclose(out, out_ref, atol=1e-6) and torch.allclose(logp, logp_ref, atol=1e-6)
    # only the chosen positions are unembedded, and they are the same numbers
    pos = kl_positions(4, ids.shape[1], 5, generator=torch.Generator().manual_seed(0))
    part, _, _ = run_from(model, layer, *layer_inputs(model, layer, ids[:4]), positions=pos)
    assert part.shape == (4, 5, full.shape[-1])
    assert torch.allclose(part, full.gather(1, pos[..., None].expand(-1, -1, full.shape[-1])), atol=1e-5, rtol=1e-5)
    # the model is left as it was
    assert torch.equal(model(input_ids=ids[:4]).logits, full)


def test_kl_positions_toy():
    g = torch.Generator().manual_seed(0)
    p = kl_positions(3, 64, 10, skip=32, generator=g)
    assert p.shape == (3, 10) and p.min() >= 32 and p.max() < 64
    assert all(len(set(row.tolist())) == 10 for row in p) and torch.equal(p, p.sort(-1).values)
    assert kl_positions(2, 40, 256, skip=32).shape == (2, 8)  # capped at the positions there are
    with pytest.raises(ValueError):
        kl_positions(1, 32, 4, skip=32)


def test_exact_start_has_zero_end_to_end_kl_toy(setup):  # noqa: F811
    """Zero-bias ICA init reproduces the layer, so the patched model is the original one."""
    model, attn, ids, calib, layer = setup
    qn, kn = fresh(attn, calib, rate=None)
    pos = kl_positions(4, ids.shape[1], 32, generator=torch.Generator().manual_seed(0))
    t = e2e_losses(model, layer, qn, kn, ids[:4], pos)
    assert t["e2e"].item() < 1e-7 and t["attn"].item() < 1e-6 and t["out"].item() < 1e-6
    # and a calibrated (no longer exact) start is clearly not
    qn, kn = fresh(attn, calib, rate=0.2)
    assert e2e_losses(model, layer, qn, kn, ids[:4], pos)["e2e"].item() > 1e-4


def test_gradient_reaches_the_neurons_through_the_later_layers_toy(setup):  # noqa: F811
    """The autograd gradient of the next-token KL alone agrees with a finite difference along it."""
    model, attn, ids, calib, layer = setup
    qn, kn = fresh(attn, calib, rate=0.2)
    params = trainable(qn, "dec") + trainable(kn, "dec")
    pos = kl_positions(4, ids.shape[1], 32, generator=torch.Generator().manual_seed(0))
    loss = lambda: e2e_losses(model, layer, qn, kn, ids[:4], pos)["e2e"]  # noqa: E731
    grads = torch.autograd.grad(loss(), params)
    assert all(g.abs().sum() > 0 for g in grads)  # query and key sides both get a gradient
    norm = torch.sqrt(sum((g.double() ** 2).sum() for g in grads)).item()
    eps = 1e-2 / norm
    with torch.no_grad():
        for p, g in zip(params, grads):
            p.add_(eps * g)
        up = loss().item()
        for p, g in zip(params, grads):
            p.sub_(2 * eps * g)
        down = loss().item()
        for p, g in zip(params, grads):
            p.add_(eps * g)
    assert (up - down) / (2 * eps) == pytest.approx(norm ** 2, rel=0.05)


def test_trainable_picks_the_output_side_or_everything_toy(setup):  # noqa: F811
    _, attn, _, calib, _ = setup
    qn, _ = fresh(attn, calib, rate=0.2)
    assert {id(p) for p in trainable(qn, "dec")} == {id(qn.D), id(qn.g)}
    assert not qn.W.requires_grad and not qn.b.requires_grad and qn.D.requires_grad
    assert len(trainable(qn, "all")) == 4 and all(p.requires_grad for p in qn.parameters())
    with pytest.raises(ValueError):
        trainable(qn, "enc")


@pytest.mark.parametrize("which", ["dec", "all"])
def test_short_fine_tune_lowers_the_end_to_end_kl_on_its_batches_toy(setup, which):  # noqa: F811
    model, attn, ids, calib, layer = setup
    qn, kn = fresh(attn, calib, rate=0.2)
    opt = torch.optim.AdamW(trainable(qn, which) + trainable(kn, which), lr=3e-3, betas=(0.9, 0.95),
                            weight_decay=0.0)
    pos = kl_positions(8, ids.shape[1], 32, generator=torch.Generator().manual_seed(0))
    batch = ids[:8]
    with torch.no_grad():
        before = e2e_losses(model, layer, qn, kn, batch, pos)["e2e"].item()
    for _ in range(40):
        t = e2e_losses(model, layer, qn, kn, batch, pos)
        opt.zero_grad(); (t["e2e"] + t["attn"] + t["out"]).backward(); opt.step()
    with torch.no_grad():
        after = e2e_losses(model, layer, qn, kn, batch, pos)["e2e"].item()
    assert after < 0.7 * before, (before, after)


def test_next_token_kl_toy():
    a = torch.randn(2, 3, 7)
    assert next_token_kl(a, a).abs().item() < 1e-7 and next_token_kl(a, torch.randn(2, 3, 7)).item() > 0


def test_schedule_warms_up_then_falls_to_zero_toy():
    f = [finetune_e2e.schedule(s, 100) for s in range(100)]
    assert f[0] == 0 and f[4] == pytest.approx(0.8) and f[5] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[5:], f[6:])) and f[99] < 1e-3


def test_ids_come_in_the_order_the_block_inputs_do_toy(on_disk):  # noqa: F811
    cache = ActCache(on_disk[0] / "cache")
    hs = list(cache.shuffled(5, 10, seed=3))
    for h, (rows, ids) in zip(hs, cache.shuffled_ids(5, 10, seed=3)):
        assert torch.equal(h, cache.read(rows))
        assert torch.equal(ids, torch.from_numpy(cache.ids[rows].astype(np.int64)))


# --- the script -------------------------------------------------------------------------------------


def finetune(on_disk, tmp_path, monkeypatch, run, extra=(), out="ft"):  # noqa: F811
    root = on_disk[0]
    monkeypatch.setattr(finetune_e2e, "__file__", str(tmp_path / "finetune_e2e.py"))  # LOG.md into tmp_path
    finetune_e2e.main([str(run), "--cache", str(root / "cache"), "--out", str(tmp_path / out), "--device", "cpu",
                       "--tokens", str(12 * SEQ), "--eval-every", str(6 * SEQ), "--lr", "3e-3",
                       "--kl-positions", "8", *extra])
    return json.loads((tmp_path / out / "results.json").read_text()), tmp_path / out


def firing(model, layer, mod, ids):
    h, _ = block_inputs(model, layer, ids)
    return mod.pre(h) > 0


def load(path):
    return torch.load(path, map_location="cpu")


@pytest.mark.parametrize("pin", [[], ["--pin", "qk"]], ids=["plain", "pin_qk"])
def test_train_dec_keeps_the_encoder_and_the_firing_toy(on_disk, tmp_path, monkeypatch, pin):  # noqa: F811
    import train
    from transformers import AutoModelForCausalLM
    res0, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.2", *pin])
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run)
    # the first evaluation reproduces the run's own last one, and later ones follow at every --eval-every
    same_evals(res["evals"][0], res0["evals"][-1])
    assert [e["train_tokens"] for e in res["evals"]] == [0, 6 * SEQ, 12 * SEQ]
    assert res["init_from"]["run"] == str(run) and res["init_from"]["ckpt"] == "ckpt_last.pt"
    assert res["args"]["train"] == "dec" and res["variant"].endswith("+e2e_dec")
    a, b = load(run / "ckpt_last.pt"), load(ft / "ckpt_last.pt")
    for side in ("qn", "kn"):
        assert set(a[side]) == set(b[side])
        assert torch.equal(a[side]["W"], b[side]["W"]) and torch.equal(a[side]["b"], b[side]["b"])
        assert not torch.equal(a[side]["D"], b[side]["D"]) and not torch.equal(a[side]["g"], b[side]["g"])
    root, layer, _ = on_disk
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval().requires_grad_(False)
    ids = ActCache(root / "cache").heldout
    for side in ("qn", "kn"):
        mods = []
        for ck in (a, b):
            _, qn, kn = train.build_from_args(model, ck["args"])
            qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
            mods.append(qn if side == "qn" else kn)
        assert torch.equal(firing(model, layer, mods[0], ids), firing(model, layer, mods[1], ids))
    assert res["evals"][-1]["q_firing_rate_mean"] == res["evals"][0]["q_firing_rate_mean"]
    # the checkpoint keeps the run's args for the analysis scripts, the fine-tune's under their own key
    assert b["args"]["tokens"] == a["args"]["tokens"] and b["args"]["finetune_e2e"]["train"] == "dec"
    entry = (tmp_path / "docs" / "LOG.md").read_text().split("end-to-end fine-tune")[-1]
    assert "toy, before" in entry and "toy, after" in entry and "--train dec" in entry and str(run) in entry


def test_train_all_moves_the_encoder_and_reports_firing_toy(on_disk, tmp_path, monkeypatch, capsys):  # noqa: F811
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.2", "--pin", "qk"])
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run, ["--train", "all"])
    a, b = load(run / "ckpt_last.pt"), load(ft / "ckpt_last.pt")
    assert not torch.equal(a["qn"]["W"], b["qn"]["W"]) and not torch.equal(a["kn"]["b"], b["kn"]["b"])
    printed = capsys.readouterr().out
    assert printed.count("firing per token") == 3 and " rate " in printed
    assert all(np.isfinite(e["kl_next_token"]) for e in res["evals"])


def test_output_offset_is_trained_in_dec_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.2", "--out-bias"])
    _, ft = finetune(on_disk, tmp_path, monkeypatch, run)
    a, b = load(run / "ckpt_last.pt"), load(ft / "ckpt_last.pt")
    assert not torch.equal(a["qn"]["c"], b["qn"]["c"]) and torch.equal(a["qn"]["W"], b["qn"]["W"])


def test_refuses_a_checkpoint_that_does_not_reproduce_its_run_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.2"])
    res = json.loads((run / "results.json").read_text())
    res["evals"][-1]["kl_attn_pattern"] *= 1.5
    (run / "results.json").write_text(json.dumps(res))
    with pytest.raises(SystemExit, match="does not reproduce"):
        finetune(on_disk, tmp_path, monkeypatch, run)


def test_outputs_load_through_the_analysis_scripts_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    from analysis import firing_rates, pair_metrics, seen_vs_unseen
    root = on_disk[0]
    _, run = train_main(on_disk, tmp_path, monkeypatch, ["--rate-cap", "0.2"])
    res, ft = finetune(on_disk, tmp_path, monkeypatch, run)
    last = res["evals"][-1]

    out = tmp_path / "svu.json"
    monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(ft), "--cache", str(root / "cache"), "--groups", "1",
                                      "--ckpt", "ckpt_last.pt", "--device", "cpu", "--out", str(out)])
    seen_vs_unseen.main()
    unseen = json.loads(out.read_text())["unseen"]
    for k in ("kl_attn_pattern", "kl_next_token", "attn_output_nmse"):
        assert unseen[k] == pytest.approx(last[k], rel=1e-5), k

    out = tmp_path / "fr.json"
    monkeypatch.setattr(sys, "argv", ["firing_rates.py", str(ft), "--cache", str(root / "cache"), "--seqs", "4",
                                      "--out", str(out)])
    firing_rates.main()
    fr, = json.loads(out.read_text())
    assert fr["rate_cap"] == 0.2 and fr["qn"]["neurons_firing_per_token"] > 0

    out = tmp_path / "pm.json"
    monkeypatch.setattr(pair_metrics, "MIN_ATTN", 0.05)  # toy attention is flat; KL_TOL stays: results.json is real
    monkeypatch.setattr(sys, "argv", ["pair_metrics.py", str(ft), "--cache", str(root / "cache"), "--out", str(out)])
    threads = torch.get_num_threads()
    pair_metrics.main()
    torch.set_num_threads(threads)
    r, = json.loads(out.read_text())["checkpoints"].values()
    assert r["kl_attn_pattern_in_results"] == pytest.approx(last["kl_attn_pattern"])
