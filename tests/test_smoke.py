"""Checks on a tiny randomly initialised Qwen3-architecture model (no downloads)."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
import pytest
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl, query_weight, swapped
from qkn.cache import ActCache, to_float16
from qkn.data import batches, heldout_and_train
from qkn.metrics import evaluate, two_seed_stability
from qkn.neurons import (FactoredHeadNeurons, HeadNeurons, init_split_sign_ica, make_neurons, n_params,
                         rate_cap_penalty)

HD = 16


def tiny(arch):
    torch.manual_seed(0)
    common = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=HD, max_position_embeddings=256)
    if arch == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(**common)), 2
    cfg = Qwen3_5TextConfig(**common, layer_types=["linear_attention"] * 3 + ["full_attention"],
                            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
                            linear_num_value_heads=4)
    return Qwen3_5ForCausalLM(cfg), 3


@pytest.fixture(scope="module", params=["qwen3", "qwen3_5"])
def setup(request):
    model, layer = tiny(request.param)
    model.eval().requires_grad_(False)
    ids = torch.randint(0, 300, (24, 64))
    attn = get_attn(model, layer)
    h, _ = block_inputs(model, layer, ids)
    return model, attn, ids, h.flatten(0, 1), layer


def fresh(attn, calib, rate):
    qn, kn = HeadNeurons(64, 4, HD, 2 * HD), HeadNeurons(64, 2, HD, 2 * HD)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=rate)
    return qn, kn


def test_manual_attention_matches_library(setup):
    model, attn, ids, _, LAYER = setup
    h, pos = block_inputs(model, LAYER, ids[:4])
    out, logp = attn_forward(attn, h, pos)
    mask = torch.full((64, 64), float("-inf")).triu(1)[None, None]
    ref, _ = attn(hidden_states=h, position_embeddings=pos, attention_mask=mask)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(4, 4, 64), atol=1e-5)


def test_zero_bias_init_reproduces_native_qk(setup):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh(attn, calib, rate=None)
    h, pos = block_inputs(model, LAYER, ids[:4])
    assert torch.allclose(qn(h), F.linear(h, query_weight(attn)), atol=1e-4)
    assert torch.allclose(kn(h), attn.k_proj(h), atol=1e-4)
    res = evaluate(model, LAYER, qn, kn, ids[:8], skip=8)
    assert res["kl_attn_pattern"] < 1e-6 and res["kl_next_token"] < 1e-6
    # each signed axis fires on about half the tokens before biases are set
    assert 0.4 < res["q_firing_rate_mean"] < 0.6


def test_query_and_key_neurons_share_a_basis(setup):
    """q . k equals the sum over aligned neuron pairs at init (before the per-head norm)."""
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh(attn, calib, rate=None)
    h, _ = block_inputs(model, LAYER, ids[:2])
    q = F.linear(h, query_weight(attn)).view(2, 64, 4, HD)[:, :, 1]          # query head 1 reads key head 0
    k = attn.k_proj(h).view(2, 64, 2, HD)[:, :, 0]
    zq, zk = F.relu(qn.pre(h))[:, :, 1], F.relu(kn.pre(h))[:, :, 0]
    gram = qn.directions()[1] @ kn.directions()[0].T          # (neurons, neurons)
    pairwise = torch.einsum("xta,ac,xtc->xt", zq, gram, zk)
    assert torch.allclose(pairwise, (q * k).sum(-1), atol=1e-3)


def test_bias_init_hits_target_rate(setup):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh(attn, calib, rate=0.07)
    for mod in (qn, kn):
        rate = (mod.pre(calib) > 0).float().mean(0)
        assert torch.allclose(rate, torch.full_like(rate, 0.07), atol=0.01)


def test_param_budget_matches_post():
    """16 query heads + 8 key heads, 256 neurons each, on d_model 2048 / head_dim 128."""
    qn, kn = HeadNeurons(2048, 16, 128, 256), HeadNeurons(2048, 8, 128, 256)
    native = 2048 * 16 * 128 + 2048 * 8 * 128
    assert round(100 * n_params(qn, kn) / native, 1) == 212.6


def test_training_lowers_loss_and_respects_cap(setup):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh(attn, calib, rate=0.2)
    opt = torch.optim.AdamW(list(qn.parameters()) + list(kn.parameters()), lr=2e-3)
    h, pos = block_inputs(model, LAYER, ids)
    out_n, lp_n = attn_forward(attn, h, pos)
    hist = []
    for _ in range(150):
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        fit = pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var()
        pen = rate_cap_penalty(qn.last_pre, 0.2) + rate_cap_penalty(kn.last_pre, 0.2)
        opt.zero_grad(); (fit + 100 * pen).backward(); opt.step()
        hist.append(fit.item())
    assert hist[-1] < 0.8 * hist[0]
    assert (qn.last_pre > 0).float().mean((0, 1)).max() < 0.3


def test_swap_restores_model(setup):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh(attn, calib, rate=0.07)
    before = model(input_ids=ids[:2]).logits
    with swapped(attn, qn, kn):
        during = model(input_ids=ids[:2]).logits
    after = model(input_ids=ids[:2]).logits
    assert torch.equal(before, after) and not torch.allclose(before, during)


def test_two_seed_stability_bounds():
    a = torch.rand(500, 2, 8)
    assert two_seed_stability(a, a) == 1.0
    assert two_seed_stability(a, torch.rand(500, 2, 8)) == 0.0


def test_layer_selection_on_hybrid_model():
    from qkn.attn import full_attention_layers
    model, layer = tiny("qwen3_5")
    assert full_attention_layers(model) == [3]
    with pytest.raises(ValueError):
        get_attn(model, 0)


def test_param_budget_qwen35_2b():
    """8 query heads + 2 key heads of dim 256, 512 neurons each, on d_model 2048."""
    qn, kn = HeadNeurons(2048, 8, 256, 512), HeadNeurons(2048, 2, 256, 512)
    native = 2048 * 8 * 256 + 2048 * 2 * 256
    assert round(100 * n_params(qn, kn) / native, 1) == 225.1


# --- activation cache -------------------------------------------------------------------

SEQ = 48  # longer than the 32 positions evaluate() skips


@pytest.fixture(scope="module", params=["qwen3", "qwen3_5"])
def on_disk(request, tmp_path_factory):
    """A tiny model, tokenizer and text file on disk, plus a cache of 24 sequences made from them."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp(request.param)
    model, layer = tiny(request.param)
    model.save_pretrained(root / "model")
    raw = Tokenizer(models.WordLevel({f"w{i}": i for i in range(300)}, unk_token="w0"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="w0").save_pretrained(root / "model")
    rng = np.random.default_rng(0)
    (root / "docs.txt").write_text("\n".join(
        " ".join(f"w{i}" for i in rng.integers(0, 300, 3 * SEQ + 5)) for _ in range(30)))
    data = ["--dataset", "text", "--dataset-name", "", "--data-files", str(root / "docs.txt"),
            "--model", str(root / "model"), "--layer", str(layer), "--seq-len", str(SEQ), "--heldout-docs", "4",
            "--device", "cpu"]
    run_script("cache_acts", data + ["--tokens", str(24 * SEQ), "--batch", "4", "--out", str(root / "cache")])
    return root, layer, data


def run_script(name, argv):
    module = __import__(name)
    old, sys.argv = sys.argv, [f"{name}.py", *argv]
    try:
        module.main()
    finally:
        sys.argv = old


def test_cached_loss_matches_live(on_disk):
    from transformers import AutoTokenizer
    root, layer, data = on_disk
    model = type(tiny("qwen3" if layer == 2 else "qwen3_5")[0]).from_pretrained(root / "model").eval()
    model.requires_grad_(False)
    attn = get_attn(model, layer)
    cache = ActCache(root / "cache")
    held, texts = heldout_and_train(AutoTokenizer.from_pretrained(root / "model"), "text", None, "train", "text",
                                    SEQ, 4, str(root / "docs.txt"))
    ids = next(batches(AutoTokenizer.from_pretrained(root / "model"), texts, SEQ, 8))
    assert torch.equal(cache.heldout, held)
    assert torch.equal(torch.from_numpy(cache.ids[:8].copy()).long(), ids)
    assert not (cache.heldout[:, None] == torch.from_numpy(cache.ids[:].copy())[None]).all(-1).any()

    live = block_inputs(model, layer, ids)
    cached = cache.read(range(8)).float(), cache.pos
    assert not torch.equal(live[0], cached[0])  # it did go through float16
    assert torch.allclose(live[0], cached[0], rtol=2 ** -10, atol=1e-6)
    qn, kn = fresh(attn, live[0].flatten(0, 1), rate=0.07)
    losses = []
    for h, pos in (live, cached):
        out_n, lp_n = attn_forward(attn, h, pos)
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        losses.append((pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var()).item())
    assert losses[0] > 0.01 and losses[1] == pytest.approx(losses[0], rel=2e-3)


def test_cache_resumes_where_it_stopped(on_disk, tmp_path):
    root, _, data = on_disk
    for n in (9, 24):  # 9 is not a multiple of the batch size
        run_script("cache_acts", data + ["--tokens", str(n * SEQ), "--batch", "4", "--out", str(tmp_path / "c")])
        assert ActCache(tmp_path / "c").n_seq == n
    a, b = ActCache(root / "cache"), ActCache(tmp_path / "c")
    assert np.array_equal(a.ids, b.ids) and np.allclose(a.h, b.h, atol=1e-2)
    with pytest.raises(SystemExit, match="different cache"):
        run_script("cache_acts", data + ["--tokens", "9999", "--seq-len", "16", "--out", str(tmp_path / "c")])


def test_cache_order_covers_every_sequence_each_epoch(on_disk):
    cache = ActCache(on_disk[0] / "cache")
    key = {cache.h[i].tobytes(): i for i in range(cache.n_seq)}
    order = [key[h.numpy().tobytes()] for b in cache.shuffled(5, 10, seed=0) for h in b]
    again = [key[h.numpy().tobytes()] for b in cache.shuffled(5, 10, seed=0) for h in b]
    first, second = order[:24], order[24:48]
    assert sorted(first) == sorted(second) == list(range(24)) and first != second and order == again


def test_float16_guard():
    for bad in (float("nan"), float("inf"), 40_000.0):
        with pytest.raises(ValueError):
            to_float16(torch.tensor([1.0, bad]))


def test_train_from_cache_end_to_end(on_disk, tmp_path, monkeypatch):
    import train
    root, _, data = on_disk
    # send the log entry to a temporary docs/LOG.md, not the repo's
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "LOG.md").touch()
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    # the cached run must not touch the dataset
    monkeypatch.setattr(train, "heldout_and_train", lambda *a: pytest.fail("streamed the dataset"))
    keep = data[data.index("--model"):]
    run_script("train", keep + ["--cache", str(root / "cache"), "--tokens", str(60 * SEQ), "--batch", "4",
                                "--calib-tokens", "300", "--eval-every", "1e9", "--out", str(tmp_path / "run")])
    res = json.loads((tmp_path / "run" / "results.json").read_text())
    assert res["cache"]["unique_tokens"] == 24 * SEQ and res["cache"]["epochs"] == 2.5
    assert res["args"]["dataset"] == "text" and res["evals"][-1]["train_tokens"] == 60 * SEQ
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    entry = (tmp_path / "docs" / "LOG.md").read_text()
    assert "2.50 epochs" in entry and str(root / "cache") in entry and "toy, numbers" in entry


# --- cheaper variants: fewer neurons, factored encoder (all numbers here are toy) ----------


def fresh_variant(attn, calib, rate, n=2 * HD, rank=None, freeze=False, seed=0):
    qn, kn = make_neurons(64, 4, HD, n, rank, freeze), make_neurons(64, 2, HD, n, rank, freeze)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=rate, seed=seed)
    return qn, kn


def test_factored_full_rank_matches_unfactored_at_init(setup):
    model, attn, ids, calib, LAYER = setup
    qa, ka = fresh(attn, calib, rate=None)
    qf, kf = fresh_variant(attn, calib, rate=None, rank=HD)
    assert isinstance(kf, FactoredHeadNeurons) and not hasattr(ka, "P")
    hd_rows = attn.k_proj.weight.view(2, HD, 64)
    assert torch.equal(kf.P.data, hd_rows)                       # P is the native key projection
    assert torch.equal(qf.P.data, query_weight(attn).view(4, HD, 64))
    h, pos = block_inputs(model, LAYER, ids[:4])
    for a, f in ((qa, qf), (ka, kf)):
        assert torch.allclose(a.pre(h), f.pre(h), atol=1e-5)
        assert torch.allclose(a(h), f(h), atol=1e-5)
        assert torch.allclose(a.W, f.W, atol=1e-5)                # effective encoder U P
    res = evaluate(model, LAYER, qf, kf, ids[:8], skip=8)
    assert res["kl_attn_pattern"] < 1e-6 and res["kl_next_token"] < 1e-6
    # with biases set, the two still agree
    qa, ka = fresh(attn, calib, rate=0.07)
    qf, kf = fresh_variant(attn, calib, rate=0.07, rank=HD)
    assert torch.allclose(ka.b, kf.b, atol=1e-5) and torch.allclose(qa(h), qf(h), atol=1e-4)


@pytest.mark.parametrize("n,rank", [(24, None), (2 * HD, 8), (24, 8), (24, HD)])
def test_cheaper_variants_initialise_and_train(setup, n, rank):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh_variant(attn, calib, rate=0.2, n=n, rank=rank)
    for mod in (qn, kn):
        assert mod.n_neurons == n and mod.D.shape == (mod.n_heads, n, HD)
        rate = (mod.pre(calib) > 0).float().mean(0)
        assert torch.allclose(rate, torch.full_like(rate, 0.2), atol=0.01)
        assert torch.allclose(mod.D[:, : n // 2], -mod.D[:, n // 2:])   # +/- pairs
    if rank is not None and rank < HD:   # P rows span the top-rank subspace of the native keys
        Pk = attn.k_proj.weight[:HD]
        resid = kn.P[0] - (kn.P[0] @ torch.linalg.pinv(Pk)) @ Pk
        assert resid.norm() < 1e-4 * kn.P[0].norm()
    params = [p for m in (qn, kn) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3)
    h, pos = block_inputs(model, LAYER, ids)
    out_n, lp_n = attn_forward(attn, h, pos)
    hist = []
    for _ in range(60):
        out_s, lp_s = attn_forward(attn, h, pos, qn, kn)
        fit = pattern_kl(lp_n, lp_s).mean() + F.mse_loss(out_s, out_n) / out_n.var()
        pen = rate_cap_penalty(qn.last_pre, 0.2) + rate_cap_penalty(kn.last_pre, 0.2)
        assert qn.last_pre.shape[-2:] == (4, n) and kn.last_pre.shape[-2:] == (2, n)
        opt.zero_grad(); (fit + 100 * pen).backward(); opt.step()
        hist.append(fit.item())
    assert np.isfinite(hist).all() and hist[-1] < hist[0]
    res = evaluate(model, LAYER, qn, kn, ids[:4], skip=8)
    assert np.isfinite(res["kl_attn_pattern"]) and 0 < res["k_firing_rate_mean"] < 0.5


def test_fewer_neurons_keep_highest_variance_axes(setup):
    """With N/2 axes kept, the zero-bias keys equal the native keys minus the dropped ICA axes."""
    model, attn, ids, calib, LAYER = setup
    qa, ka = fresh(attn, calib, rate=None)
    qs, ks = fresh_variant(attn, calib, rate=None, n=24)
    da, ds = ka.directions()[0], ks.directions()[0]
    # each kept write direction is one of the full model's (in order), and the dropped ones carry less variance
    match = (ds[:12] @ da[:HD].T).abs().argmax(-1)
    assert torch.allclose(ds[:12], da[match], atol=1e-5) and (match.diff() > 0).all()
    var = (F.relu(ka.pre(calib))[:, 0, :HD] - F.relu(ka.pre(calib))[:, 0, HD:]).var(0) * da[:HD].norm(dim=-1) ** 2
    dropped = torch.ones(HD, dtype=torch.bool); dropped[match] = False
    assert var[match].min() >= var[dropped].max() - 1e-5


def test_frozen_projection_is_not_trained(setup):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh_variant(attn, calib, rate=0.2, rank=HD, freeze=True)
    assert not kn.P.requires_grad and kn.encoder_params() == [kn.U]
    P0, U0 = kn.P.detach().clone(), kn.U.detach().clone()
    opt = torch.optim.AdamW([p for m in (qn, kn) for p in m.parameters() if p.requires_grad], lr=1e-2)
    h, pos = block_inputs(model, LAYER, ids[:4])
    out_n, _ = attn_forward(attn, h, pos)
    for _ in range(3):
        out_s, _ = attn_forward(attn, h, pos, qn, kn)
        opt.zero_grad(); F.mse_loss(out_s, out_n).backward(); opt.step()
    assert torch.equal(kn.P, P0) and not torch.equal(kn.U, U0)
    with pytest.raises(ValueError):
        make_neurons(64, 2, HD, 2 * HD, None, freeze_proj=True)
    with pytest.raises(ValueError):
        make_neurons(64, 2, HD, 2 * HD, HD + 1)


def test_param_budget_of_variants():
    """Qwen3-1.7B: 24 heads, d_model 2048, head_dim 128. Per head: encoder (W = N x d, or U = N x R
    plus P = R x d), bias N, directions N x hd, gain hd."""
    d, hd, heads = 2048, 128, 24
    native = d * hd * heads
    for n, r in [(256, None), (192, None), (128, None), (256, 128), (192, 128), (128, 128), (256, 64), (128, 64)]:
        enc = n * d if r is None else n * r + r * d
        by_hand = heads * (enc + n + n * hd + hd)
        for freeze in ([False] if r is None else [False, True]):
            qn, kn = make_neurons(d, 16, hd, n, r, freeze), make_neurons(d, 8, hd, n, r, freeze)
            assert n_params(qn, kn) == by_hand          # frozen P is still counted
    budget = lambda n, r: 100 * n_params(make_neurons(d, 16, hd, n, r), make_neurons(d, 8, hd, n, r)) / native
    assert round(budget(256, None), 1) == 212.6
    assert round(budget(256, 128), 1) == 125.1
    assert round(budget(128, None), 1) == 106.3


def test_variant_names_and_build_errors():
    import train
    assert train.variant_suffix(None, None, False, 128) == ""
    assert train.variant_suffix(256, None, False, 128) == ""
    assert train.variant_suffix(192, 128, True, 128) == "_n192_r128_frozenP"
    model, layer = tiny("qwen3")
    for bad in (dict(neurons_per_head=31), dict(neurons_per_head=3 * HD), dict(enc_rank=HD + 1)):
        with pytest.raises(ValueError):
            train.build(model, layer, bad.get("neurons_per_head"), bad.get("enc_rank"))
    # an older checkpoint's args have no enc_rank / freeze_proj
    _, qn, kn = train.build_from_args(model, {"layer": layer, "neurons_per_head": None})
    assert type(qn) is HeadNeurons and qn.n_neurons == 2 * HD


VARIANTS = [["--neurons-per-head", "24"], ["--enc-rank", str(HD)], ["--enc-rank", "8", "--freeze-proj"],
            ["--neurons-per-head", "24", "--enc-rank", "8"]]


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: "_".join(x.strip("-") for x in v))
def test_train_variants_from_cache_and_reload(on_disk, tmp_path, monkeypatch, variant):
    import train
    from transformers import AutoModelForCausalLM
    root, layer, data = on_disk
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "LOG.md").touch()
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    keep = data[data.index("--model"):]
    run_script("train", keep + variant + ["--cache", str(root / "cache"), "--tokens", str(24 * SEQ), "--batch", "4",
                                          "--calib-tokens", "300", "--eval-every", "1e9",
                                          "--out", str(tmp_path / "run")])
    res = json.loads((tmp_path / "run" / "results.json").read_text())
    n = int(variant[variant.index("--neurons-per-head") + 1]) if "--neurons-per-head" in variant else 2 * HD
    r = int(variant[variant.index("--enc-rank") + 1]) if "--enc-rank" in variant else None
    enc = n * 64 if r is None else n * r + r * 64
    total = 6 * (enc + n + n * HD + HD)
    frozen = 6 * r * 64 if "--freeze-proj" in variant else 0
    assert res["total_params"] == total and res["trainable_params"] == total - frozen
    assert res["param_budget"] == pytest.approx(total / (6 * HD * 64))
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    entry = (tmp_path / "docs" / "LOG.md").read_text()
    assert f"variant: {res['args']['variant']}" in entry and f"{100 * res['param_budget']:.1f}% of native" in entry
    # the checkpoint rebuilds through build_from_args and computes the same thing
    ck = torch.load(tmp_path / "run" / "ckpt_last.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval()
    _, qn, kn = train.build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    assert qn.n_neurons == n and qn.enc_rank == r and qn.freeze_proj == ("--freeze-proj" in variant)
    ids = ActCache(root / "cache").heldout
    again = evaluate(model, layer, qn, kn, ids, skip=32)
    assert again["kl_attn_pattern"] == pytest.approx(res["evals"][-1]["kl_attn_pattern"], rel=1e-4)


def test_train_variant_live(on_disk, tmp_path, monkeypatch):
    """Same as above without a cache (streamed toy text), for the combined variant."""
    import train
    root, layer, data = on_disk
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "LOG.md").touch()
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    run_script("train", data + ["--neurons-per-head", "24", "--enc-rank", "8", "--freeze-proj", "--tokens",
                                str(8 * SEQ), "--batch", "4", "--calib-tokens", "300", "--eval-every", "1e9",
                                "--out", str(tmp_path / "run")])
    res = json.loads((tmp_path / "run" / "results.json").read_text())
    assert res["args"]["variant"] == "n24_r8_frozenP" and np.isfinite(res["evals"][-1]["kl_attn_pattern"])


# --- more neurons: m split-sign bases per head (toy numbers) ---------------------------------


@pytest.mark.parametrize("rank", [None, HD])
def test_multi_basis_zero_bias_exact(setup, rank):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh_variant(attn, calib, rate=None, n=4 * HD, rank=rank)
    h, pos = block_inputs(model, LAYER, ids[:4])
    assert torch.allclose(qn(h), F.linear(h, query_weight(attn)), atol=1e-4)
    assert torch.allclose(kn(h), attn.k_proj(h), atol=1e-4)
    res = evaluate(model, LAYER, qn, kn, ids[:8], skip=8)
    assert res["kl_attn_pattern"] < 1e-6 and res["kl_next_token"] < 1e-6
    for mod in (qn, kn):   # each basis alone reproduces the native vectors (times 1/m)
        z, d = F.relu(mod.pre(h)), mod.directions()
        for b in range(2):
            sl = slice(2 * HD * b, 2 * HD * (b + 1))
            part = torch.einsum("...hn,hnk->...hk", z[..., sl], d[:, sl]).flatten(-2)
            assert torch.allclose(2 * part, mod(h), atol=1e-4)


@pytest.mark.parametrize("rank", [None, HD, 8])
def test_multi_basis_first_basis_is_default(setup, rank):
    """The first 2 * head_dim neurons of an m = 2 module are the m = 1 module's, encoder rows halved."""
    model, attn, ids, calib, LAYER = setup
    q1, k1 = fresh_variant(attn, calib, rate=None, rank=rank)
    q2, k2 = fresh_variant(attn, calib, rate=None, n=4 * HD, rank=rank)
    first = slice(0, 2 * HD)
    for a, b in ((q1, q2), (k1, k2)):
        if rank is None:
            assert torch.allclose(2 * b.W[:, first], a.W, atol=1e-6)
        else:
            assert torch.equal(b.P, a.P) and torch.allclose(2 * b.U[:, first], a.U, atol=1e-6)
        assert torch.equal(b.D[:, first], a.D) and torch.equal(b.g, a.g)
        assert torch.equal(b.D[:, HD:2 * HD], -b.D[:, :HD]) and torch.equal(b.D[:, 3 * HD:], -b.D[:, 2 * HD:3 * HD])
        assert not torch.allclose(b.D[:, 2 * HD:], b.D[:, first], atol=1e-2)   # basis 1 is a different basis


def test_multi_basis_similarity_and_fallback(setup):
    model, attn, ids, calib, LAYER = setup
    qn, kn = make_neurons(64, 4, HD, 6 * HD), make_neurons(64, 2, HD, 6 * HD)
    info = init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=None)
    assert info["n_bases"] == 3 and set(info["basis_similarity"]) == {1, 2}
    assert all(0 < x <= 1 for v in info["basis_similarity"].values() for x in v)
    # forcing the fallback: every later basis becomes a rotation of basis 0, still exact
    qn, kn = make_neurons(64, 4, HD, 4 * HD), make_neurons(64, 2, HD, 4 * HD)
    info = init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=None, same_basis_cos=0.0)
    assert info["rotated_fallback"] == {1: [0, 1]}
    h, _ = block_inputs(model, LAYER, ids[:2])
    assert torch.allclose(kn(h), attn.k_proj(h), atol=1e-4)


@pytest.mark.parametrize("rank", [None, 8])
def test_multi_basis_rate_init(setup, rank):
    model, attn, ids, calib, LAYER = setup
    qn, kn = fresh_variant(attn, calib, rate=0.07, n=4 * HD, rank=rank)
    for mod in (qn, kn):
        rate = (mod.pre(calib) > 0).float().mean(0)
        assert torch.allclose(rate, torch.full_like(rate, 0.07), atol=0.01)
    h, pos = block_inputs(model, LAYER, ids[:4])
    out_s, _ = attn_forward(attn, h, pos, qn, kn)
    pen = rate_cap_penalty(qn.last_pre, 0.07) + rate_cap_penalty(kn.last_pre, 0.07)
    assert qn.last_pre.shape[-1] == 4 * HD and torch.isfinite(pen) and torch.isfinite(out_s).all()


def test_param_budget_of_multi_basis_variants():
    import train
    d, hd, heads = 2048, 128, 24
    native = d * hd * heads
    for n, r in [(384, None), (512, None), (384, 128), (512, 128), (512, 64)]:
        enc = n * d if r is None else n * r + r * d
        qn, kn = make_neurons(d, 16, hd, n, r), make_neurons(d, 8, hd, n, r)
        assert n_params(qn, kn) == heads * (enc + n + n * hd + hd)
    budget = lambda n, r: 100 * n_params(make_neurons(d, 16, hd, n, r), make_neurons(d, 8, hd, n, r)) / native
    assert round(budget(512, None), 1) == 425.2
    assert round(budget(512, 128), 1) == 150.2
    assert round(budget(384, 128), 1) == 137.7
    assert train.variant_suffix(512, 128, False, 128) == "_n512_r128"
    assert "2 split-sign bases" in train.describe_variant(make_neurons(64, 2, HD, 4 * HD, 8))


def test_train_multi_basis_from_cache_and_reload(on_disk, tmp_path, monkeypatch):
    import train
    from transformers import AutoModelForCausalLM
    root, layer, data = on_disk
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "LOG.md").touch()
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    keep = data[data.index("--model"):]
    run_script("train", keep + ["--neurons-per-head", str(4 * HD), "--enc-rank", "8", "--cache", str(root / "cache"),
                                "--tokens", str(24 * SEQ), "--batch", "4", "--calib-tokens", "300",
                                "--eval-every", "1e9", "--out", str(tmp_path / "run")])
    res = json.loads((tmp_path / "run" / "results.json").read_text())
    n, r = 4 * HD, 8
    assert res["args"]["variant"] == f"n{n}_r{r}" and res["init"]["n_bases"] == 2
    assert res["total_params"] == 6 * (n * r + r * 64 + n + n * HD + HD)
    assert np.isfinite(res["evals"][-1]["kl_attn_pattern"])
    assert "basis 1 median |cos|" in (tmp_path / "docs" / "LOG.md").read_text()
    ck = torch.load(tmp_path / "run" / "ckpt_last.pt", map_location="cpu")
    model = AutoModelForCausalLM.from_pretrained(root / "model").eval()
    _, qn, kn = train.build_from_args(model, ck["args"])
    qn.load_state_dict(ck["qn"]); kn.load_state_dict(ck["kn"])
    assert qn.n_neurons == n and qn.enc_rank == r
    again = evaluate(model, layer, qn, kn, ActCache(root / "cache").heldout, skip=32)
    assert again["kl_attn_pattern"] == pytest.approx(res["evals"][-1]["kl_attn_pattern"], rel=1e-4)
