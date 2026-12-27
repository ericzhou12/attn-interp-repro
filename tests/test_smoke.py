"""Checks on a tiny randomly initialised Qwen3-architecture model (no downloads)."""
import torch
import torch.nn.functional as F
import pytest
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qkn.attn import attn_forward, block_inputs, get_attn, pattern_kl, query_weight, swapped
from qkn.metrics import evaluate, two_seed_stability
from qkn.neurons import HeadNeurons, init_split_sign_ica, n_params, rate_cap_penalty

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
