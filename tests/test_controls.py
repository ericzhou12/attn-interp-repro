"""The reference controls on tiny random models. All numbers here are toy."""
import pytest
import torch
from test_smoke import setup  # noqa: F401  (setup is a fixture)

from analysis.controls import (CONTROLS, ZeroQueries, attend, block_output, first_token_pattern, log_probs,
                               mean_block_output, run_controls, uniform_error)
from qkn.attn import attn_forward, block_inputs
from qkn.metrics import evaluate


class Recorder(torch.nn.Module):
    """Gives a projection the fields evaluate() reads from neuron modules."""

    def __init__(self, proj, n_heads):
        super().__init__()
        self.proj, self.n_heads, self.n_neurons = proj, n_heads, 1

    def forward(self, h):
        self.last_pre = h.new_ones(*h.shape[:-1], self.n_heads, 1)
        return self.proj(h)


def test_patterns(setup):  # noqa: F811
    model, attn, ids, _, layer = setup
    h, pos = block_inputs(model, layer, ids[:4])
    out, logp = attn_forward(attn, h, pos)
    assert torch.allclose(attend(attn, h, logp), out, atol=1e-6)
    assert uniform_error(attn_forward(attn, h, pos, q_fn=ZeroQueries(attn))[1]) < 1e-6
    assert uniform_error(logp) > 1e-3
    # with all attention on position 0, tokens after it cannot change what a position receives
    first = attend(attn, h, first_token_pattern(logp))
    h2 = h.clone()
    h2[:, 1:20] += 1.0
    assert torch.allclose(attend(attn, h2, first_token_pattern(logp))[:, 20:], first[:, 20:], atol=1e-6)


def test_removed_equals_zero_output_map(setup):  # noqa: F811
    model, attn, ids, _, layer = setup
    h, _ = block_inputs(model, layer, ids[:4])
    with block_output(attn, torch.zeros_like(h)):
        hooked = log_probs(model, ids[:4])
    w = attn.o_proj.weight.data.clone()
    try:
        attn.o_proj.weight.data.zero_()
        assert torch.allclose(log_probs(model, ids[:4]), hooked, atol=1e-6)
    finally:
        attn.o_proj.weight.data.copy_(w)
    assert not attn._forward_hooks


def test_run_controls(setup):  # noqa: F811
    model, attn, ids, _, layer = setup
    ids = ids[:6]
    res = run_controls(model, layer, ids)
    assert res["tokens"] == ids.numel()
    assert abs(res["native"]["kl_next_token"]) < 1e-6 and abs(res["native"]["kl_attn_pattern"]) < 1e-6
    assert all(res[n]["kl_next_token"] > 1e-7 for n in CONTROLS if n != "native")
    assert max(res["checks"]["residual_max_abs_error"].values()) < 1e-5
    # same conventions as evaluate()
    qn = Recorder(ZeroQueries(attn), attn.o_proj.in_features // attn.head_dim)
    kn = Recorder(attn.k_proj, attn.k_proj.out_features // attn.head_dim)
    ref = evaluate(model, layer, qn, kn, ids)
    for key in ("kl_attn_pattern", "kl_next_token"):
        assert res["uniform"][key] == pytest.approx(ref[key], rel=1e-2, abs=1e-6)
    # cross-entropy agrees with the library's own loss
    assert res["cross_entropy_per_token"] == pytest.approx(model(input_ids=ids, labels=ids).loss.item(), rel=1e-4)


def test_mean_output(setup):  # noqa: F811
    model, attn, ids, _, layer = setup
    h, pos = block_inputs(model, layer, ids[:6])
    want = attn_forward(attn, h, pos)[0].double().mean((0, 1))
    assert torch.allclose(mean_block_output(model, layer, ids[:6]), want, atol=1e-6)
