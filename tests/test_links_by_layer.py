"""analysis/links_by_layer.py on a tiny random model. All numbers here are toy."""
import torch
from test_smoke import tiny

from analysis.links_by_layer import count_links
from analysis.pair_metrics import strong_links
from qkn.attn import attn_forward, block_inputs, decoder_layers, get_attn


def test_counts_match_one_layer_at_a_time_toy():
    model, _ = tiny("qwen3")
    model.eval().requires_grad_(False)
    torch.manual_seed(1)
    held = torch.randint(0, 300, (3, 48))
    res = count_links(model, held)
    n_layers = len(decoder_layers(model))
    assert len(res["strong_links"]) == n_layers == len(res["per_head"])
    for layer in range(n_layers):                      # the same count, taken the slow way
        want = 0
        for doc in held:
            h, pos = block_inputs(model, layer, doc[None])
            want += len(strong_links(attn_forward(get_attn(model, layer), h, pos)[1][0]))
        assert res["strong_links"][layer] == want == sum(res["per_head"][layer])
        assert res["strong_links_without_self"][layer] <= want
    # the hooks are gone: a plain forward pass still works and catches nothing new
    assert all(len(lyr.self_attn._forward_pre_hooks) == 0 for lyr in decoder_layers(model))
