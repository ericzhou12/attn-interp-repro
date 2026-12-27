"""Toy checks of the arithmetic in analysis/reader_health.py on made-up tensors.
All numbers here are toy; they say nothing about the real neurons."""
import pytest
import torch

from analysis.reader_health import (SKIP, Adam, common_share, dead_profile, delta_W, eff_rank, first_token_split,
                                    folded, param_stats, rate_stats, reader_grads)
from qkn.neurons import make_neurons


def test_eff_rank_toy():
    assert eff_rank(torch.tensor([[2., 2, 2, 2], [5, 0, 0, 0]])).tolist() == pytest.approx([4, 1])


def test_rate_stats_toy():
    pre = -torch.ones(10, 2, 3)
    pre[:4, 0, 0] = 1      # 40% of tokens
    pre[:1, 1, 2] = 1      # 10%
    r = rate_stats(pre, cap=0.2)
    assert r["dead"] == 4 and r["dead_per_head"] == [2, 2] and r["over_cap_per_head"] == [1, 0]
    assert r["rate_max"] == pytest.approx(0.4)


def test_dead_profile_toy():
    first = torch.tensor([True, False, False, False])
    pre0 = torch.tensor([[1., -1, 1], [-1, 1, 1], [-1, -1, 1], [-1, 1, -1]])[:, None]  # 0 and 2 fire on token 0
    pre = torch.tensor([[1., -1, 1], [-1, -2, 1], [-1, -3, 1], [-2, -4, -1]])[:, None]  # neuron 1 is dead
    d = dead_profile(pre, pre0, first, torch.tensor([[0., -5, 0]]))
    assert d["dead"] == {"fired_on_first_token_at_init": 0, "bias_median": -5, "mean_over_spread_median": -3}
    assert d["alive"]["fired_on_first_token_at_init"] == 1
    assert dead_profile(pre0, pre0, first, torch.zeros(1, 3)) is None


def test_first_token_split_is_the_chain_rule_toy():
    torch.manual_seed(0)
    T = 6
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    lp, lq = (torch.randn(1, 2, T, T).double().masked_fill(mask, float("-inf")).log_softmax(-1) for _ in range(2))
    kl, first = first_token_split(lp, lq)
    assert first[..., 0].abs().max() < 1e-12 and torch.isfinite(first).all()   # row 0 can only look at itself
    p, q = lp[0, 1, 4, :5].exp(), lq[0, 1, 4, :5].exp()
    pr, qr = p[1:] / p[1:].sum(), q[1:] / q[1:].sum()
    rest = (1 - p[0]) * (pr * (pr / qr).log()).sum()
    assert (kl - first)[0, 1, 4].item() == pytest.approx(rest.item())
    # same split of mass to key 0, different rest: nothing is charged to the first token
    lr = lp.clone()
    lr[..., 5, 1:] = lp[..., 5, 1:].flip(-1)
    kl, first = first_token_split(lp, lr)
    assert first[..., 5].abs().max() < 1e-12 and (kl[..., 5] > 0).all()


def test_folded_is_the_same_function_and_chain_rule_grads_toy():
    torch.manual_seed(0)
    mod = make_neurons(16, 2, 8, 10, enc_rank=4)
    x = torch.randn(7, 16)
    full = folded(mod)
    assert torch.allclose(full(x), mod(x), atol=1e-5)
    mod(x).pow(2).sum().backward(); full(x).pow(2).sum().backward()
    g = reader_grads(mod, full.W.grad)
    assert torch.allclose(g["U"], mod.U.grad, atol=1e-3) and torch.allclose(g["P"], mod.P.grad, atol=1e-3)


def test_adam_and_delta_W_match_a_real_optimizer_step_toy():
    torch.manual_seed(0)
    mod = make_neurons(16, 2, 8, 10, enc_rank=4)
    g = {"U": torch.randn_like(mod.U), "P": torch.randn_like(mod.P)}
    upd = {}
    for k in g:
        o = Adam(); o.add(g[k]); upd[k] = o.update()
        getattr(mod, k).grad = g[k].clone()
    W0, d = mod.W.detach().clone(), {a: delta_W(mod, upd, a, 0.01) for a in ("U", "P", "U+P")}
    torch.optim.AdamW([mod.U, mod.P], lr=0.01, betas=(0.9, 0.95), weight_decay=0.0).step()
    assert torch.allclose(d["U+P"], mod.W.detach() - W0, atol=1e-5)
    assert not torch.allclose(d["U"], d["P"])


def test_common_share_toy():
    t = torch.randn(50, 1, 1)
    assert common_share(t * torch.ones(50, 1, 6)).item() == pytest.approx(1)
    assert common_share(torch.eye(6)[:, None]).item() == pytest.approx(1 / 6)


def test_param_stats_toy():
    mod = make_neurons(16, 2, 8, 10, enc_rank=4)
    with torch.no_grad():
        mod.g[0] = 0.5
    s = param_stats(mod, mod)
    assert s["W_moved"] == 0 and s["gain_at_min"] == 0.5 and s["gain_at_max"] == 0
    assert set(s) >= {"U", "P"} and "U" not in param_stats(folded(mod), folded(mod))
    assert SKIP == 32
