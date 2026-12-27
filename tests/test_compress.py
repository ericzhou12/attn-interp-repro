"""Post-hoc compression on tiny random neurons and models. Everything here is toy and says nothing
about real models."""
import pytest
import torch
from test_smoke import tiny

from analysis.compress_posthoc import (energies, input_stats, keep, low_rank, settings, spectrum, stored_params, top,
                                       with_rank)
from qkn.attn import block_inputs
from qkn.metrics import evaluate
from qkn.neurons import HeadNeurons, make_neurons, n_params

D, HD, N = 64, 16, 32


@pytest.fixture
def mod():
    torch.manual_seed(0)
    m = HeadNeurons(D, 3, HD, N).requires_grad_(False)
    m.b.normal_(); m.g.uniform_(0.5, 3.0)
    return m


@pytest.fixture
def x():
    """Toy inputs with very unequal variance per direction and a non-zero mean."""
    torch.manual_seed(1)
    return (torch.randn(500, D) * torch.logspace(1, -2, D) + 0.3) @ torch.linalg.qr(torch.randn(D, D))[0]


def test_full_rank_and_all_neurons_change_nothing(mod, x):
    """Toy: rank N and keeping all N neurons are the identity."""
    C = (x.double().T @ x.double()) / len(x)
    for c in (None, C):
        assert torch.equal(with_rank(mod, N, c).W, mod.W)
        # one step below the shortcut, the projection itself must be right too
        U = energies(mod.W[0], c)[1]
        assert torch.allclose(U @ U.T @ mod.W[0].double(), mod.W[0].double(), atol=1e-10)
    same = keep(mod, top(torch.rand(3, N), N))
    assert torch.equal(same(x), mod(x))


def test_low_rank_matches_svd_and_input_aware_is_no_worse(mod, x):
    """Toy: plain is the truncated SVD, input-aware equals truncating W C^(1/2) and mapping back,
    and each has the smaller error in its own measure."""
    C = (x.double().T @ x.double()) / len(x)
    vals, vecs = torch.linalg.eigh(C)
    half, inv_half = vecs * vals.sqrt() @ vecs.T, vecs / vals.sqrt() @ vecs.T
    W = mod.W[0].double()
    for r in (4, 12, 24):
        plain, aware = low_rank(W, r), low_rank(W, r, C)
        assert torch.linalg.matrix_rank(aware) == r
        U, S, V = torch.linalg.svd(W, full_matrices=False)
        assert torch.allclose(plain, U[:, :r] * S[:r] @ V[:r], atol=1e-8)
        U, S, V = torch.linalg.svd(W @ half, full_matrices=False)
        assert torch.allclose(aware, U[:, :r] * S[:r] @ V[:r] @ inv_half, atol=1e-6)
        err = lambda A: ((W - A) @ x.double().T).pow(2).mean().item()
        assert err(aware) < err(plain)
        assert (W - plain).norm() < (W - aware).norm()


def test_kept_neurons_and_statistics(mod, x):
    """Toy: the kept neurons' outputs are unchanged, and size and rate match a direct count."""
    C, n, size, rate = input_stats(x.split(100), {"q": mod})
    assert n == 500 and torch.allclose(C, x.double().T @ x.double() / n)
    z = mod.pre(x).relu()
    each = z[..., None] * mod.directions()  # (tokens, heads, neurons, head_dim)
    assert torch.allclose(size["q"].float(), each.norm(dim=-1).mean(0), atol=1e-5)
    assert torch.allclose(rate["q"].float(), (z > 0).float().mean(0))
    idx = top(size["q"], 10)
    want = each.gather(2, idx[None, ..., None].expand(500, -1, -1, HD)).sum(2).flatten(-2)
    assert torch.allclose(keep(mod, idx)(x), want, atol=1e-4)


def test_parameter_counts():
    """Toy sizes against the real modules, then the real layer's published counts."""
    for n in (N, 20):
        assert stored_params(3, n, HD, D) == n_params(make_neurons(D, 3, HD, n))
        assert stored_params(3, n, HD, D, 8) == n_params(make_neurons(D, 3, HD, n, 8))
    assert stored_params(24, 256, 128, 2048) == 13_378_560
    assert stored_params(24, 256, 128, 2048, 128) == 24 * (256 * 128 + 128 * 2048 + 256 + 256 * 128 + 128)


def test_all_settings_run_on_a_toy_model():
    """Toy: every setting evaluates, and the changed modules have the stated size and rank."""
    model, layer = tiny("qwen3")
    model.eval().requires_grad_(False)
    ids = torch.randint(0, 300, (4, 64))
    mods = {"q": HeadNeurons(D, 4, HD, N).requires_grad_(False), "k": HeadNeurons(D, 2, HD, N).requires_grad_(False)}
    x = block_inputs(model, layer, ids)[0].flatten(0, 1)
    C, _, size, rate = input_stats([x], mods)
    assert all(0 < v["top8"] < v["top16"] <= 1 for v in spectrum(mods, C, (16, 8)).values())
    rows = []
    for kind, n, r, m in settings(mods, C, size, rate, 0, rows, (24, 16, 12, 8), (28, 24, 20, 16), (24, 16),
                                  ((24, 16), (24, 12))):
        ev = evaluate(model, layer, m["q"], m["k"], ids)
        assert m["q"].n_neurons == m["k"].n_neurons == n
        if r:
            assert torch.linalg.matrix_rank(m["k"].W[0].double(), rtol=1e-5) == r
        rows.append({"kind": kind, "rank": r, "kl_attn_pattern": ev["kl_attn_pattern"]})
    assert len(rows) == 19 and rows[0]["kind"] == "baseline"
