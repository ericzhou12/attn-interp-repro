"""analysis/lateral_ablation.py on a small random two-pass module (toy: no model, no cache)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from lateral_ablation import SKIP, VARIANTS, variant_fn, variant_z  # noqa: E402
from qkn.neurons import make_neurons  # noqa: E402


def toy_module(seed=0, scale=0.5):
    torch.manual_seed(seed)
    mod = make_neurons(16, 2, 4, 12, lateral=True).eval()
    with torch.no_grad():
        mod.S.copy_(scale * torch.randn_like(mod.S))
        mod.b.fill_(-0.2)
    return mod


def toy_x(seed=1):
    return torch.randn(2, SKIP + 20, 16, generator=torch.Generator().manual_seed(seed))


def test_as_trained_is_the_modules_own_forward_toy():
    mod, x = toy_module(), toy_x()
    counts = []
    assert torch.allclose(variant_fn(mod, "as trained", counts)(x), mod(x), atol=1e-6)
    assert torch.allclose(variant_z(mod, x, "as trained"), torch.relu(mod.pre(x)), atol=1e-6)
    assert len(counts) == 1 and 0 < counts[0] < 12


def test_no_recruits_only_removes_firings_the_first_guess_lacked_toy():
    mod, x = toy_module(), toy_x()
    full, cut, first = (variant_z(mod, x, v) for v in ("as trained", "no recruits", "first guess as the output"))
    recruited = (full > 0) & (first == 0)
    assert recruited.any()                                   # the toy matrix does recruit
    assert (cut[recruited] == 0).all()                       # those are silent
    assert torch.equal(cut[~recruited], full[~recruited])    # everything else is untouched


def test_sign_variants_split_the_matrix_toy():
    mod, x = toy_module(), toy_x()
    u, first = mod._linear(x), variant_z(mod, x, "first guess as the output")
    up, down = variant_z(mod, x, "no silencing"), variant_z(mod, x, "no pushing up")
    own = variant_z(mod, x, "second pass off")
    assert torch.allclose(own, torch.relu(u + mod.b))
    assert (up >= own - 1e-6).all() and (down <= own + 1e-6).all()   # shifts of one sign only move one way
    assert (first >= 0).all() and (up > own + 1e-4).any() and (down < own - 1e-4).any()


def test_zero_matrix_makes_the_second_pass_variants_agree_toy():
    mod, x = toy_module(scale=0.0), toy_x()
    ref = variant_z(mod, x, "second pass off")
    for v in ("as trained", "no silencing", "no pushing up"):
        assert torch.allclose(variant_z(mod, x, v), ref)


def test_refuses_other_modules_and_unknown_variants_toy():
    x = toy_x()
    with pytest.raises(ValueError):
        variant_z(make_neurons(16, 2, 4, 12).eval(), x, "as trained")
    with pytest.raises(ValueError):
        variant_z(toy_module(), x, "nonsense")
    assert VARIANTS[0] == "as trained"
