"""analysis/reading_path.py on made-up matrices (toy numbers, no model needed)."""
import torch

from analysis.reading_path import explained, per_head, shared, shared_basis


def test_full_rank_paths_change_nothing_toy():
    torch.manual_seed(0)
    hd, heads, d = 4, 3, 10
    M = torch.randn(heads * hd, d, dtype=torch.double)
    x = torch.randn(500, d, dtype=torch.double)
    S = x.T @ x / len(x)
    C = M @ S @ M.T
    assert torch.allclose(per_head(M, C, hd, hd), M, atol=1e-8)          # every direction kept
    E, scale = shared_basis(C, hd)
    assert torch.allclose(shared(M, E, scale, d), M, atol=1e-6)          # d directions carry all of a d-wide input
    low = shared(M, E, scale, 2)
    assert torch.linalg.matrix_rank(low, atol=1e-8) == 2                 # one 2-direction projection for all heads
    assert not torch.allclose(low, M, atol=1e-3)


def test_explained_is_one_inside_the_span_and_less_outside_toy():
    torch.manual_seed(1)
    d = 8
    S = torch.eye(d, dtype=torch.double)
    B = torch.randn(3, d, dtype=torch.double)
    inside = torch.randn(2, 3, dtype=torch.double) @ B                   # reads only what B reads
    outside = torch.randn(2, d, dtype=torch.double)
    assert torch.allclose(explained(inside, B, S), torch.ones(2, dtype=torch.double), atol=1e-6)
    assert (explained(outside, B, S) < 0.99).all()
