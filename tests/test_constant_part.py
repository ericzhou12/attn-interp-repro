"""analysis/constant_part.py's running statistics on made-up vectors (toy numbers, no model needed)."""
import torch

from analysis.constant_part import Moments, mean_of, row


def test_constant_share_is_the_mean_vectors_part_of_the_second_moment_toy():
    # one head, two dims: tokens (3, 1) and (3, -1). mean (3, 0); second moment 10; constant share 0.9
    a = torch.tensor([[[3.0, 1.0]], [[3.0, -1.0]]])
    m = Moments()
    m.add(a[:1]); m.add(a[1:])                                  # in two chunks, as the script feeds it
    assert abs(m.result()["constant_share"][0] - 0.9) < 1e-9


def test_error_statistics_when_the_other_vectors_lack_exactly_the_constant_toy():
    a = torch.tensor([[[3.0, 1.0]], [[3.0, -1.0]]])
    b = a - torch.tensor([3.0, 0.0])                            # the varying part only
    m = Moments()
    m.add(a, b)
    r = m.result()
    assert abs(r["error_over_varying"][0] - 9.0) < 1e-9         # |(3, 0)|^2 = 9 against a varying part of 1
    assert abs(r["error_constant_share"][0] - 1.0) < 1e-9       # all of the difference is the constant
    assert abs(r["error_without_constant_over_varying"][0]) < 1e-9
    assert abs(r["cosine"][0] - 1 / 10 ** 0.5) < 1e-6           # (3, 1).(0, 1) / (sqrt(10) * 1)


def test_heads_are_kept_apart_and_identical_vectors_give_no_error_toy():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(50, 3, 4, generator=g) + torch.tensor([0.0, 2.0, 10.0])[None, :, None]
    m = Moments()
    m.add(a, a.clone())
    r = m.result()
    share = r["constant_share"]
    assert share[0] < 0.2 < share[1] < share[2] and share[2] > 0.98
    assert max(r["error_over_varying"]) < 1e-12 and min(r["cosine"]) > 1 - 1e-9


def test_row_and_mean_formatting_toy():
    assert mean_of([0.2, 0.4]) == 0.30000000000000004 or abs(mean_of([0.2, 0.4]) - 0.3) < 1e-12
    assert row([0.2, 0.4]) == "20 40 | mean 30.0"
