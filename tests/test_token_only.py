"""analysis/token_only.py's counting on a made-up cache (toy numbers, no model needed)."""
import numpy as np
import torch

from analysis.token_only import token_means


class FakeCache:
    def __init__(self):
        self.meta = {"d_model": 2}
        self.seq_len = 3
        # two sequences of three tokens; token 1 appears three times, token 0 twice, token 2 once, token 3 never
        self.ids = np.array([[1, 0, 1], [0, 1, 2]], dtype=np.int32)
        self.h = np.array([[[2, 0], [10, 10], [4, 0]], [[20, 20], [6, 0], [7, 7]]], dtype=np.float16)


def test_token_means_average_by_token_and_keep_the_first_position_apart_toy():
    mean, count, first = token_means(FakeCache(), n_seq=2, vocab=4, chunk=1)
    assert count.tolist() == [2, 3, 1, 0]
    assert torch.allclose(mean[1], torch.tensor([4.0, 0.0]))                 # (2 + 4 + 6) / 3
    assert torch.allclose(mean[0], torch.tensor([15.0, 15.0]))
    assert torch.allclose(mean[3], torch.tensor([49.0 / 6, 37.0 / 6]))       # never seen: the overall average
    assert torch.allclose(first, torch.tensor([11.0, 10.0]))                 # mean of the two first positions
