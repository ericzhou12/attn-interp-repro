import torch

from analysis.per_head_kl import row_stats


def test_row_stats_means_and_tail_share_toy():
    # two heads, ten rows each; one bad row in head 1 carries most of the KL
    rows = torch.full((2, 10), 0.1)
    rows[1, 3] = 8.1
    s = row_stats(rows)
    assert torch.allclose(torch.tensor(s["per_head"]), torch.tensor([0.1, 0.9], dtype=torch.float64).float(), atol=1e-6)
    assert abs(s["mean"] - 0.5) < 1e-6 and abs(s["median_row"] - 0.1) < 1e-6
    # the worst tenth of 20 rows is 2 rows: 8.1 + 0.1 out of 10.0
    assert abs(s["share_of_kl_in_worst_tenth_of_rows"] - 0.82) < 1e-6
    assert s["p99_row"] > s["p90_row"] >= s["median_row"]


def test_row_stats_on_equal_rows_toy():
    s = row_stats(torch.full((3, 40), 0.25))
    assert all(abs(v - 0.25) < 1e-9 for v in s["per_head"])
    assert abs(s["share_of_kl_in_worst_tenth_of_rows"] - 0.1) < 1e-9
