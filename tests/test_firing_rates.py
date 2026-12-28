"""analysis/firing_rates.py on made-up weights and a made-up cache (toy numbers, no model needed)."""
import numpy as np
import torch

from analysis.firing_rates import batch_noise, fires, histogram, pick_rows, rates, spread, summary, trimmed_bias


class FakeCache:
    def __init__(self, h):
        self.h = h

    def read(self, rows):
        return torch.from_numpy(np.stack([self.h[i] for i in rows]))


def test_pick_rows_takes_what_a_short_run_never_read_and_not_the_calibration_rows_toy():
    cfg = {"batch": 2, "seed": 3, "tokens": 6 * 2 * 8, "calib_tokens": 0}  # 6 steps of 2 sequences of 8 tokens
    order = np.random.default_rng(3).permutation(40)
    rows, unseen = pick_rows(40, 8, cfg, want=100)
    assert unseen
    assert set(rows) == set(order[12:]) - {0, 1}          # 12 sequences read; rows 0-1 are the calibration batch
    assert list(rows) == sorted(rows)
    rows, _ = pick_rows(40, 24, {**cfg, "tokens": 6 * 2 * 24, "calib_tokens": 24}, want=5)
    assert len(rows) == 5 and min(rows) >= 5              # ceil(24 / (24 - 16)) = 3 calibration sequences, + batch


def test_pick_rows_says_seen_when_the_run_read_the_whole_cache_toy():
    rows, unseen = pick_rows(10, 8, {"batch": 2, "seed": 0, "tokens": 1000}, want=4)
    assert not unseen and len(rows) == 4


def test_fires_matches_a_plain_relu_layer_a_factored_one_and_the_jump_rule_toy():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 6, generator=g)
    W, b = torch.randn(2, 5, 6, generator=g), torch.randn(2, 5, generator=g)
    want = torch.einsum("td,hnd->thn", x, W) + b > 0
    assert torch.equal(fires({"W": W, "b": b}, x), want)
    P, U = torch.randn(2, 3, 6, generator=g), torch.randn(2, 5, 3, generator=g)
    assert torch.equal(fires({"P": P, "U": U, "b": b}, x), torch.einsum("td,hnd->thn", x, U @ P) + b > 0)
    shift = torch.randn(2, 5, generator=g)
    u = torch.einsum("td,hnd->thn", x, W) + shift
    got = fires({"W": W, "b": b, "u_shift": shift}, x)
    assert torch.equal(got, (u > -b) & (u > 0))
    assert (got != (u + b > 0)).any()                     # a negative threshold alone would overcount


def test_rates_count_positions_after_the_skip_only_toy():
    # one neuron reading the first input: it fires on positive values
    h = np.zeros((2, 4, 2), dtype=np.float16)
    h[:, 0, 0] = 5        # skipped position
    h[0, 2, 0] = 1
    h[1, 3, 0] = 1
    state = {"W": torch.tensor([[[1.0, 0.0]]]), "b": torch.zeros(1, 1)}
    rate, n = rates(state, FakeCache(h), [0, 1], skip=1, chunk=1)
    assert n == 6 and torch.allclose(rate, torch.tensor([[2 / 6]]))


def test_summary_counts_neurons_over_the_cap_and_cuts_them_back_toy():
    rate = torch.tensor([[0.05, 0.10], [0.20, 0.00]])
    s = summary(rate, cap=0.10)
    assert abs(s["neurons_firing_per_token"] - 0.175) < 1e-6          # per head: (0.15 + 0.20) / 2
    assert abs(s["neurons_firing_per_token_cut_to_cap"] - 0.125) < 1e-6
    assert abs(s["allowed_by_cap"] - 0.20) < 1e-6
    assert s["share_over_cap"] == 0.25 and s["share_never_firing"] == 0.25
    assert abs(s["share_of_firing_above_cap"] - 0.10 / 0.35) < 1e-6
    assert abs(s["rate_max"] - 0.20) < 1e-6


def test_spread_measures_how_much_one_neurons_rate_moves_between_batches_toy():
    per_batch = torch.tensor([[[0.04, 0.10]], [[0.06, 0.10]]])           # two batches, one head, two neurons
    s = spread(per_batch, cap=0.07)
    sd = torch.tensor([0.04, 0.06]).std().item()
    assert abs(s["rate_mean"] - 0.075) < 1e-6
    assert abs(s["sd_median"] - 0.0) < 1e-9                              # median of (sd, 0) takes the lower one
    assert abs(s["sd_p90"] - 0.9 * sd) < 1e-6
    assert s["share_of_neuron_batches_over_cap"] == 0.5


def test_batch_noise_goes_away_when_batches_differ_only_by_shift_and_scale_toy():
    # each sequence is the same pattern with its own shift and scale: per-batch rates differ as saved,
    # and are identical once each batch is standardised
    g = torch.Generator().manual_seed(1)
    base = torch.randn(1, 200, 1, generator=g)
    h = torch.cat([base * s + m for s, m in ((1.0, 0.0), (2.0, 1.0), (0.5, -1.0), (3.0, 2.0))]).numpy().astype(np.float32)
    state = {"W": torch.ones(1, 1, 1), "b": torch.tensor([[-1.0]])}
    out = batch_noise(state, FakeCache(h), [0, 1, 2, 3], batch=1, cap=0.5)
    assert out["batches"] == 4
    assert out["as_saved"]["sd_median"] > 0.05
    assert out["restandardised"]["sd_median"] < 1e-6


def test_trimmed_bias_cuts_only_the_neurons_over_the_cap_back_to_it_toy():
    g = torch.Generator().manual_seed(2)
    h = torch.randn(4, 50, 3, generator=g).numpy().astype(np.float32)
    cache = FakeCache(h)
    state = {"W": torch.eye(3)[None], "b": torch.tensor([[0.0, -1.0, -3.0]])}   # rates near 50%, 16% and 0%
    rate, n = rates(state, cache, [0, 1, 2, 3], skip=0)
    b = trimmed_bias(state, cache, [0, 1, 2, 3], rate, cap=0.2, skip=0)
    after, _ = rates({**state, "b": b}, cache, [0, 1, 2, 3], skip=0)
    assert rate[0, 0] > 0.2 and abs(after[0, 0].item() - 0.2) < 1e-6           # 40 of 200 tokens, exactly
    assert torch.equal(b[0, 1:], state["b"][0, 1:])                            # neurons under the cap keep their bias
    assert b[0, 0] < state["b"][0, 0]


def test_trimmed_bias_refuses_jump_and_factored_checkpoints_toy():
    import pytest
    rate = torch.ones(1, 1)
    for state in ({"W": torch.ones(1, 1, 1), "b": torch.zeros(1, 1), "u_shift": torch.zeros(1, 1)},
                  {"U": torch.ones(1, 1, 1), "P": torch.ones(1, 1, 1), "b": torch.zeros(1, 1)}):
        with pytest.raises(SystemExit):
            trimmed_bias(state, FakeCache(np.zeros((1, 2, 1), dtype=np.float32)), [0], rate, cap=0.5, skip=0)


def test_histogram_bins_rates_in_units_of_the_cap_toy():
    # cap 10%: bins are half a point wide; anything at or above 1.5x the cap lands in the last bin
    rate = torch.tensor([[0.0, 0.012, 0.049, 0.051], [0.099, 0.101, 0.149, 0.40]])
    h = histogram(rate, cap=0.10)
    assert h["bin_width_of_cap"] == 0.05 and len(h["counts"]) == 30 and sum(h["counts"]) == rate.numel()
    assert h["counts"][0] == 1 and h["counts"][2] == 1 and h["counts"][9] == 1 and h["counts"][10] == 1
    assert h["counts"][19] == 1 and h["counts"][20] == 1 and h["counts"][29] == 2
    assert summary(rate, cap=0.10)["histogram"] == h


def test_trimmed_bias_repeats_the_cut_for_two_pass_neurons_toy():
    # six neurons that inhibit and excite each other through S: one cut moves the others, so it has to repeat
    g = torch.Generator().manual_seed(5)
    h = torch.randn(4, 80, 6, generator=g).numpy().astype(np.float32)
    cache = FakeCache(h)
    state = {"W": torch.eye(6)[None], "b": torch.full((1, 6), -0.3), "S": 0.4 * torch.randn(1, 6, 6, generator=g),
             "lat_scale": torch.ones(1, 6), "lat_shift": torch.zeros(1, 6)}
    rate, n = rates(state, cache, [0, 1, 2, 3], skip=0)
    b = trimmed_bias(state, cache, [0, 1, 2, 3], rate, cap=0.2, skip=0)
    after, _ = rates({**state, "b": b}, cache, [0, 1, 2, 3], skip=0)
    assert (rate > 0.2).any() and (after <= 0.2 + 1e-6).all()
    assert (b <= state["b"]).all() and (after > 0.18).all()      # cut back to the cap, not far below it
