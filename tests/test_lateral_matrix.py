"""analysis/lateral_matrix.py on hand-made toy states (no model, no cache)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from lateral_matrix import matrix_stats, text_stats  # noqa: E402


def toy_state(heads=2, n=6, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(heads, n, d, generator=g)
    return {"W": W, "b": torch.full((heads, n), -0.5), "D": torch.randn(heads, n, 4, generator=g),
            "S": torch.zeros(heads, n, n), "lat_scale": torch.ones(heads, n), "lat_shift": torch.zeros(heads, n)}


def chunks(d=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(50, d, generator=g) for _ in range(3)]


def test_zero_matrix_changes_nothing():
    st = toy_state()
    t = text_stats(st, chunks())
    assert t["tokens"] == 150
    assert t["share_of_first_guess_silenced"] == 0 and t["share_of_final_firing_new"] == 0
    assert t["first_guess_firing_per_token"] == t["final_firing_per_token"] > 0
    assert t["mean_abs_shift"] == 0


def test_strong_inhibition_silences_and_counts_add_up():
    st = toy_state()
    st["S"] = torch.full_like(st["S"], -5.0)
    st["S"].diagonal(dim1=1, dim2=2).zero_()  # no neuron acts on itself here
    t = text_stats(st, chunks())
    assert t["final_firing_per_token"] < t["first_guess_firing_per_token"]
    assert t["share_of_first_guess_silenced"] > 0.5 and t["mean_shift"] < 0
    # nothing can newly fire when every shift is negative
    assert t["share_of_final_firing_new"] == 0
    assert 1 <= t["senders_for_half_median"] <= 5


def test_matrix_follows_read_similarity():
    st = toy_state(n=6)
    W = torch.nn.functional.normalize(st["W"], dim=-1)
    st["S"] = -(W @ W.transpose(1, 2))  # each neuron holds back the neurons whose read resembles its own
    m = matrix_stats(st)
    assert m["by_similarity"]["read"]["correlation"] < -0.99
    assert m["diagonal_share_negative"] == 1.0 and abs(m["diagonal_mean"] + 1) < 1e-6
    assert m["neurons_per_head"] == 6 and m["heads"] == 2
    sim = m["by_similarity"]["read"]["similar"]
    assert sim["pairs"] == 0 or sim["mean_entry"] < 0


def test_one_sender_is_found():
    st = toy_state()
    st["S"][:, :, 0] = -1.0  # only neuron 0 sends anything
    t = text_stats(st, chunks())
    assert t["senders_for_half_median"] == 1 and t["senders_for_80pct_median"] == 1


def test_recruited_firings_are_measured():
    st = toy_state()
    t0 = text_stats(st, chunks())
    assert t0["recruited_under_threshold"] is None and t0["share_of_final_activation_new"] == 0
    st["S"] = torch.full_like(st["S"], 0.4)  # every firing pushes every neuron on
    t = text_stats(st, chunks())
    assert t["share_of_final_firing_new"] > 0 and t["share_of_first_guess_silenced"] == 0
    r = t["recruited_under_threshold"]
    assert 0 < r["median"] <= r["p90"] < 4
    assert 0 < t["share_of_final_activation_new"] < t["share_of_final_firing_new"]  # recruited firings are the weak ones
    assert t["spread_of_first_pass_median"] > 0


def test_own_read_frame_separates_a_strict_first_guess_from_help_by_others():
    # no neuron acts on another, but the first guess is stricter than the second threshold: every firing "new against
    # the first guess" is then the neuron's own read passing the looser threshold, and nothing is pushed up or held back
    st = toy_state()
    st["lat_shift"] = torch.full_like(st["lat_shift"], -0.8)
    t = text_stats(st, chunks())
    assert t["first_guess_firing_per_token"] < t["final_firing_per_token"]
    assert t["share_of_final_firing_new"] > 0
    assert t["own_read_firing_per_token"] == t["final_firing_per_token"]
    assert t["share_of_own_read_held_back"] == 0 and t["share_of_final_firing_pushed_up"] == 0
    assert t["share_of_new_with_own_read_above"] == 1


def test_own_read_frame_counts_what_inhibition_holds_back():
    st = toy_state()
    st["S"] = torch.full_like(st["S"], -5.0)
    st["S"].diagonal(dim1=1, dim2=2).zero_()
    t = text_stats(st, chunks())
    assert t["share_of_own_read_held_back"] > 0.5      # most neurons above threshold alone end up silent
    assert t["share_of_final_firing_pushed_up"] == 0   # a negative shift cannot push a neuron over
