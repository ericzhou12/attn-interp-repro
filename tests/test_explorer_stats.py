from analysis.explorer_stats import stats


def card(share):
    return {"rate": 0.05, "top": [], "top_tokens": [[" the", share], [" a", 0.01]]}


def test_stats_reads_cards_pairs_and_heads_toy():
    ex = {"meta": {"run": "runs/x", "toy": True, "train_tokens": 1000, "kl_attn_pattern": 0.3, "corpus_tokens": 5000},
          "neurons": {"q:0:1": card(0.1), "q:0:2": card(0.2), "k:0:1": card(0.6), "k:0:2": card(0.9), "k:0:3": {"rate": 0.0, "top": [], "top_tokens": []}},
          "pair_share": {"k": [1, 40], "median": [0.05, 0.7]},
          "heads": [{"pairs_for_90": 80, "q_active": 12.0, "k_active": 14.0}, {"pairs_for_90": 100, "q_active": 14.0, "k_active": 16.0}]}
    s = stats(ex)
    assert s["cards"] == 4 and s["toy"] is True
    assert abs(s["top_token_share"]["median"] - 0.4) < 1e-9 and abs(s["top_token_share"]["above_half"] - 0.5) < 1e-9
    assert s["top40_pair_share_median"] == 0.7 and s["pairs_for_90_median_over_heads"] == 90
    assert s["q_active"] == 13.0 and s["k_active"] == 15.0
