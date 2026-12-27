"""Toy checks of the counting rules in analysis/stability_origin.py on made-up tensors.
All numbers here are toy; they say nothing about the real neurons."""
import json

import pytest
import torch

from analysis.stability_origin import analyse, inherited_masks, pick_examples, two_by_two
from qkn.metrics import best_match, pearson_matrix


def test_two_by_two_toy():
    at_init = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]]).bool()
    after = torch.tensor([[1, 1, 0, 1, 0, 0, 0, 0]]).bool()
    t = two_by_two(at_init, after)
    assert t["counts"] == {"both": 2, "init_only": 1, "final_only": 1, "neither": 4}
    assert sum(t["shares"].values()) == pytest.approx(1)
    assert t["p_final_given_init"] == pytest.approx(2 / 3) and t["p_final_given_not_init"] == pytest.approx(1 / 5)
    assert two_by_two(at_init | True, after)["p_final_given_not_init"] is None


def test_inherited_toy():
    # one head, six neurons a; rows give (init partner, init r, final partner, final r)
    rows = [(0, .9, 0, .9),    # same partner, everyone stayed: strict
            (1, .9, 1, .9),    # same partner, but the partner itself moved: inherited, not strict
            (2, .9, 3, .9),    # changed partner: not inherited
            (4, .6, 4, .9),    # same partner but not matched at init: not inherited
            (5, .9, 5, .9),    # same partner, but the neuron itself moved: inherited, not strict
            (2, .9, 2, .6)]    # no longer matched
    r0, r1 = torch.zeros(1, 6, 6), torch.zeros(1, 6, 6)
    for i, (p0, v0, p1, v1) in enumerate(rows):
        r0[0, i, p0], r1[0, i, p1] = v0, v1
    stay_a = torch.tensor([[.9, .9, .9, .9, .1, .9]])
    stay_b = torch.tensor([[.9, .1, .9, .9, .9, .9]])
    inherited, strict = inherited_masks(r0, r1, stay_a, stay_b)
    assert inherited.tolist() == [[True, True, False, False, True, False]]
    assert strict.tolist() == [[True, False, False, False, False, False]]


def test_analyse_toy():
    torch.manual_seed(0)
    base = torch.randn(400, 2, 6).relu()
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    fresh = torch.randn(400, 2, 6).relu()
    # b starts as a shuffled copy of a; neurons 0-2 of a and their partners then keep still, the others are replaced
    a1 = torch.cat([base[..., :3], fresh[..., 3:]], -1)
    b0 = base[..., perm]
    b1 = torch.where(perm < 3, b0, torch.randn(400, 2, 6).relu())
    acts = {("a", "init"): base, ("b", "init"): b0, ("a", "final"): a1, ("b", "final"): b1}
    res, kept = analyse(acts, heads_per_group=2)
    assert res["cross_init"]["share"] == 1 and res["cross_final"]["share"] == 0.5
    assert res["table"]["counts"] == {"both": 6, "init_only": 6, "final_only": 0, "neither": 0}
    assert res["inherited"]["strict_share"] == 1 and res["inherited"]["remainder"] == 0
    assert res["stay"]["seed_a"]["share"] == 0.5
    assert res["wrong_head"]["init"]["share"] == 0
    assert res["trained_vs_other_start"]["a_final_vs_b_init"]["share"] == 0.5
    ids = torch.arange(400).reshape(4, 100)
    ex = pick_examples({"query": acts}, {"query": kept}, ids, lambda t: " ".join(map(str, t)))
    assert ex["found_not_matched_at_init"] == [] and len(ex["inherited"]) == 3
    e = ex["inherited"][0]
    assert e["shared_top_tokens"] == 8 and perm[e["neuron_b"]] == e["neuron_a"]
    for t in e["top_a"]:
        assert t["token"] == str(100 * t["doc"] + t["pos"])
        assert (t["before"] == "") == (t["pos"] == 0) and (t["after"] == "") == (t["pos"] == 99)
    json.dumps([res, ex])


def test_best_match_is_the_matrix_maximum_toy():
    torch.manual_seed(0)
    a, b = torch.randn(200, 2, 5).relu(), torch.randn(200, 2, 7).relu()
    r = pearson_matrix(a, b)
    assert torch.equal(best_match(a, b), r.max(-1).values)
    assert r[1, 2, 3].item() == pytest.approx(torch.corrcoef(torch.stack([a[:, 1, 2], b[:, 1, 3]]))[0, 1].item(), abs=1e-5)
