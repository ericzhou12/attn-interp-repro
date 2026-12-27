"""analysis/pair_metrics.py on made-up tensors and tiny random models. All numbers here are toy."""
import json
import sys
from pathlib import Path

import pytest
import torch
from test_export import run  # noqa: F401  (fixture)
from test_smoke import on_disk  # noqa: F401  (fixture)

from analysis import pair_metrics as pm
from qkn.attn import block_inputs
from qkn.credits import neuron_state


def test_strong_links_toy():
    p = torch.full((1, 5, 5), 0.01)
    p[0, 3, 0] = 0.9   # position 0 is never a link
    p[0, 1, 1] = 0.9   # query too early
    p[0, 4, 2] = 0.31
    p[0, 4, 4] = 0.5   # a word attending to itself counts
    p[0, 3, 2] = 0.29
    assert pm.strong_links(p.log(), skip=2).tolist() == [[0, 4, 2], [0, 4, 4]]


def test_centred_leaves_out_the_future_toy():
    scores = torch.tensor([[[1., -torch.inf, -torch.inf], [2, 4, -torch.inf], [0, 3, 6]]])
    assert pm.centred(scores, torch.tensor([[0, 1, 1], [0, 2, 0]])).tolist() == [1, -3]


def test_cancellation_toy():
    C = torch.tensor([[[1., 2], [3, 0]], [[-1, -2], [-3, 0]], [[3, -1], [0, 0]]])
    assert pm.cancellation(C).tolist() == [1, 1, 2]


def test_80pct_counts_toy():
    rows = torch.tensor([[1., 5, 3, 1], [10, 0, 0, 0], [2.5, 2.5, 2.5, 2.5]])
    assert pm.n_to_reach(rows, 0.8 * rows.sum(-1)).tolist() == [2, 1, 4]  # 5 + 3 is exactly 80%
    assert pm.n_to_reach(rows[:1], torch.tensor([torch.inf])).isnan().all()


def test_neuron_credit_summary_toy():
    a = torch.tensor([[3., 1, -4, 0], [-1, 2, 0, 0], [-1, 0, 0, 0]])
    shares = pm.positive_shares(a)
    assert shares.tolist() == [[0.75, 0.25, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    p = shares[:2].mean(0)  # 0.375, 0.625, 0, 0
    r = pm.side_summary(p, torch.tensor([0.5, 0.1, 0.3, 0]))
    assert r["neurons"] == 4 and r["never_fire"] == 1 and r["neurons_for_80pct"] == 2
    assert r["median_firing_rate"] == pytest.approx(0.3)
    assert r["credit_weighted_firing_rate"] == pytest.approx(0.375 * 0.5 + 0.625 * 0.1)
    assert r["credit_from_dense_neurons"] == pytest.approx(0.375) and r["top10_credit_share"] == pytest.approx(1)


def test_credits_match_a_direct_sum_over_positions_toy(run):  # noqa: F811
    """Against the definition written out: raw pair credits at s minus their mean over p = 0..t."""
    from qkn.credits import pair_credits
    h, pos = block_inputs(run.model, run.layer, run.ids[:1])
    st = neuron_state(run.attn, h, pos, run.qn, run.kn)
    cos, sin = (p[0] for p in pos)
    qh, t, s = 3, torch.tensor([40, 63, 33]), torch.tensor([7, 63, 1])
    zq, zk, dq, dk = st["zq"][0, :, qh], st["zk"][0, :, 1], run.qn.directions()[qh], run.kn.directions()[1]
    k, k_mean = pm.key_parts(run.attn, zk, dk, (cos, sin))
    C = pm.centred_credits(run.attn, zq[t], dq, (cos[t], sin[t]), k, k_mean, t, s)
    links = torch.stack([torch.full_like(t, qh), t, s], 1)
    assert torch.allclose(C.sum((-1, -2)), pm.centred(st["score_s"][0], links), atol=1e-4)
    for c, (i, j) in enumerate(zip(t.tolist(), s.tolist())):
        p = torch.arange(i + 1)
        raw = pair_credits(run.attn, zq[i].expand(i + 1, -1), zk[p], dq, dk,
                           (cos[i].expand(i + 1, -1), sin[i].expand(i + 1, -1)), (cos[p], sin[p]))
        assert torch.allclose(C[c].float(), raw[j] - raw.mean(0), atol=1e-5)
    silent = (zk[s[0]] == 0) & (zk[:41] > 0).any(0)
    assert silent.any() and (C[0][:, silent] != 0).any()  # silent at s, credited all the same


def test_whole_script_toy(run, tmp_path, monkeypatch, capsys):  # noqa: F811
    out = tmp_path / "pair_metrics.json"
    monkeypatch.setattr(pm, "MIN_ATTN", 0.05)
    monkeypatch.setattr(pm, "KL_TOL", float("inf"))  # the fixture's results.json is made up
    monkeypatch.setattr(sys, "argv", ["pair_metrics.py", str(run.path), "--cache", str(run.root / "cache"),
                                      "--show", "2", "--out", str(out)])
    threads = torch.get_num_threads()
    pm.main()
    torch.set_num_threads(threads)
    d = json.loads(out.read_text())
    assert d["toy"] is True and str(Path.home()) not in out.read_text()
    assert all(x.startswith(("toy: ", " ", "}")) for x in capsys.readouterr().out.splitlines())
    r, = d["checkpoints"].values()
    assert r["strong_links"] == d["strong_links"] == sum(d["strong_links_per_query_head"]) > 0
    assert r["pair_share_largest_error"] < 1e-4 and r["cancellation"]["median"] >= 1
    assert r["query"]["neurons"] == 4 * 32 and r["key"]["neurons"] == 2 * 32

    monkeypatch.setattr(sys, "argv", [*sys.argv, "--sample", "9"])
    pm.main()
    part = json.loads(out.read_text())
    assert part["strong_links"] == 9 and part["strong_links_found"] == d["strong_links"] > 9

    monkeypatch.setattr(pm, "KL_TOL", 0.005)
    with pytest.raises(SystemExit, match="in results.json"):
        pm.main()
