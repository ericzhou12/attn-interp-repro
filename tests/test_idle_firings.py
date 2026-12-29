"""analysis/idle_firings.py on tiny random models. All numbers here are toy."""
import json

import pytest
import torch
from test_export import run  # noqa: F401  (fixture)
from test_smoke import on_disk  # noqa: F401  (fixture)

from analysis import idle_firings as idle
from qkn.attn import attn_forward, block_inputs
from qkn.credits import attention_without, neuron_state


def head_state(run, qh=1):  # noqa: F811
    """One query head of the toy run on one sequence: what firing_effects takes, and the layer's own rows."""
    h, pos = block_inputs(run.model, run.layer, run.ids[:1])
    st = neuron_state(run.attn, h, pos, run.qn, run.kn)
    cos, sin = (p[0] for p in pos)
    kh = qh // run.attn.num_key_value_groups
    zq, zk = st["zq"][0, :, qh], st["zk"][0, :, kh]
    dq, dk = run.qn.directions()[qh], run.kn.directions()[kh]
    keys = idle.keys_of(run.attn, zk, dk, cos, sin)
    return dict(zq=zq, zk=zk, dq=dq, dk=dk, keys=keys, cos=cos, sin=sin, logp=st["lp_n"][0, qh], lp_s=st["lp_s"][0, qh])


def test_rows_with_nothing_removed_are_the_layers_own_toy(run):  # noqa: F811
    s = head_state(run)
    e = idle.firing_effects(run.attn, s["zq"], s["dq"], s["keys"], s["cos"], s["sin"], s["logp"], skip=8)
    assert torch.allclose(e["logr"].exp(), s["lp_s"].exp(), atol=1e-5)
    assert len(e["i"]) == int((s["zq"][8:] > 0).sum()) > 0 and (e["i"] >= 8).all()
    assert (e["moved"] >= 0).all() and (e["moved"] <= 1 + 1e-6).all()


def test_one_removed_firing_matches_the_direct_recomputation_toy(run):  # noqa: F811
    s = head_state(run)
    e = idle.firing_effects(run.attn, s["zq"], s["dq"], s["keys"], s["cos"], s["sin"], s["logp"], skip=8, chunk=7)
    T = len(s["zq"])
    for n in (0, len(e["i"]) // 2, len(e["i"]) - 1):
        i, a = e["i"][n:n + 1], e["a"][n:n + 1]
        row = torch.stack([attention_without(run.attn, s["zq"][i], s["dq"], s["zk"], s["dk"], (s["cos"], s["sin"]), i,
                                             torch.tensor([j]), a)[0] for j in range(T)])
        before = e["logr"][i[0]].exp()
        assert 0.5 * (row - before).abs().sum().item() == pytest.approx(e["moved"][n].item(), abs=1e-5)
        p = s["logp"][i[0]].exp()
        keep = p > 0
        rise = (p[keep] * (before[keep].log() - row[keep].log())).sum().item()
        assert rise == pytest.approx(e["benefit"][n].item(), abs=1e-4)


def test_head_kl_is_the_pattern_kl_and_a_silent_firing_moves_nothing_toy(run):  # noqa: F811
    s = head_state(run)
    kl = idle.head_kl(run.attn, s["zq"], s["dq"], s["keys"], s["cos"], s["sin"], s["logp"], skip=8)
    p = s["logp"][8:].exp()
    ref = torch.where(p > 0, p * (s["logp"][8:] - s["lp_s"][8:]), torch.zeros_like(p)).sum(-1)
    assert torch.allclose(kl, ref, atol=1e-5)
    zq = s["zq"].clone()
    i, a = (zq[8:] > 0).nonzero()[0]
    zq[i + 8, a] = 1e-12   # still counted as a firing, but it writes nothing
    e = idle.firing_effects(run.attn, zq, s["dq"], s["keys"], s["cos"], s["sin"], s["logp"], skip=8)
    n = ((e["i"] == i + 8) & (e["a"] == a)).nonzero()[0, 0]
    assert e["moved"][n].item() < 1e-6 and abs(e["benefit"][n].item()) < 1e-6


def test_script_end_to_end_toy(run, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "idle.json"
    argv = ["idle_firings.py", str(run.path), "--cache", str(run.root / "cache"), "--ckpt", "ckpt_last.pt", "--docs", "2",
            "--out", str(out)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.argv", argv)
        mp.setattr(idle, "SKIP", 8)
        idle.main()
    torch.set_grad_enabled(True)
    r = json.loads(out.read_text())
    assert r["toy"] is True and r["heldout_docs"] == 2 and r["query_firings"] > 0
    assert "toy: " in capsys.readouterr().out
    assert len(r["removed_at_once"]) == 3 * len(idle.SHARES)
    by = {(x["share"], x["ranked_by"]): x["kl_attn_pattern"] for x in r["removed_at_once"]}
    # removing the firings that move their rows least changes the pattern less than removing as many at random
    assert abs(by[(0.3, "least moved")] - r["kl_attn_pattern"]) < abs(by[(0.3, "random")] - r["kl_attn_pattern"])
    assert by[(0.3, "least benefit")] <= by[(0.3, "random")]
    assert 0 <= r["share_with_no_benefit"] <= 1 and len(r["per_head_idle_share"]) == 4
