"""The explorer export on tiny random models. All numbers here are toy."""
import base64
import json
from argparse import Namespace

import numpy as np
import pytest
import torch
from test_smoke import SEQ, on_disk  # noqa: F401  (on_disk is a fixture)

from analysis import export_explorer
from qkn.attn import attn_forward, block_inputs, query_weight
from qkn.cache import ActCache
from qkn.credits import attention_without, check_credits, neuron_state, pair_credits
from qkn.neurons import init_split_sign_ica
from train import build, load_model

LENGTH = 24  # passage tokens


@pytest.fixture(scope="module")
def run(on_disk):  # noqa: F811
    """A run directory as train.py would leave it, holding freshly initialised neurons."""
    root, layer, _ = on_disk
    model = load_model(str(root / "model"), torch.float32).eval().requires_grad_(False)
    attn, qn, kn = build(model, layer, None)
    ids = torch.randint(0, 300, (24, 64), generator=torch.Generator().manual_seed(0))
    calib = block_inputs(model, layer, ids)[0].flatten(0, 1)
    init_split_sign_ica(qn, kn, query_weight(attn), attn.k_proj.weight, calib, rate=0.2)
    args = dict(model=str(root / "model"), layer=layer, neurons_per_head=None, rate_cap=0.2, seed=0, dtype="float32",
                seq_len=SEQ, heldout_docs=4, dataset="text", dataset_name="", data_files=str(root / "docs.txt"),
                split="train", text_field="text")
    path = root / "run"
    path.mkdir()
    torch.save({"qn": qn.state_dict(), "kn": kn.state_dict(), "args": args}, path / "ckpt_last.pt")
    (path / "results.json").write_text(json.dumps(
        {"args": args, "evals": [{"train_tokens": 0, "kl_attn_pattern": 1.0, "kl_next_token": 0.5}]}))
    return Namespace(path=path, root=root, layer=layer, model=model, attn=attn, qn=qn, kn=kn, ids=ids)


def export(run, out, *extra):
    argv = ["export_explorer.py", str(run.path), "--out", str(out), "--device", "cpu", "--passages", "2",
            "--passage-tokens", str(LENGTH), "--explore-heads", "2", "--cells", "160", "--wiring-cells", "40",
            "--corpus-tokens", str(10 * SEQ), *extra]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.argv", argv)
        export_explorer.main()
    return json.loads(out.read_text())


@pytest.mark.parametrize("cached", [True, False])
def test_export_matches_schema(run, tmp_path, cached):
    d = export(run, tmp_path / "e.json", *(["--cache", str(run.root / "cache")] if cached else []))
    assert set(d) == {"meta", "heads", "passages", "neurons", "rates", "pair_share", "wiring", "labels"}
    assert set(d["meta"]) == {"model", "layer", "run", "toy", "train_tokens", "rate_cap", "seed", "q_heads", "k_heads",
                              "neurons", "head_dim", "kl_attn_pattern", "kl_next_token", "corpus_tokens", "date"}
    assert d["meta"]["toy"] is True and d["meta"]["corpus_tokens"] == 10 * SEQ
    assert [(h["head"], h["k_head"]) for h in d["heads"]] == [(0, 0), (1, 0), (2, 1), (3, 1)]
    assert set(d["heads"][0]) == {"head", "k_head", "kl", "first_token_mass", "q_active", "k_active", "pairs_for_90",
                                  "same_index_share"}
    assert np.shape(d["rates"]["q"]) == (4, 32) and np.shape(d["rates"]["k"]) == (2, 32)

    wanted = set()
    assert [p["id"] for p in d["passages"]] == ["p0", "p1"]
    for head in (h for p in d["passages"] for h in p["heads"]):
        assert [r["i"] for r in head["rows"]] == list(range(1, LENGTH))
        for r in head["rows"]:
            assert len(r["keys"]) == min(5, r["i"] + 1) and all(j <= r["i"] for j, _, _ in r["keys"])
            tops = [max(a, b) for _, a, b in r["keys"]]
            assert tops == sorted(tops, reverse=True)
            p = {j: a for j, a, _ in r["keys"]}
            assert len(r["detail"]) == 2 and p[r["detail"][0]["j"]] >= p[r["detail"][1]["j"]]
            for c in r["detail"]:
                assert set(c) == {"j", "score", "score_native", "pairs", "n_pairs", "drop"}
                assert len(c["pairs"]) == min(8, c["n_pairs"])
                if c["n_pairs"] <= 8:
                    assert sum(v for *_, v in c["pairs"]) == pytest.approx(c["score"], abs=5e-3)
                assert {a for a, _ in c["drop"]} == {a for a, _, _ in c["pairs"][:3]}
                assert all(0 <= v <= 1 for _, v in c["drop"])
                for a, b, _ in c["pairs"][:3]:
                    wanted |= {f"q:{head['head']}:{a}", f"k:{head['head'] // 2}:{b}"}
    assert set(d["neurons"]) == wanted
    for name, card in d["neurons"].items():
        side, h, a = name.split(":")
        assert card["rate"] == d["rates"][side][int(h)][int(a)]
        acts = [t["act"] for t in card["top"]]
        assert acts == sorted(acts, reverse=True) and len(acts) <= 5
        assert all(t["at"] <= 8 and t["at"] < len(t["tokens"]) <= t["at"] + 3 for t in card["top"])
        assert sum(s for _, s in card["top_tokens"]) <= 1.001
    share = d["pair_share"]
    assert set(share) == {"k", "median", "p10", "p90", "cells", "first_token_share", "same_index_median"}
    assert 0 < share["cells"] <= 160 and 0 <= share["first_token_share"] <= 1 and 0 <= share["same_index_median"] <= 1
    assert share["median"] == sorted(share["median"]) and share["median"][-1] <= 1

    shown = [h["head"] for h in d["passages"][0]["heads"]]
    assert list(d["wiring"]) == [str(h) for h in shown]
    for w in d["wiring"].values():
        assert set(w) == {"scale", "data", "n", "row_sum_top", "diag_share", "cells"}
        M = np.frombuffer(base64.b64decode(w["data"]), np.uint8).reshape(32, 32)
        assert w["n"] == 32 and 0 < w["cells"] <= 40 and M.max() == 255 and w["scale"] > 0
        assert 0 <= w["diag_share"] <= 1 and len(w["row_sum_top"]) == 32
        assert all(M[a, b] == M[a].max() if b >= 0 else not M[a].any() for a, b in enumerate(w["row_sum_top"]))
    assert list(d["labels"]["q"]) == [str(h) for h in shown]
    assert list(d["labels"]["k"]) == [str(k) for k in sorted({h // 2 for h in shown})]
    for side, by_head in d["labels"].items():
        for h, lists in by_head.items():
            assert len(lists) == 32
            for a, toks in enumerate(lists):
                assert len(toks) <= 3 and bool(toks) == (d["rates"][side][int(h)][a] > 0)
                if card := d["neurons"].get(f"{side}:{h}:{a}"):
                    assert toks == [t for t, _ in card["top_tokens"][:3]]


def test_credits_and_drop_match_the_real_forward(run):
    h, pos = block_inputs(run.model, run.layer, run.ids[:1])
    st = neuron_state(run.attn, h, pos, run.qn, run.kn)
    cos, sin = (p[0] for p in pos)
    i, j, head = torch.tensor([20, 40, 63]), torch.tensor([3, 40, 0]), 3
    zq, zk = st["zq"][0, :, head], st["zk"][0, :, 1]
    dq, dk = run.qn.directions()[head], run.kn.directions()[1]
    credits = pair_credits(run.attn, zq[i], zk[j], dq, dk, (cos[i], sin[i]), (cos[j], sin[j]))
    score = st["score_s"][0, head, i, j]
    assert check_credits(credits, score) < 1e-4 and score.abs().max() > 0.01
    with pytest.raises(AssertionError, match="do not sum"):
        check_credits(credits, score + 0.01)

    # silencing the neuron inside the module must give the same attention as attention_without
    drop = zq[i].argmax(-1)
    got = attention_without(run.attn, zq[i], dq, zk, dk, (cos, sin), i, j, drop)
    for c in range(3):
        b = run.qn.b.data[head, drop[c]].clone()
        run.qn.b.data[head, drop[c]] = -1e9
        _, logp = attn_forward(run.attn, h, pos, run.qn, run.kn)
        run.qn.b.data[head, drop[c]] = b
        assert got[c].item() == pytest.approx(logp[0, head, i[c], j[c]].exp().item(), abs=1e-5)
        assert got[c].item() != pytest.approx(st["lp_s"][0, head, i[c], j[c]].exp().item(), abs=1e-5)


def test_scan_examples_are_the_true_maxima(run, tmp_path):
    d = export(run, tmp_path / "e.json", "--cache", str(run.root / "cache"))
    cache = ActCache(run.root / "cache")
    h = cache.read(range(10)).float()
    for name in list(d["neurons"])[:20]:
        side, head, a = name.split(":")
        z = torch.relu((run.qn if side == "q" else run.kn).pre(h))[..., int(head), int(a)]  # (sequences, positions)
        best = z.max(1).values.sort(descending=True).values[:5]
        acts = [t["act"] for t in d["neurons"][name]["top"]]
        assert acts == pytest.approx(best[best > 0].tolist(), rel=1e-3)
        s, t = divmod(int(z.argmax()), SEQ)
        top = d["neurons"][name]["top"][0]
        assert top["tokens"][top["at"]] == f"w{cache.ids[s, t]}"


def test_wiring_is_the_mean_positive_credit(run):
    """With every cell used, the packed matrix must match a direct loop over the cells."""
    held, head = run.ids[:3], 3
    got = export_explorer.wiring(run.model, run.layer, run.attn, run.qn, run.kn, held, [head], 10**6, seed=0)["3"]
    M, n = torch.zeros(32, 32), 0
    for doc in held:
        h, pos = block_inputs(run.model, run.layer, doc[None])
        st = neuron_state(run.attn, h, pos, run.qn, run.kn)
        cos, sin = (p[0] for p in pos)
        for i in range(32, len(doc)):
            j = int(st["lp_s"][0, head, i, 1:].argmax()) + 1  # the top key other than position 0
            M += pair_credits(run.attn, st["zq"][0, [i], head], st["zk"][0, [j], 1], run.qn.directions()[head],
                              run.kn.directions()[1], (cos[[i]], sin[[i]]), (cos[[j]], sin[[j]]))[0].clamp(min=0)
            n += 1
    M = M.detach() / n
    back = got["scale"] * (np.frombuffer(base64.b64decode(got["data"]), np.uint8).reshape(32, 32) / 255.0) ** 2
    assert got["cells"] == n and got["scale"] == pytest.approx(M.max().item(), rel=1e-3)
    assert np.abs(back - M.numpy()).max() < 0.005 * got["scale"]
    assert got["diag_share"] == pytest.approx((M.trace() / M.sum()).item(), rel=1e-3)


def test_export_reads_a_factored_encoder_run(run, tmp_path):
    """Checkpoints of train.py's low-rank variants load through their saved args."""
    _, qn, kn = build(run.model, run.layer, 24, enc_rank=8)
    ck = torch.load(run.path / "ckpt_last.pt")
    ck |= {"qn": qn.state_dict(), "kn": kn.state_dict()}
    ck["args"] |= {"neurons_per_head": 24, "enc_rank": 8}
    torch.save(ck, tmp_path / "ckpt_last.pt")
    (tmp_path / "results.json").write_text((run.path / "results.json").read_text())
    d = export(Namespace(path=tmp_path), tmp_path / "e.json", "--cache", str(run.root / "cache"))
    assert d["meta"]["neurons"] == 24 and np.shape(d["rates"]["q"]) == (4, 24)
