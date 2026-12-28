"""analysis/veto_examples.py on a hand-made toy state (no model, no cache)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from veto_examples import find_vetoes, passes  # noqa: E402


def toy_state():
    # one head, three neurons reading three input coordinates; neuron 1 strongly cancels neuron 0, neuron 2 weakly
    W = torch.eye(3)[None]
    S = torch.zeros(1, 3, 3)
    S[0, 0, 1], S[0, 0, 2] = -3.0, -0.5
    return {"W": W, "b": torch.full((1, 3), -0.5), "S": S, "lat_scale": torch.ones(1, 3), "lat_shift": torch.zeros(1, 3)}


def test_finds_the_veto_and_its_main_sender_toy():
    h = torch.tensor([[1.0, 2.0, 1.0],     # neuron 0 passes on its own read; neurons 1 and 2 fired, so it is cancelled
                      [1.0, 0.0, 0.0],     # nobody else fired: neuron 0 fires
                      [0.2, 2.0, 0.0]])    # neuron 0 is under its own threshold: not a veto
    t, hh, a, m, share = find_vetoes(toy_state(), h)
    assert t.tolist() == [0] and hh.tolist() == [0] and a.tolist() == [0] and m.tolist() == [1]
    # neuron 1 takes away 3.0 * 1.5 and neuron 2 takes away 0.5 * 0.5
    assert abs(share.item() - 4.5 / 4.75) < 1e-6


def test_passes_match_the_formula_toy():
    st, h = toy_state(), torch.tensor([[1.0, 2.0, 1.0]])
    z1, own, fin = passes(st, h)
    assert torch.allclose(z1, torch.tensor([[[0.5, 1.5, 0.5]]])) and torch.allclose(own, torch.tensor([[[0.5, 1.5, 0.5]]]))
    assert torch.allclose(fin, torch.tensor([[[0.0, 1.5, 0.5]]]))


def test_no_veto_without_negative_entries_toy():
    st = toy_state()
    st["S"] = st["S"].abs()
    assert len(find_vetoes(st, torch.randn(40, 3, generator=torch.Generator().manual_seed(0)))[0]) == 0
