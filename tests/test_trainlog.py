"""Checks of analysis/trainlog.py on a made-up log. No model needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from trainlog import read_steps, train_curve  # noqa: E402

LOG = """device=cpu  layer=1
step 0/100 tok 0.01M  attn_kl 4.0000  out 2.0000  rate_pen 0.06000  1000 tok/s
step 20/100 tok 0.50M  attn_kl 2.0000  out 1.0000  rate_pen 0.02000  1000 tok/s
eval: {"kl_attn_pattern": 1.0}
step 40/100 tok 1.20M  attn_kl 1.0000  out 0.5000  rate_pen 1.2e-05  1000 tok/s
step 60/100 tok 1.80M  attn_kl 0.5000  out 0.3000  rate_pen 0.00000  1000 tok/s
done. results in somewhere
"""


def test_read_steps_keeps_only_step_lines(tmp_path):
    path = tmp_path / "run.log"
    path.write_text(LOG)
    rows = read_steps(path)
    assert [r["step"] for r in rows] == [0, 20, 40, 60]
    assert rows[1]["tokens"] == 0.5e6 and rows[1]["attn_kl"] == 2.0 and rows[1]["out"] == 1.0
    assert rows[2]["rate_pen"] == 1.2e-05   # scientific notation is read too


def test_train_curve_averages_each_window(tmp_path):
    path = tmp_path / "run.log"
    path.write_text(LOG)
    curve = train_curve(path, window=1e6)
    assert [c["n"] for c in curve] == [2, 2]
    assert [c["tokens"] for c in curve] == [0.5e6, 1.5e6]
    assert curve[0]["attn_kl"] == 3.0 and curve[1]["attn_kl"] == 0.75
    assert curve[0]["out"] == 1.5


def test_empty_log_gives_no_curve(tmp_path):
    path = tmp_path / "run.log"
    path.write_text("nothing here\n")
    assert train_curve(path) == []
