"""The repo is public, so what a run writes must not name the home folder. Made-up records, no model needed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train  # noqa: E402


def test_run_records_say_tilde_for_the_home_folder(tmp_path):
    home = Path.home()
    log = {"args": {"cache": str(home / ".cache" / "qkn" / "toy"), "model": "toy/model"},
           "cache": {"dir": str(home / ".cache" / "qkn" / "toy")}, "evals": [{"kl_attn_pattern": 0.5}]}
    train.write_results(tmp_path, log)
    text = (tmp_path / "results.json").read_text()
    assert str(home) not in text
    res = json.loads(text)
    assert res["args"]["cache"] == "~/.cache/qkn/toy"
    assert Path(res["cache"]["dir"]).expanduser() == home / ".cache" / "qkn" / "toy"   # still opens as a path
    assert res["evals"] == log["evals"]                                               # numbers untouched


def test_tilde_leaves_other_text_alone():
    assert train.tilde("runs/x/results.json") == "runs/x/results.json"
    assert train.tilde(Path.home() / "a") == "~/a"
