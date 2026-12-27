"""Print one line per finished run under runs/: what was trained, how big it is, and how it scored.

    python3 analysis/summary.py            # every run with a results.json
    python3 analysis/summary.py cost_r1    # only runs whose path contains this text

Needs no model. Runs on tiny random test models are marked "toy": their numbers say nothing
about real models. Stability results (runs/stability_*.json) are listed at the end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = []
    for path in sorted((ROOT / "runs").rglob("results.json")):
        name = str(path.parent.relative_to(ROOT / "runs"))
        if want not in name:
            continue
        res = json.loads(path.read_text())
        if not res.get("evals"):
            continue
        a, e = res["args"], res["evals"][-1]
        toy = "toy " if Path(a["model"]).expanduser().exists() else ""
        done = e["train_tokens"] >= 0.99 * a["tokens"]
        rows.append((name, toy + str(res.get("variant", "baseline")).split(" (")[0], 100 * res.get("param_budget", 0), a["seed"],
                     a["lr"], 100 * a["rate_cap"], e["train_tokens"] / 1e6, "" if done else "*", e["kl_attn_pattern"],
                     e.get("kl_next_token", float("nan")), e["q_neurons_active_per_token"], e["k_neurons_active_per_token"],
                     100 * e["q_dead_fraction"], 100 * e["k_dead_fraction"]))
    print(f"{'run':<36}{'design':<16}{'size %':>7}{'seed':>5}{'lr':>8}{'cap %':>6}{'tok M':>8}{'attn KL':>9}{'next KL':>9}"
          f"{'Q act':>7}{'K act':>7}{'Q dead%':>8}{'K dead%':>8}")
    for r in rows:
        print(f"{r[0]:<36}{r[1]:<16}{r[2]:>7.1f}{r[3]:>5}{r[4]:>8.0e}{r[5]:>6.1f}{r[6]:>7.2f}{r[7]:<1}{r[8]:>9.4f}{r[9]:>9.4f}"
              f"{r[10]:>7.1f}{r[11]:>7.1f}{r[12]:>8.1f}{r[13]:>8.1f}")
    if any(r[7] for r in rows):
        print("* still training, or stopped early: the numbers are from its latest evaluation")
    stab = sorted((ROOT / "runs").glob("stability_*.json"))
    if stab and not want:
        print("\ntwo-seed stability (share of neurons with a partner in the other run, r > 0.7)")
        for path in stab:
            s = json.loads(path.read_text())
            if "ckpt" not in s:        # stability_origin_*.json is another analysis (analysis/stability_origin.py)
                continue
            print(f"  {path.name:<34} {s['ckpt']:<14} query {100 * s['query']:.1f}%  key {100 * s['key']:.1f}%")


if __name__ == "__main__":
    main()
