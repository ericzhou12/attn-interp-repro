"""Read the loss lines train.py prints (every 20 steps) back out of a saved log.

    from trainlog import train_curve
    train_curve(Path("runs/seed0.log"))   # one row per 5M-token window

Needs no model. The losses are on the training batches, so a rise here is the optimisation going
wrong, not the neurons failing to carry over to new text.
"""
from __future__ import annotations

import re
from pathlib import Path

STEP = re.compile(r"step (\d+)/(\d+) tok ([\d.]+)M\s+attn_kl ([\d.eE+-]+)\s+out ([\d.eE+-]+)\s+rate_pen ([\d.eE+-]+)")
COOLDOWN = 0.25   # train.py lr_factor: the learning rate falls over the last quarter of the run
WARMUP = 0.02


def read_steps(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        m = STEP.match(line)
        if m:
            rows.append({"step": int(m[1]), "total": int(m[2]), "tokens": float(m[3]) * 1e6,
                         "attn_kl": float(m[4]), "out": float(m[5]), "rate_pen": float(m[6])})
    return rows


def train_curve(path: Path, window: float = 5e6) -> list[dict]:
    """Mean of each logged loss term over consecutive windows of `window` training tokens.
    `tokens` is the middle of the window; `n` is how many logged steps went into it."""
    rows, out = read_steps(path), []
    if not rows:
        return out
    for i in range(int(rows[-1]["tokens"] // window) + 1):
        w = [r for r in rows if i * window <= r["tokens"] < (i + 1) * window]
        if w:
            out.append({"tokens": (i + 0.5) * window, "n": len(w),
                        **{k: sum(r[k] for r in w) / len(w) for k in ("attn_kl", "out", "rate_pen")}})
    return out
