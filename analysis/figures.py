"""Draw the static figures in docs/figures/ from the runs listed in analysis/runs.json.

    python analysis/figures.py            # every figure whose runs exist
    python analysis/figures.py fidelity   # one figure

analysis/runs.json groups runs by figure:
    {"reproduction": [{"label": "seed 0", "path": "runs/..."}], "cost": [...]}
A run that has no results.json yet is skipped, so this is safe to call at any time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from svgplot import MUTED, SERIES, Svg, fmt, legend, line_panel, scatter_panel  # noqa: E402
from trainlog import COOLDOWN, train_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
# Qwen3-1.7B layer 12, 7% cap, 100M tokens, from the post's comparison table
POST = {"kl_attn_pattern": 0.200, "kl_next_token": 0.0062}
POST_TEXT = {"kl_attn_pattern": "0.200", "kl_next_token": "0.0062"}   # as printed in the post
# both of the post's rows for this model and layer, by rate cap
POST_ROWS = {0.07: POST, 0.05: {"kl_attn_pattern": 0.237, "kl_next_token": 0.0074}}


def load(group: str) -> list[dict]:
    manifest = json.loads((ROOT / "analysis" / "runs.json").read_text())
    runs = []
    for slot, entry in enumerate(manifest.get(group, [])):
        path = ROOT / entry["path"] / "results.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text())
        runs.append({**entry, "slot": slot, "args": res["args"], "evals": res["evals"],
                     "param_budget": res.get("param_budget")})
    return runs


def controls() -> dict | None:
    """Reference numbers from analysis/controls.py, if it has been run."""
    found = sorted((ROOT / "runs").glob("controls_L*.json"))
    return json.loads(found[0].read_text()) if found else None


def is_toy(run: dict) -> bool:
    return Path(run["args"]["model"]).expanduser().exists()  # a local path means a tiny random test model


def fidelity(group: str = "reproduction", name: str = "fidelity") -> Path | None:
    """Both KLs against training tokens, one panel each (they differ by 30x, so no shared axis)."""
    runs = load(group)
    if not runs:
        return None
    svg = Svg(920, 400, "Fidelity during training",
              "Attention-pattern KL and next-token KL on held-out text against training tokens.")
    items, ctl = [], controls()
    ref = {"kl_attn_pattern": ("uniform", "uniform attention"), "kl_next_token": ("removed", "attention deleted")}
    for key, title, x0 in (("kl_attn_pattern", "Attention-pattern KL (nats, lower is better)", 64),
                           ("kl_next_token", "Next-token KL (nats, lower is better)", 524)):
        series = [{"label": r["label"], "color": SERIES[r["slot"] % len(SERIES)],
                   "points": [(e["train_tokens"] / 1e6, e[key]) for e in r["evals"] if e.get(key, 0) > 0]}
                  for r in runs]
        refs = [{"value": POST[key], "label": f"post, 7% cap: {POST_TEXT[key]}", "below": True}]
        if ctl:
            refs.append({"value": ctl[ref[key][0]][key], "label": f"{ref[key][1]}: {fmt(ctl[ref[key][0]][key])}"})
        line_panel(svg, x0, 104, 372, 220, series, "training tokens (millions)", title, ylog=True, refs=refs)
        if key == "kl_attn_pattern":
            items = [(s["color"], ("toy: " if is_toy(r) else "") + r["label"],
                      f'{fmt(r["evals"][-1]["kl_attn_pattern"])} / {fmt(r["evals"][-1]["kl_next_token"])}')
                     for s, r in zip(series, runs)]
    svg.text(64, 28, "Fidelity on held-out text during training", size=15, fill="#191919", weight=600)
    svg.text(64, 48, "Layer 12 of Qwen3-1.7B. Legend values are the final attention-pattern KL / next-token KL.",
             size=12)
    legend(svg, 64, 72, items, 800)
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def frontier(group: str = "cost", name: str = "cost_frontier") -> Path | None:
    """Parameter cost against final fidelity for each variant. Blue points are on the frontier:
    no other variant is both cheaper and better on that panel's KL."""
    # a run still in training has only a half-way number, so it is left out until it finishes
    runs = [r for r in load(group) if r["param_budget"] and r["evals"][-1]["train_tokens"] >= 0.99 * r["args"]["tokens"]]
    if not runs:
        return None
    svg = Svg(920, 456, "Parameter cost against fidelity")
    svg.text(64, 28, "What each variant costs, and what it keeps", size=15, fill="#191919", weight=600)
    repeats = [r for r in runs if r.get("repeat_of")]
    runs = [r for r in runs if not r.get("repeat_of")]
    # how many neurons fire per token decides a lot by itself, so designs that fire many more are set apart
    act = lambda r: (r["evals"][-1]["q_neurons_active_per_token"] + r["evals"][-1]["k_neurons_active_per_token"]) / 2  # noqa: E731
    dense = {id(r) for r in runs if act(r) > 1.4 * act(runs[0])}
    svg.text(64, 48, "Each point is one design at the same token budget. Blue: nothing is both cheaper and more "
             "faithful." + (" Rings: a second seed." if repeats else ""), size=12)
    if dense:
        svg.text(64, 64, "Orange: about twice as many neurons fire per token, which helps by itself, so not like-for-like.",
                 size=12)
    for key, title, x0 in (("kl_attn_pattern", "Attention-pattern KL (nats)", 64),
                           ("kl_next_token", "Next-token KL (nats)", 524)):
        pts = [{"x": 100 * r["param_budget"], "y": r["evals"][-1][key], "dense": id(r) in dense,
                "control": bool(r.get("control")),
                "label": ("toy: " if is_toy(r) else "") + r["label"]} for r in runs]
        like = [p for p in pts if not p["dense"] and not p["control"]]
        for p in pts:
            beaten = any(o is not p and o["x"] <= p["x"] and o["y"] <= p["y"] and (o["x"], o["y"]) != (p["x"], p["y"])
                         for o in like)
            p["color"] = SERIES[1] if p["dense"] else MUTED if beaten or p["control"] else SERIES[0]
        if len(pts) > 7:  # too many to name: keep the best trade-offs, the largest design and the denser ones
            biggest = max(like, key=lambda p: p["x"])
            for p in pts:
                if (p["color"] == MUTED or p["control"]) and p is not biggest:
                    p["label"] = ""
        pts += [{"x": 100 * r["param_budget"], "y": r["evals"][-1][key], "label": "", "color": "#666666", "hollow": True}
                for r in repeats]
        scatter_panel(svg, x0, 112, 372, 270, pts, "neuron parameters (% of native Q+K)", title, ylog=True,
                      vrefs=[{"value": 100, "label": "native size"}], xfmt=lambda v: f"{v:.0f}%")
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def scale(group: str = "reproduction", name: str = "scale") -> Path | None:
    """Next-token KL of the rebuilt layer beside cruder changes to the same layer, one bar each.
    This is what gives the reproduction's number a scale: all bars but the post's use the same text."""
    runs, ctl = load(group), controls()
    if not runs or not ctl:
        return None
    main = runs[0]
    bars = [(("toy: " if is_toy(main) else "") + f"neurons, this repo ({main['label']})", main["evals"][-1]["kl_next_token"], SERIES[0]),
            ("neurons, the post (its own text)", POST["kl_next_token"], SERIES[0])]
    for key, label in (("mean_ablated", "attention replaced by its mean output"), ("removed", "attention block deleted"),
                       ("first_token", "every head attends to the first token"), ("uniform", "every head attends uniformly")):
        if key in ctl and ctl[key].get("kl_next_token") is not None:
            bars.append((label, ctl[key]["kl_next_token"], MUTED))
    bars.sort(key=lambda b: b[1])
    row, x0, y0, w = 30, 300, 96, 520
    svg = Svg(920, y0 + row * len(bars) + 64, "What changing this layer costs",
              "Next-token KL when layer 12's attention is rebuilt with neurons, against cruder changes to it.")
    svg.text(40, 28, "What changing this layer costs", size=15, fill="#191919", weight=600)
    svg.text(40, 48, "Next-token KL on held-out text when layer 12's attention is changed. Lower is closer to the original model.",
             size=12)
    legend(svg, 40, 72, [(SERIES[0], "rebuilt with neurons", ""), (MUTED, "cruder changes to the same layer", "")], 800)
    top = max(b[1] for b in bars) * 1.05
    ticks = [t for t in (0, 0.02, 0.04, 0.06, 0.08, 0.1) if t <= top]
    for t in ticks:
        px = x0 + w * t / top
        svg.line(px, y0 - 4, px, y0 + row * len(bars))
        svg.text(px, y0 + row * len(bars) + 16, fmt(t), size=11, anchor="middle")
    for i, (label, value, color) in enumerate(bars):
        cy = y0 + row * (i + 0.5)
        svg.text(x0 - 10, cy + 4, label, size=12, fill="#191919", anchor="end")
        svg.add(f'<rect x="{x0 + 1:.1f}" y="{cy - 8:.1f}" width="{max(1.0, w * value / top - 2):.1f}" height="16" rx="2" fill="{color}"/>')
        svg.text(x0 + w * value / top + 8, cy + 4, fmt(value), size=12, fill="#191919",
                 extra='font-variant-numeric="tabular-nums"')
    svg.text(x0 + w / 2, y0 + row * len(bars) + 38, "next-token KL (nats per token)", size=12, anchor="middle")
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def pairs(name: str = "pair_share") -> Path | None:
    """Share of a score's positive credit held by its k largest neuron pairs: median dot, 10th to 90th
    percentile bar. Read from the explainer export, so it describes whichever run that was made from."""
    path = ROOT / "docs" / "explainer" / "explorer.json"
    if not path.exists():
        return None
    ex = json.loads(path.read_text())
    ps, meta = ex["pair_share"], ex["meta"]
    x0, y0, w, h = 64, 96, 560, 230
    svg = Svg(700, 400, "How much of a score the largest pairs carry")
    toy = "toy: " if meta.get("toy") else ""
    svg.text(x0, 28, toy + "How much of a score the largest pairs carry", size=15, fill="#191919", weight=600)
    svg.text(x0, 48, f"Share of the positive credit held by the k largest pairs, over {ps['cells']:,} scores "
             f"({meta['train_tokens'] / 1e6:.0f}M token-steps, seed {meta['seed']}).", size=12)
    svg.text(x0, 66, "Dot: median score. Bar: 10th to 90th percentile. Each word's most-attended key, first token left out.",
             size=12)
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        py = y0 + h * (1 - t)
        svg.line(x0, py, x0 + w, py)
        svg.text(x0 - 8, py + 4, f"{100 * t:.0f}%", size=11, anchor="end")
    step = w / len(ps["k"])
    for i, k in enumerate(ps["k"]):
        cx = x0 + step * (i + 0.5)
        lo, mid, hi = (y0 + h * (1 - ps[q][i]) for q in ("p10", "median", "p90"))
        svg.line(cx, hi, cx, lo, stroke=SERIES[0], width=6)
        svg.add(f'<circle cx="{cx:.1f}" cy="{mid:.1f}" r="5" fill="#191919" stroke="#ffffff" stroke-width="2"/>')
        svg.text(cx + 10, mid + 4, f"{100 * ps['median'][i]:.0f}%", size=11, fill="#191919")
        svg.text(cx, y0 + h + 18, str(k), size=11, anchor="middle")
    svg.line(x0, y0 + h, x0 + w, y0 + h, stroke="#8a8a8a")
    svg.text(x0 + w / 2, y0 + h + 40, "number of pairs kept, largest first (k)", size=12, anchor="middle")
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def stability(name: str = "stability") -> Path | None:
    """Best-match correlation of each neuron with the other seed's neurons, after training (columns)
    and before any training (stepped line). The before-training line is the control: both seeds start
    from the same kind of decomposition of the same inputs, so they agree before a single step."""
    manifest = json.loads((ROOT / "analysis" / "runs.json").read_text())
    found = [json.loads((ROOT / e["path"]).read_text()) for e in manifest.get("stability", []) if (ROOT / e["path"]).exists()]
    after = next((f for f in found if f.get("ckpt") != "ckpt_init.pt"), None)
    before = next((f for f in found if f.get("ckpt") == "ckpt_init.pt"), None)
    if not after or "hist_query" not in after:
        return None
    QUERY, KEY, OUTLINE = "#257de0", "#f2a600", "#444444"
    pw, ph, y0, gap = 380, 210, 152, 84
    svg = Svg(2 * pw + gap + 104, y0 + ph + 60, "Closest twin in a second run, after and before training")
    svg.text(40, 28, "Does a second run find the same neurons?", size=15, fill="#191919", weight=600)
    svg.text(40, 48, f"Each neuron's highest correlation with any neuron of the same head in the other seed, "
             f"on {after['tokens']:,} held-out tokens.", size=12)
    svg.text(40, 66, f"Columns: after training. Line: before any training. A neuron counts as having a twin above "
             f"r = {after['r_min']}.", size=12)
    for k, (side, title, color) in enumerate((("query", "Query neurons", QUERY), ("key", "Key neurons", KEY))):
        x0 = 64 + k * (pw + gap)
        h = after[f"hist_{side}"]
        h0 = before[f"hist_{side}"] if before and len(before.get(f"hist_{side}", [])) == len(h) else None
        nb, top = len(h), max(h + (h0 or [])) * 1.12
        step = max(50, int(round(top / 4 / 50)) * 50)
        head = f"{title}: {100 * after[side]:.1f}% have a twin" + (f" (before training {100 * before[side]:.1f}%)" if h0 else "")
        svg.text(x0, y0 - 30, head, size=13, fill="#191919", weight=600)
        svg.text(x0, y0 - 12, "neurons", size=12)
        t = 0
        while t <= top:
            py = y0 + ph * (1 - t / top)
            svg.line(x0, py, x0 + pw, py)
            svg.text(x0 - 8, py + 4, str(t), size=11, anchor="end", extra='font-variant-numeric="tabular-nums"')
            t += step
        slot = pw / nb
        for i, c in enumerate(h):
            bh = ph * c / top
            if bh > 0.5:
                svg.add(f'<rect x="{x0 + i * slot + 1:.1f}" y="{y0 + ph - bh:.1f}" width="{slot - 2:.1f}" height="{bh:.1f}" '
                        f'rx="2" fill="{color}"/>')
        if h0:
            d = " ".join(f"{'L' if i else 'M'}{x0 + i * slot:.1f},{y0 + ph * (1 - c / top):.1f}H{x0 + (i + 1) * slot:.1f}"
                         for i, c in enumerate(h0))
            svg.add(f'<path d="{d}" fill="none" stroke="{OUTLINE}" stroke-width="2" stroke-linejoin="round"/>')
        px = x0 + pw * after["r_min"]
        svg.line(px, y0 - 2, px, y0 + ph, stroke="#666666", width=1.5, dash="6 4")
        svg.text(px - 6, y0 + 10, f"twin: r > {after['r_min']}", size=11, anchor="end")
        for i in range(0, nb + 1, 4):
            svg.text(x0 + i * slot, y0 + ph + 18, f"{i / nb:.1f}", size=11, anchor="middle")
        svg.line(x0, y0 + ph, x0 + pw, y0 + ph, stroke="#8a8a8a")
        svg.text(x0 + pw / 2, y0 + ph + 40, "highest correlation with a neuron in the other run", size=12, anchor="middle")
    lx = 40
    svg.add(f'<rect x="{lx}" y="78" width="10" height="10" rx="2" fill="{QUERY}"/><rect x="{lx + 13}" y="78" width="10" height="10" rx="2" fill="{KEY}"/>')
    svg.text(lx + 29, 87, "after training", size=12, fill="#191919")
    svg.line(lx + 128, 83, lx + 144, 83, stroke=OUTLINE, width=2)
    svg.text(lx + 150, 87, "before training", size=12, fill="#191919")
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def twins(name: str = "stability_origin") -> Path | None:
    """Every neuron of the first run, by whether it had a twin in the second run before training and
    after it. From analysis/stability_origin.py. The first two segments together are the twins after
    training; the first alone is the pairs that were already twins at the start."""
    manifest = json.loads((ROOT / "analysis" / "runs.json").read_text())
    entry = manifest.get("stability_origin")
    if not entry or not (ROOT / entry["path"]).exists():
        return None
    res = json.loads((ROOT / entry["path"]).read_text())
    groups = [("twin after training: the same pair as at the start", SERIES[0]), ("twin after training: not the same pair", SERIES[1]),
              ("twin only at the start", SERIES[2]), ("no twin at either time", MUTED)]
    x0, w, y0, row = 150, 640, 128, 40
    svg = Svg(900, y0 + 2 * row + 58, "Where the twins come from")
    svg.text(40, 28, "Where the twins come from", size=15, fill="#191919", weight=600)
    svg.text(40, 48, f"Each neuron of seed 0, by whether it had a twin in seed 1 (correlation above {res['r_min']}) before training "
             "and after it.", size=12)
    cx = 40
    for k, (label, color) in enumerate(groups):
        if k == 2:
            cx = 40
        ly = 72 + 18 * (k // 2)
        svg.add(f'<rect x="{cx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color}"/>')
        svg.text(cx + 16, ly, label, size=12, fill="#191919")
        cx += 16 + int(6.6 * len(label)) + 28
    for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        px = x0 + w * t
        svg.line(px, y0 - 4, px, y0 + 2 * row)
        svg.text(px, y0 + 2 * row + 16, f"{100 * t:.0f}%", size=11, anchor="middle")
    for i, (side, title) in enumerate((("query", "Query neurons"), ("key", "Key neurons"))):
        o, cy = res[side], y0 + row * (i + 0.5)
        counts = [o["inherited"]["same_partner"], o["inherited"]["remainder"], o["table"]["counts"]["init_only"], o["table"]["counts"]["neither"]]
        assert sum(counts) == o["neurons"], "the four groups must cover every neuron once"
        svg.text(x0 - 10, cy + 4, title, size=12, fill="#191919", anchor="end")
        at = 0.0
        for c, (_, color) in zip(counts, groups):
            share = c / o["neurons"]
            svg.add(f'<rect x="{x0 + w * at + 1:.1f}" y="{cy - 10:.1f}" width="{max(1.0, w * share - 2):.1f}" height="20" rx="2" fill="{color}"/>')
            if w * share > 26:
                svg.text(x0 + w * (at + share / 2), cy - 15, f"{100 * share:.1f}%", size=11, fill="#191919", anchor="middle",
                         extra='font-variant-numeric="tabular-nums"')
            at += share
    svg.text(x0 + w / 2, y0 + 2 * row + 38, "share of seed 0's neurons", size=12, anchor="middle")
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def fullbudget(group: str = "cost_full", name: str = "full_budget") -> Path | None:
    """A cheaper design against the full one over the whole training budget: attention-pattern KL on
    held-out text (from the evals) and on the training batches (from the logs), one panel each."""
    runs = load(group)
    if len(runs) < 2:
        return None
    toy = "toy: " if any(is_toy(r) for r in runs) else ""
    svg = Svg(920, 412, "A cheaper design against the full one over the whole training budget")
    cool = (1 - COOLDOWN) * runs[0]["args"]["tokens"] / 1e6
    vrefs = [{"value": cool, "label": "learning rate starts to fall"}]
    held = [{"label": r["label"], "color": SERIES[r["slot"] % len(SERIES)],
             "points": [(e["train_tokens"] / 1e6, e["kl_attn_pattern"]) for e in r["evals"] if e["train_tokens"] > 0]}
            for r in runs]
    line_panel(svg, 64, 116, 372, 220, held, "training tokens (millions)", "Held-out text (nats, lower is better)",
               ylog=True, vrefs=vrefs)
    train = [{"label": r["label"], "color": SERIES[r["slot"] % len(SERIES)],
              "points": [(row["tokens"] / 1e6, row["attn_kl"]) for row in train_curve(ROOT / r["log"])][1:]}
             for r in runs if r.get("log") and (ROOT / r["log"]).exists()]
    if len(train) == len(runs):   # the first 5M-token window is left out: it is the fall from the start
        line_panel(svg, 524, 116, 372, 220, train, "training tokens (millions)",
                   "Training batches, 5M-token averages (nats)", ylog=True, vrefs=vrefs)
    svg.text(64, 28, toy + "Attention-pattern KL over the full training budget, two designs", size=15, fill="#191919",
             weight=600)
    svg.text(64, 48, "Same seed, data and learning rate. Legend values: size as a share of the original query and "
             "key weights, then the final held-out KL.", size=12)
    legend(svg, 64, 72, [(s["color"], r["label"], f'{100 * r["param_budget"]:.0f}% of original size, '
                          f'{fmt(r["evals"][-1]["kl_attn_pattern"])}') for s, r in zip(held, runs)], 800)
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def inside(group: str = "cost_full", name: str = "full_budget_inside") -> Path | None:
    """What the key neurons were doing at each eval of the full-budget runs: how many fire per token,
    how often the busiest one fires (against the cap), and how many never fire. One panel each."""
    runs = [r for r in load(group) if len([e for e in r["evals"] if e["train_tokens"] > 0]) > 2]
    if len(runs) < 2:
        return None
    toy = "toy: " if any(is_toy(r) for r in runs) else ""
    svg = Svg(920, 372, "What the key neurons were doing during the two full-budget runs")
    cool = (1 - COOLDOWN) * runs[0]["args"]["tokens"] / 1e6
    a = runs[0]["args"]
    cap = 100 * (a["rate_cap"] if a.get("rate_cap_k") is None else a["rate_cap_k"])  # the key neurons' cap
    panels = [("k_neurons_active_per_token", 1, "Key neurons firing per token", None),
              ("k_firing_rate_max", 100, "Busiest key neuron (% of tokens)", {"value": cap, "label": f"cap {cap:.0f}%", "below": True}),
              ("k_dead_fraction", 100, "Key neurons that never fire (%)", None)]
    for i, (key, mult, title, ref) in enumerate(panels):
        series = [{"label": r["label"], "color": SERIES[r["slot"] % len(SERIES)],
                   "points": [(e["train_tokens"] / 1e6, mult * e[key]) for e in r["evals"] if e["train_tokens"] > 0]}
                  for r in runs]
        line_panel(svg, 56 + i * 296, 112, 236, 190, series, "training tokens (millions)", title,
                   refs=[ref] if ref else None,
                   vrefs=[{"value": cool, "label": "learning rate starts to fall" if i == 0 else ""}])
    svg.text(56, 28, toy + "What the key neurons were doing, checked on held-out text every 10M tokens", size=15,
             fill="#191919", weight=600)
    svg.text(56, 48, "A healthy run keeps a steady number firing, keeps its busiest neuron near the cap and loses none.",
             size=12)
    legend(svg, 56, 72, [(SERIES[r["slot"] % len(SERIES)], r["label"], "") for r in runs], 800)
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def collapse(name: str | None = None) -> Path | None:
    """Effective rank of the cheap reader's shared projection P, one line per head, at a few named points
    (the start and end of a run, or the checkpoints kept during one). One figure per entry of
    `reader_health` in runs.json, from analysis/reader_health.py. Returns the last one written."""
    manifest = json.loads((ROOT / "analysis" / "runs.json").read_text())
    entries = [e for e in manifest.get("reader_health", []) if (ROOT / e["path"]).exists()]
    loaded = [(e, json.loads((ROOT / e["path"]).read_text())) for e in entries]
    loaded = [(e, res) for e, res in loaded if all(st["ckpt"] in res for st in e["stages"])]
    if not loaded:
        return None
    # one y range for every figure of this kind, so that they can be compared
    every = [v for e, res in loaded for st in e["stages"] for sd in "qk" for v in res[st["ckpt"]]["params"][sd]["P"]["eff_rank"]]
    made = None
    for entry, res in loaded:
        stages, labels = entry["stages"], [st["label"] for st in entry["stages"]]
        svg = Svg(920, 372, "How many directions the shared projection of each head uses")
        for i, (side, word, color) in enumerate((("k", "Key", "#f2a600"), ("q", "Query", SERIES[0]))):
            per_stage = [res[st["ckpt"]]["params"][side]["P"]["eff_rank"] for st in stages]
            series = [{"label": f"head {h}", "color": color, "points": [(j, per_stage[j][h]) for j in range(len(stages))]}
                      for h in range(len(per_stage[0]))]
            line_panel(svg, 72 + i * 440, 104, 336, 220, series, "", f"{word} side: directions in use (log scale)", ylog=True,
                       refs=[], xfmt=lambda v: labels[int(v)] if abs(v - round(v)) < 1e-9 and 0 <= int(v) < len(labels) else "",
                       yrange=(min(every), max(every)))
        svg.text(64, 28, f"The shared projection of the {entry['design']} design, one line per head", size=15,
                 fill="#191919", weight=600)
        svg.text(64, 48, "Effective rank: how many directions carry the projection's weight. Points: "
                 + ", ".join(labels) + ".", size=12)
        OUT.mkdir(parents=True, exist_ok=True)
        made = OUT / f"{name or entry.get('figure', 'projection_collapse')}.svg"
        svg.save(made)
    return made


def caps(group: str = "reproduction", name: str = "cap_rows") -> Path | None:
    """Final KLs at each firing-rate cap, this repo beside the post. The axis is logarithmic, so two
    parallel lines mean the tighter cap costs the same percentage in both, whatever the gap between them."""
    done = [r for r in load(group) if r["evals"][-1]["train_tokens"] >= 0.99 * r["args"]["tokens"]]
    by_cap: dict[float, dict] = {}
    for r in done:
        by_cap.setdefault(round(r["args"]["rate_cap"], 4), r)     # the first listed run at each cap
    rows = [c for c in sorted(POST_ROWS, reverse=True) if c in by_cap]
    if len(rows) < 2:
        return None
    labels = [f"{100 * c:g}% cap" for c in rows]
    toy = "toy: " if any(is_toy(by_cap[c]) for c in rows) else ""
    svg = Svg(920, 372, "Fidelity at each firing-rate cap, this repo and the post")
    for i, (key, title) in enumerate((("kl_attn_pattern", "Attention-pattern KL (nats, log scale)"),
                                      ("kl_next_token", "Next-token KL (nats, log scale)"))):
        series = [{"label": "the post", "color": "#666666", "dash": "6 4",
                   "points": [(j, POST_ROWS[c][key]) for j, c in enumerate(rows)]},
                  {"label": "this repo", "color": SERIES[0],
                   "points": [(j, by_cap[c]["evals"][-1][key]) for j, c in enumerate(rows)]}]
        digits = 3 if key == "kl_attn_pattern" else 4               # as the post prints them
        line_panel(svg, 72 + i * 440, 110, 336, 210, series, "", title, ylog=True, refs=[], xpad=0.35,
                   point_labels=lambda v, d=digits: f"{v:.{d}f}", xticks=list(range(len(rows))),
                   xfmt=lambda v: labels[int(v)])
    svg.text(64, 28, "A tighter cap costs the same here as in the post", size=15, fill="#191919", weight=600)
    svg.text(64, 48, "Final numbers after 100M token-steps. Parallel lines on a log scale mean the same percentage change.",
             size=12)
    legend(svg, 64, 72, [(SERIES[0], toy + "this repo (seed 0, held-out text)", ""), ("#666666", "the post (dashed, its own text)", "")], 800)
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


def firing(group: str = "cost", name: str = "firing_count") -> Path | None:
    """Fidelity against how many neurons fire per token, for runs of one budget. Runs that share a reader are
    joined by a line, whether they differ in neuron count or in firing cap. Both axes are logarithmic."""
    import re
    runs = [r for r in load(group) if r["param_budget"] and not r.get("repeat_of")
            and r["evals"][-1]["train_tokens"] >= 0.99 * r["args"]["tokens"]]
    if not runs:
        return None
    act = lambda r: (r["evals"][-1]["q_neurons_active_per_token"] + r["evals"][-1]["k_neurons_active_per_token"]) / 2  # noqa: E731
    same = [r for r in runs if r["args"]["lr"] == runs[0]["args"]["lr"]
            and r["evals"][-1]["train_tokens"] == runs[0]["evals"][-1]["train_tokens"]]
    fams = []
    for label, color, pattern in (("full reader", SERIES[0], r"^(baseline|n\d+)$"),
                                  ("frozen rank-64 reader", SERIES[1], r"^(n\d+_)?r64_frozenP$"),
                                  ("frozen rank-32 reader", SERIES[2], r"^(n\d+_)?r32_frozenP$")):
        members = sorted((r for r in same if re.match(pattern, r["args"].get("variant") or "")), key=act)
        if len(members) > 1:
            fams.append((label, color, members))
    if len(fams) < 2:
        return None
    in_fam = {id(r) for _, _, members in fams for r in members}
    others = [r for r in same if id(r) not in in_fam]
    what = lambda r: f'{r["args"].get("neurons_per_head") or 256} neurons, {100 * r["args"]["rate_cap"]:g}% cap'  # noqa: E731
    toy = "toy: " if any(is_toy(r) for r in same) else ""
    svg = Svg(920, 472, "Fidelity against how many neurons fire per token")
    for key, title, x0 in (("kl_attn_pattern", "Attention-pattern KL (nats, log scale)", 64),
                           ("kl_next_token", "Next-token KL (nats, log scale)", 524)):
        pts = [{"x": act(r), "y": r["evals"][-1][key], "color": color,
                "label": what(r) if fi == 0 else ""}
               for fi, (_, color, members) in enumerate(fams) for i, r in enumerate(members)]
        pts += [{"x": act(r), "y": r["evals"][-1][key], "color": MUTED, "label": ""} for r in others]
        scatter_panel(svg, x0, 134, 372, 270, pts, "neurons firing per token, log scale", title, ylog=True, xlog=True,
                      paths=[{"color": color, "points": [(act(r), r["evals"][-1][key]) for r in members]}
                             for _, color, members in fams])
    svg.text(64, 28, toy + "Fidelity is mostly a matter of how many neurons fire", size=15, fill="#191919", weight=600)
    svg.text(64, 48, "Each point is one design after the same short budget. Runs that share a reader are joined, whether "
             "they differ in neuron count or firing cap.", size=12)
    def sizes(members) -> str:
        lo, hi = (f'{100 * f(r["param_budget"] for r in members):.0f}%' for f in (min, max))
        return lo if lo == hi else f"{lo} to {hi}"

    legend(svg, 64, 72, [(color, f"{label} ({sizes(members)} of native size)", "") for label, color, members in fams]
           + ([(MUTED, "other designs", "")] if others else []), 820)
    OUT.mkdir(parents=True, exist_ok=True)
    svg.save(OUT / f"{name}.svg")
    return OUT / f"{name}.svg"


FIGURES = {"fidelity": fidelity, "scale": scale, "caps": caps, "firing": firing, "pairs": pairs, "stability": stability, "twins": twins,
           "frontier": frontier, "fullbudget": fullbudget, "inside": inside, "collapse": collapse}

if __name__ == "__main__":
    for fig in (sys.argv[1:] or list(FIGURES)):
        made = FIGURES[fig]()
        print(f"{fig}: {made.relative_to(ROOT) if made else 'no runs yet, skipped'}")
