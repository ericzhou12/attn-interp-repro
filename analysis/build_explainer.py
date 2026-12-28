"""Write docs/explainer/data.js from explorer.json and the runs in analysis/runs.json.

    python analysis/build_explainer.py

Needs no model. Safe to call at any time: missing runs are left out and the page says what is
missing. explorer.json is not kept in git; without it the ledger data already in data.js is kept.
See docs/explainer/SCHEMA.md.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from trainlog import COOLDOWN, train_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "explainer"
# Qwen3-1.7B layer 12, 100M tokens, from the post's comparison table
POST = [
    {"label": "Post, 7% cap", "rate_cap": 0.07, "kl_next_token": 0.0062, "kl_attn_pattern": 0.200,
     "stability_q": 0.211, "stability_k": 0.171},
    {"label": "Post, 5% cap", "rate_cap": 0.05, "kl_next_token": 0.0074, "kl_attn_pattern": 0.237,
     "stability_q": 0.186, "stability_k": 0.170},
]
EVAL_KEYS = ["train_tokens", "kl_attn_pattern", "kl_next_token", "attn_output_nmse", "q_neurons_active_per_token",
             "k_neurons_active_per_token", "q_firing_rate_max", "k_firing_rate_max", "q_dead_fraction",
             "k_dead_fraction"]
ARG_KEYS = ["model", "layer", "rate_cap", "seed", "tokens", "lr", "batch", "seq_len", "neurons_per_head", "enc_rank",
            "variant", "pin", "act", "opt", "w_out", "out_bias"]


def run_record(entry: dict) -> dict | None:
    path = ROOT / entry["path"] / "results.json"
    if not path.exists():
        return None
    res = json.loads(path.read_text())
    args = res["args"]
    rec = {"label": entry["label"], "path": entry["path"], "note": entry.get("note", ""),
           "repeat_of": entry.get("repeat_of"),   # label of the design this run repeats with another seed
           "stopped": entry.get("stopped"),       # why a run ended short of its token budget, if it did
           "control": bool(entry.get("control")),  # a run made to test a reading, not a design on offer
           "family": entry.get("family"),          # which group of the "closer" section's screens a run belongs to
           "toy": Path(args["model"]).expanduser().exists(), "param_budget": res.get("param_budget"),
           "args": {k: args[k] for k in ARG_KEYS if k in args},
           "evals": [{k: e[k] for k in EVAL_KEYS if k in e} for e in res["evals"]]}
    if "param_counts" in res:  # group the stored parameters by what they do, as a share of native Q+K
        native, parts = res["native_qk_params"], {"read": 0, "mix": 0, "write": 0, "other": 0}
        for name, count in res["param_counts"].items():
            kind = {"W": "read", "P": "read", "U": "mix", "D": "write"}.get(name.split(".")[-1], "other")
            if "." in name:
                parts[kind] += count
        rec["parts"] = {k: v / native for k, v in parts.items()}
        rec["trainable"] = res["trainable_params"] / native
    if "cache" in res:
        rec["cache"] = {"unique_tokens": res["cache"]["unique_tokens"], "epochs": res["cache"]["epochs"]}
    log = ROOT / entry["log"] if entry.get("log") else None
    if log and log.exists():   # losses on the training batches, averaged over 5M-token windows
        rec["train"] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}
                        for row in train_curve(log)]
        rec["cooldown_from"] = (1 - COOLDOWN) * args["tokens"]   # where the learning rate starts to fall
    return rec


def load_explorer(data_js: Path) -> dict | None:
    """explorer.json if it is there (it is not kept in git), otherwise the copy already in data.js."""
    path = SITE / "explorer.json"
    if path.exists():
        return json.loads(path.read_text())
    if data_js.exists():
        text = data_js.read_text()
        return json.loads(text[text.index("=") + 1:].rstrip().rstrip(";")).get("explorer")
    return None


def load_tour(explorer: dict | None) -> dict | None:
    """Hand-picked ledger examples from analysis/tour.json. They point at token positions, so they
    are kept only while the page still shows the run they were picked on and the tokens still match."""
    path = ROOT / "analysis" / "tour.json"
    if not explorer or not path.exists():
        return None
    tour = json.loads(path.read_text())
    meta = explorer["meta"]
    if tour["run"] != meta["run"] or tour["train_tokens"] != meta["train_tokens"]:
        print(f"tour.json was written for {tour['run']} at {tour['train_tokens']} tokens; the page shows "
              f"{meta['run']} at {meta['train_tokens']}, so the examples are left out")
        return None
    stops = []
    for stop in tour["stops"]:
        ok = stop["passage"] < len(explorer["passages"])
        if ok:
            psg = explorer["passages"][stop["passage"]]
            block = next((h for h in psg["heads"] if h["head"] == stop["head"]), None)
            row = next((r for r in block["rows"] if r["i"] == stop["i"]), None) if block else None
            ok = (row is not None and any(d["j"] == stop["j"] for d in row.get("detail", []))
                  and psg["tokens"][stop["i"]] == stop["query_tok"] and psg["tokens"][stop["j"]] == stop["key_tok"])
        if ok:
            stops.append({k: stop[k] for k in ("title", "note", "passage", "head", "i", "j")})
        else:
            print(f"tour stop left out, it no longer matches the data: {stop['title']}")
    return {"caveat": tour["caveat"], "stops": stops} if stops else None


def closer(manifest: dict) -> dict:
    """What the "closer" section needs besides run records: per-neuron firing rates of the two full runs
    (analysis/firing_rates.py), the trimmed checkpoint's evaluation, the seen-against-unseen checks
    (analysis/seen_vs_unseen.py) and the pair metrics (analysis/pair_metrics.py). ``best`` holds the same
    measurements for the best full run's checkpoint with every neuron trimmed to the cap. Whatever is missing is left out."""
    res = {"firing": [], "trimmed": None, "seen": [], "pairs": [], "cards": [], "best": None, "fresh": None}
    cs = manifest.get("kl_cards")                                 # written by analysis/explorer_stats.py
    if cs and (ROOT / cs["path"]).exists():
        res["cards"] = [{"run": r["run"], "cards": r["cards"], "corpus_tokens": r["corpus_tokens"],
                         "top_token_share_median": r["top_token_share"]["median"],
                         "one_word_share": r["top_token_share"]["above_half"],
                         "top40_pair_share": r["top40_pair_share_median"]}
                        for r in json.loads((ROOT / cs["path"]).read_text())["runs"]]
    pm = manifest.get("kl_pairs")                                 # written by analysis/pair_metrics.py
    if pm and (ROOT / pm["path"]).exists():
        doc = json.loads((ROOT / pm["path"]).read_text())
        for ckpt, c in doc["checkpoints"].items():
            res["pairs"].append({"run": str(Path(ckpt).parent), "strong_links": c["strong_links"],
                                 "cancellation": c["cancellation"]["median"],
                                 "pairs_for_80pct": c["pairs_for_80pct"]["per_link"]["median"],
                                 "active_query": c["active_query_neurons_at_t"]["median"],
                                 "active_key": c["active_key_neurons_at_s"]["median"]})
    fr = manifest.get("kl_firing")
    if fr and (ROOT / fr["path"]).exists():
        for run in json.loads((ROOT / fr["path"]).read_text()):
            if run["run"] not in fr["labels"]:
                continue
            side = lambda s: {"firing": s["neurons_firing_per_token"], "median": s["rate_median"], "max": s["rate_max"],
                              "over_cap": s["share_over_cap"], "counts": s["histogram"]["counts"],
                              "batch_sd": s.get("batch_noise", {}).get("as_saved", {}).get("sd_median"),
                              "batch_sd_restandardised": s.get("batch_noise", {}).get("restandardised", {}).get("sd_median")}
            res["firing"].append({"label": fr["labels"][run["run"]], "run": run["run"], "rate_cap": run["rate_cap"],
                                  "sequences": run["sequences"], "unseen": run["unseen"],
                                  "bin_width_of_cap": run["qn"]["histogram"]["bin_width_of_cap"],
                                  "query": side(run["qn"]), "key": side(run["kn"])})
        res["firing"].sort(key=lambda r: list(fr["labels"]).index(r["run"]))
    tr = manifest.get("kl_trimmed")
    if tr and (ROOT / tr["path"]).exists():
        ev = json.loads((ROOT / tr["path"]).read_text())
        res["trimmed"] = {"label": tr["label"], "run": ev["run"], **{k: ev["unseen"][k] for k in ("kl_attn_pattern", "kl_next_token")}}
    for entry in manifest.get("kl_seen", []):
        if (ROOT / entry["path"]).exists():
            ev = json.loads((ROOT / entry["path"]).read_text())
            keys = ("kl_attn_pattern", "kl_next_token")
            res["seen"].append({"label": entry["label"], "run": ev["run"], "sequences_per_group": ev["sequences_per_group"],
                                "unseen": {k: ev["unseen"][k] for k in keys}, "seen": [{k: g[k] for k in keys} for g in ev["seen"]]})
    bt = manifest.get("kl_best")                                  # the best full run, read with the cap enforced
    if bt and (ROOT / bt["trimmed"]).exists():
        ev, keys = json.loads((ROOT / bt["trimmed"]).read_text()), ("kl_attn_pattern", "kl_next_token")
        best = {"label": bt["label"], "run": bt["run"], "sequences_per_group": ev["sequences_per_group"],
                "unseen": {k: ev["unseen"][k] for k in keys}, "seen": [{k: g[k] for k in keys} for g in ev["seen"]]}
        if (ROOT / bt.get("pairs", "-")).exists():                # pair metrics of the trimmed checkpoint
            for ckpt, c in json.loads((ROOT / bt["pairs"]).read_text())["checkpoints"].items():
                if str(Path(ckpt).parent) == bt["run"]:
                    best["pairs"] = {"strong_links": c["strong_links"], "cancellation": c["cancellation"]["median"],
                                     "pairs_for_80pct": c["pairs_for_80pct"]["per_link"]["median"]}
        if (ROOT / bt.get("firing", "-")).exists():               # rates as trained, and after the trim on other text
            for run in json.loads((ROOT / bt["firing"]).read_text()):
                if run["run"] == bt["run"]:
                    side = lambda s: {"firing": s["neurons_firing_per_token"], "median": s["rate_median"], "max": s["rate_max"],
                                      "over_cap": s["share_over_cap"],
                                      "trimmed_firing": s["trimmed_on_other_sequences"]["neurons_firing_per_token"],
                                      "trimmed_max": s["trimmed_on_other_sequences"]["rate_max"]}
                    best["firing"] = {"sequences": run["sequences"], "query": side(run["qn"]), "key": side(run["kn"])}
        if (ROOT / bt.get("cards", "-")).exists():                # analysis/explorer_stats.py on the trimmed checkpoint
            for r in json.loads((ROOT / bt["cards"]).read_text())["runs"]:
                if r["run"] == bt["run"]:
                    best["cards"] = {"cards": r["cards"], "top_token_share_median": r["top_token_share"]["median"],
                                     "one_word_share": r["top_token_share"]["above_half"],
                                     "top40_pair_share": r["top40_pair_share_median"]}
        if (ROOT / bt.get("lateral", "-")).exists():              # analysis/lateral_matrix.py: what the second pass does
            lm = json.loads((ROOT / bt["lateral"]).read_text())
            best["lateral"] = {side: {"share_negative": lm[side]["matrix"]["share_negative"],
                                      "read_correlation": lm[side]["matrix"]["by_similarity"]["read"]["correlation"],
                                      "first_guess_firing": lm[side]["text"]["first_guess_firing_per_token"],
                                      "final_firing": lm[side]["text"]["final_firing_per_token"],
                                      "silenced": lm[side]["text"]["share_of_first_guess_silenced"],
                                      "new": lm[side]["text"]["share_of_final_firing_new"],
                                      "new_activation": lm[side]["text"].get("share_of_final_activation_new"),
                                      "under_threshold": (lm[side]["text"].get("recruited_under_threshold") or {}).get("median"),
                                      "senders_for_half": lm[side]["text"]["senders_for_half_median"],
                                      # against the neuron's own read at the final threshold
                                      "own_read_firing": lm[side]["text"].get("own_read_firing_per_token"),
                                      "held_back": lm[side]["text"].get("share_of_own_read_held_back"),
                                      "pushed_up": lm[side]["text"].get("share_of_final_firing_pushed_up")}
                               for side in ("query", "key")}
        if (ROOT / bt.get("ablation", "-")).exists():             # analysis/lateral_ablation.py: parts switched off
            ab = json.loads((ROOT / bt["ablation"]).read_text())
            best["ablation"] = {"heldout_docs": ab["heldout_docs"],
                                "variants": [{"variant": v["variant"], "kl_attn_pattern": v["kl_attn_pattern"],
                                              "firing": (v["q_firing_per_token"] + v["k_firing_per_token"]) / 2}
                                             for v in ab["variants"]]}
        if (ROOT / bt.get("control", "-")).exists():              # the matched control, also trimmed to the cap
            cv = json.loads((ROOT / bt["control"]).read_text())
            best["control"] = {"run": cv["run"], "unseen": {k: cv["unseen"][k] for k in keys},
                               "seen": [{k: g[k] for k in keys} for g in cv["seen"]]}
        res["best"] = best
    res["fresh"] = fresh_text(manifest.get("kl_fresh"))
    return res


def fresh_text(entry: dict | None) -> dict | None:
    """Each full run on three kinds of text (analysis/seen_vs_unseen.py --row-range on a cache twice the size of
    the one the runs trained on): the held-out documents, cached sequences the run never read, and cached
    sequences it trained on. ``reference`` is a run that read both halves equally often, so its ratio between
    the halves is the difference between the two samples of text; dividing it out, group by group, leaves how
    much lower a run scores on text it trained on (``memorised``). None when the files are not there."""
    if not entry:
        return None
    keys = ("kl_attn_pattern", "kl_next_token")
    load = lambda run, name: (json.loads((ROOT / run / name).read_text()) if (ROOT / run / name).exists() else None)
    mean = lambda groups, k: sum(g[k] for g in groups) / len(groups)

    def ratio(a, b, k):  # mean over groups of a/b on the same rows, and its standard error
        r = [x[k] / y[k] for x, y in zip(a, b)]
        m = sum(r) / len(r)
        return m, (sum((v - m) ** 2 for v in r) / (len(r) - 1) / len(r)) ** 0.5

    ref = entry["reference"]
    ref_new, ref_old = load(ref["run"], "rows_new_half.json"), load(ref["run"], "rows_old_half.json")
    if not (ref_new and ref_old):
        return None
    res = {"runs": [], "sequences": len(ref_new["groups"]) * ref_new["sequences_per_group"],
           "heldout_docs": ref_new["sequences_per_group"]}
    for e in entry["runs"]:
        new, old = load(e["run"], "rows_new_half.json"), load(e["run"], "rows_old_half.json")
        if not (new and old):
            continue
        rec = {"label": e["label"], "run": e["run"], "held_out": {k: new["unseen"][k] for k in keys},
               "never_read": {k: mean(new["groups"], k) for k in keys},
               "trained_on": {k: mean(old["groups"], k) for k in keys}, "memorised": {}, "memorised_se": {}}
        for k in keys:
            (mn, sn), (mo, so) = ratio(new["groups"], ref_new["groups"], k), ratio(old["groups"], ref_old["groups"], k)
            rec["memorised"][k] = 1 - mo / mn
            rec["memorised_se"][k] = (mo / mn) * ((sn / mn) ** 2 + (so / mo) ** 2) ** 0.5
        for part in ("first", "later"):                           # the never-read rows split by place in the document
            ev = load(e["run"], f"rows_new_half_{part}.json")
            if ev:
                rec[f"never_read_{part}"] = {k: mean(ev["groups"], k) for k in keys}
        fr = load(e["run"], "rows_fresh.json")
        if fr:
            rec["fresh"] = {k: mean(fr["groups"], k) for k in keys}
        res["runs"].append(rec)
    both = {"label": ref["label"], "run": ref["run"], "held_out": {k: ref_new["unseen"][k] for k in keys},
            "second_half": {k: mean(ref_new["groups"], k) for k in keys},
            "first_half": {k: mean(ref_old["groups"], k) for k in keys}}
    fr = load(ref["run"], "rows_fresh.json")
    if fr:
        both["fresh"] = {k: mean(fr["groups"], k) for k in keys}
        same = next((r for r in res["runs"] if r["run"] == entry["runs"][-1]["run"]), None)
        other = load(entry["runs"][-1]["run"], "rows_fresh.json")
        if same and other:                                        # the same design on the smaller cache, same fresh rows
            both["fresh_change"], both["fresh_change_se"] = {}, {}
            for k in keys:
                m, se = ratio(fr["groups"], other["groups"], k)
                both["fresh_change"][k], both["fresh_change_se"][k] = m - 1, se
            both["held_out_change"] = {k: both["held_out"][k] / same["held_out"][k] - 1 for k in keys}
    res["both_halves"] = both
    return res


def main() -> None:
    manifest = json.loads((ROOT / "analysis" / "runs.json").read_text())
    runs = {}
    for group in ("reproduction", "cost", "cost_full", "kl_full", "kl_screens"):
        runs[group] = [r for r in (run_record(e) for e in manifest.get(group, [])) if r]
    stability = []
    for entry in manifest.get("stability", []):
        path = ROOT / entry["path"]
        if path.exists():
            stability.append({"label": entry["label"], **json.loads(path.read_text())})
    out = SITE / "data.js"
    controls = sorted((ROOT / "runs").glob("controls_L*.json"))  # written by analysis/controls.py
    data = {"built": date.today().isoformat(), "post": POST, "runs": runs, "stability": stability,
            "controls": json.loads(controls[0].read_text()) if controls else None,
            "explorer": load_explorer(out)}
    data["tour"] = load_tour(data["explorer"])
    ph = manifest.get("posthoc")                                  # written by analysis/compress_posthoc.py
    if ph and (ROOT / ph["path"]).exists():
        res = json.loads((ROOT / ph["path"]).read_text())
        data["posthoc"] = {"label": ph["label"], "run": res["run"], "rows": res["rows"], "spectrum": res.get("spectrum")}
    so = manifest.get("stability_origin")                         # written by analysis/stability_origin.py
    if so and (ROOT / so["path"]).exists():
        res = json.loads((ROOT / so["path"]).read_text())
        data["stability_origin"] = {"label": so["label"], "r_min": res["r_min"],
                                    **{side: {k: res[side][k] for k in ("neurons", "stay", "table", "inherited", "wrong_head",
                                                                       "trained_vs_other_start")} for side in ("query", "key")}}
    data["reader_health"] = []                                    # written by analysis/reader_health.py
    for rh in manifest.get("reader_health", []):
        if not (ROOT / rh["path"]).exists():
            continue
        res = json.loads((ROOT / rh["path"]).read_text())
        stages = [{"label": st["label"],
                   **{side: {"p_eff_rank": [round(v, 2) for v in res[st["ckpt"]]["params"][side[0]]["P"]["eff_rank"]],
                             "dead_per_head": res[st["ckpt"]]["acts"][side[0]]["dead_per_head"]} for side in ("query", "key")}}
                  for st in rh["stages"] if st["ckpt"] in res]
        if len(stages) == len(rh["stages"]):   # a set that is only half computed is left out
            data["reader_health"].append({"design": rh["design"], "title": rh["title"], "caption": rh["caption"],
                                          "stages": stages})
    data["closer"] = closer(manifest)
    out.write_text("window.QKN = " + json.dumps(data, separators=(",", ":")) + ";\n")
    n = {g: len(v) for g, v in runs.items()}
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB): runs {n}, "
          f"stability {len(stability)}, explorer {'yes' if data['explorer'] else 'missing'}")


if __name__ == "__main__":
    main()
