# Explainer data

`docs/explainer/index.html` reads one global, `window.QKN`, from `data.js`. Two scripts fill it:

- `analysis/export_explorer.py` (needs the model and a checkpoint) writes `explorer.json`.
- `analysis/build_explainer.py` (no model) merges `explorer.json` with the runs listed in
  `analysis/runs.json` and writes `data.js`.

All numbers are plain JSON numbers, rounded to 4 significant figures to keep the file small.

## explorer.json

```
{
  "meta": {
    "model": "Qwen/Qwen3-1.7B", "layer": 12, "run": "runs/...", "toy": false,
    "train_tokens": 100000000, "rate_cap": 0.07, "seed": 0,
    "q_heads": 16, "k_heads": 8, "neurons": 256, "head_dim": 128,
    "kl_attn_pattern": 0.21, "kl_next_token": 0.007,      // held-out, from the run's last eval
    "corpus_tokens": 1000000,                             // tokens scanned for the neuron examples
    "date": "2026-12-27"
  },

  "heads": [                      // every query head, in order
    { "head": 0, "k_head": 0,
      "kl": 0.18,                 // attention-pattern KL of this head on the held-out docs
      "first_token_mass": 0.62,   // mean native attention this head puts on position 0
      "q_active": 14.2,           // mean query neurons firing per token in this head
      "k_active": 11.0,           // same for its key head
      "pairs_for_90": 6,          // median number of pairs needed for 90% of the positive credit
                                  //   of a score, over the cells sampled for "pair_share"
      "same_index_share": 0.71    // median share of the positive credit on pairs (a, a)
    }
  ],

  "passages": [
    { "id": "p0",
      "tokens": ["The", " White", " Rabbit"],            // decoded token strings, in order
      "heads": [                                         // only the heads chosen for the explorer
        { "head": 3,
          "rows": [                                      // one per query position i >= 1
            { "i": 17,
              "keys": [[12, 0.63, 0.61], [3, 0.11, 0.14]],   // [j, p_neuron, p_native], top 5 by
                                                             //   max(p_neuron, p_native), sorted
              "detail": [                                // for the top 2 keys by p_neuron
                { "j": 12,
                  "score": 7.42,                         // neuron model's pre-softmax score
                  "score_native": 7.60,
                  "pairs": [[117, 45, 4.01], [117, 9, 1.20], [30, 45, -0.52]],
                                                         // [q_neuron, k_neuron, credit], top 8 by
                                                         //   |credit|; credits of ALL pairs sum
                                                         //   to "score"
                  "n_pairs": 154,                        // active query x active key neurons
                  "drop": [[117, 0.09], [30, 0.66]]      // [q_neuron, p_neuron of key j after
                }                                        //   that query neuron is zeroed at i and
              ]                                          //   the row is recomputed], for the query
            }                                            //   neurons of the top 3 pairs
          ]
        }
      ]
    }
  ],

  "neurons": {                    // every neuron in the top 3 "pairs" of a detail, or in its "drop"
    "q:3:117": {                  // side : head : index   (key neurons use the KEY head index)
      "rate": 0.041,              // firing rate on the scanned corpus
      "top": [                    // 5 strongest activations, each from a different sequence
        { "tokens": [" was", " already", " late", ")"],  // up to 8 tokens before, the token, 2 after
          "at": 3,                                       // index of the firing token in "tokens"
          "act": 5.31 }
      ],
      "top_tokens": [[")", 0.44], ["]", 0.21]]           // most common firing tokens among the top
    }                                                    //   200 activations, with their share
  },

  "rates": {                      // per-neuron firing rates on the scanned corpus
    "q": [[0.03, 0.05]],          // [head][neuron]
    "k": [[0.04, 0.02]]
  },

  "pair_share": {                 // how concentrated scores are: over sampled cells (query i, its
    "k": [1, 2, 3, 5, 8, 12, 20, 40],     // most-attended key j other than position 0), the share of
    "median": [0.31, 0.45],               // the positive credit carried by the top-k pairs.
    "p10": [0.12, 0.22],
    "p90": [0.55, 0.71],
    "cells": 20000,
    "first_token_share": 0.28,    // share of the sampled rows whose overall top key is position 0
    "same_index_median": 0.66     // median share of the positive credit on same-index pairs (a, a):
  },                              //   the init lines query neuron a up with key neuron a

  "wiring": {                     // the average ledger of each explorer head; key = query head number
    "3": {
      "scale": 0.52,              // s, the largest entry of the matrix M (see "The wiring matrix")
      "data": "AAEAAg...",        // base64 of n*n bytes, row-major: row = query neuron, column = key
                                  //   neuron, byte = round(255 * sqrt(M / s)), so M = s * (byte/255)^2
      "n": 256,                   // neurons per head
      "row_sum_top": [0, 17, -1], // per query neuron, the key neuron it gives the most credit to
                                  //   (-1 if its whole row is zero)
      "diag_share": 0.41,         // share of the total of M on the diagonal; null if M is all zero
      "cells": 8000               // cells averaged
    }
  },

  "labels": {                     // up to 3 most common firing tokens per neuron, most common first:
                                  //   the first entries of a card's "top_tokens", without the shares
    "q": { "3": [[")", "]"], []] },       // query head -> one list per neuron, for the explorer heads
    "k": { "1": [[" the"], [" of"]] }     // key head -> the same, for the explorer heads' key heads
  }                               // [] = the neuron never fired on the scanned corpus
}
```

### How a credit is defined

For query head `h` at position `i` and its key head at position `j`, the model's score is

    score(i, j) = scaling * < rope_i(norm_q(q_i)), rope_j(norm_k(k_j)) >

with `q_i = sum_a z_a(i) d_a` and `k_j = sum_b z'_b(j) d'_b`. The per-head norm divides by a
scalar that depends on the whole vector, and applies a fixed per-dimension weight; the rotary
embedding is linear. Holding the two norm scalars at their actual values, the score is exactly
bilinear in the activations, so

    credit(a, b) = scaling * z_a(i) * z'_b(j) * < rope_i(w_q * d_a), rope_j(w_k * d'_b) > / (rms_q(i) * rms_k(j))

and the credits of all active pairs sum to the score. The export checks that sum against the
score computed by `attn_forward` and fails if they disagree.

### The wiring matrix

For one query head, `M[a][b]` is the mean over sampled cells of `max(credit(a, b), 0)`. A cell is a
held-out query position `i >= 32` and its most-attended key `j` under the neuron model, not counting
position 0: most heads put their single largest weight on the first token, and that resting attention
would swamp the picture. `pair_share` and `same_index_share` pick `j` the same way. Negative credits
count as zero, so `M` shows what pushes attention up, not the whole score. The square root in `data`
keeps weak pairs visible, so byte values are not proportional to credit. `diag_share` and `row_sum_top`
come from the exact matrix. `diag_share` is a ratio of totals over many cells, unlike
`same_index_share`, which is a median over cells.

### Drop

`drop` does not hold the norm fixed: it zeroes one query neuron, recomputes the query vector,
its norm and the whole attention row, and reports the new attention on key `j`.

## Hand-picked examples (`tour`)

`analysis/tour.json` lists a few ledger entries worth opening first, each a (passage, head, looking
word `i`, earlier word `j`) with a title and a short note. `build_explainer.py` copies them into
`data.js` as `tour: { caveat, stops: [{title, note, passage, head, i, j}] }`, but only while the page
shows the run and token count they were picked on and the two tokens are still the ones named in the
file. After exporting from a different checkpoint the stops are dropped (the script says so) and need
to be picked again. `#example-2` in the page address opens the second stop.

The notes are a person's reading of each neuron's strongest firings. They are not measured labels.


## `stability_origin` (optional)

From `analysis/stability_origin.py`, listed in `analysis/runs.json` under `stability_origin`.
`{label, r_min, query: {...}, key: {...}}`. Each side keeps `neurons`, `stay` (a neuron against its own
start), `table` (the 2x2 of twin before x twin after: `counts`, `shares`, the two conditional rates),
`inherited` (`same_partner`, `remainder`, ...), `wrong_head` and `trained_vs_other_start` (controls).
The page draws one stacked bar per side from `inherited.same_partner`, `inherited.remainder`,
`table.counts.init_only` and `table.counts.neither`, which add up to `neurons`.

## `runs` (from `analysis/runs.json`)

`runs: {reproduction: [...], cost: [...], cost_full: [...], kl_full: [...], kl_screens: [...]}`. Each entry of
`analysis/runs.json` is `{label, path, note?, repeat_of?, log?, family?}` and becomes one record:
`{label, path, note, repeat_of, family, toy, param_budget, args, evals, parts?, trainable?, cache?, train?, cooldown_from?}`.

- `evals`: one row per held-out check (`train_tokens`, both KLs, neurons active per token, busiest
  neuron's firing rate, dead fraction, each for query and key). The last row is the run's result. A
  run whose last row is short of `args.tokens` is still training: the page lists it in tables and
  keeps it off the size-against-fidelity charts.
- `repeat_of`: the label of the design this run repeats with another seed (drawn as a ring).
- `cost`: short screens of different designs. `cost_full`: the full design first, then cheaper
  designs trained for the same full budget; the page compares the first two.
- `kl_full` and `kl_screens` feed the section "Can it get closer to the original?". `kl_full` holds the
  full-length runs it compares: `family` `plain` and `standardised` (both needed), and optionally
  `architecture` (the best changed design) and `control` (that design's matched control). `kl_screens` are short runs
  with `family` `caps` (the plain method at several firing caps, the line the others are judged
  against), `standardised` or `settings`. A screen that has not reached `args.tokens` is left off.
- `log` (in `runs.json`): the run's saved training log. When it is there, `train` holds the losses on
  the training batches averaged over 5M-token windows (`tokens` is the middle of the window, `n` the
  number of logged steps, then `attn_kl`, `out`, `rate_pen`), read by `analysis/trainlog.py`, and
  `cooldown_from` is the token count at which the learning rate starts to fall.

## `closer` (optional)

Extra measurements for the same section, read by `analysis/build_explainer.py` from the files named
under `kl_firing`, `kl_trimmed`, `kl_seen`, `kl_pairs`, `kl_cards`, `kl_best` and `kl_fresh` in `analysis/runs.json`. Whatever is missing is left out.

```
"closer": {
  "firing": [                       // one per full run, from analysis/firing_rates.py
    { "label": "plain method", "run": "runs/...", "rate_cap": 0.07,
      "sequences": 200, "unseen": false,      // false: the run trained on the counted text
      "bin_width_of_cap": 0.05,               // histogram bins are this share of the cap wide
      "query": { "firing": 13.0,              // neurons firing per token
                 "median": 0.051, "max": 0.066, "over_cap": 0.0,   // per-neuron firing rates
                 "counts": [0, 2, 14],        // neurons per bin; the last bin holds everything above
                 "batch_sd": 0.0088,          // how far one neuron's rate moves between batches
                 "batch_sd_restandardised": 0.0026 },   // the same with inputs standardised per batch
      "key": { } }
  ],
  "trimmed": { "label": "...", "run": "runs/...", "kl_attn_pattern": 0.196, "kl_next_token": 0.0068 },
                                    // held-out result with every neuron lowered to the cap
  "seen": [                         // from analysis/seen_vs_unseen.py
    { "label": "plain method", "run": "runs/...", "sequences_per_group": 24,
      "unseen": { "kl_attn_pattern": 0.253, "kl_next_token": 0.0088 },
      "seen": [ { "kl_attn_pattern": 0.237, "kl_next_token": 0.0069 } ] }   // one per training group
  ],
  "pairs": [                        // from analysis/pair_metrics.py, medians over the strong links
    { "run": "runs/...", "strong_links": 31563, "cancellation": 1.46, "pairs_for_80pct": 240,
      "active_query": 16, "active_key": 23 }
  ],
  "cards": [                        // from analysis/explorer_stats.py, one per run's explorer export
    { "run": "runs/...", "cards": 1229, "corpus_tokens": 1000448,
      "top_token_share_median": 0.07,   // median over cards: share of the 200 strongest firings on one token
      "one_word_share": 0.035,          // share of cards where that is above one half
      "top40_pair_share": 0.69 }        // median share of a score's positive credit on its 40 largest pairs
  ],
  "best": {                         // the `architecture` run of kl_full, measured with every neuron trimmed to the cap
    "label": "...", "run": "runs/...", "sequences_per_group": 24,
    "unseen": { "kl_attn_pattern": 0.157, "kl_next_token": 0.0055 },   // held-out text
    "seen": [ { "kl_attn_pattern": 0.145, "kl_next_token": 0.0039 } ], // one per training group
    "pairs": { "strong_links": 31563, "cancellation": 1.92, "pairs_for_80pct": 434 },
    "firing": { "sequences": 200,
                "query": { "firing": 18.2, "median": 0.071, "max": 0.086, "over_cap": 0.61,   // as trained
                           "trimmed_firing": 17.5, "trimmed_max": 0.083 },                    // after the trim, on other text
                "key": { } },
    "cards": { "cards": 1240, "top_token_share_median": 0.075, "one_word_share": 0.023, "top40_pair_share": 0.51 },
    "lateral": {                    // analysis/lateral_matrix.py: what the second pass does (two-pass designs only)
      "query": { "share_negative": 0.53,        // of the neuron-to-neuron amounts
                 "read_correlation": -0.64,     // of an amount with the similarity of the two neurons' readings
                 "first_guess_firing": 14.1,    // neurons per token in the first pass
                 "final_firing": 17.7,          // neurons per token that fire in the end
                 "silenced": 0.03, "new": 0.23, // of the first guess; of the final firing
                 "new_activation": 0.08,        // share of the final activation carried by the new firings
                 "under_threshold": 0.10,       // how far under the first guess's threshold such a neuron's first value was (median, in spreads)
                 "senders_for_half": 41,        // neurons that carry half of what a neuron receives
                 "own_read_firing": 21.2,       // neurons per token that would fire on their own read at the final threshold
                 "held_back": 0.19,             // of those: silent in the end, cancelled by other neurons
                 "pushed_up": 0.03 },           // of the final firing: fires only with the other neurons' push
      "key": { } },
    "ablation": {                   // analysis/lateral_ablation.py: the trained layer with parts of the second pass off
      "heldout_docs": 24,
      "variants": [ { "variant": "as trained", "kl_attn_pattern": 0.157, "firing": 17.8 } ] },   // also "no silencing", ...
    "control": {                    // the `control` run of kl_full, trimmed to the cap the same way (optional)
      "run": "runs/...", "unseen": { "kl_attn_pattern": 0.191, "kl_next_token": 0.0066 },
      "seen": [ { "kl_attn_pattern": 0.176, "kl_next_token": 0.0050 } ] }
  },
  "fresh": {                        // analysis/seen_vs_unseen.py --row-range / --fresh on a cache twice the size (or null)
    "sequences": 192, "heldout_docs": 24,     // sequences per kind of text; documents in the held-out set
    "runs": [                       // the full runs trained on the smaller cache, in the order of kl_fresh.runs
      { "label": "plain method", "run": "runs/...",
        "held_out":   { "kl_attn_pattern": 0.253, "kl_next_token": 0.0088 },   // the held-out documents
        "never_read": { "kl_attn_pattern": 0.250, "kl_next_token": 0.0082 },   // cached sequences the run never read
        "trained_on": { "kl_attn_pattern": 0.242, "kl_next_token": 0.0076 },   // cached sequences it trained on
        "memorised":  { "kl_attn_pattern": 0.017, "kl_next_token": 0.043 },    // how much lower on trained-on text,
        "memorised_se": { },                                                    // with the text difference divided out
        "never_read_first": { }, "never_read_later": { },   // never-read rows that open a document / that do not (optional)
        "fresh": { } }                                      // sequences from after the cache's end (optional)
    ],
    "both_halves": {                // the reference: the same design as the last run, trained on the whole larger cache
      "label": "...", "run": "runs/...",
      "held_out": { }, "first_half": { }, "second_half": { },   // it read both halves equally often
      "fresh": { },                                             // sequences neither run read
      "fresh_change": { "kl_attn_pattern": -0.006, "kl_next_token": 0.001 },   // against the last run, same fresh rows
      "fresh_change_se": { }, "held_out_change": { } }
  }
}
```
