# attn-interp-repro

A small-scale reproduction of the Qwen experiment in Goodfire's
[Neuron-Based Attention Might Just Work](https://www.goodfire.com/research/neuron-based-attention-might-just-work)
(Dec 23, 2026).

The post replaces an attention layer's query and key projections with sparse ReLU
neurons, so that every attention score becomes a sum over (query neuron, key neuron)
pairs. This repo reimplements the post's method comparison on **layer 12 of
Qwen3-1.7B**, which fits on one machine.

## What is implemented

| Piece | Where | From the post, or my choice |
|---|---|---|
| Per-head neurons: `z = ReLU(Wx + b)`, `out = sum_a z_a (g * D_a)`, unit-norm `D`, gain clamped to [0.8, 2.5], no decoder bias (`--out-bias` adds one), no linear skip | `qkn/neurons.py` | post |
| 256 neurons per 128-d head (16 query heads, 8 key heads) | `train.py` | post |
| Split-sign ICA init: FastICA per key head, each axis becomes a +/- pair of ReLU neurons, queries moved to the same basis | `init_split_sign_ica` | post |
| Biases set at the 93rd percentile of calibration pre-activations (7% firing) | `train.py` | post |
| Local loss: match the layer's attention pattern and attention block output, no logits | `train.py` | post (terms), mine (equal weights) |
| Rate cap `ReLU(rate_j - 0.07)^2` with a straight-through rate | `rate_cap_penalty` | post (form), mine (weight 100, sigmoid surrogate) |
| 100M training tokens, 24 held-out documents of 1,024 tokens | `train.py` defaults | post |
| Cheaper variants (optional): `--neurons-per-head N` (N < 256 keeps the N/2 highest-variance ICA axes), `--enc-rank R` (encoder factored as `U (P x)`, P initialised from the native projection, or its top-R principal subspace for R < 128), `--freeze-proj` (P not trained). Budget counts every stored parameter: 212.6% baseline, 125.1% at R=128, 106.3% at N=128. N = 256 m (m >= 2) stacks m complete split-sign ICA bases, each weighted 1/m, so init stays exact (150.2% at N=512, R=128) | `qkn/neurons.py`, `train.py` | mine |
| Metrics: next-token KL, attention-pattern KL, firing rates, two-seed stability (r > 0.7) | `qkn/metrics.py`, `stability.py` | post (definitions where given) |

Qwen3.5 (gated attention, hybrid layers) is also supported through `--model` and
`--layer`, though the post did not train neurons on it.

## Target numbers

From the post's comparison table, Qwen3-1.7B layer 12, 100M tokens:

| | KL next token | KL attention pattern | Two-seed stability (Q / K) |
|---|---|---|---|
| Post, 7% cap | 0.0062 | 0.200 | 21.1% / 17.1% |
| Post, 5% cap | 0.0074 | 0.237 | 18.6% / 17.0% |
| This repo, 7% cap, seed 0 | 0.0088 | 0.253 | 19.1% / 26.4% |
| This repo, 7% cap, seed 1 | 0.0089 | 0.253 | (the other half of the pair above) |
| This repo, 5% cap, seed 0 | 0.0105 | 0.297 | not run (needs a second 5% seed) |
| This repo, before any training | | | 47.2% / 40.6% |
| This repo, 7% cap, neuron inputs standardised (`--pin qk`), seed 0 | 0.0068 | 0.196 | not run |
| This repo, 7% cap, standardised + second pass + cap controller, cap enforced, seed 0 | 0.0055 | 0.157 | not run |

This repo's rows are AdamW, 16M cached tokens read 6.25 times. The last two rows are changed designs, not reproductions.
The first standardises every neuron's input before its threshold, which the post does for key neurons only (see K-pinning
under known differences). The second adds a second pass in which the neurons of a head adjust each other's input
(`--lateral`), a controller that holds each neuron at the cap (`--cap-mode control`) and twice the learning rate. A
matched run with only the learning rate doubled ends at 0.0066 / 0.191, so nearly all of the gain is the second pass
and controller. That design is 238% of the original query and key size against 213%, its neurons were trimmed to the cap after training
(`analysis/firing_rates.py --trim`), and each strong attention link rests on more neuron pairs than in the plain runs
(434 against 240). Both are measured on this repo's held-out text, so neither is a like-for-like comparison with the
post's rows. Training the same design on 32M cached tokens in place of 16M did not help (0.0053 / 0.157, and no change on a
larger sample of fresh text), so the repetition is not what limits it. That larger sample also shows that the 24 held-out
documents are harder than typical text: on 192 sequences it never read, the last row scores 0.0047 / 0.154. The order of
the rows is the same on both. Training it twice as long (200M token-steps) lowers both numbers by about 3% and 4%
(0.0051 / 0.152 held-out, 0.0046 / 0.149 on the fresh sequences), so length is a weak lever. A short fine-tune of the
finished layer on next-token KL itself, through the rest of the model (`finetune_e2e.py --train all`), made both numbers
about 5% worse with the cap enforced; no control was run, so the cause is open. The gains above are a
trade against how readable a score is (the pair counts just given), and whether the second design is better at equal
readability has not been measured. See "Lowering the KL" in `docs/REPORT.md`. A shorter write-up of all the results, written as a post, is `docs/POST.md`. The plain 7% rows are 42% and 27% above the post's row, and the
5% row is 42% and 25% above its row. So the level does not reproduce, but the step from one row to the other does:
tightening the cap from 7% to 5% raises next-token KL by 19% in both, and attention-pattern KL by 17% here against 18.5%
in the post. The two seeds agree to within 1%, so the gap is not run-to-run noise. The two seeds share more neurons before training than after
it, because both start from an ICA of the same inputs, and 76% / 78% of the pairs that match after training were
already paired at the start (`analysis/stability_origin.py`). So the stability number here is not evidence that
training finds the same neurons twice. The
cause of the gap is not known yet (`docs/REPORT.md` lists what was checked). For scale, deleting this layer's attention block
altogether gives a next-token KL of 0.0625 on the same text.

![Both of the post's rows for this layer beside this repo's runs](docs/figures/cap_rows.svg)

## Status

Checked on the real Qwen3-1.7B weights (Apple MPS, float32), all logged in `docs/LOG.md`:

- With zero biases the ICA init reproduces the native layer: both KLs are about 1e-9.
- Two full runs (7% cap, 100M token-steps, seeds 0 and 1) give the rows above. No neuron is dead and
  the busiest fires on 7.2% of tokens, so the cap holds.
- One full run at the 5% cap (seed 0). The busiest neuron fires on 5.1% of tokens; 5 of 2,048 key neurons are dead.
- Two-seed stability with a before-training control (`stability.py`, `--ckpt ckpt_init.pt`).
- Reference controls on the same held-out text (`analysis/controls.py`), so the KLs have a scale.
- A cheaper design that holds over a full run: a rank-64 reader with its shared projection frozen
  (`--enc-rank 64 --freeze-proj`) is 69% of native Q+K, against 213% for the post's design, and reaches
  attention-pattern KL 0.330 and next-token KL 0.0119 after 100M token-steps (one seed). That is 30% and 35%
  worse than the full design. The same reader with the projection trained does not train properly
  (0.492 / 0.0187, with dead key neurons). See `docs/REPORT.md`, "Cutting the cost".

Checked only on tiny randomly initialised Qwen3 and Qwen3.5 models (605 tests, `bash scripts/check.sh`;
toy, they say nothing about real models):

- The hand-written attention forward pass matches the library's output.
- At init, `q . k` equals the sum over aligned neuron pairs, and pair credits add up to the score.
- Bias init gives a 7% firing rate on calibration data.
- Parameter budget for Qwen3-1.7B is 212.6% of native Q+K, the figure the post reports.
- The cache, the cheaper variants, the export for the explainer and the controls.

Not yet verified:

- Why this repo's numbers are worse than the post's.
- How low the KL can go at the 7% cap. This is the current goal; the best so far is the last row of the table
  above (`docs/REPORT.md`, "Lowering the KL"), and whether it is better at equal readability is not measured.
- How far size can be traded for sparsity. In 10M-token-step runs, fidelity follows how many neurons fire per
  token, not how many there are: 128, 192 and 256 neurons with the full reader lie on one line, the frozen
  rank-64 reader sits about 20% above it, and doubling the firing cap to 14% improves either by about 30%
  (`docs/figures/firing_count.svg`). The frozen reader at a 10% cap equals the full design at the post's 7% cap
  in those short runs (0.379 / 0.0142 against 0.379 / 0.0141) at a third of the size, with 18 neurons firing per
  token instead of 12; at 14% it is better, with about three times as many neuron pairs behind each strong
  attention link. Over a full run the 10% design ends 7% / 13.5% behind the full design (0.272 / 0.0100), and
  nobody has read the neurons of a looser-cap design.
- Whether a trained shared projection can be made to work. Two attempts failed (default and a third of the
  learning rate); neither had anything holding the projection's norm in place.
- Whether the post's "layer 12" is 0- or 1-indexed. Default here is index 12; try `--layer 11` for the other
  reading. The post's count of strong links does not settle it: indices 11, 12 and 13 all have far more than it reports.
- `train.py` without `--cache` (streaming the dataset live) has not been rerun since the cache was added.

## Run

On a Mac, `bash run_mac.sh` does all of the below (tests, timing run, full run) and logs to `runs/`.

```bash
uv venv && uv pip install -r requirements.txt
.venv/bin/python -m pytest -q

# short timing run: prints tokens/s so you can size the full run
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python train.py --tokens 3e5 --eval-every 1.5e5 --calib-tokens 50000 --out runs/timing

# full run (7% cap, 100M tokens), then a second seed and the stability number
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python train.py --seed 0
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python train.py --seed 1
.venv/bin/python stability.py runs/Qwen3-1.7B_L12_cap0.07_seed0 runs/Qwen3-1.7B_L12_cap0.07_seed1

# faster: save the layer's inputs once (about 4 KB per token, resumable), then train from them, repeating as needed
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i .venv/bin/python cache_acts.py --tokens 20e6
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i .venv/bin/python train.py --cache ~/.cache/qkn/Qwen3-1.7B_L12 --seed 0
```

Each run appends an entry to `docs/LOG.md` and writes `results.json` (metrics at every evaluation) to its folder under `runs/`.
Use `--rate-cap 0.05` for the post's second row.
`--rate-cap-k` gives the key neurons their own cap, and `--rate-cap` then caps the query neurons only (run folder suffix
`_capk0.042` and so on); the bias calibration, the penalty, `--cap-mode control`, `finetune_e2e.py --train all` and the
analysis scripts all use it for the key side, to test whether the firing allowance is better spent on one side than the other.
Cheaper variants take `--neurons-per-head 192`, `--enc-rank 128` and `--freeze-proj` (combinable); the default run folder gets a suffix such as `_n192_r128_frozenP`, and `results.json` records `param_budget`, `total_params` and `trainable_params`. Multiples of 256 such as `--neurons-per-head 512 --enc-rank 128` spend the factored savings on more neurons (several ICA bases per head).

`--out-bias` adds one trained constant vector per head to the neurons' output, for queries and for keys (off by default;
the run folder gets the suffix `_obias`). A large part of each native query and key vector is the same on every token,
and a neuron held to a 7% firing rate cannot supply a constant. The vector starts as the average, over the calibration
tokens, of the native vector minus what the neurons give once their biases are set, and is then trained at `--lr` with
the biases and gains. It is counted in the parameter totals. With it, an attention score is no longer a sum over neuron
pairs alone, so `pair_metrics.py`, `export_explorer.py` and `compress_posthoc.py` in `analysis/` refuse such checkpoints.

`--enc-hidden H` gives each side (query neurons, key neurons) one hidden layer of width H shared by all its heads, and
every neuron reads it as well as the residual stream: `u = W x + W2 gelu(V x + v0)`, then the usual standardising
(with `--pin`), bias and ReLU (off by default; the run folder gets the suffix `_ench{H}`). This is a known idea, not a
new one: a more expressive encoder for a sparse dictionary, which in sparse-autoencoder work closes part of the gap
between the units a one-step linear encoder picks and the best ones (the "amortisation gap"). The output side is
unchanged, so a score is still a sum over neuron pairs, but a neuron's input side is no longer one linear read of the
residual stream. `W2` starts at zero, so the start is the same as without the option; `V` starts random with each
hidden unit scaled to unit spread on the calibration tokens. `V` and `W2` train with the weight matrices
(`--lr-mat`), `v0` with the biases, and all three are counted in the size (about 167% of native Q+K extra at
H = 1024 for Qwen3-1.7B). It does not combine with `--enc-rank`, `--act jump` or `--fix-norm`.
`analysis/reader_health.py`, `compress_posthoc.py` and `reading_path.py --full` read a neuron's input as `W x` alone
and refuse such checkpoints; `firing_rates.py` counts the hidden read, `--trim` included.

`--cap-mode control` replaces the rate penalty with threshold control (default `penalty`; run folder suffix `_capctl`).
The penalty sees each neuron's rate on one batch, which is noisy, so neurons settle below the cap to stay safe (about
5.1% unpinned, 6.6% with `--pin qk`, against 7%). With `control` the loss has no rate term and the biases get no
gradient; after each optimizer step every bias moves by `--cap-gain` (default 0.02) times the batch's rate error,
converted to bias units with the slope of a Gaussian's tail at the cap, so each neuron fires on the cap's share of
tokens on average. Unpinned biases are held in units of each neuron's running spread around its running mean. This is
the fixed-sparsity idea of TopK and BatchTopK sparse autoencoders (the threshold comes from the data, not a penalty),
applied per neuron instead of per token. Checkpoints are unchanged. It does not combine with `--act jump`.
`finetune_e2e.py --train all` uses the penalty by default and the same controller with `--cap-mode control`.

`--experts E` (off by default; suffix `_exp{E}`) makes the layer a mixture of experts. This is not new: it is the
idea of Switch sparse autoencoders, where a router picks one of several expert dictionaries per input (there slightly
worse than one flat dictionary of the same size, and cheaper to run). Each head's neurons are split into E equal blocks
and a router per head (`R x + r0`) sends each token to one block; only that block can fire. The router starts from
k-means on the head's own native vectors with equal token shares, is trained straight-through from its softmax, and a
term weighted by `--w-balance` (default 10, from a toy check) keeps the shares equal. With 1024 neurons and E = 4 each
block is one full ICA basis, so the zero-bias init is exact. `--rate-cap` is still a share of all tokens, so 1024
neurons, E = 4 at 1.75% fire as many per token as 256 at 7%; compare runs by the measured `neurons_active_per_token`.
Only the full encoder with ReLU is supported, and not with `--enc-hidden`; with `--cap-mode control` the controller holds each neuron's rate over all tokens. `firing_rates.py`, `reader_health.py`, `compress_posthoc.py` and
`reading_path.py --full` refuse such checkpoints.

`--lateral` (off by default; suffix `_lat`) makes the neurons fire in two passes over the same read `u` (`W x`, plus
the hidden read with `--enc-hidden`): first `z1 = ReLU(std1(u) + b)`, then `pre = std2(u + S z1) + b` and
`z = ReLU(pre)`, where `S` is a trained matrix per head (neurons x neurons) and `std1`, `std2` are the standardising
of `--pin`, each with its own statistics. So a neuron that fires in the first pass can switch another one in the same
head off or on ("neuron a suppresses neuron b"). This is not new: it is one step of learned iterative sparse coding
(LISTA, Gregor and LeCun 2010), the "explaining away" step that a one-pass encoder lacks. Only the second pass counts:
the output, the rate penalty, the controller and the firing counts all use it, and the output side is unchanged, so a
score is still a sum over neuron pairs. `S` starts at zero, so the start is the same as without the option; it trains
with the weight matrices (`--lr-mat`) and is counted in the size (25.0% of native Q+K extra for Qwen3-1.7B at 256
neurons per head). The bias calibration finds the bias and the second pass's statistics together, for a non-zero `S`
too. A saved pinned module keeps the second pass folded into `W`, `S` and `b`, and the first pass's own scale and
offset per neuron as two buffers (`lat_scale`, `lat_shift`). It does not combine with `--enc-rank`, `--act jump`,
`--fix-norm` or `--experts`. `firing_rates.py` counts the second pass, and its `--trim` repeats the cut until no neuron is over the cap; `reader_health.py`,
`compress_posthoc.py` and `reading_path.py --full` refuse such checkpoints.

`finetune_e2e.py RUN_DIR --cache DIR --out OUT_DIR` continues a finished run with an end-to-end loss: the KL between
the original model's next-token distribution and the patched model's, with the gradient going back through the frozen
later layers into the neurons, plus the two local terms of `train.py`. This is not new: it is the short end-to-end
fine-tune used for sparse autoencoders, applied to these neurons. Each step recomputes the residual stream at the layer
from the cached token ids, because the cached block inputs are the normed residual stream and the later layers need the
unnormed one. The next-token KL is taken at `--kl-positions` (256) random positions per sequence from position 32 on, so
that the 152k-wide unembedding is computed only there. `--train dec` (default) trains only the neurons' output side
(`D`, `g`, and `c` if there is one), so which neurons fire on which tokens does not change; `--train all` trains every
neuron parameter in its folded form, with the rate penalty or, with `--cap-mode control`, with `train.py`'s controller
moving the biases after every step (they then get no gradient). The learning rate warms up over `--warmup` tokens and
then falls to zero on a cosine. The first evaluation must reproduce the run's own last one, and with `--lr 0` so must
the final one (under the controller it is only reported, because the controller still moves the biases).
The output folder is laid out like a `train.py` run, so the analysis scripts read it; its checkpoint keeps the source
run's args, with the fine-tune's settings under `finetune_e2e`. No fine-tune has helped so far: three settings of the
output side changed next-token KL by -1% to +4%, and one of the whole layer by +5% (`docs/REPORT.md`, "Lowering the KL";
detail in `docs/REPORT_FULL.md`, parts 6 and 9 of the same section).

## Explainer and figures

`docs/explainer/index.html` is a self-contained page (open it in a browser). Pick a word in a
passage and it shows that word's attention score as a list of query-neuron x key-neuron pairs,
with the text each neuron fires on, followed by charts of fidelity, sparsity and parameter cost.

```bash
# 1. pair credits, neuron examples and firing rates from a trained run (needs the model)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python analysis/export_explorer.py RUN_DIR --cache ~/.cache/qkn/Qwen3-1.7B_L12
# 2. merge that with the runs listed in analysis/runs.json into docs/explainer/data.js (no model)
python3 analysis/build_explainer.py
# 3. static SVG charts for docs/REPORT.md
python3 analysis/figures.py
```

`analysis/runs.json` lists which runs each chart shows. `docs/explainer/SCHEMA.md` describes the
data, including how a pair's credit is defined.
`analysis/tour.json` holds the hand-picked examples the page opens with; they are tied to one
checkpoint and are dropped automatically when the page is rebuilt from another.

Other analysis scripts: `analysis/controls.py` (what cruder changes to the layer cost, for scale),
`analysis/seen_vs_unseen.py` (does a run score better on text it was trained on; `--row-range`, `--chunks` and
`--fresh` pick which text), `analysis/doc_chunks.py` (marks which part of its document each cached sequence is, and
saves fresh sequences from just after the cache as a larger test set),
`analysis/compress_posthoc.py` (how much of a finished layer can be cut with no retraining),
`analysis/stability_origin.py` (were two seeds' matching neurons already paired before training),
`analysis/trainlog.py` (reads the training-loss lines back out of a run's log),
`analysis/reader_health.py` (what state a run's neurons are in, and how hard one optimizer step hits it),
`analysis/pair_metrics.py` (the post's pair metrics: cancellation and how many pairs carry a strong link),
`analysis/links_by_layer.py` (how many strong links the original model has at each layer),
`analysis/lateral_matrix.py` (what the second pass of a `--lateral` run does: which neurons adjust which, and how
often a neuron is held back or pushed up), `analysis/lateral_ablation.py` (the same layer re-measured with parts of
the second pass switched off), `analysis/veto_examples.py` (text to read: which neuron cancels which, and where) and
`analysis/idle_firings.py` (how many query-neuron firings change nothing in their attention row: each firing removed
alone, then the least useful share removed at once, with random removal as the control).

`bash scripts/train_guarded.sh OUT_DIR [train.py flags]` trains one run and stops it if held-out
attention-pattern KL rises at two evals in a row and is more than 5% above the run's best eval. It keeps
a checkpoint from every eval.

`bash scripts/read_run.sh RUN_DIR CACHE_DIR` reads a finished full run the standard way: it lowers every neuron to
the cap (`ckpt_trimmed.pt`), then scores the trimmed checkpoint on the held-out documents and, if the cache folder
has them, on the fresh sequences. Only trimmed numbers count for a run trained with `--cap-mode control`.

`python3 analysis/summary.py` prints one line per run under `runs/` (design, size, tokens, both KLs),
and needs no model.

## Layout

| Path | What it is |
|---|---|
| `train.py`, `cache_acts.py`, `stability.py` | Training, the activation cache, the two-seed stability number |
| `qkn/` | The library: neurons and their init, the hand-written attention pass, cache reader, metrics, pair credits |
| `analysis/` | Scripts that turn finished runs into figures and the explainer's data |
| `docs/LOG.md` | Every run: command, model, data, numbers, date |
| `docs/REPORT.md` | Results summary: the main result of every experiment and its caveats |
| `docs/REPORT_FULL.md` | The long version of the report, with every table (frozen at 2026-12-28) |
| `docs/POST.md` | The same results written as a post |
| `docs/explainer/`, `docs/figures/` | The interactive page and the static charts |
| `runs/` | One folder per run with `results.json` (checkpoints are not kept in git) |
| `tests/`, `scripts/check.sh` | Tests on tiny random models; run the script before a commit |

## Known differences from the post

- **Optimizer.** For the weight matrices the post uses NorMuonH per head (orthogonalised updates, each
  head's matrix held at its starting norm), with AdamW for biases and gains. The runs reported here use
  AdamW for everything. A plain per-head Muon (`--opt muon`, not the post's variant) and fixed weight sizes
  (`--fix-norm`) exist as options; in 10M screens Muon was worse than AdamW and fixed sizes made no difference
  (`docs/LOG.md`). Both schedules warm up for 2%, hold, and cool down over the last quarter; the post adds an
  inverse-square-root decay, this holds flat and cools with a cosine.
- **Training data.** The post does not name its dataset for this experiment. Default here
  is `HuggingFaceFW/fineweb` (`sample-10BT`), streamed.
- **Loss weights, learning rate, batch size, straight-through surrogate.** Not stated in
  the post or its appendix. The learning rate (6e-4) was picked from three short runs (see `docs/LOG.md`); the
  other values are first guesses and have not been tuned.
- **K-pinning.** In the post's training each key neuron's pre-activation is standardised with running
  statistics before its bias is applied, which the post says prevents dead key neurons. The reproduction runs
  in the table above were trained without it. It is now an option: `--pin k` standardises the key side as the
  post describes, and `--pin qk` both sides, which is this repo's extension. In 10M screens `--pin qk` lowered
  both KLs by about 30%, and a 100M run with it reaches 0.196 / 0.0068 (attention pattern / next token), 23%
  better than the plain runs and level with the post's attention-pattern KL. `--pin k` has not had a 100M run.
- **Baselines** (QK transcoders, TopK variants, SAEs, MOLT) are not implemented.
- **Pair metrics.** `analysis/pair_metrics.py` computes the post's pair metrics on centred scores. Median
  cancellation is 1.46 at the 7% cap (post: 1.60) and 1.33 at 5% (post: 1.43). The post's count of pairs for 80%
  of credit is not defined in its appendix; this repo's reading gives 240 and 135 (post: 322 and 196). These are
  measured on 31,563 strong links, where the post counts 3,935 on the same amount of text. Layer numbering does
  not explain that (`analysis/links_by_layer.py`); the cause is unknown.

The appendix was checked against this code on 2026-12-27 (`docs/REPORT.md`, "The gap to the post"). The
design, the initialisation, the objective, the token budget and the evaluation match. The differences are
the ones listed above, so this is the same method trained with a different recipe.
