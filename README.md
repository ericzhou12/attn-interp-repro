# attn-interp-repro

A small-scale reproduction of the Qwen experiment in Goodfire's
[Neuron-Based Attention Might Just Work](https://www.goodfire.com/research/neuron-based-attention-might-just-work)
(Dec 23, 2026).

The post replaces an attention layer's query and key projections with sparse ReLU
neurons, so that every attention score becomes a sum over (query neuron, key neuron)
pairs. Their headline model is Inkling-2 Mini (26B parameters, all 24 layers). Their
method comparison is on **layer 12 of Qwen3-1.7B**, and that is what this repo
reimplements, since it fits on one machine.

## What is implemented

| Piece | Where | From the post, or my choice |
|---|---|---|
| Per-head neurons: `z = ReLU(Wx + b)`, `out = sum_a z_a (g * D_a)`, unit-norm `D`, gain clamped to [0.8, 2.5], no decoder bias, no linear skip | `qkn/neurons.py` | post |
| 256 neurons per 128-d head (16 query heads, 8 key heads) | `train.py` | post |
| Split-sign ICA init: FastICA per key head, each axis becomes a +/- pair of ReLU neurons, queries moved to the same basis | `init_split_sign_ica` | post |
| Biases set at the 93rd percentile of calibration pre-activations (7% firing) | `train.py` | post |
| Local loss: match the layer's attention pattern and attention block output, no logits | `train.py` | post (terms), mine (equal weights) |
| Rate cap `ReLU(rate_j - 0.07)^2` with a straight-through rate | `rate_cap_penalty` | post (form), mine (weight 100, sigmoid surrogate) |
| 100M training tokens, 24 held-out documents of 1,024 tokens | `train.py` defaults | post |
| Metrics: next-token KL, attention-pattern KL, firing rates, two-seed stability (r > 0.7) | `qkn/metrics.py`, `stability.py` | post (definitions where given) |

Qwen3.5 (gated attention, hybrid layers) is also supported through `--model` and
`--layer`, though the post did not train neurons on it.

## Target numbers

From the post's comparison table, Qwen3-1.7B layer 12, 100M tokens:

| | KL next token | KL attention pattern | Two-seed stability (Q / K) |
|---|---|---|---|
| Post, 7% cap | 0.0062 | 0.200 | 21.1% / 17.1% |
| Post, 5% cap | 0.0074 | 0.237 | 18.6% / 17.0% |
| This repo | not yet run | not yet run | not yet run |

## Status

Verified (16 tests on tiny randomly initialised Qwen3 and Qwen3.5 models, `pytest -q`):

- The hand-written attention forward pass matches the library's output.
- With zero biases the ICA init reproduces the native queries and keys, so both KLs are ~0.
- At init, `q . k` equals the sum over aligned neuron pairs.
- Bias init gives a 7% firing rate on calibration data.
- Parameter budget for Qwen3-1.7B is 212.6% of native Q+K, the figure the post reports.
- `train.py` runs end to end on a tiny local model and the loss falls.

Not yet verified:

- Nothing has been run on the real Qwen3-1.7B weights, on Apple MPS, or on the default
  streamed dataset. The results row above is empty until that run is done.
- Whether the post's "layer 12" is 0- or 1-indexed. Default here is index 12; try `--layer 11` for the other reading.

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
```

Each run appends an entry to `docs/LOG.md` and writes `results.json` (metrics at every evaluation) to its folder under `runs/`.
Use `--rate-cap 0.05` for the post's second row.

## Known differences from the post

- **Optimizer.** The post uses NorMuonH with per-head sphere retraction; this uses AdamW
  with warmup, plateau and a cosine cooldown.
- **Training data.** The post does not name its dataset for this experiment. Default here
  is `HuggingFaceFW/fineweb` (`sample-10BT`), streamed.
- **Loss weights, learning rate, batch size, straight-through surrogate.** Not stated in
  the post; the values here are first guesses and have not been tuned.
- **No key-neuron revival** (the post's "K-pinning"). Dead-neuron fractions are reported instead.
- **Baselines** (QK transcoders, TopK variants, SAEs, MOLT) and the pair-credit metrics
  are not implemented.
