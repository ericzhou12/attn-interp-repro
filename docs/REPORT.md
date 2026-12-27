# Report: query and key neurons on one layer of Qwen3-1.7B

Last updated: 2026-12-27 17:35.

**Change of goal, 17:15.** The aim is now the lowest KL to the base model at the post's 7% cap, not a
smaller layer. The size figures below are relative to one layer's query and key matrices: the full
design at every layer would add about 11.5% to the whole model. The cost work in this report is
finished and kept as background; what it found about firing counts is the yardstick for what comes next.
Every number below is from the real Qwen3-1.7B weights unless it is marked toy.

## The short version

- **The method works here, but not as well as the post reports.** Two full runs (7% cap, 100M
  token-steps, seeds 0 and 1) reach attention-pattern KL **0.253** and next-token KL **0.0088** and
  0.0089. The post's row is 0.200 and 0.0062, so these runs are 27% and 42% worse. I did not tune
  anything to close the gap.
- **The post's second row (5% cap) reproduces the same way.** One run reaches 0.297 and 0.0105
  against the post's 0.237 and 0.0074, so 25% and 42% worse. Tightening the cap from 7% to 5% costs
  the same here as in the post (attention-pattern KL up 17% here and 18.5% there, next-token KL up
  19% in both). The trend between the two rows reproduces; the level does not.
- **The gap is not explained yet.** It is not run-to-run noise (the two seeds agree to within 1%),
  and re-reading the same 16M tokens accounts for about 3% of it at most. The other known
  differences are untested. The post's appendix (read on 2026-12-27) confirms this is the same
  method trained with a different recipe: its optimizer for the weight matrices and its
  standardising of key pre-activations are not implemented here. Nothing was rerun for that.
- **Swapping in the rebuilt layer costs 14% of what deleting the layer's attention costs** (0.0088
  against 0.0625 nats of next-token KL). That is the fairest one-line summary of fidelity.
- **Scores are not short lists.** About 177 neuron pairs are active for a typical score, and the
  40 largest carry 69% of the positive credit in the median case.
- **Cost: the reading matrix can be cut a lot; neurons cannot.** With no retraining, a rank-96 reader
  makes the layer smaller than the matrices it replaced and raises next-token KL from 0.0088 to 0.0129.
  The follow-up that would confirm and fine-tune this was stopped by a safety classifier (see below).
- **Trained from scratch, a rank-64 reader looked like the best cheap design, and then failed the
  long run.** It is 69% of the original query and key size (the post's design is 213%) and was about
  30% worse on both KLs after 10M token-steps. Given the full 100M it ended at 0.492 / 0.0187, no
  better than its 10M run and about twice as bad as the full design. Its training loss rose for as
  long as the learning rate was at its peak.
- **The likely cause is how the cheap reader's shared projection trains, not the design's size.**
  Three things point that way. A checkpoint analysis found the projection shared by a head's key neurons
  had collapsed towards a single direction, and that one optimizer step on it at the default rate
  wrecks the firing rates while a step at a third of the rate does not. A rank-128 reader trained
  at a third of the rate did better even in a short run (0.596 to 0.535, dead key neurons 9.9% to
  0.2%). And more rank made short runs worse, which capacity cannot explain.
- **A lower learning rate alone does not fix it.** The rank-64 design at a third of the rate did
  not collapse, yet it stalled at 0.45 from 20M token-steps and stopped itself at 50M. Checkpoints
  kept during that run show the shared projection drifting the same way as before, only slower.
- **Freezing that projection does fix it, and gives the first cheap design that holds.** The
  rank-64 reader with its projection frozen, trained for the full 100M token-steps, ends at
  **0.330 / 0.0119** at **69% of the original size**. It improved at every check and no neuron
  died. That is 30% and 35% worse than the full design, which is three times its size (213%).
  It also falls more slowly than the full design throughout, so it looks like a design with a
  lower ceiling, not one that needs more training.
- **What decides fidelity is mostly how many neurons fire per token, not how many there are.** In
  short runs, every design with the full reader falls on one line when plotted against its firing
  count, whether it has 128, 192 or 256 neurons or a looser cap; firing twice as many lowers
  attention-pattern KL by about 28%. The cheap frozen reader sits about 20% above that line at any
  firing count. Doubling the neurons to 512 looked like a win (better than the full design at 88% of
  the original size) until a matched control showed it was only the doubled firing.
- **So size can be traded for sparsity, and that is the real choice.** In short runs the cheap
  reader at a 10% cap matches the full design at the post's 7% cap (0.379 / 0.0142 against
  0.379 / 0.0141) at a third of the size, with 18 neurons firing per token instead of 12. At a 14%
  cap it is 17% better, with about three times as many neuron pairs behind each strong attention
  link (630 against 210). The full-length run of the 10% design is training now.
- **Two-seed stability matches the post on paper, but the control undercuts it.** 19.1% of query
  neurons and 26.4% of key neurons have a twin in the other seed (post: 21.1% and 17.1%). Before any
  training the same measure gives 47.2% and 40.6%, because both runs start from the same kind of
  decomposition of the same inputs. Three quarters of the twins after training are pairs that were
  already twins at the start, and twins with no twin at the start are no more common than chance.
  So this number shows that two runs from a shared start stay partly in step. It does not show that
  training finds the same neurons twice.

## Where things stand

| Step | State |
|---|---|
| Code runs on the real model and on Apple MPS | Done. Starting point reproduces the original layer exactly (both KLs about 1e-9) |
| Activation cache (16M tokens of layer-12 inputs) | Done. Training is about 10x faster from it |
| Learning-rate check | Done. 6e-4 chosen before any long run |
| Reference controls (what crude changes to this layer cost) | Done |
| Seed 0, 7% cap, 100M token-steps | **Done: 0.253 / 0.0088** |
| Why it is worse than the post | Open. One cause ruled out (see below) |
| Cost comparison, round 1 (six designs, 10M token-steps each) | **Done.** Best cheap design: rank-64 reader, 69% of the original size |
| Seed 1, 7% cap, 100M token-steps | **Done: 0.253 / 0.0089**, the same as seed 0 |
| Two-seed stability, with a before-training control | **Done: 19.1% / 26.4%** after training, 47.2% / 40.6% before |
| Where the twins come from (per-neuron check) | **Done:** 76% / 78% of twins were already paired at the start |
| Rank-64 reader at the full 100M token-steps | **Done: 0.492 / 0.0187.** No better than its 10M run; training went unstable (see "Cutting the cost", part 3) |
| Cost comparison, round 2 (four designs) | **Done.** Rank-32 reader matches rank 64 at 41% of the original size; a lower learning rate helps the rank-128 reader |
| Second-seed repeats of two designs (10M) | **Done.** Seeds differ by 1% or less, so gaps of 5% or more between designs are real |
| Batch-size check (10M, a quarter of the batch) | **Done.** 3.5% and 5% better than the default; a guessed setting matters by a few percent |
| How much of the trained layer can be removed without retraining | Done (19 settings). Follow-up stopped by a safety classifier |
| Rank-64 reader with its projection frozen (10M screen) | **Done: 0.462 / 0.0170**, the best design under the original size (69%) |
| Rank-64 reader again at a third of the learning rate (2e-4) | **Stopped at 50M by its rule.** No collapse, but it stalled at 0.45 from 20M and crept up (0.451, 0.455, 0.462). A lower rate alone is not the fix |
| 5% cap row (seed 0, 100M token-steps) | **Done: 0.297 / 0.0105** (post: 0.237 / 0.0074). The same gap as the 7% row, and the same price for the tighter cap as in the post. Its stability number is not run |
| Rank-64 reader with its projection frozen, 100M token-steps | **Done: 0.330 / 0.0119** at 69% of the original size. Better at every check, no dead neurons. 30% / 35% worse than the full design |
| The post's appendix against this code | **Done** (you pasted it at 13:40). Same method, different training recipe; nothing rerun |
| The post's pair metrics (cancellation, pairs per link) | **Done.** Cancellation 1.46 (post 1.60) at 7%, 1.33 (post 1.43) at 5%. We count 8x as many strong links; layer numbering does not explain it |
| Frozen-projection screens (rank 32, rank 96, 512 neurons; 10M each) | **Done.** Rank matters little above 64. 512 neurons beat the full design at 88% of the original size, but only by firing twice as many |
| Firing-count controls (256 neurons at a 14% cap, both readers; 10M each) | **Done.** Both improve by about 30%. Firing count is the lever, not neuron count |
| Pair metrics on the short runs | **Done.** Twice the firing means three to four times the pairs behind each strong link |
| Two more caps per reader (5% and 10%; 10M each) | **Done.** Each reader is a straight line against firing count. The cheap reader at a 10% cap equals the full design at 7% (0.379 / 0.0142 against 0.379 / 0.0141) at a third of the size |
| Cheap frozen reader at a 10% cap, 100M token-steps | **Done: 0.272 / 0.0100** with 18 neurons firing. 7% / 13.5% behind the full design at the 7% cap (13 firing), at a third of the size. Level in short runs, behind from 30M on |
| Where a cheaper reading path could come from, and a counting baseline | **Done** (measurements, no training). One shared projection for all heads loses half of what per-head rank 64 loses; rebuilding attention from token identity alone gets 1.35 against the neurons' 0.25 |
| Lowest KL at the 7% cap (the new goal) | Starting. See "Next" under "Cutting the cost" |
| Cost round 3: 512 neurons on the cheap reader | Taken out of the queue until the cheap reader trains properly over a long run |

## What the two numbers mean

- **Attention-pattern KL**: how far the rebuilt layer's attention patterns are from the original
  layer's, in nats per attention row, on 24 held-out documents. Lower is closer.
- **Next-token KL**: how much the whole model's next-word predictions move when the rebuilt layer
  is swapped in. Lower is closer.

Neither has a scale on its own, so I measured crude changes to the same layer on the same documents
(`analysis/controls.py`, `runs/controls_L12.json`):

| Change to layer 12 | Attention-pattern KL | Next-token KL |
|---|---|---|
| Nothing (plumbing check) | 0 | -3e-10 |
| **Rebuilt with neurons, this repo (seed 0)** | **0.253** | **0.0088** |
| Rebuilt with neurons, the post's 7% row (its own text) | 0.200 | 0.0062 |
| Every head attends uniformly | 3.05 | 0.085 |
| Every head attends to the first token only | infinite | 0.072 |
| Attention block deleted | n/a | 0.0625 |
| Attention block replaced by its mean output | n/a | 0.0611 |

![What changing this layer costs](figures/scale.svg)

**Deleting this layer's attention entirely costs only 0.0625 nats.** So next-token KL should be read
as a fraction of 0.0625, not against zero: this run is at 14% and the post's number would be about 10%
(a rough comparison, since the post used different held-out text). Wrong attention costs more than no
attention: uniform and first-token attention are both worse than deleting the block.

## Results

### Seed 0 (the post's 7% row)

![Fidelity during training](figures/fidelity.svg)

| Training token-steps | Attention-pattern KL | Next-token KL | Neurons firing per token (Q / K) |
|---|---|---|---|
| 0 (after init) | 4.69 | 0.112 | 17.7 / 18.6 |
| 10M | 0.395 | 0.0144 | 11.2 / 9.9 |
| 20M | 0.336 | 0.0121 | 11.5 / 10.6 |
| 50M | 0.285 | 0.0100 | 12.0 / 11.8 |
| 80M | 0.268 | 0.0093 | 12.3 / 12.2 |
| 100M | **0.253** | **0.0088** | 13.2 / 13.4 |

- No neuron is dead. The busiest fires on 7.2% of tokens (query) and 7.1% (key), so the 7% cap holds.
- Heads differ a lot: attention-pattern KL runs from 0.09 (head 5) to 0.40 (head 3).
- The curve is still falling at the end, but slowly. A little more training would not reach 0.200.

### Seed 1

The same run with a different random seed ends at attention-pattern KL **0.2529** and next-token KL
**0.00887** (seed 0: 0.2531 and 0.00879), with 13.2 / 13.4 neurons firing per token and none dead.
The two curves lie on top of each other from 20M token-steps on. So one run of this recipe is a
reliable reading of the recipe, and differences between designs of a few percent at 100M would be real.
The short 10M screening runs have their own noise check: a second seed of the full design and of
the rank-64 design each landed within 1% of the first (0.3791 / 0.3794 and 0.4985 / 0.4999 on
attention-pattern KL).

### The 5% cap row

The post's table has a second row for this layer, with the firing-rate cap at 5%. The same recipe
with only the cap changed (seed 0, 100M token-steps):

![Fidelity at each firing-rate cap, this repo and the post](figures/cap_rows.svg)

| | Attention-pattern KL | Next-token KL | Neurons firing per token (Q / K) |
|---|---|---|---|
| This repo, 5% cap | **0.297** | **0.0105** | 9.4 / 9.4 |
| The post, 5% cap | 0.237 | 0.0074 | |
| This repo, 7% cap (seed 0) | 0.253 | 0.0088 | 13.2 / 13.4 |
| The post, 7% cap | 0.200 | 0.0062 | |

- **The gap to the post is the same at both caps**: 25% and 42% at 5%, 27% and 42% at 7%.
- **The price of the tighter cap matches the post.** Going from 7% to 5% raises attention-pattern KL
  by 17% here and 18.5% in the post, and next-token KL by 19% in both. So the trend between the two
  rows reproduces and the level does not.
- The busiest neuron fires on 5.1% of tokens on both sides, so the cap holds. 5 of the 2,048 key
  neurons never fire on the held-out text; no query neuron is dead.
- The two runs keep the same distance all the way through training: the 5% run's attention-pattern
  KL is 1.19 times the 7% run's at 10M token-steps and 1.17 times at 100M.
- **What this adds:** the gap is a roughly constant factor that does not move with the cap. That
  points at something the two rows share (optimizer, data, loss weights, batch, schedule) and away
  from how the cap is enforced. It does not say which.
- **Limits:** one seed at 5%. The post's stability number for this row (18.6% / 17.0%) is not run,
  because it needs a second 5% run, and the before-training control below shows what that number
  would and would not mean.

### The gap to the post

This is a disagreement with the paper, so it is logged (`docs/LOG.md`) and left alone, not tuned away.

**Checked: is it run-to-run noise?** No. Seeds 0 and 1 differ by 0.1% on attention-pattern KL and
0.9% on next-token KL. The gap to the post is 27% and 42%.

**Checked: does it depend on the firing-rate cap?** No. The 5% row is 25% and 42% worse than the
post's, almost exactly the 7% row's 27% and 42% (see above).

**Checked: did re-reading the data hurt?** Training read the same 16M tokens 6.25 times. If the
neurons had memorised that text, they would score clearly better on it than on unseen text
(`analysis/seen_vs_unseen.py`, same checkpoint):

| Text | Attention-pattern KL | Next-token KL |
|---|---|---|
| Held-out (never trained on) | 0.2531 | 0.0088 |
| Training text, four groups of 24 sequences | 0.237 / 0.249 / 0.249 / 0.251 | 0.0069 / 0.0089 / 0.0081 / 0.0079 |

Seen text is about 0.007 (3%) better on attention-pattern KL. The gap to the post is 0.053. So
memorisation is a small part at most. This cannot show whether 100M distinct tokens would train
better than 16M repeated ones, only that the neurons did not memorise.

The same table shows how much the choice of 24 documents moves each number: about 3% either way for
attention-pattern KL, about 13% either way for next-token KL. The post's evaluation text is not
ours, so some of the next-token gap could be the sample. The attention-pattern gap is far outside
that spread.

**Not checked yet, in my order of suspicion:**

1. **Optimizer.** The README records that the post uses NorMuonH with per-head sphere retraction.
   This repo uses AdamW.
2. **Guessed settings.** Batch size (8 sequences of 1,024 tokens, so 12,207 steps), loss weights and
   the rate-penalty weight are first guesses. The learning rate came from a 5M-token check, which
   cannot show what is best at 100M.
   **Checked at 10M: a quarter of the batch size (four times as many steps on the same tokens) is
   3.5% better on attention-pattern KL and 5% better on next-token KL** (0.366 / 0.0133 against
   0.379 / 0.0141), several times the seed noise. So a guessed setting does move the result. This
   cannot show that batch size explains the 27% and 42% gap: it is a short run, and extra early
   updates need not carry over to 100M. I left the default alone. A 100M run at the smaller batch
   would settle how much a guessed setting can account for; it is a candidate for later today.
3. **Training text.** The post does not name its dataset.
4. **Key pre-activations are not standardised.** In the post's training each key neuron's
   pre-activation is standardised with running statistics before its bias is applied (it calls
   this K-pinning) and the post says this prevents dead key neurons. This repo does not do it. No
   key neuron is dead at the end of the 7% runs, so it cannot matter here in that way, but it also
   changes how the key side trains, and that is untested. (Earlier versions of this report called it
   "key-neuron revival", which was my misreading of the name.)

**The post's appendix, checked on 2026-12-27.** Two safety stops kept me from reading it overnight.
You pasted it into the session at 13:40 and asked for a verdict: a different method, or not. I
checked each training detail it gives for this experiment against the code.

What matches:

- **The neurons.** ReLU on a linear read, unit-norm write directions, a gain for each head and output
  dimension kept in [0.8, 2.5], no decoder bias, 256 per head (212.6% of the original query and key weights).
- **The start.** ICA per key head on its own key vectors with the first 16 positions of each
  sequence left out, the query heads moved to the same basis, every axis split into a +/- pair, and
  biases set at the 93rd percentile.
- **The objective.** This layer's attention pattern and attention output, plus the squared-hinge
  rate cap.
- **The budget and the evaluation.** 100M tokens, two seeds, 24 held-out documents of 1,024 tokens,
  query positions from 32 on.

What differs:

| | The post | This repo |
|---|---|---|
| Optimizer for the weight matrices | NorMuonH per head: orthogonalised updates, each head's matrix held at its starting norm | AdamW |
| Optimizer for biases and gains | AdamW | AdamW (the same) |
| Key pre-activations during training | standardised with running statistics | not standardised |
| Schedule (both: 2% warmup, flat, cooldown over the last quarter) | adds an inverse-square-root decay | flat, then cosine |
| Learning rate, batch size, loss weights, penalty weight, training text | not given for this experiment | my guesses |

**Verdict: the same method, trained with a different recipe.** The design, the start, the
objective, the budget and the evaluation all match. What differs is how the weights are optimised
(the optimizer and the key standardising). That is not a different approach to the run, so by your rule nothing is rerun
and the repo stays as it is. The two differences are recorded here and in the README.

What it changes about the gap: the optimizer and the key standardising are now the two named
candidates for the 27% and 42%, next to the settings the appendix does not give. None is tested.
Both mechanisms hold something fixed that drifted in the cheap readers here (matrix norms, and key
neurons going silent), so they are also the first thing to try if a trained shared projection is
ever wanted again. That would be a change to the optimizer and to the key neurons' forward pass
during training.

### Learning-rate check (5M token-steps each, one seed, done before the long run)

| Learning rate | Attention-pattern KL | Next-token KL | Dead neurons (Q / K) |
|---|---|---|---|
| 2e-4 | 0.624 | 0.0215 | 0% / 0% |
| 6e-4 | 0.473 | 0.0172 | 0% / 0.1% |
| 2e-3 | 0.466 | 0.0172 | 0.9% / 6.1% |

6e-4 matches 2e-3 on both KLs without killing key neurons, so every later run uses it. This shows
2e-4 was too low. It does not show 6e-4 is best at 100M tokens.

### Inside the rebuilt layer (seed 0, final checkpoint)

From `analysis/export_explorer.py` on the held-out documents. A "score" is one head's number for one
(looking word, earlier word) pair before the softmax; the neurons turn it into a sum of
"pair credits", one per (query neuron, key neuron) pair that is firing. The credits add up to the
score to within 1e-5 (checked).

![How much of a score the largest pairs carry](figures/pair_share.svg)

- **About 177 pairs are active per score** (13.2 query neurons x 13.4 key neurons).
- **Credit is spread out.** For each word's most-attended earlier word (not counting the first
  token), the largest pair carries 6% of the positive credit in the median case, the top five 21%,
  and the top forty 69%. At 10M tokens these were 9%, 31% and 85%: more training made the scores
  *less* concentrated, as more neurons came to fire per token (11 then, 13 now).
- **Training leaves the starting wiring.** The init pairs query neuron a with key neuron a. After
  training only 2% of the positive credit sits on those same-numbered pairs (median score).
- **76% of attention rows put their largest weight on the document's first token**, which is where
  these heads rest when they have nothing to look for. The numbers above leave that token out.
- **Reading neurons.** I read the strongest examples of 14 randomly chosen neurons. About half had
  an obvious description (sentence-ending punctuation; "you / people / children / the customer";
  the last item of a list; words like bored, disappointed, intimidated). The rest looked like a mix
  (name fragments, abbreviations). This is 14 neurons and only their strongest firings, which is
  known to flatter neurons. It is an impression, not a measurement.

### The post's pair metrics

The post's table also scores how a strong attention link is built out of neuron pairs. Its appendix
defines these on the *centred* score (how far a link's score is above the average score over all
earlier words), over links where a head of the original layer puts at least 30% of its attention on
one earlier word. `analysis/pair_metrics.py` computes them for the finished runs (an Opus agent
wrote it; I checked its link count by a separate route).

| | Post, 7% | This repo, 7% (seeds 0 / 1) | Post, 5% | This repo, 5% | Rank 64, projection frozen | Before training |
|---|---|---|---|---|---|---|
| Pairs add up to the score | 100% | 100% | 100% | 100% | 100% | 100% |
| Cancellation (1 = no pair works against the score) | 1.60 | 1.46 / 1.47 | 1.43 | 1.33 | 1.35 | 10.7 |
| Pairs needed for 80% of the positive credit (our reading, median) | 322 | 240 / 238 | 196 | 135 | 254 | 362 |

- **Scores here cancel less and need fewer pairs than the post reports**, by 7 to 9% on cancellation
  and by 25 to 31% on pairs. The two seeds agree to under 1%, so it is not noise. Both are in the
  direction the post counts as better, but this is a disagreement, and I have not explained it.
- **The step from the 7% to the 5% cap goes the same way as in the post**: cancellation falls 9%
  here and 11% there, pairs fall 44% here and 39% there.
- **The pair count is our reading.** The appendix you pasted does not define it. Ours is, per link,
  the fewest pairs whose positive credits reach 80% of that link's positive credit. Its mean (294 and
  178) happens to sit nearer the post's numbers than its median. I did not pick the one that matches.
- **We find eight times as many strong links** (31,563 against the post's 3,935) on the same amount
  of text. I checked whether the post might mean a neighbouring layer: no. Layers 11 and 13 have
  more strong links than layer 12, not fewer, and no layer of the model has fewer than 11,000
  (`analysis/links_by_layer.py`). A random sample of 3,935 of our links gives the same medians. So
  the post either uses a different kind of text or keeps a subset of links by a rule the appendix
  does not give.
- **The cheap design cancels less than the full one** (1.35 against 1.46) although it copies the
  layer 30% worse. So low cancellation is not a sign of a better copy.
- **Before training the same layer scores 10.7 on cancellation**, so training is what makes scores
  add up cleanly. The pair count separates trained from untrained much less well (362 against 240).
- **About a fifth of a link's positive credit goes to key neurons that are silent on the attended
  word.** That follows from centring: a neuron that fires on the other words and not on this one
  lowers the average.
- The numbers in "Inside the rebuilt layer" above split the raw score and count only active pairs.
  They answer a different question and should not be set beside the post's table.

### Two-seed stability

The post's question: if you train twice from different seeds, does the second run contain the same
neurons? Its measure, which `stability.py` follows: a seed-0 neuron has a twin if some neuron of the
same head in seed 1 fires in step with it on held-out text (Pearson correlation above 0.7).

![Closest twin in a second run](figures/stability.svg)

| | Query neurons with a twin | Key neurons with a twin |
|---|---|---|
| **After training (seeds 0 and 1, 100M token-steps)** | **19.1%** | **26.4%** |
| The post, after training | 21.1% | 17.1% |
| Control: before any training | 47.2% | 40.6% |
| Reference: seed 0 at 100M against seed 0 at 10M | 31.6% | 38.3% |

- **Against the post.** Query is close (19.1% against 21.1%). Key is higher here (26.4% against
  17.1%). Logged as a disagreement and not tuned. Untested candidate reasons: the post revives dead
  key neurons during training and this repo does not; the optimizer differs; the post does not say
  how it pairs neurons up (here: best match, same head only, a seed-1 neuron may be used twice).
- **The control changes what the number means.** Before a single training step, the two runs already
  agree on 47% and 41% of neurons. Both start from an independent-component analysis of the same
  inputs, and that analysis finds many of the same directions whatever the seed. Training then moves
  the runs *apart*: agreement after training is half of what it was at the start.
- **So what can be claimed.** About a fifth to a quarter of trained neurons have a twin in the other
  run. That is a fact about the two runs. It is not evidence that training *discovers* the same
  neurons twice, because the twins could be neurons that never moved far from the shared start.
  The post does not report this control, so the same question applies to its 21% and 17%.
- **Same run, different lengths.** Seed 0 at 10M and at 100M token-steps share 32% and 38%. Even one
  run keeps changing its neurons late in training, which fits the picture of training pulling
  neurons away from where they began.

**Where the twins come from.** `analysis/stability_origin.py` follows every seed-0 neuron from its
start to its trained state and asks whether it had a twin in seed 1 at each end
(`runs/stability_origin_cap0.07.json`; it reproduces the four shares above exactly).

![Where the twins come from](figures/stability_origin.svg)

| Seed-0 neurons | Query (4,096) | Key (2,048) |
|---|---|---|
| Twin at the start and after training | 655 (16.0%) | 439 (21.4%) |
| Twin only at the start | 1,280 (31.2%) | 393 (19.2%) |
| Twin only after training | 127 (3.1%) | 102 (5.0%) |
| No twin at either time | 2,034 (49.7%) | 1,114 (54.4%) |
| Of the twins after training: same partner as at the start | 595 of 782 (**76%**) | 421 of 541 (**78%**) |
| Chance of a twin after training, given one at the start / given none | 34% / 6% | 53% / 8% |
| Still fires like its own starting self (r > 0.7) | 2.3% | 9.2% |
| Control: twin in an *unrelated* head of the other run, after training | 2.5% | 5.5% |
| Control: trained neuron against the other run's *untrained* neurons | 1.4% | 8.3% |

- **Three quarters of the twins are inherited pairings.** They are the same two neurons that were
  already twins before training.
- **But the neurons themselves changed.** Only 2% of query and 9% of key neurons still fire like
  their starting selves, and a trained neuron rarely matches the other run's untrained neurons. So
  the twins are not leftovers that never moved. They started as near-copies and then changed in the
  same way in both runs, which is what the same training on the same data from the same starting
  point would do.
- **Twins that were not twins at the start are at the level of chance.** They are 3.1% of query and
  5.0% of key neurons. Neurons from an unrelated head pass the same test 2.5% and 5.5% of the time.
  (A rough comparison: the control is over all neurons, not only the unpaired ones.)
- **The key-side threshold is weak.** A correlation above 0.7 turns up 5.5% of the time between
  unrelated key heads, against 2.5% for query heads. The agent that ran this traced the strongest
  key pairs to first-token neurons and to a group of 282 tokens with near-identical layer inputs;
  leaving those out moves the shares by under one point, so they are not what produces the result.
- **What this cannot show:** whether training would find the same neurons from *unrelated* starts.
  Both runs begin from an ICA of the same inputs. Answering that needs a run with a different kind of
  start (for example a random start), which is a change to the method and has not been run. One pair
  of seeds, one layer, one threshold.

Has this been done before? Comparing a score with its value before training is a routine control,
not a new method. The post reports the after-training number only, in its main text and in its
appendix. The appendix does say that randomly initialised dictionaries reproduce across seeds only
1% to 4% of the time and gives the ICA start as the remedy. That agrees with the control here: the
shared start is what the two runs have in common.

### Cutting the cost

The neurons cost 212.6% of the native query and key parameters (13.4M against 6.3M). The matrix each
head uses to read the residual stream (256 x 2,048) is 200 of those 212.6 points; the write
directions are the rest. So every idea below is a way to make that reading matrix cheaper.

**Where this stands, in one table.** Sizes are a share of the original query and key weights. KLs are
attention-pattern / next-token on held-out text. The target to beat is the full design after 100M
token-steps: 212.6%, 0.253 / 0.0088.

| Idea | Size | Best result so far | Verdict |
|---|---|---|---|
| Cut the finished layer's reader to a lower rank, no retraining (part 1) | 97% at rank 96 | 0.424 / 0.0129 | Works as a worst case. The fine-tuning follow-up was stopped by a safety classifier and is waiting for you |
| Fewer neurons, full reader (part 2) | 160% at 192 neurons | 0.426 / 0.0157 after 10M | Saves little for what it costs |
| Low-rank reader, shared projection trained, default learning rate (parts 2 and 3) | 69% at rank 64 | 0.498 after 10M, 0.492 after 100M | Fails over a long run: the projection collapses |
| The same at a third of the learning rate (part 4) | 69% | 0.451 at 30M, then worse; stopped at 50M | No collapse, but it stalls. A lower rate alone is not the fix |
| **Low-rank reader, shared projection frozen (parts 2 and 5)** | **69% stored, 19% trained** | **0.330 / 0.0119 after 100M** (0.462 / 0.0170 after 10M) | **Holds over a long run.** 30% / 35% worse than the full design at a third of its size |
| Rank-32 reader, projection trained (part 2) | 41% | 0.494 / 0.0184 after 10M | A short screen of a design that fails long runs at rank 64 |
| Other frozen ranks (part 6) | 41% at rank 32, 97% at rank 96 | 0.509 and 0.452 after 10M (rank 64: 0.462) | Rank 64 is about the right size: rank 96 buys 2%, rank 32 costs 10% |
| 512 neurons on the frozen reader (part 6) | 88% | 0.336 / 0.0124 after 10M | Looks better than the full design, but only because twice as many neurons fire. At a matched firing count it is no better than 256 neurons |
| **Frozen rank-64 reader with a looser cap (part 6)** | **69%** | After 10M: **0.379 / 0.0142 at a 10% cap**, 0.316 / 0.0120 at 14% (full design at 7%: 0.379 / 0.0141) | **Size traded for sparsity.** Equal to the full design at a third of the size when 18 neurons fire instead of 12. Long run at the 10% cap is training |

One cheap design holds over 100M token-steps: the rank-64 reader with its projection frozen, 30%
behind the full design at a third of its size. The short runs since then (part 6) say where the
rest of the fidelity comes from: not from more rank or more neurons, but from letting more neurons
fire per token. So the question is no longer "how small", it is "how much sparsity is a smaller
layer worth".

**1. Cutting the finished layer, with no retraining.** `analysis/compress_posthoc.py` takes seed 0's
100M checkpoint, removes something, and evaluates on the same held-out text. Nothing is retrained,
so each row is the worst case for that cut: fine-tuning afterwards could only improve it. The rows
say nothing about training a smaller design from scratch.

| Cut | Size, % of native Q+K | Attention-pattern KL | Next-token KL |
|---|---|---|---|
| None (as trained) | 212.6% | 0.253 | 0.0088 |
| Reader cut to rank 192 | 181.4% | 0.296 | 0.0099 |
| Reader cut to rank 128 | 125.1% | 0.372 | 0.0116 |
| Reader cut to rank 96 | 97.0% | 0.424 | 0.0129 |
| Reader cut to rank 64 | 68.9% | 0.528 | 0.0148 |
| 224 neurons per head (32 "least useful" removed) | 186.1% | 1.150 | 0.0198 |
| 192 neurons, "least useful" removed | 159.5% | 1.332 | 0.0223 |
| 192 neurons, removed at random (one draw) | 159.5% | 0.569 | 0.0188 |
| 128 neurons, "least useful" removed | 106.3% | 1.529 | 0.0295 |

"Rank R" means the reading matrix is replaced by the closest matrix that reads the input through
only R numbers (closest on real inputs). "Least useful" ranks neurons by the average size of what
they add. All 19 rows are in `docs/LOG.md` and `runs/posthoc_compress_seed0.json`.

- **Lowering the reader's rank is cheap; removing neurons is not.** A rank-96 reader makes the layer
  slightly smaller than the matrices it replaced and costs 21% of deleting the attention (0.0129 of
  0.0625), up from 14%, before any fine-tuning.
- **Removing the "least useful" neurons is worse than removing random ones.** The agent that ran this
  traced it to one thing: the key for the document's first token. The original layer puts about a
  third of its attention there. The neurons that build that key fire almost nowhere else, so they
  look useless on average, and the statistics skipped the first 16 positions anyway.
- **A side check suggests most of the rank damage is the same vector.** With only the original
  first-token key put back, the rank 128 / 96 / 64 cuts give attention-pattern KL 0.271 / 0.281 /
  0.312 against 0.260 for the untouched layer. This was measured on 8 training sequences, attention
  only. If it holds on held-out text, a rank-64 reader (69% of the original size) loses little.
- **That is not confirmed, and the next step was stopped.** I asked the agent to redo the cuts with
  the first token weighted by the attention it receives, and to add a way to fine-tune from a cut
  checkpoint. A safety classifier stopped its reply. I did not pass the task to another agent or do
  it another way. It is the most promising lead here and it is waiting for you.
- Training moved the reader well outside where it started: only 63% (query) and 51% (key) of its
  squared norm is still inside its 128 starting directions (one-off check).

**2. Training cheaper designs from scratch.** Each row is one run of 10M token-steps with the same
data, seed and settings (`runs/cost_r1/`, `runs/cost_r2/`). 10M is a screen, not a final answer, and
part 3 shows one way it misleads.

![Parameter cost against fidelity](figures/cost_frontier.svg)

| Design | Size, % of native Q+K | Attention-pattern KL | Next-token KL | Notes |
|---|---|---|---|---|
| 256 neurons (the post's design) | 212.6% | 0.379 | 0.0141 | the baseline for this table |
| 192 neurons | 159.5% | 0.426 | 0.0157 | |
| 256 neurons, rank-128 reader | 125.1% | 0.596 | 0.0217 | 9.9% of key neurons dead |
| 256 neurons, rank-128 reader, a third of the learning rate | 125.1% | 0.535 | 0.0191 | round 2; 0.2% of key neurons dead |
| 256 neurons, rank-128 reader, original projection frozen | 125.1% stored, 25.1% trained | 0.493 | 0.0183 | |
| 128 neurons | 106.3% | 0.510 | 0.0191 | |
| 256 neurons, rank-96 reader | 97.0% | 0.524 | 0.0190 | round 2 |
| 256 neurons, rank-64 reader | 68.9% | 0.498 | 0.0182 | smaller than the matrices it replaces |
| **256 neurons, rank-64 reader, projection frozen** | **68.9% stored, 18.9% trained** | **0.462** | **0.0170** | the best design under the original size |
| 192 neurons, rank-64 reader | 64.2% | 0.524 | 0.0194 | round 2 |
| **256 neurons, rank-32 reader** | **40.8%** | **0.494** | **0.0184** | round 2; the smallest so far |

- **At 10M the rank-64 reader looks like the one to chase.** It is a third of the full design's size,
  smaller than the original query and key matrices, and it matches the designs at 106% and 125%.
  Against the full design at the same budget it is about 30% worse on both KLs. Part 3 below shows
  this does not carry over to a long run at this learning rate.
- **Halving the neurons and cutting the reader's rank cost about the same fidelity, but the rank cut
  saves far more.** 128 neurons: 106% of native, 0.510. Rank 64: 69% of native, 0.498.
- **The rank-128 reader with a trained projection is the odd one out.** It is worse than rank 64 and
  its key neurons die. Freezing its projection fixes that, so the harm comes from training that
  projection at this learning rate. I first guessed the rank-64 design was spared because it starts
  its projection differently. Part 3 shows it is not spared: the same harm appears, later. A lower
  learning rate for rank 128 is running now.
- **Round 2: a rank-32 reader does as well as rank 64 at 41% of the original size.** That is a
  fifth of the post's design. It carries the warning from part 3: this is a 10M screen at a learning
  rate the low-rank reader does not hold over a long run.
- **More rank made things worse, not better.** With a trained projection at the default learning
  rate, rank 32 / 64 / 96 / 128 give 0.494 / 0.498 / 0.524 / 0.596. More rank is more capacity, so
  this is not a capacity effect. It fits a training problem that grows with the size of the shared
  projection.
- **A third of the learning rate helps the rank-128 reader even in a short run**: 0.596 to 0.535,
  and dead key neurons from 9.9% to 0.2%. For the full design the same change made a short run
  worse (the learning-rate check above). So the low-rank reader wants a lower rate than the full one.
- **Dropping neurons on top of a low-rank reader is not worth it**: 192 neurons with rank 64 saves
  5 points of size and costs 5% on attention-pattern KL.
- **Every low-rank design lands between 0.49 and 0.54 at 10M, whatever its rank**, against 0.379 for
  the full design. I do not know why yet.
- **Freezing the shared projection is the best cheap design so far.** With the rank-64 reader's
  projection kept at its starting value (the 64 strongest directions of each head's own query or key
  vector) and only the per-neuron part trained, the layer reaches 0.462 / 0.0170. That is 7% better
  than training the projection, at the same stored size, and the neurons behave like the full
  design's: the busiest stays at the cap and about 12 fire per token. So training the shared
  projection at this learning rate costs fidelity even in a short run where nothing visibly breaks.
  What it cannot show is the long run: a frozen projection cannot learn new directions, and the full
  design does use directions outside the head's own.
- **How much is noise:** a second seed of the full design and of the rank-64 design each landed
  within 1% of the first. So rank 32 and rank 64 are tied, and the 5% gaps above are real.
- Caveats: part 3 shows the order can change by 100M.

**3. The rank-64 reader over the full budget.** The same design as the bold row above, trained for
100M token-steps with the same seed, data and learning rate as seed 0 (`runs/cost_100M/n256_r64`).

![Attention-pattern KL over the full budget, two designs](figures/full_budget.svg)

| | Size, % of native Q+K | Attention-pattern KL | Next-token KL | Key neurons that never fire |
|---|---|---|---|---|
| 256 neurons, full reader (seed 0), 100M | 212.6% | 0.253 | 0.0088 | 0% |
| 256 neurons, rank-64 reader, 100M | 68.9% | 0.492 | 0.0187 | 14.3% |
| 256 neurons, rank-64 reader, 10M (from the table above) | 68.9% | 0.498 | 0.0182 | 0% |

- **Ten times the training bought nothing.** The 100M run ends within 1% of the 10M run on
  attention-pattern KL and slightly worse on next-token KL. Against the full design the gap grew
  from about 30% at 10M to 94% and 113% at 100M.
- **It got worse for most of the run.** Held-out attention-pattern KL was 0.562 at 10M token-steps,
  rose at every check to 0.737 at 70M, and fell only in the last quarter. The last quarter is where
  the training schedule lowers the learning rate to zero. The full design fell at every check.
- **The training loss rose too** (right panel). So this is the training going wrong, not neurons
  that fit the training text and fail on new text.
- **What it looked like inside:** while the learning rate was at its peak, the busiest neurons sat
  above the 7% cap (9% to 14%), fewer neurons fired per token (key side: 6.9 at 10M down to 3.5 at
  80M), and key neurons died (17% at 80M). Everything but the dead neurons recovered at the end.

  ![What the key neurons were doing during the two runs](figures/full_budget_inside.svg)

- **Likely cause:** the learning rate (6e-4) was chosen on the full design and is too high for this
  one. The diagnosis below and round 2's lower-rate run both support that. No long run has
  confirmed it yet; that run is queued.
- **What this means for the 10M screens:** a 10M run starts lowering its learning rate at 7.5M, which
  hides this problem. So a low-rank design that looks good at 10M has not been shown to hold up
  over a long run. That applies to the round 2 and round 3 designs too.
- **What this cannot show:** that the rank-64 design is too small. A layer of exactly this shape
  that does better on next-token KL already exists: the finished full layer cut to rank 64 with
  nothing retrained gets 0.0148, against this run's 0.0187 (on attention-pattern KL the cut is the
  worse of the two, 0.528 against 0.492). One seed.

**What went wrong inside (checkpoint analysis by an Opus agent, no training, CPU only).**
`analysis/reader_health.py` reads the saved layers and measures them on the same held-out text. I
re-derived its headline numbers myself from the checkpoints and they match.

![The shared projection of each head, before and after training](figures/projection_collapse.svg)

- **The shared projection on the key side collapsed towards a single direction.** In this design
  every neuron of a head reads its input through one shared projection of 64 directions.
  "Effective rank" counts how many of those directions carry the projection's weight. For the eight
  key heads it was about 44 at the start, 37 after the 10M run, and 19.9, 2.7, 13.3, 3.8, 2.1,
  10.3, 2.6, 3.1 after the 100M run. The query side did not collapse (38 to 35).
- **The dead key neurons sit where the collapse is worst** (rank correlation 0.90 over the eight
  heads; dead per head: 14, 47, 4, 40, 61, 28, 53, 45). They are not the first-token neurons from
  part 1: only 3% of them fired on the first token at the start, against 20% of the neurons that
  survived.
- **A step on the shared projection is what does the damage, and only late.** The agent computed
  the optimizer's update from 20 training batches with the weights held still, and applied it once
  to a copy of the layer. This is a probe, not training; it overstates real steps, so only compare
  rows.

  | Layer the step is applied to | Step on both parts | On the projection only | On the per-neuron part only | Same layer rewritten as a full reader |
  |---|---|---|---|---|
  | Rank 64 after 100M, lr 6e-4 | loss +7.9 | +5.1 | +0.33 | +0.45 |
  | Rank 64 after 100M, lr 2e-4 | +0.11 | +0.07 | +0.01 | +0.01 |
  | Rank 64 after 10M, lr 6e-4 | +0.02 | +0.01 | 0.00 | +0.09 |
  | Full reader after 100M, lr 6e-4 | | | | +0.008 |

  The loss before the step is 0.75 (0.41 for the full reader). At the end of the long run one step
  at the default rate throws hundreds of neurons over the firing cap; at a third of the rate it is
  about 70 times less harmful. After only 10M the same design is not fragile at all. So the
  weakness builds up during training: the projection shrank by 38% while the per-neuron part grew
  by 43% to 74%, which makes a fixed-size step on the projection count for more.
- **The firing cap is not the culprit.** Leaving the cap's penalty out of the step makes it far
  worse. The penalty is what pulls the firing rates back down.
- **The leftover error is spread evenly**: 1.8 to 2.4 times the full design's in every head and
  every position band. It is not a few bad heads, the dead neurons, or the first token.
- **My "one neuron's correction moves all the others" guess was only half right.** A step moves a
  head's neurons together in the full design too. What differs is the size of the move, about ten
  times larger here.
- **What this cannot show:** only the end-of-run state was saved, so the story of what happened
  between 2M and 75M is an argument, not a measurement. It also cannot say whether the collapse
  caused the bad training or resulted from it. One seed. The next long run keeps a checkpoint from
  every check so this can be seen directly.

**4. A third of the learning rate: the collapse goes away, but the design still does not train.**
The same rank-64 design at lr 2e-4 (`runs/cost_100M/n256_r64_lr2e-4`), planned for 100M token-steps.
It stopped itself at 50M under the rule I had fixed in advance (worse at two checks in a row).

| Token-steps | Rank 64, lr 2e-4 | Rank 64, lr 6e-4 (the failed run) | Full design, lr 6e-4 |
|---|---|---|---|
| 10M | 0.506 | 0.562 | 0.395 |
| 20M | 0.454 | 0.603 | 0.336 |
| 30M | 0.451 | 0.646 | 0.311 |
| 40M | 0.455 | 0.681 | 0.297 |
| 50M | 0.462 | 0.715 | 0.285 |

(Attention-pattern KL on held-out text. Next-token KL moves the same way: 0.0181, 0.0160, 0.0156,
0.0155, 0.0159.)

- **It did not break.** No neuron died, about as many fire per token as in the full design, and
  the rises are 1% to 2% a check where the failed run rose 7%.
- **It did not train either.** It all but stopped improving after 20M, and from 30M it drifted the
  wrong way, on the training batches as well. The full design fell by 15% over the same stretch.
- **The checkpoints kept during this run show the same drift that ended in the collapse, only
  slower.** Every 10M token-steps the key side's shared projection loses about two directions of
  effective rank (44 at the start, 31 at 50M) and about 6% of its size, while the per-neuron part
  grows. At the default rate the end state was 3.5. This is the first time the drift is measured
  while it happens. That it is what happened in the default-rate run is still an inference. Same
  scale as the collapse figure above:

  ![The shared projection during the lower-rate run](figures/projection_drift.svg)

- **So a lower learning rate for everything is not the fix.** The trained shared projection drifts
  at both rates. The design that cannot drift this way is the one with the projection frozen, which
  was also the best at 10M (part 2). Its 100M run is next.
- **What this cannot show:** the number this run would have reached after its learning rate came
  down, which is where the failed run won back a third of its loss. My stop rule was too eager for
  this case: it stopped a run that had stalled, not one that was breaking. I have changed the rule
  for later runs (two rises in a row and more than 5% above its best check), and said so in the log
  before the next run started. One seed.

**5. The projection frozen, over the full budget: the first cheap design that holds.** The same
rank-64 reader, with its shared projection left at its starting value (the 64 strongest directions
of each head's own query or key vectors) and only the per-neuron mixing weights, write directions,
biases and gains trained. Same seed, data, learning rate and schedule as the full design.

| Token-steps | Rank 64, projection frozen (69%) | Full design (213%) | Rank 64, projection trained (69%) |
|---|---|---|---|
| 10M | 0.465 / 0.0172 | 0.395 / 0.0144 | 0.562 / 0.0198 |
| 30M | 0.382 / 0.0139 | 0.311 / 0.0112 | 0.646 / 0.0223 |
| 50M | 0.354 / 0.0129 | 0.285 / 0.0100 | 0.715 / 0.0254 |
| 70M | 0.342 / 0.0124 | 0.272 / 0.0095 | 0.737 / 0.0258 |
| 100M | **0.330 / 0.0119** | 0.253 / 0.0088 | 0.492 / 0.0187 |

- **It holds.** It is better at every one of its ten checks, no neuron is dead at any of them, and
  12.7 / 12.8 neurons fire per token at the end (full design: 13.2 / 13.4). The guard never fired.
- **The price: 30% on attention-pattern KL and 35% on next-token KL, for a layer a third the size.**
  Swapping it in costs 19% of what deleting the layer's attention costs; the full design costs 14%.
  It is smaller than the query and key matrices it replaces (69%).
- **It is a third better than the same design with the projection trained** (0.492 / 0.0187), so
  the earlier failure was about training the shared projection, as the checkpoint analysis said.
- **It beats cutting the finished layer.** With no retraining, a rank-96 cut at 97% of the original
  size gets 0.424 / 0.0129 (part 1). This is better on both at 69%.
- **It has a lower ceiling than the full design.** It is 18% behind at 10M and 30% behind at 100M,
  and the distance grows at every check. Each neuron reads a fixed 64-dimensional slice of the
  input, and only 19% as many weights train as in the layer it replaces. More training would not
  close the distance.
- **Short screens can be trusted for this family.** Its 10M screen (0.462) matched the long run's
  10M check (0.465), and the long run then improved by 29%, close to the full design's 33%. That
  was not true of the trained-projection designs.
- **Limits.** One seed, one rank, one choice of frozen directions. It shows that freezing beats the
  two trained-projection runs here, which had nothing holding the projection's size in place. It
  does not show that a trained projection could not work with such a constraint (the post's own
  optimizer has one; see "The gap to the post").

**6. What actually buys fidelity: how many neurons fire.** Five more frozen-projection designs,
then two controls, all for 10M token-steps with the same seed and data.

| Design | Size | Cap | Attention-pattern KL / next-token KL | Neurons firing per token | Pairs behind a strong link |
|---|---|---|---|---|---|
| Full reader, 256 neurons | 213% | 5% | 0.454 / 0.0166 | 8 | |
| Full reader, 256 neurons | 213% | 7% | 0.379 / 0.0141 | 12 | 211 |
| Full reader, 256 neurons | 213% | 10% | 0.318 / 0.0116 | 17 | |
| Full reader, 256 neurons | 213% | 14% | 0.266 / 0.0098 | 24 | 620 |
| Frozen rank 64, 256 neurons | 69% | 5% | 0.569 / 0.0198 | 9 | |
| Frozen rank 64, 256 neurons | 69% | 7% | 0.462 / 0.0170 | 12 | 207 |
| **Frozen rank 64, 256 neurons** | **69%** | **10%** | **0.379 / 0.0142** | **18** | |
| Frozen rank 64, 256 neurons | 69% | 14% | 0.316 / 0.0120 | 26 | 634 |
| Frozen rank 64, 512 neurons | 88% | 7% | 0.336 / 0.0124 | 23 | 909 |
| Frozen rank 64, 512 neurons | 88% | 3.5% | 0.506 / 0.0170 | 11 | 274 |
| Frozen rank 32, 256 neurons | 41% | 7% | 0.509 / 0.0193 | 12 | |
| Frozen rank 32, 512 neurons | 57% | 7% | 0.390 / 0.0152 | 22 | 844 |
| Frozen rank 96, 256 neurons | 97% | 7% | 0.452 / 0.0167 | 12 | |

"Pairs behind a strong link" is the median number of neuron pairs needed for 80% of a link's positive
credit (this repo's reading of the post's count; see "The post's pair metrics").

![Fidelity against how many neurons fire](figures/firing_count.svg)

- **512 neurons looked like the answer and were not.** At the same 7% cap they beat the full design
  by 11% at 88% of the original size. With the cap halved so that as many neurons fire as in the
  256-neuron designs, they are no better than 256 neurons on the same reader (0.506 against 0.462).
- **The two controls confirm it.** I wrote down beforehand that if firing count were the lever, 256
  neurons at a 14% cap would land near the 512-neuron result. They landed at 0.316, slightly better
  than 512 neurons' 0.336, at 69% of the original size instead of 88%. The full reader gains the
  same 30% from the same change.
- **One line explains the earlier "fewer neurons" result too.** With the full reader, 128, 192 and
  256 neurons at the 7% cap and 256 neurons at 5%, 10% and 14% all lie on one straight line on the
  chart above. A line through the 5% and 14% runs predicts the two caps between them to within 0.5%
  (2% for the frozen reader). The cheaper designs of part 2 were worse because fewer of their
  neurons fired, not because they had fewer.
- **Two separate prices.** The cheap frozen reader costs about 20% at any firing count. Halving the
  firing count costs about 43% for either reader (twice the firing is about 28 to 30% less KL).
- **Rank matters little above 64.** Rank 96 is 2% better than rank 64 for 28 more points of size;
  rank 32 is 10% worse for 28 fewer.
- **What more firing costs.** Each strong attention link is then explained by a longer list: about
  three times as many pairs at a 14% cap (620 against 211), and four times with 512 neurons at 7%
  (909). Pairs also work against each other more (cancellation 1.7 at the 14% cap, against 1.27).
  The reader makes no difference to either number: at the same cap the cheap reader's scores are
  built the same way as the full reader's.
- **So size can be traded for sparsity.** The cheap reader at a 14% cap is 17% better than the full
  design at the post's 7% cap, at a third of the size. Reading between the 7% and 14% frozen runs,
  I predicted it would match the full design with about 18 neurons firing, a cap near 10%. The 10%
  run then came in at 0.3785 / 0.01422 with 17.8 firing, against the full design's 0.3791 / 0.01406
  with 11.9: level, inside seed noise.
- **Limits.** All of this is 10M token-steps and one seed per point. Nobody has read the neurons of
  a design with a looser cap; the post's reason for the cap is that neurons which fire often stop
  meaning one thing. The pair counts say the scores get longer, not whether they stop being
  readable.

**The full-length check.** The cheap frozen reader at a 10% cap, trained for 100M token-steps, ends
at **0.272 / 0.0100** with 18.4 / 18.6 neurons firing per token. The full design at the 7% cap ends
at 0.253 / 0.0088 with 13.2 / 13.4. So at a third of the size it is 7% behind on attention-pattern
KL and 13.5% behind on next-token KL: level in the short runs, behind from 30M on, as expected from
the cheap reader gaining less from long training. One seed.

**7. Two measurements made while looking for an architectural saving** (no training;
`analysis/reading_path.py`, `analysis/token_only.py`).

- **One shared reading projection for the whole layer would be a better cheap reader than one per
  head.** Squeezing the original layer through each head's own top 64 directions costs 0.66 of
  attention-pattern KL before any training, nearly all of it on the key side (0.66 with only keys
  squeezed, 0.09 with only queries). One shared 384-direction projection for all 24 heads costs
  0.31, with a projection a quarter the size. Not built.
- **Trained neurons read beyond their own head.** In the full design after 100M token-steps, a
  neuron's own head's query or key vector accounts for 88% of what it reads; a shared
  256-direction projection accounts for 92%.
- **The two neurons of a starting pair become different neurons** (read directions at a cosine of
  about -0.4 after training, from -1), so giving each pair one shared reader is not an option.
- **Counting is not a substitute.** Rebuilding this layer's attention from token identity alone (the
  average input per token, with the first position counted separately) gives an attention-pattern
  KL of 1.35. Uniform attention gives 3.05, the neurons 0.25. The table is also 50 times the size of
  the matrices it would describe.

**Next (the new goal): lower KL at the 7% cap.** The baselines to beat are 0.379 / 0.0141 after
10M token-steps and 0.253 / 0.0088 after 100M; the post reports 0.200 / 0.0062 for the same design.
Every comparison reports neurons firing per token beside the KL, because of part 6: in the 7% runs
about 13 fire where the cap would allow 18, so "fires more under the same cap" has to be told apart
from "trains better". Candidates, in the order I would try them: the post's own training recipe
(its optimizer and its standardising of key pre-activations), end-to-end training on the model's
output, an activation without shrinkage, and more updates or more data.

## How this differs from the post

- **Repeated data.** Layer inputs for 16M tokens are saved once and reused, so a 100M-token-step run
  makes 6.25 passes over the same 16M tokens. Evaluation is always on documents never trained on.
- **Optimizer.** AdamW here for everything. The post uses NorMuonH per head for the weight matrices
  (orthogonalised updates, each head's matrix held at its starting norm) and AdamW for biases and gains.
- **No standardising of key pre-activations** (the post's K-pinning).
- **Schedule.** Both warm up for 2%, hold, and cool down over the last quarter. The post adds an
  inverse-square-root decay; this repo holds the rate flat and cools with a cosine.
- **Hyperparameters.** Loss weights, batch size and the rate-penalty weight are my first guesses.
  The learning rate came from the check above. The post's appendix does not give them either.
- **One layer of one model.** Nothing here tests other layers or rebuilding every layer at once.
- **The post's pair metrics** are computed (see "The post's pair metrics"), on eight times as many
  strong links as the post counts, and with one definition that is this repo's reading.
- The post's appendix was checked against the code on 2026-12-27 (see "The gap to the post").

## Decisions I made while you were asleep

- Trained from a cache of saved layer inputs instead of running the frozen model every step
  (85% of each step was recomputing the same inputs). This is what makes data repeat.
- Raised the learning rate from 2e-4 to 6e-4 after the three-way check, before any long run.
- After seed 0 came in worse than the post: changed nothing, logged it, ran the repeated-data check.
- Put seed 1 and stability ahead of the second batch of cost runs, since you asked for the rest of
  the reproduction first.
- Added one batch-size sensitivity run. It is a check on how much a guessed setting matters, not a
  new default.
- After cost round 1, picked the rank-64 reader for the 100M run and dropped the planned 512-neuron
  variants, because the rank-128 reader they were built on trains badly.
- When a safety classifier stopped the compression follow-up, left it stopped and went on with the
  from-scratch cost runs, which do not depend on it.
- After stability came back higher before training than after: had an Opus agent write the
  per-neuron check before reporting the number, so the report would not overstate it.
- Queued a third cost round (512 neurons with a rank-64 or rank-32 reader) without waiting for round
  2. Once the reader is low-rank, extra neurons are cheap: 512 neurons with a rank-64 reader is 88%
  of the original size, against 213% for the post's design. One of the three halves the firing cap
  to 3.5%, so that about as many neurons fire per token as in the 256-neuron design. **Later taken
  out of the queue** (see two items down).
- Queued the post's 5% cap row last (one seed). Its stability number would need a second 5% run.
  After the row came in I did not queue that second run: it costs 85 minutes, and the 7% row
  already showed that the number mostly measures the shared starting point. The cost runs go first.
- When the rank-64 reader's 100M run came in no better than its 10M run: checked the training logs
  before anything else, wrote it up as a failed run, and did not change any setting to rescue it.
  The lower-learning-rate rerun is a new, labelled run, not a replacement for this one.
- Had an Opus agent diagnose the failed run from its checkpoints while the GPU was busy with round
  2, and checked its headline numbers myself before reporting them.
- Let the lower-rate run be stopped by the rule I had set, even though it had only stalled, and
  then loosened the rule for later runs with the reason logged. I did not restart the stopped run:
  the frozen-projection design is the better use of the next two hours.
- Reordered the queue at 08:55: the lower-rate rerun goes ahead of the 5% cap row, and cost round 3
  is on hold. Every later cost run depends on whether the cheap reader can be trained over a long
  run, and round 3's short screens use the setting that hid the failure. Nothing depends on the 5%
  row, and both long runs should be done by about 13:30.
- `docs/LOG.md` now writes `~` in place of the home folder's path, because the repo is public.
  Later (12:40) did the same for run records and run logs under `runs/`, including the ones already
  written, so that `runs/` could be committed.

## Problems overnight

- **The lid was closed and the Mac slept between short wake-ups** from about 00:15 to 01:22, so
  everything in that window ran at a fraction of full speed. Since 01:22 a `caffeinate -s` assertion
  keeps it awake (renewed at 10:20; it expires by itself at about 22:20).
- **MPS has no float64.** The first real run crashed in the ICA init; fixed by moving tensors to the
  CPU first. Tests had not caught it because they run on the CPU.
- **Two safety stops** on the post's appendix overnight. I did not work around either. You pasted the
  appendix at 13:40 and the comparison is in "The gap to the post".
- **A third safety stop**, on an Opus agent's reply to the compression follow-up (see "Cutting the cost").
  Your standing instruction is to switch flagged work to Opus 5.5. I did not, because the permission
  system had already refused that kind of re-routing once tonight. Tell me if you want it done.
- The first two learning-rate runs shared the GPU with the cache job, so their speed is not meaningful.
- `docs/LOG.md` has two accidental duplicate baseline entries from a sanity loop, and a one-step
  run (`runs/init_seed0`) that only recreates seed 0's starting checkpoint. Both are labelled there.

## What changed in the repo

Committed on 2026-12-27 as seven commits on the branch `repro-results-2026-12-27`; `main` is unchanged.

- `cache_acts.py`, `qkn/cache.py`, `train.py --cache`: the activation cache.
- `qkn/neurons.py`, `train.py`: cheaper variants (`--neurons-per-head`, `--enc-rank`, `--freeze-proj`)
  with parameter accounting; default learning rate 6e-4; each run saves its starting checkpoint.
- `stability.py`: histograms, per-head numbers, and a before-training control.
- `analysis/summary.py`: one line per run. `analysis/compress_posthoc.py`: cuts with no retraining.
- `qkn/credits.py`: pair credits.
- `analysis/`: `controls.py`, `seen_vs_unseen.py`, `export_explorer.py`, `build_explainer.py`,
  `figures.py`.
- `docs/explainer/`: the interactive page. `scripts/screen.sh`: matched comparisons.
- `README.md`: results row, status, layout and explainer sections; one sentence removed.
- `analysis/stability_origin.py`: where two seeds' matching neurons come from.
- `analysis/trainlog.py`: reads the training-loss lines back out of a run's log.
- `analysis/reader_health.py` (Opus agent): what state a run's neurons are in, where its error is,
  and how hard one optimizer step hits it. `scripts/train_guarded.sh`: a run that stops itself if it
  gets worse twice in a row and keeps a checkpoint from every check.
- `analysis/figures.py caps`: the two cap rows beside the post's (`docs/figures/cap_rows.svg`).
- `train.py` writes `~` for the home folder in `results.json` and in its log, because the repo is
  public. The existing files under `runs/` were rewritten the same way (path strings only, numbers
  checked unchanged), except those of the run in progress.
- `analysis/summary.py` no longer stops on the twins-origin file.
- `analysis/pair_metrics.py` (Opus agent): the post's pair metrics. `analysis/links_by_layer.py`: the
  original model's strong links at every layer. Both written after the commits above; not committed.
- `analysis/reading_path.py`, `analysis/token_only.py`: where a cheaper reader could come from, and the counting baseline. Not committed with the first seven.
- 128 tests pass (`bash scripts/check.sh`), all on toy models.

## How to look at it

- Open `docs/explainer/index.html` in a browser. It is built from seed 0's final checkpoint: pick a
  word and read its attention score as a list of neuron pairs.
- `docs/LOG.md` has every run with its command and numbers.
- `python3 analysis/summary.py` prints one line per run (design, size, tokens, both KLs); add a word
  to filter, for example `python3 analysis/summary.py cost`.
