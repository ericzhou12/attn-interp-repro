# Full report: query and key neurons on one layer of Qwen3-1.7B

Last updated: 2026-12-28 21:56. This is the long version and it is frozen at that date. The short version,
with the main result of every experiment and its caveats, is [REPORT.md](REPORT.md); new results go there and
into [LOG.md](LOG.md).

**Change of goal, 17:15.** The aim is now the lowest KL to the base model at the post's 7% cap, not a
smaller layer. That work is in "Lowering the KL (the current goal)". The size figures below are relative to one layer's query and key matrices: the full
design at every layer would add about 11.5% to the whole model. The cost work in this report is
finished and kept as background; what it found about firing counts is the yardstick for what comes next.
Every number below is from the real Qwen3-1.7B weights unless it is marked toy.

## The short version

- **Best result so far: 0.157 / 0.0055 at the 7% cap, with the cap enforced on every neuron**
  (attention-pattern KL / next-token KL, 100M token-steps, seed 0, finished 2026-12-28 05:57). That is
  20% better on both numbers than the previous best (0.196 / 0.0068) and 38% better than the plain
  reproduction (0.253 / 0.0088). The post's row is 0.200 / 0.0062, on its own text and recipe. Three
  things changed from the previous best: the neurons fire in two passes (in the second, each neuron's
  input is adjusted by what the other neurons of its head did in the first), a controller holds every
  neuron at the cap, and the learning rate is doubled. A matched run with only the learning rate doubled
  gives 0.191 / 0.0066, so the learning rate is worth 2.5% / 3.1% and the second pass with the controller
  17.6% / 17.3% on top of it (about 15% at equal firing). The cost: the layer is 238% of the original query
  and key size (213% before), and each strong attention link is spread over more neuron pairs (434 against
  354). See "Lowering the KL", part 7.
- **Re-reading the training text is not what limits these runs, and the 24 held-out documents are a hard
  sample.** The best design trained again on a cache twice the size, so that each token is read 3.1 times in
  place of 6.25, is 0.6% better on attention-pattern KL and no better on next-token KL, measured on 192
  sequences that neither run has read. The larger cache also gave the first large sample of unseen text: on it
  the best run scores 0.154 / 0.0047, against 0.157 / 0.0055 on the 24 held-out documents that every row in
  this report is quoted on. The order of the designs is the same on both (best against plain: -38% / -43% on
  the larger sample, -38% / -38% on the held-out documents). A run does score a little better on text it has
  re-read, 2.8% / 8.6% for the best run, and that does not carry over to new text. See part 8. A run of the
  best design at twice the length (200M token-steps) ends 2.7% / 4.0% lower than the 100M run with the cap enforced
  (0.152 / 0.0051 on the held-out documents, 0.149 / 0.0046 on fresh text), so length is a weak lever. See part 9.
- **Fine-tuning the finished layer on the model's final output made it worse.** A short stage that trains every
  neuron parameter against next-token KL itself, through the rest of the model, left the best run 5% worse on
  both numbers with the cap enforced (0.162 / 0.0050 against 0.154 / 0.0048 on fresh text). With the three
  output-side fine-tunes before it, that is four settings and no gain. No control was run, so the cause is
  open. See part 9.
- **The gains are a trade against how readable a score is, and that has not been settled.** Every row here is at
  the same 7% cap, but the better designs use more of it and combine neurons in a more tangled way: 240 neuron
  pairs carry 80% of a strong attention link in the plain run, 354 with standardising, 434 in the best design.
  The 38% gain splits into about 13% from firing more within the cap and about 29% from better use of the same
  firing (the two multiply), and the second pass's share of the latter is what raised the pair count. Whether the
  best design is better at equal readability has not been measured (part 9).
- **The previous best, 0.196 / 0.0068,** changes one thing from the plain reproduction: each neuron's
  input is standardised before its threshold, which the post does for key neurons and this run does for
  query neurons as well. Neither is a reproduction of the post's row.
- **The plain method works here, but not as well as the post reports.** Two full runs (7% cap, 100M
  token-steps, seeds 0 and 1) reach attention-pattern KL **0.253** and next-token KL **0.0088** and
  0.0089. The post's row is 0.200 and 0.0062, so these runs are 27% and 42% worse. I did not tune
  anything to close the gap.
- **The post's second row (5% cap) reproduces the same way.** One run reaches 0.297 and 0.0105
  against the post's 0.237 and 0.0074, so 25% and 42% worse. Tightening the cap from 7% to 5% costs
  the same here as in the post (attention-pattern KL up 17% here and 18.5% there, next-token KL up
  19% in both). The trend between the two rows reproduces; the level does not.
- **Most of the gap goes away with one step those runs left out.** It was never run-to-run noise
  (the two seeds agree to within 1%). The post's appendix (read on 2026-12-27) lists two things the
  reproduction runs lack: standardising of key pre-activations, and a different optimizer for the
  weight matrices. With standardising on both sides the gap goes from 27% / 42% to -2% / +10%. The
  post's own version (keys only) has been run for 10M token-steps only, where it gives a third of
  that gain, so this does not show that the post's recipe gives the post's number here. The
  optimizer is still untested in the post's form.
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
| Why it is worse than the post | Mostly answered at 22:20: the runs lacked the standardising step. With it on both sides the gap is -2% / +10% (it was 27% / 42%). The post's keys-only version and its optimizer are not run at full length |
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
| Lowest KL at the 7% cap: 15 screens of training settings and options (10M each) | **Done.** Standardising each neuron's input on both sides is 30% / 32% better (0.267 / 0.0096 against 0.379 / 0.0141). Half of that is firing more neurons under the same cap |
| Why unstandardised neurons stay under the cap | **Done.** The cap acts on a per-batch rate that moves by 1 point between batches; neurons settle 2 to 3 standard deviations under it |
| Standardised design at 100M token-steps | **Done: 0.196 / 0.0068**, 23% better than the baseline on both numbers and at the post's attention-pattern KL (0.200 / 0.0062). Unchanged when every neuron is trimmed to the cap (0.196 / 0.0068) |
| Does the standardised design memorise the cached text | **Done, and re-measured on 2026-12-28 against text of the same kind it never read:** 2.5% / 7.7% better on text it trained on, against 1.7% / 4.3% for the baseline. The earlier figures (4.8% / 17% against 2.8% / 10%) compared with the held-out documents, which are harder text |
| Seven screens on top of the standardised design (10M each) | **Done.** Twice the learning rate is 9.5% / 8.6% better at equal firing (0.242 / 0.0088), and batch 2 with it 12% / 12% (0.237 / 0.0085). Half the rate is 15% worse. Muon +3%, output weight and the constant vector no help |
| Larger changes (wider layer, end-to-end fine-tune, hidden-layer encoder, router over neuron blocks, cap controller, second pass) | **Screens done** (10M each). A second pass among the neurons is the best single change (8% / 9%); with the cap controller 13% / 16%. A hidden layer helps less for more size; a wider layer, a router over blocks and an end-to-end fine-tune do not help. Table in "Lowering the KL", part 6 |
| Second pass + cap controller at 100M token-steps | **Done: 0.157 / 0.0055 with the cap enforced** (0.155 / 0.0054 as trained), 20% better than the standardised design and 38% better than the plain one. Every head improves 18% to 25%. Costs: 238% size, 434 pairs per strong link against 354, a larger gap between training and held-out text |
| Matched control for that run (standardised design at the same learning rate, 100M) | **Done: 0.191 / 0.0066.** The learning rate alone is worth 2.5% / 3.1% at this length (9.5% at 10M); the second pass with the controller is 17.6% / 17.3% better than the control |
| Larger cache (32M tokens in place of 16M), then the best design on it | **Done: no gain.** 0.157 / 0.0053 on the held-out documents (0.157 / 0.0055 on the 16M cache); on 192 fresh sequences -0.6% on attention-pattern KL and no change on next-token KL. Repetition is not the limit at 100M |
| What the gap between held-out and training text is made of | **Done.** Mostly the 24 held-out documents being a hard sample (2% / 15% to 18% above four samples of 192 unseen sequences), and for the rest memory of re-read text (2.8% / 8.6% for the best run). Design gains are unchanged on the larger sample |
| The best design at 200M token-steps (32M cache) | **Done: 2.7% / 4.0% lower** than the matched 100M run on fresh text, cap enforced (0.149 / 0.0046). Expected beforehand: 4% to 8%. Length is a weak lever; no more runs of this kind (part 9) |
| Ideas checked against saved results before building (2026-12-28) | **Done: five dropped.** Moving neurons between heads, aiming at the worst rows, a wider space per head, query neurons that see the context's keys, an even number of firing neurons per token (part 9) |
| A per-head sharpness correction | **Done, no gain.** The best scale is exactly 1.0 for every head |
| End-to-end fine-tuning stage (`finetune_e2e.py`) | **Done, no gain.** A gentle fine-tune of the output side moved next-token KL by 1%; a faster one made both numbers worse. Fine-tuning every neuron parameter of the best run (2M tokens, the controller holding the cap) made both numbers 5% worse with the cap enforced; no control run, cause open (part 9). Shelved |
| Which heads the standardised run improves | **Done.** All 16, by 20% to 29% |
| What the lower KL costs in sparsity | **Done.** 354 pairs behind a strong link against 240 (post: 322); cancellation 1.60 against 1.46 (post: 1.60) |
| A constant vector per head, 10M screens | **Done.** 10% / 12% better for the plain design, 3% / 2% worse for the standardised one. Not a route to a lower best KL |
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

Measured properly on 2026-12-28, once a cache twice the size gave text of the training kind that this run
never read ("Lowering the KL", part 8): the run scores 1.7% / 4.3% lower on text it trained on than on such
text, and for the best design halving the repetition changed nothing on next-token KL. So re-reading did not
hurt to speak of. That is for a design trained on 32M tokens in place of 16M; a run that never repeats text
has still not been done.

The same table shows how much the choice of 24 documents moves each number: about 3% either way for
attention-pattern KL, about 13% either way for next-token KL. The post's evaluation text is not
ours, so some of the next-token gap could be the sample. The attention-pattern gap is far outside
that spread.

That turned out to matter (part 8). On 192 sequences this run never read, it scores 0.250 / 0.0082, against
0.253 / 0.0088 on the 24 held-out documents. Against the post's row that is 25% and 32% worse in place of 27%
and 42%. So about ten points of the next-token gap may be our sample of 24 documents, and almost none of the
attention-pattern gap. The post's own evaluation text is unknown, so this is a bound on one cause, not a
like-for-like figure.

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

### Lowering the KL (the current goal)

The aim since 17:15 on 2026-12-27: the lowest KL to the original model at the post's 7% cap, with the
full design (256 neurons per head). Each idea gets a 10M-token-step screen against the same baseline
(0.379 / 0.0141, 11.9 neurons firing per token); what wins gets a 100M run before it is believed.
Seed 0 throughout, one seed each; two seeds of the baseline differ by about 1%.

**1. What the screens found** (`runs/kl_r1`, `runs/kl_r2`; 10M token-steps each).

| Change from the baseline | Attention-pattern KL | Next-token KL | Neurons firing | Against the baseline |
|---|---|---|---|---|
| none (batch 8, lr 6e-4) | 0.379 | 0.0141 | 11.9 | |
| **inputs standardised on both sides** (`--pin qk`) | **0.267** | **0.0096** | 16.7 | **-30% / -32%** |
| keys standardised only (`--pin k`) | 0.334 | 0.0126 | 14.3 | -12% / -10% |
| standardised, with the no-shrinkage activation (`--act jump`) | 0.317 | 0.0119 | 14.0 | -16% / -16% |
| batch 2 at twice the learning rate | 0.349 | 0.0129 | 9.8 | -8% / -8% |
| batch 2, twice the rate, output weight 3x | 0.357 | 0.0117 | 9.9 | -6% / -17% |
| output term weighted 3x / 10x | 0.385 / 0.395 | 0.0129 / 0.0120 | 12.2 / 12.8 | +2% / -8%, +4% / -15% |
| Muon optimizer for the matrices (best of three rates) | 0.393 | 0.0147 | 9.0 | +4% / +5% |
| weight matrices held at their starting size (`--fix-norm`) | 0.377 | 0.0139 | 11.9 | no change |

- **Standardising is the one large gain.** Before a neuron's threshold is applied, its input is rescaled
  so that over tokens it has mean 0 and spread 1. The threshold then sets how often the neuron fires
  directly, whatever happens to the weights. This is the post's "K-pinning", which it applies to keys;
  applying it to queries as well is this repo's extension and is worth twice as much again. It is batch
  normalisation of the neuron's input, a method from 2015, not a new idea. After training it is folded
  into the weights, so the saved neurons are plain ReLU neurons of the same form as before.
- **More updates per token help a little**, if the learning rate rises with them (batch 2, twice the
  rate: 8% better). Not yet tried together with standardising.
- **The loss weight trades one KL for the other.** Weighting the output term more buys next-token KL
  (the number that means capability lost) with attention-pattern KL.
- **Muon, fixed weight sizes and the no-shrinkage activation did not help** at the settings tried. The
  Muon here is the plain one applied per head, not the post's variant.

**2. Why standardising helps: two effects of about equal size** (`analysis/firing_rates.py`).

- **The baseline leaves a third of its firing allowance unused, because the cap is enforced on a noisy
  measurement.** The penalty looks at each neuron's firing rate on one batch. That rate moves by about
  1 percentage point from batch to batch, so a neuron averaging 7% would be over the cap, and pushed
  down, on half its batches. Neurons settle where they are rarely over: 4.7% after 10M token-steps and
  5.2% after 100M. Every unstandardised run sits 2.1 to 2.9 standard deviations of that noise under its
  cap, at a 7% cap or a 10% one, and a small batch (more noise) sits lower still.
- **Standardising on each batch removes most of the noise** (0.27 points instead of 0.98), so neurons
  can sit at 6.5% and the layer fires 16.7 neurons per token instead of 11.9, under the same rule.
- **That is half the gain.** By the firing-count line of part 6 above, firing 16.7 instead of 11.9
  is worth about 15%. The cleanest matched pair is the unstandardised run at a 10% cap, which fires
  the same number of neurons: the standardised run at 7% is 16% / 18% better than it. So the rest is
  better neurons at equal firing, not more firing.
- **The cap is respected on average, and exactly if asked.** Standardised neurons sit at the cap, so
  on text the run never saw about one neuron in eight is slightly over 7% (the largest at 8.0%); no
  baseline neuron is. Lowering those neurons' thresholds until each fires on exactly 7%
  (`--trim`) changes attention-pattern KL from 0.2673 to 0.2678.

**3. The full-length run** (`runs/kl_100M/pin_qk`: 100M token-steps, seed 0, 7% cap).

| Run | Attention-pattern KL | Next-token KL | Neurons firing (Q / K) |
|---|---|---|---|
| Baseline | 0.253 | 0.0088 | 13.2 / 13.4 |
| **Inputs standardised on both sides** | **0.196** | **0.0068** | 16.9 / 16.7 |
| The same, every neuron trimmed to the cap | 0.196 | 0.0068 | 16.6 / 16.2 |
| The post's row | 0.200 | 0.0062 | not given here |

- **23% better than the baseline on both numbers** (22.7% / 22.4%), with no dead neurons. It passed
  the baseline's final result after 20M token-steps (0.235 / 0.0084) and was still falling slowly at
  the end (0.1969 to 0.1956 over the last 10M).
- **The lead is smaller than in the short screen** (30% / 32% there). With more training the
  baseline's neurons creep towards the cap (median rate 4.7% at 10M, 5.2% at 100M), which closes
  part of it.
- **About half of the gain is again firing more.** 16.8 neurons against 13.3 is worth about 10% by
  the firing-count line (slope taken from the 5% and 7% baselines at this length); the other 14% is
  better neurons at equal firing. There is no equal-firing matched pair at this length, so the split
  rests on that line.
- **The result does not depend on neurons over the cap.** On 200 cached sequences 11.7% of query
  neurons and 4.5% of key neurons fire above 7% (the largest at 7.9%). Lowering those 574 thresholds
  until each neuron fires on exactly 7% gives 0.1959 / 0.00683 against 0.1956 / 0.00682. One caveat:
  a 100M run has seen every cached sequence, so these rates were counted on text it trained on.
- **Every head improves, by about the same amount** (`analysis/per_head_kl.py`): 20% to 29% on each of the 16
  query heads, and the whole spread of per-row KL moves down together (median 0.206 to 0.161, 99th percentile
  0.92 to 0.70). So this is a uniform gain, not a few repaired heads.
- **The neurons look about as specific as before, by a crude measure** (`analysis/explorer_stats.py`). For
  half of the neurons that matter in the sampled scores, the most common token accounts for under 7% of the
  200 strongest firings, in both runs; 4.8% are one-word neurons (plain run: 3.5%). Seven cards read from each run
  looked alike. This sees tokens, not meanings, and is a first look only.
- **The price is denser scores** (`analysis/pair_metrics.py`). With more neurons firing, a strong attention
  link rests on about half again as many neuron pairs: 354 for 80% of its positive credit, against 240 for the
  plain run (the post reports 322), and the credits cancel a little more (1.60 against 1.46; the post: 1.60).
  The cap is a ceiling on each neuron, not a fixed sparsity, so a method that fills it is less sparse.
- **Against the post: level on attention-pattern KL (2% under), 10% above on next-token KL.** The
  baseline was 27% and 42% above. This is not a reproduction of the post's row: the post standardises
  keys only, uses its own optimizer and trains on fresh text; this run standardises both sides, uses
  AdamW and re-reads 16M tokens. Keys only was 12% / 10% better than the baseline in a 10M screen
  and has not had a full-length run.
- **It fits the training text a little more than the baseline does** (`analysis/seen_vs_unseen.py`,
  four groups of training sequences against the held-out documents). On training text its
  attention-pattern KL is 4.8% lower than on held-out text and its next-token KL 17% lower; for the
  baseline those are 2.8% and 10%. Put another way, the gain over the baseline is 24% to 25% and 27%
  to 31% on training text, and 23% / 22% on held-out text. So some of what is left of the gap to the
  post, mostly in next-token KL, may come from re-reading the same 16M tokens 6.25 times. That is a
  guess until a run on more text tests it.
  **Tested on 2026-12-28 (part 8): the guess was wrong.** Most of that difference is the held-out documents
  being harder text, not memory. Against text of the same kind that it never read, this run is 2.5% / 7.7%
  lower on its training text (the baseline: 1.7% / 4.3%), and for the best design halving the repetition
  did not improve next-token KL on new text.

**4. A second lead: the neurons have no way to produce a constant** (`analysis/constant_part.py`).

- Qwen3 normalises each head's query and key vector before the dot product, so only direction counts.
  After that normalisation, **half of each head's query vector and four fifths of its key vector is
  one constant vector**, the same on every token. It sets the head's default pattern and how sharp
  the pattern is.
- A neuron capped at 7% cannot supply a constant, and the module has no constant term. The trained
  neurons do not reproduce it: after 100M token-steps their vectors are at a cosine of 0.39 to 0.44
  to the original ones, and two thirds (queries) to five sixths (keys) of the difference is a single
  constant vector per head.
- **The missing constant is why training starts worse than uniform attention.** The starting KL is
  4.69 (uniform attention: 3.05). Adding one fixed vector per head takes it to 1.77 with no training.
- **This does not show the final KL would be lower.** The neurons reach 0.25 without a constant, by
  some other route whose cost is unknown, and adding the constant to an already trained checkpoint
  makes it much worse (2.16), as expected for neurons trained without one.
- A constant output vector is standard in sparse autoencoders (the decoder bias). It is not part of
  this method, so a run with it is a changed design: one always-on vector per head, 128 numbers,
  outside the firing cap (`--out-bias`, off by default).
- **Result of the 10M screens: it helps the plain design and not the standardised one.** Plain: 0.342 /
  0.0124 against 0.379 / 0.0141 (10% / 12% better, same firing count). Standardised: 0.276 / 0.0098 against
  0.267 / 0.0096 (3% / 2% worse, same firing count). With the constant the rebuilt vectors are much closer to
  the original ones (cosine 0.74 to 0.77 for queries and 0.93 to 0.94 for keys, against about 0.4), so the
  same patterns are reached by a more faithful route, but the best KL does not move. The constant barely
  changes during training (AdamW cannot move a vector of length 22 far in 1,220 steps), so what was tested is
  close to a fixed constant; a freely trained one is untested.

**5. Settings on the standardised design** (`runs/kl_r3`, 10M token-steps each, against 0.267 / 0.0096).

| Change | Attention-pattern KL | Next-token KL | Against the default |
|---|---|---|---|
| batch 2 at twice the learning rate | 0.237 | 0.0085 | -12% / -12% |
| twice the learning rate (1.2e-3) | 0.242 | 0.0088 | -9.5% / -8.6% |
| Muon for the matrices | 0.259 | 0.0094 | -3% / -2% |
| constant vector per head | 0.276 | 0.0098 | +3% / +2% |
| output term weighted 3x | 0.282 | 0.0092 | +6% / -4% |
| half the learning rate (3e-4) | 0.308 | 0.0110 | +15% / +15% |

All fire the same number of neurons (16.6 per token, 15.9 for batch 2), so these are like-for-like. The
default learning rate was too low for this design: the runs are short of steps, and standardising removed
the dead neurons that made larger steps unsafe before. A short run favours a high rate more than a long one
does, so the size of this gain at 100M token-steps is not known.

**6. Next: larger changes, not more settings** (Eric's direction, 2026-12-27 23:50). The settings above are
frozen at `--pin qk --lr 1.2e-3`, and each idea below is compared at equal firing per token:
a layer two or four times as wide with each neuron firing proportionally less often; an end-to-end
fine-tune on next-token KL; a hidden layer in the neurons' encoder; a router that sends each token to
one block of neurons (a mixture of experts); a controller that holds each neuron exactly at the cap. All
five exist in the sparse-autoencoder literature in some form; none has been tried on these neurons. Kept
for idle GPU time: a 100M run of the post's keys-only version as a matched control, and a run on a cache
twice the size to test the repeated-text guess (done on 2026-12-28, part 8).

Results so far (10M token-steps each, against 0.242 / 0.0088 with 16.6 neurons firing per token; ideas
tested without training are marked):

| Change | Result | Reading |
|---|---|---|
| 512 neurons per head at half the cap | 0.258 / 0.0092, 15.5 firing | About 3% worse at equal firing. More neurons do not help at a fixed number firing; the 1,024-neuron screen is dropped |
| Per-head sharpness correction (no training) | best scale is 1.00 for all 16 heads | No gain to be had. Dropped |
| A dedicated first-token score (no training) | 8% of the KL is the first-token-against-rest split | Could gain 8% at most. Dropped |
| A few always-on dense directions per head (no training, no neurons) | 32 directions per side: 0.32; 64: 0.13 | One sparse neuron is worth two or more dense directions, so a dense-plus-sparse hybrid is unlikely to pay. Not built |
| **Hidden layer of 1,024 in the encoder** (`--enc-hidden`) | **0.226 / 0.0085**, 16.2 firing | **About 8% / 4% better at equal firing.** The first larger change that is a real gain. 380% of the original size; a neuron's firing is no longer one linear read |
| Cap controller (`--cap-mode control`) | 0.229 / 0.0081 at 18.4 firing as trained; 0.233 trimmed to the cap, against 0.242 | 4% better once trimmed, which is the unused allowance and nothing more. As trained, most neurons end slightly over the cap |
| End-to-end fine-tune, output side only, lr 1e-3 | 0.206 / 0.0071 from 0.196 / 0.0068 | Worse: restarting a finished run at a high rate mostly adds noise. The gentler run is four rows down |
| Mixture of experts: 1,024 neurons in 4 routed blocks (`--experts`) | 0.309 / 0.0113, 13.2 firing, 854% of the original size | **Worse**: about 14% worse at equal firing, and it fires fewer neurons than allowed. The router kept all blocks in use. Matches the known result for sparse autoencoders |
| More firing for queries, less for keys, same total (`--rate-cap-k`) | 0.264 / 0.0090 | 9% worse |
| More firing for keys, less for queries, same total | 0.243 / 0.0090 | No change. The even split is at or near the best |
| Gentle end-to-end fine-tune of the output side (lr 5e-5, 1M tokens, from the 100M run) | next-token KL 0.00682 to 0.00676 | 1% better. With which neurons fire held fixed, there is nothing to gain. Shelved |
| **Hidden layer + cap controller** | 0.210 / 0.0079 as trained; **0.213 trimmed to the cap, against 0.242** | **12% better with the cap enforced.** The two gains add up. Best 10M design so far |
| Hidden layer four times as wide (4,096) | 0.223 / 0.0085, 15.9 firing | About 2% better than 1,024 at equal firing, at 2.3 times the size. Not worth it |
| **Second pass in which neurons act on each other** (`--lateral`) | **0.223 / 0.0080**, 16.5 firing, 238% of the original size | **8% / 9% better at equal firing: the best single change.** Known as learned iterative sparse coding (2010). What it learns is mostly a veto: neurons that fired cancel neurons with a similar reading (part 7) |
| Second pass + hidden layer | 0.217 / 0.0081, 16.2 firing, 404% | 3% better again on attention-pattern KL, slightly worse on next-token KL. The two overlap |
| **Second pass + cap controller** | 0.207 / 0.0073 as trained; **0.211 / 0.0074 trimmed to the cap, against 0.242 / 0.0088** | **13% / 16% better with the cap enforced: the best 10M design.** 238% of the original size. Its 100M run is part 7 |

**7. The best design at full length** (`runs/kl_100M/lat_capctl`: 100M token-steps, seed 0, 7% cap,
finished 2026-12-28 05:57). Standardised inputs, a second pass, the cap controller, learning rate 1.2e-3.

| Run (100M token-steps) | Attention-pattern KL | Next-token KL | Neurons firing (Q / K) | Size |
|---|---|---|---|---|
| Plain reproduction | 0.253 | 0.0088 | 13.0 / 12.9 | 213% |
| Standardised (part 3), trimmed to the cap | 0.196 | 0.0068 | 16.6 / 16.2 | 213% |
| The same at learning rate 1.2e-3 (the matched control), trimmed to the cap | 0.191 | 0.0066 | 16.6 / 16.3 | 213% |
| Second pass + controller, as trained | 0.155 | 0.0054 | 18.2 / 18.1 | 238% |
| **The same, every neuron trimmed to the cap** | **0.157** | **0.0055** | 17.5 / 17.5 | 238% |
| The post's row | 0.200 | 0.0062 | not given here | 213% |

What the second pass is: every neuron first makes a guess from its own read of the input, as before. Then
each neuron's input is adjusted by a learned amount for every other neuron of its head that fired in the
first guess, and the neurons fire again. Only the second firing is used. This is one step of learned
iterative sparse coding (LISTA, Gregor and LeCun 2010), a known method; using it for these neurons is new
here.

What the second pass turned out to do (`analysis/lateral_matrix.py` on 40 cached sequences and
`analysis/lateral_ablation.py` on the held-out documents, both on the trimmed checkpoint). It is mostly a
veto. A neuron fires in the end where its own reading of the input, plus what the other neurons add or take
away, passes its threshold.

- **Almost every firing is the neuron's own reading passing the threshold:** 97% of query firings and 98.5%
  of key firings. Only 3% / 1.5% fire because other neurons pushed them up.
- **What the other neurons do is cancel.** On their own reading 21 neurons per token would fire. The others
  hold back 19% / 17% of those, which leaves the 17.5 that fire.
- **Who cancels whom follows the sparse-coding pattern.** A neuron is pushed down when a neuron with a similar
  reading fires and pushed up when one with an opposite reading fires (correlation between an adjustment and
  the similarity of the two readings: -0.64 for queries, -0.62 for keys). Only neurons that fired in the first
  guess send anything, and the first guess is strict: 14 neurons per token. Half of what a neuron receives
  comes from about 41 of the other 255.
- **The layer depends on the cancelling.** Switching parts off in the trained layer, with no retraining:

| Second pass, with a part switched off | Attention-pattern KL | Neurons firing (Q / K) |
|---|---|---|
| As trained | 0.157 | 17.8 / 17.8 |
| No neuron pushed up (negative adjustments only) | 0.192 (+22%) | 15.6 / 15.8 |
| No neuron held back (positive adjustments only) | 0.365 (+132%) | 23.8 / 23.3 |
| No adjustments at all (own reading only) | 0.368 (+134%) | 21.3 / 21.1 |

  This shows what the trained layer leans on, not what a layer trained without that part would reach: the
  matched control, trained with no second pass, gets 0.191, not 0.368.
- **What a veto looks like in the text** (`analysis/veto_examples.py`; 14 neuron pairs read on each side, so
  examples, not a count). In the most frequent ones the neuron doing the cancelling is the one for the kind of
  token at hand, and the cancelled neuron mostly fires on other words: a sentence-end neuron cancels a neuron
  for " for", " to", " required" at full stops; a neuron for " if", " can", " must" cancels one for " have",
  " were", " been" at " can" and " may". There the veto removes a firing that belonged to another neuron. A
  typical neuron is cancelled on 13% of the tokens where its own reading passes the threshold (90th
  percentile: 35% of them for query neurons, 28% for key neurons).

**Two corrections, both mine.** First I wrote here that the adjustments were mostly negative; that came from
the 10M screen's matrix (72% / 59% of entries negative, against 53% / 51% in this run). Then I wrote that the
second pass "recruits far more than it silences" and that the added firings were near misses tipped over by
other neurons. The counts behind that are right (the second pass silences 3% of the first guess, and 23% /
22% of the final firing was not in the first guess), but they compare against the first guess, which has its
own stricter threshold. Of those added firings, 87% / 94% pass the final threshold on the neuron's own
reading, without help. Measured against the neuron's own reading, the 10M and 100M runs do the same thing
(the 10M run holds back 36% / 25% and pushes up 3%); what changed with length is how strict the first guess is.

- **20% better than the previous best on both numbers** (19.7% / 19.8%, both trimmed to the cap), and 38%
  better than the plain reproduction. Ahead at every check from the first (10M: 0.212 against 0.268) and
  still falling at the end (0.1571 to 0.1547 over the last 10M).
- **The gain is the design, not the learning rate.** The matched control (`runs/kl_100M/pin_qk_lr1.2e-3`,
  finished 2026-12-28 07:50) is the previous best with the learning rate doubled and nothing else changed.
  It ends at 0.1909 / 0.00662 trimmed: 2.5% / 3.1% better than the previous best, at the same firing. The
  second pass with the controller is 17.6% / 17.3% better than the control (about 15% at equal firing).
  The two gains behave differently over a run. The learning-rate gain shrinks: 8.5% at the 10M check, 4.4% at
  30M, 2.5% at the end, so a higher rate gets there sooner and ends in nearly the same place. The design gain
  grows: 13% at 10M, 17% at 50M, 19% at the end (as trained). Because of the first, the planned screen of a
  further doubled rate was dropped.
- **The cap needs enforcing afterwards.** As trained, the controller leaves most neurons slightly over 7%
  (median 7.10% / 6.95%, largest 8.6%), firing 18.2 per token where 17.9 are allowed. Lowering 3,442
  thresholds until no neuron is over the cap costs 1.7% (0.1547 to 0.1573). Only the trimmed row counts.
- **Most of the gain is at equal firing.** The trimmed layer fires 6% more neurons per token than the
  previous best and the control, all within the cap. By the firing-count line that explains about 3 of the
  20 points.
- **Every head improves, by 18% to 25%,** and the spread over attention rows keeps its shape.
- **The model is intact:** next-token KL 0.0055 is a twelfth of what deleting this layer's attention
  costs (0.0625).
- **It is less sparse where it matters for reading.** 434 neuron pairs carry 80% of a strong link's score,
  against 354 for the previous best and 240 for the plain run (the post: 322), and the pairs pull against
  each other more (cancellation 1.92 against 1.60 and 1.46; the post: 1.60). The number of neurons firing
  at each end of a link is unchanged, so the same neurons are being combined in a more tangled way.
- **A neuron is somewhat harder to explain.** In the plain design a neuron fires when one weighted sum of
  the input passes a threshold. Here that is still true of 97% to 98% of its firings, but about 18% of the
  times its own sum passes the threshold, other neurons of its head cancel it, so "why did it not fire here"
  now has a second kind of answer. A first look at
  what the neurons fire on (`analysis/explorer_stats.py`: the most common token is 7.5% of a typical
  neuron's strongest firings, against 7.0% for both earlier runs; seven cards read from each) shows no
  difference in kind, which is weak evidence. Whether they still mean one thing each is open.
- **It does not fit the training text more than the control does** (corrected on 2026-12-28, part 8). On
  training text its next-token KL is 22% lower than on the held-out documents (attention-pattern KL 4.7%
  lower); the previous best and the control had 17% and 4.8%, the plain run 10% and 2.8%. I first read that as
  the second pass and controller memorising more. Measured against text of the same kind that the run never
  read, the best run is 2.8% / 8.6% lower on its training text and the control 2.7% / 6.9%, which is the same
  within the error of about 1 point. The rest of the 22% is the held-out documents being harder text.
- **What this cannot show.** The second pass and the controller apart at this length: the control
  separates only the learning rate. At 10M the second pass alone gave 8% / 9%, the controller alone 4% once
  trimmed, and both 13% / 16% (part 6). One seed for every row. And "below the
  post's row" is not a like-for-like claim: the post's numbers are from its own held-out text and a
  smaller, single-pass design.

**8. More text, and what the 24 held-out documents are worth** (`runs/kl_100M/lat_capctl_32M`: the best design
again, 100M token-steps, seed 0, 7% cap, trained on a cache of 32M tokens in place of 16M, so each token is read
3.1 times in place of 6.25; 2026-12-28 09:15 to 11:06, no early stop).

| The best design, trimmed to the cap | 24 held-out documents | 192 fresh sequences that neither run read |
|---|---|---|
| trained on the 16M-token cache | 0.1573 / 0.00548 | 0.1541 / 0.00478 |
| trained on the 32M-token cache | 0.1565 / 0.00532 | 0.1533 / 0.00478 |
| change | -0.5% / -2.8% | -0.56% / +0.1% (standard errors 0.03 / 0.45 points) |

- **Repetition was not the limit.** Written down before the run: if re-reading costs held-out KL, the held-out
  numbers should fall and the gap to training text should shrink. Held-out KL hardly moved, and on eight times
  more unseen text the next-token gain is zero. The 0.6% on attention-pattern KL is consistent across all
  eight groups of text, but it is also the size of the difference between the two runs at their first eval
  (0.7%), before either had repeated anything, so it may be the order of the data and not its amount.
- **A large sample of unseen text for the first time.** The second half of the 32M cache is text cut exactly
  like training text that the four earlier full runs never read. Until now the only unseen text was the 24
  held-out documents. Each run on three kinds of text (`analysis/seen_vs_unseen.py --row-range`; 192
  sequences per column except the first, the same rows for every run):

  | Run (100M token-steps, 16M cache) | 24 held-out documents | Never read | Trained on | Lower on trained-on text, text difference taken out |
  |---|---|---|---|---|
  | plain reproduction | 0.2531 / 0.00879 | 0.2504 / 0.00817 | 0.2416 / 0.00760 | 1.7% / 4.3% |
  | standardised | 0.1959 / 0.00683 | 0.1918 / 0.00600 | 0.1835 / 0.00538 | 2.5% / 7.7% |
  | matched control (learning rate doubled) | 0.1909 / 0.00662 | 0.1869 / 0.00580 | 0.1785 / 0.00525 | 2.7% / 6.9% |
  | second pass + controller | 0.1573 / 0.00548 | 0.1542 / 0.00464 | 0.1471 / 0.00412 | 2.8% / 8.6% |

  The last column divides out the difference between the two samples of text, using the 32M-cache run, which
  read both halves equally often. Its standard errors are 0.1 to 0.4 points on attention-pattern KL and about
  1 point on next-token KL.
- **Memory of re-read text is real, small, and does not carry over.** The standardised designs remember one
  and a half to two times as much as the plain one. It scales with the number of readings: the 32M-cache run,
  which read each token half as often, is 1.3% / 4.4% lower on text it read, about half of 2.8% / 8.6%. And it
  is worth nothing on new text, as the first table shows.
- **The design gains hold on eight times more unseen text**, compared group by group on the same rows
  (standard errors under 1 point): standardised against plain -23.4% / -26.6% (on the held-out documents
  -22.6% / -22.3%); the learning rate alone -2.5% / -3.3% (-2.5% / -3.1%); second pass with controller
  against the control -17.5% / -20.1% (-17.6% / -17.3%); best against plain -38.4% / -43.3% (-37.9% /
  -37.7%). The attention-pattern gains agree to within a point. The next-token gains of the two design
  changes are 3 to 4 points larger on the larger sample.
- **The 24 held-out documents are a hard sample for next-token KL.** Four samples of 192 unseen sequences
  put the best run at 0.152 to 0.154 and 0.0045 to 0.0048; the held-out documents give 0.157 / 0.0055, which
  is 2% and 15% to 18% higher. Every run shows it (plain 1% / 8%, standardised and control 2% / 14%). Two
  explanations were checked and ruled out. It is not that held-out documents are all openings of documents
  while training sequences are every 1,024-token chunk (`analysis/doc_chunks.py` marks which is which; 53.5%
  of training sequences are openings): on never-read text the best run scores 0.1532 / 0.00471 on openings and
  0.1521 / 0.00449 on later chunks. And it is not a few bad documents: scored one at a time, the median
  held-out document is at 0.0054 and the three highest at 0.0081 to 0.0083. A group of 24 documents moves
  next-token KL by 6% to 7% either way, so a set this far out (2 to 2.8 of those) turns up a few times in a
  hundred by chance. Whether it is chance or something about the first documents of the dataset's stream, I
  cannot tell.
- **What this changes in how to read this report.** Every row is quoted on the same 24 documents, so
  comparisons between rows stand, and they were re-checked above. As absolute numbers, the next-token KLs
  here are about 15% higher than on typical text for the improved designs (8% for the plain run), and the
  attention-pattern KLs about 2% higher. From now on a full run is also read on the 192 fresh sequences
  (`analysis/seen_vs_unseen.py RUN --cache DIR --fresh`), which no run on either cache has read.
- **A third correction, mine.** In parts 3 and 7 I read the difference between held-out and training text as
  the run fitting its training text, and wrote that the second pass and controller fit it more. That
  difference mixed the hard held-out sample (13 to 15 points for the best run) with memory (the rest). Both
  passages are corrected in place.
- **What this cannot show.** Whether text that is never repeated, or far more than 32M tokens, trains
  better: both caches repeat. One seed per run. The fresh sequences follow the cache in the same stream, so
  they are the same kind of web text, not a different distribution.
- **Next** (started 2026-12-28 13:07): the same design for 200M token-steps on the 32M cache. With repetition
  ruled out, training length is the cheapest unknown left among the options that exist. From 10M to 100M this
  design gained 8.4% / 8.6% per doubling; I expect 4% to 8% from this one, and under 3% would say more steps
  are not a lever for this design at this size. Result: part 9.

**9. Twice the length, five ideas checked against the data before building, and a fine-tune through the rest of
the model** (2026-12-28).

*Twice the length* (`runs/kl_200M/lat_capctl_32M`, 13:07 to 16:55, against `runs/kl_100M/lat_capctl_32M`, the same
in everything but length; both trimmed to the cap, firing 17.7 / 17.5 per token in both):

| Best design, cap enforced | 100M token-steps | 200M token-steps | Change |
|---|---|---|---|
| 24 held-out documents | 0.1565 / 0.00532 | 0.1521 / 0.00514 | -2.8% / -3.5% |
| 192 fresh sequences, paired | 0.1533 / 0.00478 | 0.1492 / 0.00458 | -2.65% (SE 0.04) / -4.0% (SE 0.4) |

- **Doubling the training buys about 3% / 4%.** I had written 4% to 8% beforehand, and that under 3% would mean
  more steps are not a lever. Attention-pattern KL is under 3% on every reading. From 10M to 100M the same design
  gained 8.4% / 8.6% per doubling, so the returns more than halved within one more doubling.
- It is the lowest row in this report, at twice the training of every other row. One seed, and a run twice as long
  is not the 100M run continued (the schedule stretches with it).
- Eric's comment on this run and the larger-cache run of part 8: redundant testing, and what he wants is ideas that
  differ in kind, not more of a setting. The larger-cache run did settle a question this report had left open
  (repetition) and gave the fresh-text sample; this one only confirms a trend. No more runs of this kind.

*Five ideas, each tested against results already saved or one measurement on the best 100M run
(`runs/kl_100M/lat_capctl`, `ckpt_trimmed.pt`), with no training. All five are dropped.*

| Idea | What the data says | Source |
|---|---|---|
| Move neurons from easy heads to hard ones | Per-head KL runs from 0.060 to 0.252, but with KL following (neurons firing)^-0.49 the best split of the same total predicts 2.1% lower mean KL | `runs/per_head_kl_kl_100M_lat_capctl.json` |
| Fix the worst attention rows | The worst tenth of rows holds 26% of the KL (median row 0.130, mean 0.157). The error is everywhere a little | the same file |
| More than 128 internal dimensions per head (possible, because both sides of the dot product are replaced) | The neurons' write directions do not fill the 128 they have: 90% of their energy sits in 50 (queries) and 48 (keys) dimensions, where random directions would use 85 | the checkpoint's `D` |
| Query neurons that see which key neurons fired earlier, so they stay silent when there is nothing to find | About a tenth of query firings are idle, not a third: removing the least useful 10% at once costs 0.9%, 20% costs 5.6%, 30% costs 13.6% (random removal: 18%, 41%, 71%) | `analysis/idle_firings.py`, `runs/idle_firings_kl_100M_lat_capctl.json` |
| Give every token about the same number of firing neurons | Rows with few firing neurons are the good ones (mean KL 0.103 with under 8 firing, 0.239 with 30 or more). The layer already puts more neurons on spread-out rows | scratch check, 12 held-out documents |

- **What the checks add up to.** The remaining error is a broad floor, not a defect in one place: no head, row or
  group of neurons stands out, and the layer already spends its firing where rows are hard. A useful change has to
  make each firing count for more.
- **Firings lean on each other.** Removed one at a time, 31% of query firings leave their row no worse against the
  original. Removed together, the 30% with the least single-firing benefit cost 27%. So crediting single firings
  (or single neuron pairs) overstates what is spare, which fits the cancellation of 1.92 in part 7.
- **Idleness is not a property of some neurons.** The idle share per neuron runs from 8% to 19% (10th to 90th
  percentile), so there is no set of wasteful neurons to re-seed.
- Two builds were started and stopped within minutes on the same day, before these checks: more refinement passes
  (a setting of the second pass, and the reading step already shows shrinking returns), and neurons that write to
  every head of their side (each head would receive about 290 active neurons in place of 18, the same trade as a
  looser cap).
- What these checks cannot show: none of them retrains anything. They say where the trained layer has no slack,
  not what a layer trained under a different rule would do.

*A fine-tune through the rest of the model* (`runs/e2e/all_capctl_lr5e-5`, 19:15 to 21:01, read by 21:52). The
local training never sees what the model does with the layer's output. This stage does: it starts from the best
100M run and trains every neuron parameter for 2M tokens on next-token KL itself (weight 50) plus the two local
terms, at a low learning rate (5e-5), 2 sequences per step, with the controller holding the cap. The idea is known
from sparse-autoencoder work (end-to-end dictionary learning). Expected beforehand: next-token KL lower,
attention-pattern KL level or slightly higher.

| Cap enforced | The run it started from | Fine-tuned | Change |
|---|---|---|---|
| 24 held-out documents | 0.1573 / 0.00548 | 0.1654 / 0.00575 | +5.2% / +5.0% |
| 192 fresh sequences, paired | 0.1541 / 0.00478 | 0.1620 / 0.00501 | +5.1% (SE 0.08) / +5.0% (SE 0.3) |
| Neurons firing per token, queries / keys | 17.50 / 17.45 | 16.97 / 16.98 | -3.0% / -2.7% |

- **Both numbers are 5% worse, in every one of the 8 fresh groups.** The expectation was wrong on next-token KL.
  The first evaluation reproduced the starting run exactly, so this is the fine-tune and not a loading error, and
  the numbers were already worse at the first check, a quarter of the way in.
- **About 1.4 points of the 5 are firing.** At 2 sequences per step the controller held single neurons less
  tightly than in ordinary training (16% of query neurons more than a tenth over the cap, against 6%), so
  enforcing the cap took off more firing and left 2.9% fewer neurons firing. About 3.5% is a loss at equal firing.
- **Why is not known, because no control was run.** Three candidates: noisy steps at 2 sequences each moving a
  finished layer off its optimum (what the fast output-side fine-tune of part 6 showed), the controller's noise at
  this batch size, or the next-token term pulling against the local terms. The same fine-tune with the learning
  rate at zero (the controller alone, about 25 minutes) or without the next-token term (about 100 minutes) would
  separate them. Neither was run; a control was planned only for a gain.
- What it shows: with the three output-side settings of part 6, four short fine-tunes and no gain, so this stage is
  not a lever at 2 sequences per step. What it does not: whether training with the next-token term from the start,
  at a full batch, would help. At 337 tokens per second that is about 80 hours per 100M tokens on this machine.

*The trade-off behind the whole section* (Eric's point, 2026-12-28). The cap is the same 7% in every row, but a
design that fills the cap, or that makes neurons cancel each other, gives denser scores:

| Design, 100M token-steps | Neurons firing per token | Pairs for 80% of a strong link | Cancellation | Attention-pattern KL |
|---|---|---|---|---|
| Plain | 13.0 | 240 | 1.46 | 0.253 |
| Standardised | 16.6 | 354 | 1.60 | 0.196 |
| Second pass + controller | 17.5 | 434 | 1.92 | 0.157 |
| The post | not given | 322 | 1.60 | 0.200 |

By the firing-count line, firing 17.5 in place of 13.0 accounts for about 13% of the 38% gain, and the remaining
29% is at equal firing (the two multiply). But equal firing is not equal readability: the second pass barely fires more than the
standardised design and still raises the pair count from 354 to 434. So "lowest KL" is the wrong target alone. The
comparison that would settle whether the best design is an improvement or a slide along the trade-off is the best
design at a lower cap, set so that its pair count comes down to the plain run's 240, against the plain run's 0.253.
It has not been run.

Built on 2026-12-27: `finetune_e2e.py`, a fine-tuning stage that trains on the model's final output
directly (end-to-end, known from sparse-autoencoder work). It targets next-token KL itself and needs the
whole model in the loop, so it is slow (about 700 tokens per second here, against 16,700 for ordinary
training) and is used as a short stage after ordinary training. Its first GPU run reproduced the starting
numbers exactly; the two real runs of the output side are in the table in part 6 (no gain), and the run of every
neuron parameter is in part 9 (5% worse).

## How this differs from the post

- **Repeated data.** Layer inputs for 16M tokens are saved once and reused, so a 100M-token-step run
  makes 6.25 passes over the same 16M tokens. Evaluation is always on documents never trained on. Measured
  on 2026-12-28 with a cache twice the size: halving the repetition changes next-token KL on new text by
  nothing and attention-pattern KL by 0.6% ("Lowering the KL", part 8).
- **Optimizer.** AdamW here for everything. The post uses NorMuonH per head for the weight matrices
  (orthogonalised updates, each head's matrix held at its starting norm) and AdamW for biases and gains.
  A plain per-head Muon was screened and was worse than AdamW.
- **Standardising of key pre-activations** (the post's K-pinning) is not in the reproduction runs. It
  now exists as an option and is the first result of "Lowering the KL": applied to both sides, a
  100M run reaches 0.196 / 0.0068.
- **The best run here is a different design from the post's.** It adds a second pass among the neurons
  and a controller on firing rates, and is 238% of the original query and key size against 213%.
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

Everything up to 17:35 on 2026-12-27 is on `main` (pushed).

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
  original model's strong links at every layer.
- `analysis/reading_path.py`, `analysis/token_only.py`: where a cheaper reader could come from, and the
  counting baseline.
- 128 tests pass (`bash scripts/check.sh`), all on toy models.

## How to look at it

- Open `docs/explainer/index.html` in a browser. It is built from seed 0's final checkpoint: pick a
  word and read its attention score as a list of neuron pairs.
- `docs/LOG.md` has every run with its command and numbers.
- `python3 analysis/summary.py` prints one line per run (design, size, tokens, both KLs); add a word
  to filter, for example `python3 analysis/summary.py cost`.
