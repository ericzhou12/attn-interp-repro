# Report: query and key neurons on one layer of Qwen3-1.7B

Last updated: 2026-12-31. This is the short version: the main result of every experiment and what limits it.
The long version, with every table, the per-run detail and the corrections made along the way, is
[REPORT_FULL.md](REPORT_FULL.md) (frozen at 2026-12-28). Every run's command, data and numbers are in
[LOG.md](LOG.md).

**What was done.** An attention head scores each earlier word with a dot product of a query vector and a key
vector. Following Goodfire's post "Neuron-Based Attention Might Just Work", the two matrices that make those
vectors in layer 12 of Qwen3-1.7B were replaced by sparse neurons: 256 per head, each allowed to fire on at
most 7% of tokens (the cap). A score then becomes a sum of credits, one for each pair of a query neuron and a
key neuron that both fire. The neurons are trained to copy the original layer. Every number below is from the
real Qwen3-1.7B weights; none is from a toy model.

## How to read the numbers

- **Two numbers per run, written A / B.** A is attention-pattern KL: how far the rebuilt layer's attention
  patterns are from the original layer's. B is next-token KL: how much the whole model's next-word
  predictions move when the rebuilt layer is swapped in. Lower is closer for both.
- **Text.** 24 held-out documents of 1,024 tokens, unless a number says "fresh text", which is 192 sequences
  that no run has read.
- **Length.** A full run is 100M token-steps (16M cached tokens read 6.25 times, about 2 hours). A screen is
  10M token-steps. One seed unless said.
- **Trimmed to the cap.** After training, each neuron that fires above 7% is turned down until it fires on
  exactly 7%. For the designs that sit at the cap, only the trimmed number is quoted.
- **Size** is a share of this layer's original query and key matrices. The post's design is 213%, which at
  every layer would add about 11.5% to the whole model.

**Scale** (`analysis/controls.py`, same documents). Making every head attend uniformly gives 3.05 / 0.085.
Deleting this layer's attention block altogether costs only 0.0625 on B. So B is best read as a share of
0.0625: 14% for the plain reproduction (0.0088) and 9% for the best design (0.0055).

![What changing this layer costs](figures/scale.svg)

## The main rows

All at the 7% cap and seed 0, and 100M token-steps unless the row says otherwise.

| Run | A / B | Neurons firing per token | Size | Pairs for 80% of a strong link |
|---|---|---|---|---|
| The post's row | 0.200 / 0.0062 | not given | 213% | 322 |
| Plain reproduction (seed 1 agrees within 1%) | 0.253 / 0.0088 | 13.0 | 213% | 240 |
| Inputs standardised on both sides | 0.196 / 0.0068 | 16.6 | 213% | 354 |
| The same with the learning rate doubled (matched control) | 0.191 / 0.0066 | 16.6 | 213% | not measured |
| **Second pass + cap controller on top (the best design)** | **0.157 / 0.0055** | 17.5 | 238% | 434 |
| The best design at 200M token-steps, on a 32M-token cache | 0.152 / 0.0051 | 17.6 | 238% | not measured |
| Cheapest design that holds (rank-64 reader, projection frozen) | 0.330 / 0.0119 | 12.7 | 69% | 254 |

The last column is how many neuron pairs it takes to carry 80% of the credit behind a strong attention link.
More pairs means a score is harder to read (section 7).

## 1. Reproducing the post's two rows

| | Here | The post | Gap |
|---|---|---|---|
| 7% cap (seeds 0 and 1) | 0.253 / 0.0088 and 0.253 / 0.0089 | 0.200 / 0.0062 | 27% / 42% worse |
| 5% cap (seed 0) | 0.297 / 0.0105 | 0.237 / 0.0074 | 25% / 42% worse |

- **The step between the rows reproduces; the level does not.** Tightening the cap from 7% to 5% costs 17% /
  19% here and 18.5% / 19% in the post.
- No neuron is dead at 7%, and the busiest fires on 7.2% of tokens, so the cap holds.

### The gap to the post

Logged and left alone. Nothing was tuned to close it.

- **Ruled out:** seed noise (the seeds agree within 1%), the cap (the gap is the same at both), and
  re-reading the cached text (the run scores only 1.7% / 4.3% better on text it trained on than on unseen text
  of the same kind).
- **Partly the evaluation text.** The 24 held-out documents are a hard sample for next-token KL (section 6).
  On fresh text the plain run scores 0.250 / 0.0082, which is 25% / 32% above the post's row.
- **The training recipe differs.** Checked against the post's appendix on 2026-12-27: the neurons, the
  starting point, the objective, the budget and the evaluation match. The post uses a different optimizer for
  the weight matrices (here AdamW), standardises the key neurons' inputs during training (not done in these
  runs) and has a slightly different schedule. It does not give the learning rate, batch size, loss weights
  or training text, so those are guesses here. Verdict: the same method, trained with a different recipe.
- **Standardising closes most of it, but that is not the post's recipe.** With inputs standardised on both
  sides the gap is -2% / +10% (section 5). The post standardises keys only, which gave a third of that gain
  in a 10M screen and has no full run. The post's optimizer in its own form is untested.
- **Guessed settings move the result by a few percent.** The learning rate (6e-4) came from a 5M-token check
  of three values. A quarter of the batch size was 3.5% / 5% better in a 10M screen.

## 2. Two-seed stability

The post's question: does a second run from another seed contain the same neurons? A neuron has a twin if a
neuron of the same head in the other run fires in step with it (correlation above 0.7).

| | Query neurons with a twin | Key neurons with a twin |
|---|---|---|
| After training, seeds 0 and 1 | 19.1% | 26.4% |
| The post | 21.1% | 17.1% |
| Control: before any training | 47.2% | 40.6% |

![Closest twin in a second run](figures/stability.svg)

- **The control undercuts the number.** Both runs start from the same decomposition (ICA) of the same inputs,
  so they agree more before training than after it.
- **76% / 78% of the twins after training are the same two neurons that were twins at the start.** Twins that
  were not twins at the start are 3.1% / 5.0% of neurons, which is the level of chance: neurons from an
  unrelated head pass the same test 2.5% / 5.5% of the time.
- **The neurons did change.** Only 2% / 9% still fire like their starting selves. The pairs started as near
  copies and then moved the same way in both runs.
- **What it shows:** two runs from a shared start stay partly in step. **What it does not show:** that
  training finds the same neurons twice. That needs a run from a different kind of start, which has not been
  done. The post does not report this control, so the same question applies to its number.
- One pair of seeds and one threshold. The key-side number is higher than the post's, and that is unexplained.

## 3. How a score is built

- **Scores are not short lists.** About 177 neuron pairs are active per score in the plain run. For a word's
  most-attended earlier word, the largest pair carries 6% of the positive credit, the top five 21% and the
  top forty 69% (medians). The credits add up to the score to within 1e-5.
- **The post's two pair metrics,** on links where a head puts at least 30% of its attention on one word:

| | Post, 7% | Here, 7% | Post, 5% | Here, 5% | Here, before training |
|---|---|---|---|---|---|
| Cancellation (1 = no pair works against the score) | 1.60 | 1.46 | 1.43 | 1.33 | 10.7 |
| Pairs for 80% of the positive credit (median) | 322 | 240 | 196 | 135 | 362 |

- **Scores here cancel less and need fewer pairs than the post reports.** That is a disagreement, and it is
  unexplained. The step from 7% to 5% goes the same way as in the post.
- **Caveats.** The post's appendix does not define the pair count, so ours is one reading of it. We find
  eight times as many strong links as the post counts on the same amount of text (31,563 against 3,935), and
  neighbouring layers do not explain it. Low cancellation is not a sign of a better copy: the cheap design
  cancels less (1.35) while copying the layer 30% worse.
- **Reading neurons by hand.** Of 14 randomly chosen neurons, about half had an obvious description (sentence
  ends, words for people, the last item of a list). That is an impression from their strongest firings, not
  a measurement.

## 4. Cutting the cost

Finished on 2026-12-27, when the goal changed to the lowest KL. The matrix each head reads its input through
is 200 of the design's 213 size points, so every idea here makes that reader cheaper. Every row comes
from a 100M run, except the one stopped at 50M.

| Design | Size | A / B | Verdict |
|---|---|---|---|
| Full design | 213% | 0.253 / 0.0088 | The target |
| Finished layer's reader cut to rank 96, nothing retrained | 97% | 0.424 / 0.0129 | A worst case for that cut. Removing neurons instead is far worse (192 of 256 kept: 0.57 to 1.33) |
| Rank-64 reader, its shared projection trained | 69% | 0.492 / 0.0187 | Fails: no better than its own 10M screen. The projection collapses towards one direction and 14% of key neurons die |
| The same at a third of the learning rate | 69% | stalled at 0.45, stopped at 50M | No collapse, but the same drift, only slower |
| **Rank-64 reader, projection frozen** | **69%** | **0.330 / 0.0119** | Holds. 30% / 35% worse than the full design at a third of its size |
| The same at a 10% cap | 69% | 0.272 / 0.0100 | 7% / 13.5% behind the full design, with 18 neurons firing per token in place of 13 |

- **What decides fidelity is how many neurons fire per token, not how many there are.** In 10M screens every
  full-reader design (128, 192 or 256 neurons, caps from 5% to 14%) falls on one line: twice the firing gives
  about 28% lower attention-pattern KL. The frozen cheap reader sits about 20% above that line at any firing
  count. Every later gain is checked against this line.
- **512 neurons looked like a win and were not.** At the same cap they beat the full design. With the cap
  halved so that equally many fire, they are no better than 256.
- **So size can be traded for sparsity, and the price is readability.** At a 14% cap a strong link rests on
  about three times as many pairs (620 against 211).
- **Two measurements without training.** One reading projection shared by all heads loses half of what a
  rank-64 projection per head loses (0.31 against 0.66); it was not built. Rebuilding attention from token
  identity alone, a counting baseline, gets 1.35 against the neurons' 0.25.

![Fidelity against how many neurons fire](figures/firing_count.svg)

- **Caveats.** The firing-count line and most design comparisons are 10M screens with one seed each (two
  repeats landed within 1%). A 10M screen hid the trained-projection failure, because its learning rate starts
  falling at 7.5M. The collapse was read from end-of-run checkpoints, so whether it caused the bad training
  or resulted from it is open. Fine-tuning a cut layer was stopped by a safety classifier and has not
  been run, so the cut row is a worst case only. Nobody has read the neurons of a looser-cap design.

## 5. Lowering the KL

The goal since 2026-12-27: the lowest KL at the 7% cap with 256 neurons per head. Each idea got a 10M screen
and was judged at equal firing. Winners got a full run.

**What helped.** Each row is measured against the row above it; the first against the plain reproduction.

| Change | 10M screen | Full run |
|---|---|---|
| Standardise each neuron's input on both sides, so its threshold sets its firing rate directly | -30% / -32% | 0.196 / 0.0068 (-23% / -22%) |
| Double the learning rate (1.2e-3) | -9.5% / -8.6% | 0.191 / 0.0066 (-2.5% / -3.1%) |
| A second pass among a head's neurons, plus a controller that holds each neuron at the cap | -13% / -16% | **0.157 / 0.0055** (-17.6% / -17.3%) |

- **None of the three is a new method.** Standardising is batch normalisation (2015), which the post applies
  to keys only. The second pass is one step of learned iterative sparse coding (LISTA, 2010). Using them on
  these neurons is what is new here.
- **Half of the standardising gain is firing more under the same cap.** The cap penalty acts on a noisy
  per-batch rate, so plain neurons settle near 5% under a 7% cap, and standardised neurons sit at the cap.
  The other half is at equal firing. All 16 heads improve, by 20% to 29%.
- **The best design is 38% better than the plain reproduction on both numbers,** and every head improves by
  18% to 25%. About 13% comes from firing more and about 29% is at equal firing (the two multiply).
- **The second pass is mostly a veto.** 97% / 98.5% of firings are a neuron's own reading passing its
  threshold. What the other neurons do is hold back 19% / 17% of would-be firings, and a neuron is held back
  when one with a similar reading fires. Switching the veto off in the trained layer takes A from 0.157 to
  0.365.
- **The learning-rate gain shrinks with length** (8.5% at 10M, 2.5% at the end) **and the design gain grows**
  (13% at 10M, 19% at the end).

**What was tried and not kept.** 10M screens at equal firing unless a row says otherwise.

| Idea | Result |
|---|---|
| Mixture of experts: 1,024 neurons in 4 routed blocks | About 14% worse, at 854% size |
| 512 neurons per head at half the cap | About 3% worse |
| A hidden layer in the neurons' encoder | 8% / 4% better, but 380% size, and on top of the second pass it adds 3% on A and nothing on B |
| Muon optimizer for the matrices (plain, not the post's variant) | 4% / 5% worse on the plain design, 3% / 2% better on the standardised one |
| Weight matrices held at their starting norm | No change |
| An activation without shrinkage | Worse than ReLU once inputs are standardised (0.317 against 0.267) |
| A constant vector per head | 10% / 12% better for the plain design, 3% / 2% worse for the standardised one |
| Output term weighted more | Trades one KL for the other |
| Uneven firing split between queries and keys | No change, or 9% worse |
| Measured without training: a sharpness correction per head, a dedicated first-token score, always-on dense directions | In that order: nothing to gain; 8% at most; unlikely to pay, since one sparse neuron is worth two or more dense directions |
| Twice the cached text (32M tokens), full run | -0.6% / no change on fresh text |
| Twice the training (200M token-steps) | -2.7% / -4.0% on fresh text |
| End-to-end fine-tune on next-token KL, four settings | From 1% better to 5% worse |

- **More text and more training are weak levers.** Halving the repetition changed nothing on next-token KL,
  so re-reading the cache is not the limit. Doubling the length bought about 3% / 4%, where each doubling
  from 10M to 100M had bought 8% to 9%. The 200M run is the lowest row in this report (0.152 / 0.0051, and
  0.149 / 0.0046 on fresh text).
- **The fine-tune through the rest of the model made the best run 5% worse on both numbers** with the cap
  enforced (2M tokens, every neuron parameter, worse in all 8 groups of fresh text). About 1.4 of the 5 points
  are fewer neurons firing after the trim. No control was run, so the cause is open: noisy steps at 2
  sequences each, the controller at that batch size, or the next-token term itself.
- **Five more ideas were checked against saved results and dropped before building.** Moving neurons from
  easy heads to hard ones (the best split predicts 2% lower KL). Aiming at the worst attention rows (the worst
  tenth holds only 26% of the KL). More than 128 internal dimensions per head (90% of what the neurons write
  sits in about 50 of the 128 they have). Query neurons that stay silent when no key matches (about a tenth
  of query firings are idle, not a third). Evening out the firing per token (rows with few firing neurons are
  already the good ones). Together they say the remaining error is a broad floor, not a defect in one place.
  None of these checks retrains anything.

## 6. What the evaluation text is worth

The 32M-token cache gave the first large sample of unseen text.

- **The 24 held-out documents are a hard sample.** On 192 fresh sequences the best run scores 0.154 / 0.0048,
  against 0.157 / 0.0055 on the held-out documents: about 2% and 15% higher. Every run shows it (plain: 1% /
  8%). It is not that held-out documents are all openings of documents, and it is not a few bad documents.
  Whether it is chance is open.
- **Comparisons between rows stand.** Every row is on the same 24 documents, and the design gains were
  re-checked on fresh text: best against plain is -38% / -43% there and -38% / -38% on the held-out documents.
- **Runs remember re-read text a little, and it does not carry over.** The best run is 2.8% / 8.6% better on
  text it trained on than on unseen text of the same kind (plain: 1.7% / 4.3%).

## 7. The trade against readability

Every row is at the same 7% cap, but the better designs use more of it and combine neurons in a more tangled
way. From the plain run to the standardised one to the best design, the pairs behind a strong link go 240,
354, 434 (the post: 322), and cancellation goes 1.46, 1.60, 1.92 (the post: 1.60), while A goes 0.253, 0.196,
0.157.

- **Equal firing is not equal readability.** The second pass barely fires more neurons than the standardised
  design (17.5 against 16.6) and still raises the pair count from 354 to 434.
- **Whether the best design is better at equal readability has not been measured.** The run that would settle
  it is the best design at a lower cap, set so that its pair count comes down to the plain run's 240, against
  the plain run's 0.253.
- **A neuron in the best design is somewhat harder to explain.** About 18% of the times its own reading
  passes the threshold, other neurons cancel it, so "why did it not fire here" has a second kind of answer.
- **By a crude measure the neurons look as specific as before.** The most common token is 7.5% of a typical
  neuron's strongest firings, against 7.0% in both earlier designs, and seven neurons read by hand from each
  run looked alike. That is weak evidence.

## Caveats that apply throughout

- **One layer of one model.** Nothing here tests other layers, or rebuilding every layer at once.
- **One seed for almost every row.** Only the plain 7% run has two. Two 10M screens repeated within 1%.
- **Comparisons with the post are not like for like.** Its text is unknown, its recipe differs, and the best
  design here is a different design from the post's (a second pass, 238% size).
- **All training text repeats.** Both caches are re-read. A run on text that is never repeated has not been
  done.
- **Absolute next-token KLs are about 15% high** for the improved designs (8% for the plain run), because of
  the held-out sample.
- **10M screens can mislead.** They hid the trained-projection failure, and they overstate gains that shrink
  with length (learning rate 9.5% to 2.5%, standardising 30% to 23%).
- **Switch-off tests have no retraining.** They show what the trained layer leans on, not what a layer
  trained without that part would reach.
- **The second pass and the controller are not separated at full length.** At 10M: 8% / 9% for the second
  pass alone, 4% for the controller alone, 13% / 16% together.
- **Readability is measured by proxies** (pair counts, cancellation, token statistics). Only a few dozen
  neurons were read by hand across all runs, and only their strongest firings.
- **Settings are first guesses** (batch size, loss weights, penalty weight), each worth a few percent.

## Not run

- The best design at a lower cap matched to the plain run's pair count (about 2 hours). It would settle
  section 7.
- Controls for the fine-tune: the same stage with the learning rate at zero (about 25 minutes), or without
  the next-token term (about 100 minutes).
- The post's keys-only standardising at full length, and the post's optimizer in its own form.
- A second seed of the best design, and a second 5% run, which its stability number would need.
- A stability run from a start that is not ICA.
- Fine-tuning from a cut layer (stopped by a safety classifier).
- One reading projection shared by all heads.

## Where to look

- [REPORT_FULL.md](REPORT_FULL.md): every table and the reasoning behind each step. [LOG.md](LOG.md): every
  run.
- [POST.md](POST.md): the same results written as a post.
- `docs/explainer/index.html`: pick a word and read its attention score as a list of neuron pairs.
- `python3 analysis/summary.py`: one line per run.
