---
title: "Neuron-Based Attention in Qwen"
date: "Dec 2026"
summary: "Can an attention layer be rebuilt out of sparse neurons on a small model without breaking it? Reproducing Goodfire's neuron-based attention on one layer of Qwen3-1.7B: the trends reproduce, the level does not, and pushing the KL ~38% lower at the same sparsity cap costs readability."
tags: ["research", "interpretability", "attention"]
minutes: 22
---

# Neuron-Based Attention in Qwen

## TLDR:

Can an attention layer be rebuilt out of sparse neurons on a small model without breaking it, and how much fidelity is left to gain at the same sparsity? I rebuilt the query and key projections of one attention layer of Qwen3-1.7B (layer 12) out of sparse ReLU neurons following the Goodfire post, so that every attention score becomes a sum over (query neuron, key neuron) pairs. The method works and the trends reproduce, i.e. tightening the firing cap from 7% to 5% costs the same here as it does in the post; however the level does not, my plain runs land at 0.253 attention-pattern KL and 0.0088 next-token KL vs the post's 0.200 and 0.0062.

After that I stopped reproducing and tried to lower the KL at the same 7% cap. Standardising each neuron's input before its threshold on both sides, adding a second pass where the neurons of a head adjust each other, and holding every neuron at the cap with a controller brings the layer to 0.157 / 0.0055 with the cap enforced on every neuron, which is ~38% better than the plain reproduction. The gains are not free though: each strong attention link ends up spread over more neuron pairs (434 vs 240), so this is a trade against how readable a score is. Fidelity also turns out to mostly follow how many neurons fire per token and not how many neurons there are, and longer training, more data, a mixture of experts, and end-to-end fine-tuning did not help.

## Intro & Background

An attention score is a dot product between a query vector and a key vector, both of which are dense, which makes it hard to say why one token looks at another. Goodfire's post replaces the query and key projections of a layer with sparse ReLU neurons. Each head gets a set of query neurons and a set of key neurons that read the residual stream, each neuron writes one fixed direction into its head's query or key vector when it fires, and a cap keeps every neuron firing on only a few percent of tokens. Since only a handful of neurons fire on any token, the score between two tokens can be itemized into credits, one per (query neuron, key neuron) pair that fired. For more background read the [Goodfire post](https://www.goodfire.com/research/neuron-based-attention-might-just-work)!

There are two numbers that measure how close the rebuilt layer is to the original, and I quote them together as attention-pattern KL / next-token KL throughout. Attention-pattern KL is how far the rebuilt layer's attention rows are from the original layer's, and next-token KL is how much the whole model's next-token predictions move when the rebuilt layer is swapped in. Neither has a scale on its own, so I also measured cruder edits to the same layer: making every head attend uniformly gives 3.05 / 0.085, and deleting the layer's attention block entirely costs 0.0625 nats of next-token KL.

![Figure 1](figures/scale.svg)

**Figure 1.** **Swapping in the rebuilt layer costs ~14% of what deleting the layer's attention costs.** Next-token KL on 24 held-out documents when layer 12's attention is changed, seed 0. The post's number is on its own text.

This led to the questions I had going in: Does the method reproduce on a small model with a simple training recipe? Do two seeds find the same neurons? And since swapping in the rebuilt layer is not lossless, how low can the KL be pushed at the same cap, and what does that cost?

## Setup

I used Qwen3-1.7B (28 layers) and rebuilt layer 12, the same model and layer as the Qwen experiment in the post. The layer has 16 query heads and 8 key heads of 128 dimensions each and every head gets 256 neurons, so 4,096 query neurons and 2,048 key neurons in total. A neuron is `z = ReLU(Wx + b)` and writes `z` times a unit-norm direction into its head's query or key vector. This costs 212.6% of the layer's original query and key weights (13.4M vs 6.3M parameters), and nearly all of that is the matrix each head uses to read the residual stream. If every layer were rebuilt this way it would add ~11.5% to the whole model.

Following the post, the neurons start from an ICA of each head's key vectors with every axis split into a +/- pair of neurons, and are trained locally to match the layer's attention pattern and the attention block's output, with a penalty on any neuron that fires above the cap. No logits are involved in training. At the start the rebuilt layer is actually worse than uniform attention (4.69 vs 3.05 attention-pattern KL). Each run is 100M token-steps with AdamW at a batch of 8 sequences of 1,024 tokens. Everything ran on one M5 Pro Mac (48 GB) with PyTorch MPS, so to make this feasible I cached the layer's inputs for 16M tokens of FineWeb once and trained from the cache, which means a 100M run re-reads the same text 6.25 times. One run takes ~2 hours this way.

All numbers are on 24 held-out documents of 1,024 tokens that no run trained on, at query positions from 32 on, same as the post. The recipe is not exactly the post's: the post uses its own optimizer for the weight matrices and standardises the key neurons' pre-activations during training, and it does not give the learning rate, batch size, loss weights or training text for this experiment, so those are my guesses. I did not tune anything to match the post's numbers. Most rows are one seed; the two seeds I ran of the plain recipe differ by under 1%. For the improved designs, numbers are quoted after every neuron's threshold is trimmed so that no neuron fires above the cap (referred to as cap enforced for this post).

## Results

### Reproducing the post's two rows

The plain method works on the small model. Swapping in the rebuilt layer moves the model's next-token predictions by 0.0088 nats, ~14% of what deleting the layer's attention costs, and no neuron is dead at the end of training.

| Run (100M token-steps) | Attention-pattern KL | Next-token KL |
|---|---|---|
| This repo, 7% cap (seeds 0 / 1) | 0.253 / 0.253 | 0.0088 / 0.0089 |
| The post, 7% cap | 0.200 | 0.0062 |
| This repo, 5% cap (seed 0) | 0.297 | 0.0105 |
| The post, 5% cap | 0.237 | 0.0074 |

However the level does not reproduce: my 7% runs are 27% / 42% worse than the post's row and the 5% run is 25% / 42% worse. This is not run-to-run noise since the two seeds agree to within 1%. What does reproduce is the step between the rows. Tightening the cap from 7% to 5% raises attention-pattern KL by 17% here vs 18.5% in the post, and next-token KL by 19% in both. The gap is therefore a roughly constant factor that does not move with the cap, which points at something the two rows share (optimizer, text, settings) and away from how the cap is enforced.

![Figure 2](figures/cap_rows.svg)

**Figure 2.** **A tighter cap costs the same here as in the post.** Final numbers after 100M token-steps on a log scale, where parallel lines mean the same percentage change. This repo on its held-out text (seed 0), the post on its own text.

### Two-seed stability

The post asks whether a second seed contains the same neurons: a neuron has a twin if some neuron of the same head in the other seed fires in step with it on held-out text (correlation above 0.7). Here 19.1% of query neurons and 26.4% of key neurons have a twin, vs 21.1% and 17.1% in the post.

The interesting part is the control. Before a single training step, the two runs already agree on 47.2% and 40.6% of neurons, because both start from an ICA of the same inputs and the ICA finds many of the same directions regardless of seed. Training then moves the runs apart. Following every neuron from its start to its trained state, 76% / 78% of the twins after training are the same two neurons that were already twins at the start, and twins that were not twins at the start (3.1% / 5.0% of neurons) are about as common as twins found in an unrelated head of the other run (2.5% / 5.5%). The neurons themselves did change though, only 2.3% / 9.2% still fire like their starting selves, so the twins started as near-copies and then changed in the same way in both runs.

![Figure 3](figures/stability.svg)

**Figure 3.** Each neuron's highest correlation with any neuron of the same head in the other seed, on 24,576 held-out tokens. Columns = after training, line = before any training. A neuron counts as having a twin above r = 0.7.

Thus this number shows that two runs from a shared start stay partly in step. It does not show that training finds the same neurons twice. The post reports the after-training number only, so the same question applies to its 21% and 17%.

### How a score is built

About 177 neuron pairs are active for a typical score (13.2 query neurons × 13.4 key neurons), and their credits add up to the score (checked to 1e-5). The credit is spread out: for each token's most-attended earlier token (not counting the first token), the largest pair carries 6% of the positive credit in the median case, the top five 21% and the top forty 69%. So scores are not short lists. Additionally, 76% of attention rows put their largest weight on the document's first token, which is where these heads rest when they have nothing to look for.

On the post's own pair metrics, measured over strong links (where a head of the original layer puts at least 30% of its attention on one earlier token), scores here cancel less and need fewer pairs than the post reports: cancellation is 1.46 vs 1.60, and 240 pairs are needed for 80% of a link's positive credit vs 322. The pair count is my reading of the metric since the post does not define it exactly. Before training the same layer has a cancellation of 10.7, so training is what makes the scores add up cleanly. I also find ~8x as many strong links as the post on the same amount of text (31,563 vs 3,935), and a neighbouring layer does not explain it. There is some more digging to be done here.

I read the strongest examples of 14 randomly chosen neurons. About half had an obvious description (sentence-ending punctuation; "you / people / children / the customer"; the last item of a list; words like bored, disappointed, intimidated) and the rest looked like a mix. This is an impression and not a measurement.

### Cutting the cost

I originally thought the size was a bigger deal than it is, so the first round of work was on making the layer cheaper. The reading matrix is 200 of the 212.6 points of size, so every idea here is a way to make it cheaper.

Giving each head's neurons a shared rank-64 projection to read from makes the layer 69% of the original query and key size, and it looked fine in short runs (~30% worse after 10M token-steps). Given the full 100M it ended at 0.492 / 0.0187, no better than its 10M run. The shared projection collapses towards a single direction during training, and a lower learning rate only slows this down. Freezing the projection fixes it: the same design ends at 0.330 / 0.0119, which is 30% / 35% worse than the full design at a third of the size. Without any retraining, the trained layer's reading matrix can also be cut to rank 96, which makes the layer smaller than the matrices it replaced and raises next-token KL from 0.0088 to 0.0129.

The more useful finding from this round is that what decides fidelity is mostly how many neurons fire per token, not how many neurons there are. In 10M-token-step runs every design with the full reader falls on one line when plotted against its firing count, whether it has 128, 192 or 256 neurons or a looser or tighter cap. Firing twice as many neurons lowers attention-pattern KL by ~28%. Doubling the neurons to 512 looked like a win (11% better than the full design at 88% of the size) until a matched control with the cap halved showed that it was only the doubled firing.

![Figure 4](figures/firing_count.svg)

**Figure 4.** **Fidelity follows how many neurons fire per token.** Each point is one design after 10M token-steps. Runs that share a reader are joined, whether they differ in neuron count or firing cap.

So size can be traded for sparsity. The cheap frozen reader at a 10% cap ends a full run at 0.272 / 0.0100 with ~18 neurons firing per token, 7% / 13.5% behind the full design at the 7% cap, at a third of the size. The later comparisons in this post therefore report the firing count next to the KL, since a design that just fires more is spending sparsity and has not improved.

One more control from this round: rebuilding the layer's attention from token identity alone (i.e. a lookup of which tokens attend to which) gives an attention-pattern KL of 1.35, where uniform attention gives 3.05 and the neurons 0.25. Counting tokens is not a substitute for reading the residual stream.

### Standardising the neurons' inputs

The full design at every layer would only add ~11.5% to the model, so I pivoted from shrinking the layer to minimizing the KL at the post's 7% cap. The first large gain is standardising each neuron's input (mean 0 and spread 1 over tokens) before its threshold is applied. The post does this for key neurons; doing it for query neurons as well was worth about twice as much again in short runs (30% / 32% better for both sides vs 12% / 10% for keys only). This is [batch normalisation](https://arxiv.org/abs/1502.03167) of the neuron's input and not a new idea, and it is folded into the weights after training so the saved neurons are plain ReLU neurons of the same form as before.

At the full 100M token-steps the standardised design reaches 0.196 / 0.0068, 23% better than the plain reproduction on both numbers, and every one of the 16 query heads improves by 20% to 29%.

There are two effects of about equal size behind this. The first is that the plain recipe leaves about a third of its firing allowance unused. The penalty looks at each neuron's firing rate on one batch, and that rate moves by ~1 percentage point from batch to batch, so neurons settle 2 to 3 standard deviations of that noise under the cap (~5.2% instead of 7% by the end of a full run). Standardising removes most of the noise, so in the 10M screens the layer fires 16.7 neurons per token instead of 11.9 under the same rule. The second is better neurons at equal firing: a plain run at a 10% cap fires the same number of neurons as the standardised run at 7%, and the standardised run is still 16% / 18% better.

### A second pass among the neurons

The best single change after that was a second pass. Every neuron first makes a guess from its own read of the input, as before. Then each neuron's input is adjusted by a learned amount for every other neuron of its head that fired in the first guess, and the neurons fire again; only the second firing is used. This is one step of learned iterative sparse coding (LISTA, Gregor and LeCun 2010), a known method that as far as I know has not been used on these neurons. I paired it with a controller that moves each neuron's bias after every step to hold it at the cap, in place of the penalty, and a doubled learning rate.

| Run (100M token-steps, cap enforced) | Attention-pattern KL | Next-token KL | Neurons firing per token (Q / K) | Size |
|---|---|---|---|---|
| Plain reproduction | 0.253 | 0.0088 | 13.0 / 12.9 | 213% |
| Standardised | 0.196 | 0.0068 | 16.6 / 16.2 | 213% |
| Standardised, learning rate doubled (control) | 0.191 | 0.0066 | 16.6 / 16.3 | 213% |
| **Second pass + controller** | **0.157** | **0.0055** | 17.5 / 17.5 | 238% |
| The post's row (its own text and recipe) | 0.200 | 0.0062 | not given | 213% |

Each ran on seed 0 and is scored on the same 24 held-out documents.

This is 20% better than the standardised design on both numbers and 38% better than the plain reproduction, and every head improves by 18% to 25%. The control shows the gain is the design and not the learning rate: the doubled rate alone is worth 2.5% / 3.1% at this length (it was 9.5% in the 10M screen, so a higher rate mostly gets there sooner), and the second pass with the controller is 17.6% / 17.3% better than the control (~15% at equal firing). Next-token KL of 0.0055 is about a twelfth of what deleting the layer's attention costs. Being below the post's row is not a like-for-like claim though, since this is a larger two-pass design scored on different text.

What the second pass learns is mostly a veto. 97% of query firings and 98.5% of key firings are the neuron's own reading passing its threshold. On their own reading ~21 neurons per token would fire, and the other neurons hold back 19% / 17% of those. A neuron is pushed down when a neuron with a similar reading fires and pushed up when one with an opposite reading fires (correlation between an adjustment and the similarity of the two readings: -0.64 for queries and -0.62 for keys), which is the sparse-coding pattern. For example, a sentence-end neuron cancels a neuron for " for", " to" and " required" at full stops, removing a firing that belonged to another neuron. Switching parts of the second pass off in the trained layer shows how much it leans on the cancelling:

| Second pass, with a part switched off (no retraining) | Attention-pattern KL |
|---|---|
| As trained | 0.157 |
| No neuron pushed up | 0.192 (+22%) |
| No neuron held back | 0.365 (+132%) |
| No adjustments at all | 0.368 (+134%) |

This shows what the trained layer leans on and not what a layer trained without a second pass would reach, which is the control's 0.191.

### What did not help

| Change | Result |
|---|---|
| 512 neurons per head at half the cap | ~3% worse at equal firing |
| Mixture of experts: 1,024 neurons per head in 4 routed blocks | ~14% worse at equal firing, at 854% of the original size |
| A hidden layer of 1,024 in each neuron's encoder | ~8% / 4% better at equal firing, but 380% of the original size and it overlaps with the second pass |
| A constant vector per head | 10% / 12% better for the plain design, 3% / 2% worse for the standardised one |
| More of the cap for queries and less for keys, or the reverse | The even split is at or near the best |
| Twice the cached text (32M tokens, each read half as often) | -0.6% / no change on fresh text |
| Twice the training (200M token-steps) | 2.7% / 4.0% lower on fresh text (0.149 / 0.0046) |
| End-to-end fine-tune on next-token KL, four settings | -1% to +4% on the output side only; +5% on both numbers for the whole layer |

All but the last three rows are 10M-token-step screens, compared at equal firing. The mixture of experts result matches what is known for sparse autoencoders ([Switch SAEs](https://arxiv.org/abs/2410.08201)). Doubling the training length was a weak lever; from 10M to 100M the same design gained ~8.5% per doubling, so the returns more than halved within one more doubling. Re-reading the cached text was also not the limit.

The end-to-end fine-tune ([known from sparse autoencoder work](https://arxiv.org/abs/2405.12241)) is the surprising one. Training every neuron parameter of the best run for 2M tokens on next-token KL itself, through the frozen later layers, left it 5% worse on both numbers with the cap enforced (0.162 / 0.0050 vs 0.154 / 0.0048 on fresh text). I expected next-token KL to fall. About 1.4 of the 5 points are fewer neurons firing once the cap is enforced, and I did not run a control so the cause of the rest is open.

I also checked five ideas against the trained layer before building any of them, and all five were dropped. Per-head KL runs from 0.060 to 0.252 but moving neurons from easy heads to hard ones predicts only ~2%. The worst tenth of attention rows holds 26% of the KL, so the error is everywhere a little. 90% of the energy of the neurons' write directions sits in ~50 of their 128 dimensions, so a wider space per head would not help. Only about a tenth of query firings are idle (removing the least useful 10% at once costs 0.9%, however removing 30% costs 13.6%), so letting query neurons see the context's keys has little to save. And rows with few firing neurons are already the good ones.

### How hard the held-out text is

The larger cache also gave the first large sample of unseen text, 192 fresh sequences that no run has read. On it the best run scores 0.154 / 0.0048 vs 0.157 / 0.0055 on the 24 held-out documents, so the held-out documents are a hard sample: ~2% higher on attention-pattern KL and ~15% higher on next-token KL than typical text. This is not because they are all openings of documents and it is not a few bad documents. Every row in this post is quoted on the same 24 documents so the comparisons between rows stand, and the design gains hold on the larger sample (best vs plain: -38% / -43%). For the plain run it also means that ~10 points of the next-token gap to the post may just be my sample (25% / 32% worse on fresh text vs 27% / 42%). A run does score a little better on text it has re-read, 2.8% / 8.6% for the best run, but that does not carry over to new text.

### The trade against readability

The cap is the same 7% in every row, but a design that fills the cap or makes neurons cancel each other gives denser scores:

| Design (100M token-steps) | Neurons firing per token | Pairs for 80% of a strong link | Cancellation | Attention-pattern KL |
|---|---|---|---|---|
| Plain | 13.0 | 240 | 1.46 | 0.253 |
| Standardised | 16.6 | 354 | 1.60 | 0.196 |
| Second pass + controller | 17.5 | 434 | 1.92 | 0.157 |
| The post | not given | 322 | 1.60 | 0.200 |

By the firing-count line, firing 17.5 neurons in place of 13.0 accounts for ~13% of the 38% gain and the remaining ~29% is at equal firing (the two multiply). However equal firing is not equal readability. The second pass barely fires more than the standardised design and still raises the pair count from 354 to 434. Therefore the lowest KL is the wrong target by itself, and whether the best design is an improvement or just a slide along the trade-off is not settled.

## Limitations, Discussion, & Future Work

Due to limitations in compute, this is one layer of one small model, and nothing here tests other layers or rebuilding every layer at once. Most rows are one seed and ran only once. Every run re-reads a cache of 16M or 32M tokens, and a run that never repeats text has not been done.

The level of the post's rows does not reproduce with my recipe, and I never ran the post's own recipe (its optimizer and keys-only standardising) at full length, so I cannot say how much of the gap is the recipe, the text or my guessed settings. The trend reproducing and the gap being a constant factor makes me think it is the recipe. With standardising on both sides the gap goes from 27% / 42% to -2% / +10%, but that is my extension and not the post's row.

The best design is also not the post's design. It is larger (238% vs 213%), its scores are denser, and a neuron is somewhat harder to explain: about 18% of the times a neuron's own sum passes its threshold the other neurons of its head cancel it, so "why did it not fire here" now has a second kind of answer. Nobody has read these neurons properly either. I looked at the strongest firings of a handful of neurons per design and they looked alike in kind, which is weak evidence. A lower KL is not better interpretability.

My working hypothesis is that at a fixed cap the remaining error is a broad floor set by how many neurons fire per token, kind of like a bitrate, and not a defect in one place. No head, row or group of neurons stands out, the layer already spends its firing where rows are hard, and the firings lean on each other: removed one at a time, 31% of query firings leave their row no worse, but removing the 30% with the least individual benefit together costs 27%. A useful change then has to make each firing count for more, which is what standardising and the second pass did, and both of them made the scores denser.

I would love to see the comparison that settles the trade-off: the best design at a lower cap, set so that its pair count comes down to the plain run's 240, against the plain run's 0.253. Other things I have not run are the post's exact recipe at full length, a stability test from a start that is not shared between seeds, and training with the next-token term from the start instead of as a short fine-tune (which would take ~80 hours per 100M tokens on this machine). Most of all, none of this uses the neurons to explain something the model does, and that would be the real test of whether itemized attention scores are useful.

## How to reproduce

Everything runs on one Mac from the [repo](https://github.com/ericzhou12/attn-interp-repro). A short report of every experiment is `docs/REPORT.md`, the full one with every table is `docs/REPORT_FULL.md`, and every run with its command, data and numbers is in `docs/LOG.md`.

- Cache the layer's inputs once: `python cache_acts.py --tokens 16e6`
- The plain reproduction: `python train.py --cache ~/.cache/qkn/Qwen3-1.7B_L12 --seed 0 --lr 6e-4`
- The best design: `python train.py --cache ~/.cache/qkn/Qwen3-1.7B_L12 --seed 0 --lr 1.2e-3 --pin qk --lateral --cap-mode control --out runs/kl_100M/lat_capctl`
- Enforce the cap and score a finished run: `bash scripts/read_run.sh runs/kl_100M/lat_capctl ~/.cache/qkn/Qwen3-1.7B_L12`
