# SD1 · One greedy token from layer 13

Only this offline study is authorized. The transformer is frozen SmolLM2-135M revision
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Use its fixed tokenizer and pinned TinyStories train corpus
from the Phase 6.1A manifest. No verification engine, cache, rollouts, other sites or timing study.

## Population and labels

Draw one contiguous uniformly positioned 33-token window per eligible story with context reset.
Exclude previously used documents by index and normalized content digest, special tokens and
repeated windows. Shuffle stories with seed 71301. Freeze IDs, start offsets and tokens in
the hashed samples manifest. Never access TEST. Use the first eligible positions in document order
within each shuffled split, including partial final documents. Use the same population for all arms.
Count skipped greedy EOS emissions (ID 0). EOS remains a valid unknown target. Ties favor smaller IDs.

Capture h at the input to zero-based layer 13's MLP and check against the post-attention normalization.
For each of 32 prefixes P record b = argmax D(P). Independently append b to that prefix to compute
y = argmax D(P+b), without a cache. Check a divergent prefix against isolated recomputation and
perturb future tokens. No post-emission activation or target scores enter fitting.

- A learns b from h or frozen E(h). O learns the observed next token on the identical prefixes.
  Score both against b and observed continuation. Neither arm has access to b as input.
- B learns y from h or E(h) concatenated with the fixed 576-dimensional input embedding of b.
  Agreement with y alone earns credit. Observed continuation accuracy applies only where b matches
  the story and a following token exists. Disclose the denominator. No ground truth exists on a divergent branch.

## Training and selection

Pilot seed 71303 exercises all arms, encoders, tree families and direct controls on 1,024 fitting
positions per stage and SCREEN only. Pilot checks feasibility, label alignment, memory and recovery.
Before scaling require pilot evidence and independent science and testing passes on the same frozen SHA.

Use nested first 100,000 TRAIN and FIT for development and 500,000 each for confirmation.
Use 8,192 each for SELECT (encoder), TUNE (head) and SCREEN (selection), all separate.
Keep 100,000 fresh VAL positions locked until the entire comparison plan is fixed.
All validation metrics are descriptive for this study. No selection on VAL.

Use RAW and width 512, 1024 and 2048 dense ReLU features, with random frozen initialization,
SAE standardized input MSE, TC full-vocabulary cross entropy and JOINT equal weights on MSE and
cross entropy divided by log(49152). Only h enters encoders. TC and JOINT B append standardized
known-token embeddings at their native affine heads. Freeze encoders before fresh FIT heads.
AdamW with learning rate 0.004, decay 0.01, shuffled batches of 2048, 8 development epochs or
5 confirmation epochs per stage, validation every epoch, minimum loss checkpoint and patience 3.
Use affine and width-128 ReLU controls on all confirmed representations plus applicable native heads.
Strong direct heads also see TRAIN then FIT with identical per-stage opportunities. Fit pooled RAW
trees on both sets. B ablation refits the finalist tree and fresh heads with zero embedding at fixed input size.
Frequency and longest-seen suffix counts pool the same two stages. Compare orders 0 through 3
plus the known emission in B (orders 0 through 4). Use count ranking and deterministic low-ID ties.

Screen with seed 71307 by top-one SCREEN agreement within each arm and family at CART 1024 leaves.
Advance one width per family. Sweep best-first vector of class counts using Gini decrease.
CART considers 16 random coordinates per split, RF and Extra Trees 8, extending a constant subset
until a variable coordinate is available. CART and RF use exact sorted thresholds among candidates.
RF bootstraps examples. Extra Trees uses all rows and random cuts. Mix equal normalized leaf
distributions, storing only nonzero counts. Always rank the entire 49,152-way vocabulary.
Compare CART 64, 256, 1024, 4096, 16384 leaves, RF and Extra Trees 8, 16, 32, 64 components at
4096 and 16384 aggregate leaf caps. Use realized leaves for the empirical top-L greedy mass ceiling
on single CART only. This is an upper bound on top-one agreement for the observed evaluation distribution.

Choose one learned winner per arm across algorithms and lock the best setting per algorithm for that
representation. Ties prefer smaller total cap, fewer trees, then alphabetical algorithm, narrower width
and alphabetical method. Lock the strongest token-only order by agreement then shortest order.
Confirm all learned family leaders under the winner's budget, width-matched random and RAW.
Compare all three locked algorithms on winner and RAW. Report deterministic token counts once.
Use a fixed B example from the winning representation's locked CART on seed 71311, first full context.

## Evidence and stop

Five fresh paired seeds 71311, 71317, 71321, 71327, 71333. Report top-one, top-five coverage, distinct
proposals, observed accuracy, seed SD and paired differences. Resample whole validation documents
2,000 times, using common document draws and all paired seeds averaged within each draw, for percentile
95% intervals. Primary B advantage requires strictly positive differences on at least four seeds and
positive lower limits against matched RAW and the locked history baseline. Also check pooled RAW
before attributing benefit to supervised features. Other comparisons are descriptive. Never infer
nonlinear necessity, accepted length, distribution preservation or speedup. Publish and stop for Rana.
