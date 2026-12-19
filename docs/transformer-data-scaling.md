# Phase 6.1A · Training data, story position and history

[Configuration](../configs/framework/transformer-data-scaling.yaml) · [Frozen parent](transformer-mlp-trees-v1.md)

Why did affine probes outperform small MLPs? Evaluate all 30 zero-based layers independently, from the normalized MLP input to the observed next token over 49,152 classes. Pin SmolLM2-135M, tokenizer, original dependencies and TinyStories V2 GPT4 training text as in Phase 6. Verify the original prefix and full corpus digest. Never use TEST, transformer targets or features from later positions. No timing or operation comparisons.

## Data plan

Exclude the original study documents by ID and normalized content. Select distinct complete documents from the pinned training text in order, then permute with PCG64 seed 6101. No padding, no special tokens and no joined documents. Build two disjoint cohorts. The first has one uniform random 33-token slice per eligible document. Score 32 consecutive shifts with context reset at the start. Pair it with the first 33 tokens of the same story for opening comparisons. The second requires at least 544 tokens. Draw 32 distinct target offsets per story uniformly without replacement from offset 512 onward. Each offset is scored once with exactly 32, 128 or 512 preceding tokens. The shorter histories are suffixes of the same example. This controls for length and position within the second cohort. Report coverage over scanned records only.

TRAIN and FIT each supply nested random samples of 8,192, 100,000, 500,000 and 1,000,000 targets. Other comparisons use 100,000 per stage. SELECT selects encoder or first-stage weights, TUNE selects final weights and SCREEN selects the development recipe, with 8,192 targets each. Use 100,000 fresh VAL positions per condition in 3,125 documents. Partitions are document disjoint. Reuse matched positions across methods. Compare both random and opening training on both evaluations at the anchor. Recompute full model and TRAIN unigram on each scored split. Store binary16 inputs from float32 forward passes with rounding checks, layer, token and causality sentinels.

## Pilot

Freeze sample hashes before any training. Capture development subsets at all layers and verify activation identity. Test all methods, the equal-update path and paired scoring on a separate development seed. Estimate operational resources from successful Slurm evidence before full launch. Reuse verified pilot captures.

## Selection and replication

Use dense ReLU width 32 throughout. For each layer, screen AdamW at 0.001 and 0.004 with weight decay 0.01 on the random-window anchor, seed 61091. Compare early checkpoints (epochs 1–4) and extended checkpoints (through epoch 8) within each trajectory. Check after each epoch, retain minimum held-out loss, stop after three stale checks. Count stale stops or less than 1% improvement over the last three intervals as convergence diagnostics. Report unresolved optimization separately. For each method choose the rate minimizing mean SCREEN cross-entropy across fresh heads, breaking ties toward the lower rate. Freeze this rule and its selections before VAL. Report learning curves and check for declining training loss with rising tuning loss.

Use batches of 2,048 with shuffled passes and a partial last batch. Allow 32, 8, 5 and 5 epochs per stage in increasing sample-size order. At every size also compare direct affine and direct MLP at exactly 489 updates per stage with full batches continued across permutations. Use the endpoint regardless of intermediate losses in this diagnostic. Retain all five paired seeds in the configuration.

Fit direct affine, direct MLP and jointly trained two-hidden-layer probes on TRAIN then FIT with independent optimizer states. Include FIT-only affine and MLP controls. TC trains on TRAIN labels. Freeze its encoder, evaluate the native classifier and fit fresh affine and MLP heads on FIT. At the random anchor also evaluate SAE, JOINT and fixed random encoders. SAE sees unlabeled TRAIN activations, random projections see no fitting labels and JOINT receives the TC label exposure. Normalize from training inputs only. Record all selected hashes and replay predictions after serialization. Retain encoder checkpoints and the first confirmation seed's full anchor models. Keep predictions as packed correctness indicators for paired inference.

## Analysis

For each layer use the 1M random-window direct affine minus direct MLP difference as the primary comparison. Report sample SD across seeds and paired percentile intervals from 2,000 resamples of 3,125 validation documents with replacement (PCG64 seed 6101), averaging across seeds within documents. Intervals condition on the fitted models. Require convergence of all ten final fits. A positive lower 95% bound and at least four positive pairs indicate persistence. A nonpositive mean with upper bound at most 0.25 percentage points indicates closure. Otherwise report inconclusive. Treat layer comparisons as descriptive and correlated.

Report counts reaching full-model accuracy minus 1, 2 and 5 percentage points at each common setting. Four of five qualify. For nonlinear claims require failure of each adequately optimized affine route, including applicable native heads, and report paired nonlinear-only successes. Keep linear successes separate. Assess scaling increments, fixed-update sensitivity, the two-by-two opening contrast and matched context differences separately. Differences across cohorts cannot identify context effects. TEST stays sealed.

## Execution checks

The CPU census found 11,007 stories with at least 544 tokens among 855,979 unique ordinary documents in the scanned prefix. Select 10,143 long and 66,393 ordinary stories, keeping the cohorts disjoint. This coverage describes the scanned prefix only. The pilot's completed evidence hash belongs in the immutable full launch record along with the SHA and both independent verdicts. Require successful accounting, paired replay, cache checks and a resource estimate before launching capture. Fit in bfloat16 autocast with float32 cross-entropy reductions, checking against PyTorch gradients. Evaluate in float32. Use smoothed empirical log counts (0.01 per class) for the initial bias of each new output head. JOINT averages input-standardized reconstruction MSE and cross-entropy divided by log vocabulary size. Standardize fresh readout features using FIT only.
