# Phase 6.1A · Training data, story position and history

[Configuration](../configs/framework/transformer-data-scaling.yaml) · [Frozen parent](transformer-mlp-trees-v1.md)

Why did affine probes outperform small MLPs? Evaluate all 30 zero-based layers independently, from the normalized MLP input to the observed next token over 49,152 classes. Pin SmolLM2-135M, tokenizer, original dependencies and TinyStories V2 GPT4 training text as in Phase 6. Verify the original prefix and full corpus digest. Never use TEST, transformer targets or features from later positions. No timing or operation comparisons.

## Data plan

Exclude the original study documents by ID and normalized content. Select distinct complete documents from the pinned training text in order, then permute with PCG64 seed 6101. No padding, no special tokens and no joined documents. Build two disjoint cohorts. The first has one uniform random 33-token slice per eligible document. Score 32 consecutive shifts with context reset at the start. Pair it with the first 33 tokens of the same story for opening comparisons. The second requires at least 544 tokens. Draw 32 distinct target offsets per story uniformly without replacement from offset 512 onward. Each offset is scored once with exactly 32, 128 or 512 preceding tokens. The shorter histories are suffixes of the same example. This controls for length and position within the second cohort. Report coverage over scanned records only.

TRAIN and FIT each supply nested random samples of 8,192, 100,000, 500,000 and 1,000,000 targets. Other comparisons use 100,000 per stage. SELECT selects encoder or first-stage weights, TUNE selects final weights and SCREEN selects the development recipe, with 8,192 targets each. Use 100,000 fresh VAL positions per condition in 3,125 documents. Partitions are document disjoint. Reuse matched positions across methods. Compare both random and opening training on both evaluations at the anchor. Recompute full model and TRAIN unigram on each scored split. Store binary16 inputs from float32 forward passes with rounding checks, layer, token and causality sentinels.

## Pilot

Freeze sample hashes before any training. Capture development subsets at all layers and verify activation identity. Test all methods, the equal-update path and paired scoring on a separate development seed. Estimate operational resources from successful Slurm evidence before full launch. Reuse verified pilot captures.
