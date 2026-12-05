# Direction 1 controlled sensitivity

This historical campaign predates the [canonical v3 workflow](../../DICTIONARY_LEARNING.md).

The frozen run specification is `configs/framework/sensitivity/v1.yaml`. Each
dataset uses its archived two-layer teacher, cached FIT/SELECT logits and fixed
split hashes. No teacher is retrained. Overlapping A/B/C training settings
share one checkpoint per seed. The width-128 K=128 control uses plain ReLU.

TopK-TC uses the Direction 1 input encoder. The separate L1-TC experiment
reuses the original SparseTranscoder architecture with unit-norm output-head
columns and mean per-example latent L1 sum. Its fidelity objective is divided
by FIT teacher-logit variance for this study. If the observed SELECT activity
span across λ is under five active features, a predeclared 0.5/1.0 extension
adds three seeds per setting before any TEST access. The decision is logged.

Workers fit a fixed leaf-budget grid, skip bounds above a dataset's possible
leaf count, and choose the minimum leaf size by SELECT logit NMSE per budget.
Epoch checkpoints, optimizer state, trained encoders embedded in tree exports,
and completed budget files are reusable by resubmitting missing array indices.
After the complete SELECT lock, a CPU report job evaluates TEST and records
individual fits, mean/SD curves, teacher agreement, NMSE and complete CPU
inference latency. Cross-method choices use mean SELECT task accuracy with
SELECT NMSE as a tie-breaker. A final dependent job compares paired endpoint
changes across datasets at a common leaf budget.
