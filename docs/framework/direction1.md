# Direction 1 — two-layer teacher

The active research experiment targets the final logits of a 64 → 256 → 2
teacher with one hidden ReLU. It uses the existing `OriginalMLP` directly.
The historical three-layer/local-region framework remains available separately.
This campaign schedules only signed DNF final-logit experiments.

The frozen config is `configs/framework/direction1.yaml`. The formula generator
requires distinct, non-subsuming clauses, shared variables, both polarities, and
a nondegenerate uniform-development positive rate. Samples mix uniform bits with
35% random satisfied-clause injection. One registry deduplicates all three
splits. Each complete search uses every FIT row unless the config names a
subsample. Teacher and feature checkpoints use SELECT only. One frozen teacher
and FIT/SELECT logit cache are shared across every search group. Teacher reuse
checks the settings, data, and checkpoint fingerprints.

SAE learns reconstruction, TC predicts final logits, and output-aware SAE
minimizes reconstruction plus error through the frozen teacher applied to the
reconstruction. Joint SAE + TC adapts the earlier hidden-state design by using
the original input and independently learned input and final-logit heads. Both
heads update the same encoder. Loss denominators are mean coordinatewise FIT
variances. Stable TopK enforces activity where configured. The untruncated ReLU
control has no explicit sparsity penalty. The deployed program stores only the
encoder and the sklearn CART predictor. The Torch tree interpreter is used to
verify exported prediction parity.

Exploration runs a budgeted search over encoders and vector regression trees.
Pruning values are derived using the FIT-only pruning path. A SELECT Pareto
sample over total tree nodes and logit NMSE is frozen alongside repeated
shortlist feature seeds. These are representation repeats on one teacher.
They are not independent teacher replications. TEST data is first read by
the evaluation stage after the selection lock is installed.

## Execution

Use the current Slurm resource and publication policy from AGENTS.md. The
module exposes `init`, `teacher`, `search`, `evaluate`, `report`, and `resume`.
Use `search --family` for independent family jobs after the teacher passes the
99% SELECT balanced-accuracy gate. `teacher --reuse-teacher` accepts a prior
Direction 1 raw run directory with a compatible frozen teacher. During training,
every epoch saves optimizer and sampler state. Tree trials save separately.
Completed stages are reused on resume. CUDA is mandatory for teacher and
feature fitting. Use a matched CPU allocation for final latency measurement
when a separate CPU evaluation step is practical.

The CPU predictor's latency includes encoding, tensor/array conversion, and
tree inference. Timing uses two Torch threads, batch sizes 1 and 256, warmup,
and repeated measurements. MACs, activation/TopK work and tree comparisons are
recorded independently. The report includes only the two main figures and one
comparison table, with full metrics and timings linked separately.
