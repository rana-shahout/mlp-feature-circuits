# Frozen feature MLP distillation

Use the research venv and export PYTHONPATH=$PWD. Run
`python scripts/slurm/submit-feature-mlp.py` for registration and pilot.
Review the six two-site pilot cells and save pilot-profile.json in the raw
run. Resume with `--raw RUN --full` after review. Only enable
`--preemptable-gpu` with authorization for long GPU runs. Each retry checks
accounting, serializes writers and restores checkpoints on the same inputs.
A new code/config revision requires a fresh registration.

The source manifest pins the final-output study. DNF and MNIST share one
teacher each and their five selected dictionaries. The T4 majority study
uses six distinct frozen teachers, including development. Every student
targets the full detached logits. The loss divides squared vector error by
summed FIT population variance, floored at 1e-12. Nonlinear student inputs
use per-coordinate FIT RMS with a pooled FIT RMS floor folded into the first weight matrix. The
unscaled affine baseline centers both matrices, uses FP64 QR and SVD,
and minimizes mean squared vector error plus lambda times squared weight
norm, with an unpenalized intercept. Ties favor lower ridge or LR.
The probability head remains affine and receives no logit score.

Search every YAML layout independently at both rates on development.
Keep affine and the original suffix layout, then the cheapest qualifying
student for each validation criterion or lowest NMSE if unmet. Add the
nearest cheaper unused shape per winner and fill to six by farthest log
parameter distance. Cost ties use MACs, depth and lexicographic widths.
Across learned finalists pick the lowest total MAC qualifying development
winner per criterion, falling back to lowest validation error. Add a
one-hidden RAW width rounded down to its total budget at LR 0.003 and
a random encoder control with the same student layout and LR. Random
uses PyTorch Linear initialization at dictionary seed plus 100000 and
a fresh strict global quantile on 8192 centered FIT rows.

The common validation operating points require a mean accuracy drop at most
0.005 and mean agreement at least 0.99. Logit preservation adds NMSE at
most 0.01. Report all-five robust and cheapest-total choices separately.
DNF reuses SELECT. MNIST and majority use reserved validation. TEST
has prior exposure and is exploratory. No tree scores enter selection.
Online timing uses 4096 ordered examples for parity, strict feature
support, FP32 value checks, and equal predicted classes. Only qualified
routes receive end-to-end times. No sparsity discount applies. Every
historical cache is checked for exact values in 2048-row CPU batches.

## Single development repair

The initial development run `20261214t172418z-8b1ad6f6-c173-4bc3-8034-ebe3c522c05f`
amplified FIT-inactive coordinates on reserved validation rows. In MNIST x TC,
609 dimensions were inactive on FIT and some fired on 64 validation examples.
The old fixed 1e-6 denominator yielded a maximum scaled magnitude of 387849.
Use the larger of coordinate RMS and pooled RMS of the same FIT matrix
for every nonlinear student, including RAW. An entirely zero FIT matrix
uses scale one. Keep every coordinate. Replay the full development grid
with fresh student initialization. The affine ridge path and native heads
remain unscaled. No TEST data entered this decision.
