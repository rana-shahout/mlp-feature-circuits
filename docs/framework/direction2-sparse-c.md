# Direction 2 · Sparse local affine replacement

This isolated pilot reuses the existing DNF and Digits8x8 teacher artifact
hashes and split identities. Each seed trains new local dictionaries on
raw input and the teacher's true hidden activation. Composed inference
computes `E2(ReLU(C1 E1(x) + c1))`. The native second affine map remains in
the layer-1-only mode. The first affine map and ReLU remain in layer-2-only
mode. The v3 BatchTopK encoder is shared with Direction 1. Its deployment
threshold and centering are fitted exclusively on FIT.

| Objective family | Readout | Objective |
| --- | --- | --- |
| SAE | Native induced | Reconstruction NMSE |
| Output-aware SAE | Native induced | Reconstruction + output NMSE + 0.25 preactivation NMSE |
| Local TC | Learned | Preactivation NMSE |
| Joint SAE+TC | Learned | Reconstruction + preactivation NMSE |

All terms have independent FIT denominators. Layer 2 computes preactivation
and output error once, with combined weight 1.25 for output-aware SAE.
The native offset is `b + W v`. Centering occurs only in the encoder.

## Constraint and provenance

The versioned Python reference is [Nir's Colab source](../../references/nir/dnf_fi_astra_colab.py).
The recorded SHA-256 is
`a7abaa69109478669258d2f958730959c21a54ec8ba7bacdd18b2846a1070b0c`.
The complete Colab was never run. The requested synthesis PDF was unavailable
in this checkout during implementation.

`local.py` adapts the SVD projectors and post-Adam projection from
`null_projectors` and `fit`. Its support search adapts `jointmask` using
deployment FIT codes, balanced greedy edge removal across atoms and a diagonal
approximation to the suffix Gauss–Newton curvature in preactivation
coordinates. SAE ranks reconstruction damage; output-aware SAE adds the
declared local and suffix sensitivities. Rank and residual certification
are independent of the search approximation. Infeasible rows describe the
searched support family. The generic expansion bound is conditional on
full spark. A valid nonzero decoder may induce a completely unused column.
The export checks the native identity and forbidden coefficients before
literal zeroing, and evaluation checks parity as in the reference audit.

Learned heads retain coefficients by squared weight times FIT activation
variance. Their gradients and post-update weights are masked. Joint uses a
combined normalized decoder-column norm. Frozen pruning matches the requested
support budget using activation-scaled pruning and mean compensation computed
on the same recorded FIT support subset. Only sparse adaptation projects the
dictionary. Every refit, including the single matched dense control, starts
from the same selected warm checkpoint with the same sampler sequence.

The [frozen configuration](../../configs/framework/direction2-sparse-c.yaml)
uses five dictionary seeds and width 128 with target activity 16. FIT/SELECT
loss curves, masked state, optimizer, sampler state and selected checkpoint
are saved. The independent report stage verifies the sealed exports before
using previously exposed TEST partitions. CPU PyTorch CSR and exact static
feature omission are timed alongside the eager full encoder and dense
readout. Active-edge estimates remain analytical.

## Execution

From the repository root, source `setup.sh` and run
`python scripts/slurm/submit-direction2-sparse-c.py` for registration and CUDA
validation. After verifying the smoke job and timings, use
`python scripts/slurm/submit-direction2-sparse-c.py --launch RAW` on the registered
run to submit the resumable experiment and dependent lock/report stages.
Use the finalized results index for reports and Slurm provenance.
