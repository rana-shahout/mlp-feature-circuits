# Absolute Value — Controlled Continuous Benchmark
The current scope and launch procedure are in [Direction 1 — Absolute Value — Dictionary Quality](absolute-value-direction1.md). This document describes the earlier pilot.


The canonical benchmark follows the signed sparse-input absolute-value experiment in [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html#computation-in-superposition). It uses unweighted MSE and an identity output in a two-affine-layer ReLU teacher. Each split has its own data seed. Standard, mixed and compressed conditions use paired latent draws within each sparsity. A separate seeded orthogonal matrix defines mixed observations.

- Standard uses signed inputs and width 128, with independent trained and constructed teachers.
- Mixed rotates the inputs and folds the inverse into the first affine layer of both standard teachers. Teacher output and recovered constituents have the same coordinate order across both geometries.
- Compressed trains widths 64 and 32 from independent random initialization. Compare widths at fixed sparsity. Normalized incoming weights, compensating outgoing weights and signed pair interactions accompany coordinate and co-activation errors.

FIT target variance is the mean of within-coordinate population variances. R² divides by the held-out mean of within-coordinate variances. Rare support means a binary active-coordinate pattern observed at most once in FIT. Report the number of eligible samples alongside conditional errors. The manifests preserve all-zero and duplicate rows and provide hashes and frequency statistics. Dictionary optimization receives observed FIT and SELECT inputs and corresponding frozen teacher outputs. Evaluation loads latents and positive and negative activations from separate files. Mixed oracles require a dense inverse rotation, whose coefficient count is reported for future efficiency comparisons.

The benchmark teacher exposes the shared operator interfaces. Direction 1 can fit a multi-output CART or a linear readout on encoder outputs. Direction 2 uses the existing local sparse affine deployment and applies the original hidden ReLU in composition. Direction 3 uses the existing feature-program readout to return continuous output vectors. The integration tests exercise these operators on the same regression target. Existing classification campaign entry points retain their classification metrics. The benchmark pilot runs only standalone dictionary learning.

The deployed BatchTopK pilot uses the existing four objectives and FIT cutoff calibration. Calibration chooses a gap between scores with a numerical margin so repeated samples at the quantile do not flip the gate with batch shape. At each K and objective, tune the width on SELECT, preferring widths within the activity band and then comparing objective loss. The repeated settings use five separate dictionary seeds and keep teacher and data fixed. For TC, input reconstruction is an evaluation-only ridge probe. The report keeps replacement-to-teacher and replacement-to-function errors separate. Constituent recovery uses FIT-selected feature indices, signs and one-to-one assignments. Ridge probes and matching are scored on SELECT. TEST files are generated during registration of the dataset and reserved for a later locked evaluation.

Run the `teachers`, `standard`, and `mixed` phases of `scripts/slurm/absolute-value.sbatch` with the frozen YAML and the same raw run directory. Start the pilot phases after the teacher job completes and check the deployed-gate validation before releasing the pilot. Store the frozen YAML, execution metadata and log links in the browsable results bundle. With the raw results and bundle paths, run `python -m src.framework.absolute_value.report RAW BUNDLE` to produce the compact report, metrics and paired PNG/PDF figures. The report omits dictionary figures until trial data exist. Co-activation plots include bins with at least 20 SELECT examples and retain all bin counts in the raw metrics.

The submission helper freezes the committed config and source tree before execution.
Run `python scripts/slurm/submit-absolute-value.py register configs/framework/absolute-value-v1.yaml`
then pass its printed bundle path to the helper's `submit` action. The dependency
chain requires a successful benchmark CUDA smoke before teachers, and successful
teachers before both pilot jobs. The CPU collection job records Slurm outcomes
and prepares the artifacts for review.

After the standard and mixed pilots complete, register
`configs/framework/absolute-value-compressed-v1.yaml` with `--source SOURCE_BUNDLE`
to transfer the selected width 256 and K=8 setting to the width-64 and width-32
teachers at S=0.9. The helper verifies the original selection and scheduler
outcomes, freezes the resolved configuration, and reuses the exact teacher and
dataset identities from the first run. The compressed follow-on has its own
results bundle.
