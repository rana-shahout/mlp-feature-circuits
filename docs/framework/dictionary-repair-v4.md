# Digits dictionary repair v4

The v4 development campaign uses the canonical dictionary trainer,
with an explicit checkpoint schema. Historical v3 states dispatch to
their original selection and gate calibration. The legacy training
snapshots and published campaigns remain the record of their results.

An eligible checkpoint has completed LR and sparsity warmup. Among
activity-feasible checkpoints, the optimized validation objective
wins. The best unconstrained fidelity checkpoint and the closest
activity fallback are preserved separately from the latest resumable
state. The training minimum and patience govern stopping, while the
stability measurement describes a checkpoint independently.
Selection uses the actual weighted objective. Joint scores
reconstruction and direct teacher logits, and records preservation
through the teacher as a secondary diagnostic.

The frozen plan is configs/framework/dictionary-repair-v4.yaml. Budgets
are converted from equivalent passes using the FIT row count and batch
size. Sampling uses replacement. The inactivity clock counts processed
draws. History records full digits FIT diagnostics and a fixed sampled
MNIST FIT diagnostic bank, while final measurements use the entire FIT
bank for that fit. Global-quantile BatchTopK selects the nearest
attainable activity for a FIT calibration bank, accounting for
strict-threshold ties. The older mean-of-batch-minima estimator remains
a separately identified calibration candidate. Neither gate depends on
other evaluation examples.

The separate MNIST dataset uses the official CVDF training and test
files with recorded checksums. Pixel-identical development examples
stay together. The official test bytes are checksummed only. The
reserved tree-validation split and both benchmark TEST partitions
are excluded from model evaluation. MNIST teacher selection uses its
dictionary-validation split and requires 97% balanced accuracy.
Its two affine layers are 784→256→10 with a single ReLU.

Each benchmark uses one calibration seed, up to four JumpReLU and two
BatchTopK anchor candidates per objective, and five independent
evaluation seeds. MNIST also tests one smaller width at the same L0 for
BatchTopK and one lower L0 at the same width for JumpReLU. These are
development-only sensitivity checks. The nested size diagnostic holds
the chosen architecture, sparsity policy and update cap fixed. Smaller
subsets use more equivalent passes at the same draw count. Early
stopping may end some runs earlier. The dense TC normalization control
changes head constraints and retrains the encoder end to end.

Probe centering and scaling use FIT only. The probe removes constant
features, uses a double-precision truncated covariance eigensolve,
and searches the fixed ridge grid on SELECT, including a least-squares
diagnostic. Probe coefficients never replace the deployed trained head.

## Resume

From a clean committed checkout, source setup.sh in Bash and use
scripts/slurm/submit-dictionary-repair.py for preparation and CUDA smoke.
After validation, use its --launch option with the registered raw
directory. Research and report jobs depend on Slurm and write to pool.
Resume a stopped shard with scripts/slurm/dictionary-repair-v4.sbatch,
the same stage and raw path, and the original dataset and array index.
Run the report stage after final jobs terminate. The results index
links the summary and full histories.

CART code can now validate deployment cache identity and honor explicit
pruning coefficients. Its fixed-anchor plots include visible quality
flags in the linked metrics. Optional secondary_depth_budgets enable
within-depth regularization selection on SELECT, using the same grids
for Raw CART. This repair launches no CART or Direction 2 experiments.
