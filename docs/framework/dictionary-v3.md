# Dictionary Learning v3

The [v2 methods and implementation notes](../../DICTIONARY_LEARNING.md) remain
the reference for the normalized objectives, gate math and decoder geometry.
V3 is a new FIT/SELECT-only development workflow. It has no tree stage, no
TEST loader and no program or latency measurements. The frozen teacher and
cached FIT/SELECT logits are checked against their immutable provenance.

## Development protocol

- Audit all recoverable v2 histories. Calibrated activity at the end of v2's
  pretraining is compared with activity from the full anchors. V2 FIT metrics
  were sampled and used the training batch gate, so the archived FIT–SELECT
  gaps are screening evidence.
- Validate a signed identity reconstruction and an exact copy of the teacher
  as a noncompetitive TC. Each objective trains a width-512 unregularized
  ReLU control on the complete budget.
- Fit all four objectives and gates at width/L0 128/16 and 256/32. Per
  objective and anchor, penalized mechanisms get three initial coefficients
  and two geometric refinements or bracket extensions. Each calibration fit
  runs to 6,000 updates. Selection uses the terminal deployment L0; the
  winning first-seed checkpoint continues under its original identity, and
  two independent seeds repeat its coefficient.
- The hard gate chosen on the width-256 SELECT comparison is used for the
  64/8 and 512/64 capacity endpoints. Separate variants investigate a
  SELECT-driven adaptive penalty, JumpReLU-TC threshold LR, bandwidth,
  warmup and residual recycling, output-aware AuxK settings, initialization
  and unit normalization, objective weights and a constant LR. Digits also
  repeats an anchor with weight decay. This is a bounded set of contrasts.
- Optimize for at least 10,000 updates before allowing convergence, using
  three intervals of relative fidelity and activity variation. Review at
  15,000 and extend to 20,000 only when development fidelity or sparsity
  still improves, the sampled FIT–SELECT gap is at most 0.02, and the run
  is not stable. Keep capped runs and report them separately.
- Save standalone encoders, exact-identity checkpoints, calibration traces,
  probe metrics, activity histograms and rates, age-based deaths at the
  selected checkpoint, and activation correlations. The probe is ridge
  regression on frozen FIT codes with a fixed standardized covariance
  penalty of 0.001 and no use of SELECT in fitting.
- Require three identical-setting seeds to pass for readiness. Reconstruction
  threshold is 0.10, relevant output threshold 0.02, L0 tolerance ±10%,
  training-dead fraction below 5%, stability, and FIT–SELECT gap at most
  0.02 on each relevant loss. Joint preservation is separately reported.

## Execution

The frozen plan is `configs/framework/dictionary-v3/development.yaml`.
From the repository root, activate the research venv with `source setup.sh`
and launch with `python scripts/slurm/submit-dictionary-v3.py`. This queues
standalone smoke tests, CPU audits, four objective shards per dataset, and
dependent dataset reports. Each dataset uses one GPU at a time. All artifacts
are stored in pool independently of the submission session.

Resume a failed objective from the existing run using
`scripts/slurm/dictionary-v3.sbatch fit --run-dir RAW --family FAMILY` under
a CUDA allocation. Do not change the frozen config or delete partial
checkpoints. Reports disclose any unmet readiness tests.
