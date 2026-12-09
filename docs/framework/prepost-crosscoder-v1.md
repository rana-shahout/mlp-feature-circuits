# Pre/post MLP crosscoder quality campaign

The pre/post masking in Lindsey et al. §3.3.3 uses pre-MLP inputs to decode
both the pre-MLP vector and the MLP output. Section 2 weights each ReLU
activation by the sum of its decoder column norms over target spaces.
[Crosscoder basics and pre/post MLP crosscoders](https://transformer-circuits.pub/2024/crosscoders/#cross-layer-pre-post)

The recipe reuses Joint's input-only affine encoder, ReLU gate, two affine
heads, optimizer and resumable checkpoint format. The historical Joint
weighted L1 option uses the Euclidean norm of the concatenated, scaled decoder
columns. Here each column contributes the sum of the two head norms. The
regularizer backpropagates through both norms. Both decoder matrices are
unconstrained and each reconstruction loss has weight one.

Let each head's FIT scale be the square root of the mean squared centered
vector norm. The implementation stores the affine heads in original units
and centers the encoder with the FIT input mean. Its raw encoder matrix is
the normalized-coordinate encoder divided by the FIT input scale. Its raw
head matrix is the normalized-coordinate head times the corresponding scale,
and its raw bias includes the target mean. The normalized squared vector
errors and norm-weighted penalty therefore equal those from explicitly
normalized targets. Forward evaluation and export operate directly on
original inputs. Fitted head biases initialize at the respective FIT means.

## Frozen plan

Use the verified DNF, official MNIST development data, and standard
absolute-value artifacts named in the campaign configuration. The data audit
records the architecture, preprocessing and SHA-256 identities for FIT,
SELECT, teacher checkpoints and available cached logits. Reserved split
payloads are unopened. Classification targets are continuous logits and
regression targets are frozen continuous teacher outputs.

Run a 128-update CUDA pilot at the larger starting width per dataset.
Record measured timing and extrapolated training cost before launching the
full campaign. Run the larger-width zero-penalty control first with an initial
6,000 updates and continuation to the 12,000-update cap. Require the stated
reconstruction and gap tolerances before each dataset advances. The staged
development bracket uses all listed coefficients at the larger width and
zero plus three representative coefficients at the smaller width.
The run uses AdamW with zero weight decay, 512 examples sampled with
replacement per update, 200 LR warmup steps, cosine decay to 10% of the
base rate, and 1,000 penalty warmup steps for positive coefficients.
Training resumes with identical sampler, optimizer and schedule states.
The full budget is allocated to each development and confirmation fit.
AuxK, feature recycling, adaptive sparsity, alternate ridge training, and
structural constraints are disabled.

Checkpoints at full penalty with SELECT input NMSE at most 0.10, direct
output NMSE at most 0.02, and absolute FIT–SELECT gaps at most 0.02 for
both heads have priority. Within each feasibility tier, minimize the
SELECT regularized objective. Lock the lowest joint reconstruction error,
lowest observed activity, and the available point nearest their geometric
activity midpoint, deduplicating identical settings. If no development
point qualifies, confirm the closest point by worst relative head error.
Each locked point uses all five predeclared independent seeds.
Report whether classification agreement reaches 99% separately.
A stability check uses the last four full-penalty evaluations and measures
variation in both SELECT errors and L0. The thresholds are engineering
tolerances. The optimizer, FIT scaling, widths, schedules, tolerances and
seed selection are local choices.

Ridge and truncated linear refits on frozen FIT codes diagnose the available
linear readout fidelity. Compare their SELECT results with the trained heads;
an improvement can reflect the regularization tradeoff or unfinished
optimization. The separate teacher-through-reconstruction diagnostic uses
the frozen teacher evaluated on reconstructed input.

## Slurm execution and publication

The registered run snapshots the training commit alongside the frozen YAML.
The pilot stage uses short L40S allocations. Once all three pilots have
finished, a dependent CPU job verifies the outputs and writes a measured
runtime estimate before submitting the primary L40S jobs on
`mit_normal_gpu`. One GPU job per dataset stages its own control,
development search, and locked confirmation cohort. Each fit has an
independent resumable state file and the dataset job verifies the teacher
weights and predictions before declaring itself complete.

A dependent publication job reconciles Slurm status and artifact hashes,
writes the report and updates the results index. The report includes
per-seed machine-readable training histories, aggregate tables, historical
Joint context, and the selected and final state keys within each checkpoint.
