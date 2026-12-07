# JumpReLU — Smooth Sparsity Training

This FIT/SELECT study retains the frozen teacher and the existing SAE, TC,
output-aware SAE, and Joint losses. The hard gate is strict, with feature
activation equal to its score only above its own threshold.

## Decoder-scaled sparsity

The tanh penalty averages over examples and sums over features. Each head
contributes its decoder column divided by the square root of target dimension
times mean FIT target variance. For Joint, concatenate those rescaled input and
output columns before computing the Euclidean norm. This is the square root of
the existing normalized squared column norm. An active unit-normalized column
has magnitude one, even when its two heads have different output scales. SAE
and output-aware SAE use the reconstruction column, and TC uses the output
column. Each scale enters once. Gradients flow through each decoder magnitude.
Decoder gradient projection removes radial gradients under the existing unit
constraint. Compensating decoder and activation rescalings leave their product
unchanged, and the unit constraint removes that rescaling freedom.

## Recovery surrogate

For bandwidth b and threshold t, let K be 1/b inside the open interval
(t-b/2, t+b/2) and zero outside it. The recovery variant uses score derivative
1[s>t] + tK and threshold derivative -tK, multiplied by the upstream gradient.
The binary-count version uses +K and -K respectively. The original rule
omits the boundary term in the score derivative. This is an adaptation of the
broader gradient flow described in Anthropic's appendix. The published equation
specifies the hard forward gate. The public circuit-tracer repository documents
attribution with pretrained models. The recovery variant propagates the local
jump-boundary term to the encoder and keeps the original threshold derivative.

[Anthropic architecture and CLT appendix](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
· [Circuit Tracer repository](https://github.com/decoderesearch/circuit-tracer)

## Training protocol

Threshold initialization starts at a pooled FIT score quantile corresponding to
target activity, with the existing positive floor. Bandwidth is in units of
initial FIT score SD. The sensitivity checks vary bandwidth and initial score
scale individually. The negative-preactivation penalty sums ReLU of negative
scores over width, averages over the batch and uses a separately tuned
coefficient. Diagnostics track the deployed gate throughout training, including
early steps, per-term encoder gradient norms and periodic linear probes.

The study compares short warmup, a full linear ramp, and a fidelity-only hold
followed by a ramp and a fixed-coefficient phase. Gradual runs retain
checkpoints from the start of learning-rate eligibility and run through their
budget. Activity feasibility and validation fidelity drive checkpoint choice.

The optional warm start copies the encoder and heads from a compatible
deployed BatchTopK reference. It uses a log offset from the saved cutoff and
checks exact initial feature parity on FIT before updating parameters. A zero
cutoff starts at exactly zero. The jump height, and hence the tanh path's
threshold surrogate, is zero at that boundary. Encoder and decoder updates
still operate through the active score derivative.

Start with MNIST TC and Joint, then run the other objective families and
benchmarks. Each group starts at its highest activity. The relaxed-activity
development seed calibrates L0 and tanh separately, checks sharpness,
bandwidth and score scale individually, then compares the preactivation and
schedule variants. Smaller target settings reuse the selected components and
retune lambda. Smaller targets with fidelity, activity, or dead-feature flags
remain development results. The final comparisons train three arms with
five fresh seed IDs and track each arm's activity feasibility and readiness.
