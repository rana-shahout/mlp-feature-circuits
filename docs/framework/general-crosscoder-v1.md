# General acausal crosscoder quality

The ordered activation sites are input, hidden post-ReLU, and output. The
frozen affine–ReLU–affine teacher supplies all sites for the same example.
The output site contains logits or continuous regression outputs. Each
site is centered and divided by its FIT root mean squared centered vector
norm. The shared affine encoder is implemented with concatenated site blocks,
one bias, and one ReLU. A packed affine decoder splits into the original
site boundaries. The objective gives each normalized site squared error
unit weight and multiplies each feature activation by the sum of the
normalized decoder-block column norms. This is the fully connected acausal
form in Sections 2 and 2.1. The masking, analysis and benchmark questions
are left for later work. [Primary article](https://transformer-circuits.pub/2024/crosscoders/)

The versioned export requires the whole named activation mapping. Output
metrics measure reconstruction with the original output present in the
encoder input. Checkpoints include FIT normalization, site metadata, selected
and final states, sampler and optimizer state. Atomic FIT and SELECT caches
verify frozen-source hashes, aligned IDs, order, site definitions, payload
hashes and fresh teacher execution. DNF and absolute value use split-local
row IDs and MNIST uses official training indices.

The frozen YAML specifies widths, coefficients, seeds and tolerances.
L40S pilots measure runtime and peak allocated GPU memory. The large-width
zero-penalty control must pass each site target before development.
A FIT-mean baseline uses the same normalization. AdamW uses zero weight
decay, cosine decay to 10% of the base LR after warmup, 512 jointly sampled
examples, and gradient clipping at five. Training uses the full 12,000-step
cap, with a 6,000-step resume boundary for controls and development.
Auxiliary objectives and decoder constraints are absent.

Development covers the full positive coefficient bracket at the wider
width and samples it at the smaller width. Select the width with the lowest
observed passing L0, breaking ties with reconstruction loss. Refine at up
to two log midpoints between neighboring coefficients with at least a 15%
activity ratio and a passing less-sparse endpoint. Lock zero and up to four
positive coefficients distinct by at least 8% activity, retaining the lowest
activity passing development point when possible. Five fixed seeds repeat
each locked setting. A stronger sparsity point can fail fidelity and remain
in the curve.

Among full-lambda checkpoints, prioritize those passing every engineering
site tolerance and the per-site gap tolerance, then minimize SELECT
reconstruction plus the full penalty. Stability uses the last four
full-lambda evaluations of each trained site NMSE and global L0. Their range
must be within 5% of the first value with floors of 0.01 NMSE and one active
feature. Fidelity, stability and budget exhaustion are recorded separately.
