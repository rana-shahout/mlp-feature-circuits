# Direction 1 — Dictionary Learning v2

This historical guide describes the commands at the recorded campaign commit
`8f570057aa1e709ffad80e91d4b23a64e9b9d905`.
For current training see the [canonical guide](../../DICTIONARY_LEARNING.md).

The validation campaign reuses the archived two-affine-layer DNF and digits
teachers and verified FIT/SELECT/TEST banks. The prior Direction 1 model,
training commands, configurations, checkpoints, and reports remain the legacy
reference. The deployment path is an input encoder followed by multi-output
CART trained on teacher logits.

## Definitions

The fixed denominators are mean coordinatewise variances on FIT. The losses
are `Lx = MSE(Pz + bx, x) / vx`, `Ly = MSE(Bz + by, F(x)) / vy`, and
`LOA = MSE(F(Pz + bx), F(x)) / vy`. SAE uses `Lx`, TC uses `Ly`,
output-aware SAE uses `alpha Lx + beta LOA`, and joint uses
`alpha Lx + beta Ly`.
The teacher is frozen, with gradients through reconstructed inputs. The two
joint heads are independent. Zero-weight joint heads are absent. Inputs and
reconstructions are in original teacher coordinates.

For encoder scores from a centered affine map:

- ReLU uses the per-example sum of absolute latents, averaged over the batch,
  multiplied by a warmed-up λ. λ=0 is the unpenalized control.
- TopK keeps at most K positives per row. Equal cutoff scores prefer smaller
  feature indices. Full width uses ReLU directly. No L1 is added.
- BatchTopK selects N×K from the flattened batch. Every selection checkpoint
  uses a deployment threshold equal to the mean of the minimum retained
  positives on deterministic FIT batches. Empty batches are logged and
  excluded from that mean. An entirely empty calibration falls back to zero.
- JumpReLU passes scores strictly above positive per-feature thresholds.
  With rectangle kernel `R = 1[abs(s - theta) < h/2]`, the activation surrogate
  derivatives are `1[s > theta]` for scores and `-theta R / h` for thresholds.
  The L0 step contributes `-R / h` to threshold gradients and zero to score
  gradients. The log-threshold chain rule applies. Thresholds start at a FIT
  score quantile and bandwidth is relative to the initialized score SD.

AuxK uses the top positive dead-feature scores and bias-free residual
predictions, with detached targets and fixed FIT variances. Joint AuxK uses
both weighted residuals with one auxiliary code. Output-aware AuxK uses the
input residual. Initially only competitive TopK and BatchTopK use AuxK.
ReLU uses L1 warmup and aligned initialization. There is no feature resampling.

Decoder columns use unit norm in normalized target coordinates. Joint columns
concatenate `p / sqrt(d vx)` and `b / sqrt(q vy)`, with one shared
projection and rescaling. Decoder gradients are projected in those coordinates
before clipping and Adam. The weighted-L1 alternative instead multiplies each
latent magnitude by its combined decoder norm. Encoder rows are initialized
parallel to input directions when present. TC uses random input-space
directions. Biases use FIT means and score scale is measured on FIT. Encoder
and decoder weights are independent after initialization.

## Procedure and code-reading guide

- `gates.py` implements `topk`, `batch_topk`, `Jump`, FIT threshold
  calibration and selective features for independent activation gates.
- `objectives.py` defines `Dictionary.terms`, `normalize`, `project` and
  `residual_loss`.
- `training.py` defines `fit` and `evaluate`. Adam supports linear LR warmup,
  constant or cosine schedules, clipping, sparsity warmup and optional EMA.
  Optimization is update-budgeted using seeded sampling with replacement.
  Checkpoints retain model, optimizer, sampler and RNG state, elapsed history,
  activity ages, and the best deployment-calibrated state. Schedule and
  coefficient state are derived exactly from the stored update number.
  Selection uses fixed full-strength SELECT objective after minimum training
  and warmup. Patience detects a plateau, while persistent movement at the cap
  is reported as unconverged.
- `campaign.py` stages dictionaries and CART, and `reporting.py` audits
  recoverable legacy heads on SELECT and evaluates locked exports on TEST.
  The benchmark TEST splits have prior exposure.

The frozen configuration is `configs/framework/dictionary-v2/validation.yaml`.
It uses 3 seeds, an anchor width of 128, a target inference L0 of 16 ± 4 and
3,600 updates as the outer budget. Five ReLU and five JumpReLU coefficients
per objective and dataset are calibrated for 600 updates on one seed using
SELECT activity, with SELECT fidelity as tie-breaker. Anchor training uses
the chosen coefficient on all seeds and flags any resulting mismatch. The
output-aware TopK ablation changes normalization, alignment, and AuxK in
sequence from a legacy-style recipe on the shared update budget. TopK L0
levels 8 and 32 are included for the same objective. Calibration fits and their
histories are retained. The first campaign uses bounded training rather than
automatically increasing budgets indefinitely.

## Published methods and adaptations

[Gao et al.](https://arxiv.org/html/2406.04093v1) and their
[training implementation](https://github.com/openai/sparse_autoencoder)
inform TopK, aligned initialization, tangent projection, and AuxK. Our
fixed FIT variance denominator, inactivity window and output/joint residuals
adapt that recipe. [Dunefsky et al.](https://arxiv.org/html/2406.11944v2)
and their [reference repository](https://github.com/jacobdunefsky/transcoder_circuits)
inform TC's sparse input-to-output mapping. [Braun et al.](https://arxiv.org/html/2405.12241v2)
motivate differentiating through a frozen teacher. Our squared final-logit
preservation replaces their end-to-end language-model objective.
[Bussmann et al.](https://arxiv.org/html/2412.06410v1) give global BatchTopK
and minimum-retained-value threshold calibration.
[Rajamanoharan et al.](https://arxiv.org/html/2407.14435v1) and the
[SAE Lens implementation](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/saes/jumprelu_sae.py)
inform the two rectangular-kernel surrogate gradients. The combined joint
normalization, four-objective factorial comparison and CART deployment are
local adaptations. This is a controlled validation, without claims of exact
reproduction or semantic interpretability.

Use `source setup.sh` and `python scripts/slurm/submit-dictionary-v2.py` from
a clean committed checkout. For resumption on an authorized GPU allocation,
use `python -m src.framework.direction1.dictionary_v2.campaign fit --run-dir
RAW --family FAMILY`. The CPU stages `audit`, `trees`, and `report` take the
same run argument and preserve completed artifacts.
