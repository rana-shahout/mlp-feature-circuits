# Direction 1 dictionary learning

The [v4 digits repair](docs/framework/dictionary-repair-v4.md) uses the shared trainer with a new checkpoint schema. The protocol below documents the historical v3 experiments.

**Dictionary Learning v3** is the canonical protocol for DNF and Digits8x8.
It uses the original frozen two-layer teachers, FIT and SELECT partitions,
and cached final logits. No sparse configuration met all existing three-seed
readiness criteria. Open [the results index](results/INDEX.md) on Engaging for
the reports, checkpoint catalog, configurations, histories, and logs.
Run `bash scripts/init-results.sh` once per checkout to expose pool results.

## Objectives

The centered affine encoder takes the original input, with scores
$s=A(x-\mu)+a$ and latents $z=\phi(s)$. Decoder heads map back to original
input coordinates or final teacher logits. Define

$$
L_x = \frac{\operatorname{MSE}(Pz+b_x,x)}{v_x},
\qquad
L_y = \frac{\operatorname{MSE}(Bz+b_y,F(x))}{v_y},
\qquad
L_{\mathrm{OA}}
  = \frac{\operatorname{MSE}(F(Pz+b_x),F(x))}{v_y}.
$$

The denominators are fixed mean coordinatewise FIT variances.
The teacher is frozen, and the output-aware loss differentiates through
the reconstructed input. Joint uses independent input and output heads with
one shared encoder. A zero-weight joint head is absent.

| Objective | Main loss |
| --- | --- |
| SAE | $L_x$ |
| TC | $L_y$ |
| Output-aware SAE | $\alpha L_x+\beta L_{\mathrm{OA}}$ |
| Joint SAE + TC | $\alpha L_x+\beta L_y$ |

## Gates and optimization

- **ReLU-L1** uses ReLU and an L1 penalty equal to the mean per-example sum
  of absolute codes. A zero coefficient is the unpenalized control.
- **TopK** keeps at most K positive scores per input and breaks ties by
  ascending feature index. Full-width TopK takes the ordinary ReLU path.
- **BatchTopK** keeps at most $NK$ positives across a training batch of
  $N$ examples. At each evaluated checkpoint, deployment uses a scalar
  threshold equal to the mean minimum retained positive activation over
  nonempty FIT calibration batches. Empty batches are recorded. If all are
  empty the threshold is zero.
- **JumpReLU** passes scores above learned positive per-feature thresholds
  and penalizes mean L0. The activation and L0 term use rectangular-kernel
  threshold gradients, with a log-threshold parameterization and separate
  threshold learning rate. Initial thresholds and kernel width use FIT
  score statistics.

Initialization sets decoder biases to FIT means and scales initial encoder
scores on FIT. Aligned initialization starts encoder rows parallel to the
input decoder directions when available. TC initializes in input space.
Unit decoder constraints and tangent projections operate in normalized target
coordinates. Joint uses a single combined column
$[p/\sqrt{d v_x};\,b/\sqrt{q v_y}]$, preserving the ratio between heads.
Weighted L1 is the alternative scale-invariant penalty.

TopK and BatchTopK use AuxK over inactive features. The auxiliary code
predicts detached residuals using bias-free decoder weights and fixed FIT
variance normalization. Output-aware AuxK uses the input residual. Joint
AuxK uses both weighted residuals. The separately labeled recycling variant
reinitializes dead features from large residuals and resets their Adam
moments. AuxK and recycling run during training.

The [frozen v3 plan](configs/framework/dictionary-v3/development.yaml)
defines warmups, decay, budget, convergence and readiness. Penalized anchors
use three coarse coefficients and two refinements, each trained to 6,000
updates. Selection uses terminal deployment L0 on SELECT. The selected
first-seed state continues under its exact identity, and the other two seeds
repeat its coefficient. The adaptive controller and recovery variants have
separate identities. Final runs can extend from 15,000 to 20,000 updates
under the frozen criteria. Readiness requires fidelity, L0 within 10%,
fewer than 5% training-dead features, stability, and a bounded FIT–SELECT
gap for every seed. JumpReLU calibration and JumpReLU-TC feature collapse
remain unresolved. The reports document which other criteria each fit missed.

## Training and resuming

Use the repository's Slurm rules and submit authorized runs from a clean,
committed checkout. The launcher registers new pool directories and snapshots
source at the recorded commit.

```bash
source setup.sh
python scripts/slurm/submit-dictionary-v3.py
```

For a stopped shard, use the original registered raw run and the existing
source snapshot. Substitute its path for `RAW` and the objective ID for
`FAMILY`. This command runs inside an authorized CUDA allocation with the
research environment active.

```bash
bash scripts/slurm/dictionary-v3.sbatch fit --run-dir /path/to/RAW --family FAMILY
```

The wrapper uses the campaign module in the registered source snapshot.
The optimizer checks the complete stored identity on resume. Use the
recorded Git revision for historical [v2](docs/archive/dictionary-learning-v2.md)
and [v1 sensitivity](docs/framework/sensitivity.md) experiments.

## Load the saved dictionary

Use the [checkpoint catalog](results/direction1/dictionary-v3/CHECKPOINTS.md)
to locate the candidate directory. Encoder exports use PyTorch object
serialization. Load them from trusted local runs only. The legacy
`dictionary_v2.gates.Encoder` import remains available for older exports.

```python
from src.framework.direction1.dictionary.checkpoints import load_dictionary, load_encoder

encoder = load_encoder(candidate / "encoder.pt")
codes = encoder(x)
selected_codes = encoder.features(x, [2, 0, 5])

# Use the run's original FIT inputs and cached FIT teacher logits.
dictionary = load_dictionary(candidate / "state.pt", fit_inputs, fit_logits)
reconstruction = dictionary.input_head(codes) if dictionary.input_head is not None else None
prediction = dictionary.output_head(codes) if dictionary.output_head is not None else None
```

Here `candidate` is a `pathlib.Path`, and `x` is a batch in the original
teacher input coordinates. Use the same device and dtype for inputs and the
loaded model. Selective extraction computes requested affine rows in order
for ReLU, deployed BatchTopK, JumpReLU and full-width TopK. Competitive TopK
needs scores across the full dictionary. Use `encoder(x)[:, indices]` for
that gate.

## Code-reading order

Start in [the canonical package](src/framework/direction1/dictionary/).

1. `gates.py` defines scoring, activation, FIT BatchTopK calibration,
   selective extraction and encoder export.
2. `objectives.py` defines heads, losses, initialization, decoder geometry,
   and AuxK. `recovery.py` implements residual recycling.
3. `optimization.py` handles updates, selection, and exact resume.
   `calibration.py` ranks activity matches and proposes coefficient refinements.
4. `evaluation.py` measures losses and activity. `diagnostics.py` adds the
   linear probe, utilization, stability and readiness. `checkpoints.py`
   loads selected models and encoder exports.
5. [The v3 campaign](src/framework/direction1/dictionary/campaign.py)
   owns frozen inputs, experimental stages and configuration. Its
   `reporting.py` publishes the FIT/SELECT-only comparisons.

The [historical v2 methods note](docs/archive/dictionary-learning-v2.md#published-methods-and-adaptations)
records the published references and local adaptations reused in v3.
