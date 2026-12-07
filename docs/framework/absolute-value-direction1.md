# Direction 1 — Absolute Value — Dictionary Quality

The primary benchmark uses signed sparse continuous inputs with zero probability
0.9 and an independently initialized 64 → 256 → 64 affine–ReLU–affine teacher.
Train with vector MSE on FIT, select the checkpoint on SELECT, and freeze it before
dictionary training. The benchmark checks a supplementary exact decomposition
and requires trained-teacher SELECT NMSE below 0.001 before releasing dictionary
jobs. The 20,000-example TEST split is specified by a reserved seed and is
materialized only for a later authorized evaluation.

Widths 128 and 256 compete at each target K of 8, 16, and 32 for each canonical
Direction 1 objective. Deployed BatchTopK uses the validated margin calibration
on FIT. SELECT chooses width by activity feasibility and the objective's fidelity
loss. The selected width is repeated with five fresh training seeds. TC and
joint direct heads learn the frozen teacher's final 64 outputs. SAE, output-aware
SAE and joint also report output preservation through the teacher on decoded
inputs. The previous TC reconstruction result was an evaluation-only FIT linear
probe. Current TC results omit decoder reconstruction and preservation metrics.

Register `configs/framework/absolute-value-direction1-v2.yaml` with
`scripts/slurm/submit-absolute-value.py register`, then pass the printed bundle
to its `submit` action. Registration moves the earlier absolute-value pilot
links to the historical index and preserves their underlying artifacts. The
optional mixed control is documented in [the historical pilot](absolute-value.md).

The v2 configuration uses the first 1,024 FIT rows to calibrate deployment.
With 8,192 rows, the numerical cutoff margin excluded score gaps near the
requested 32 active features. The calibration audit checked that the smaller
sample retained the rounding guard and reached the intended SELECT activity.
To reuse the verified frozen teacher and FIT/SELECT data from the earlier
attempt, supply its bundle using `--teacher-source` during registration.
