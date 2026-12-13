# CART with probability and logit supervision

Run `source setup.sh` and `PYTHONPATH=. python scripts/slurm/submit-cart-sites.py submit`
on main. Use `status RAW` or `resume RAW --start STAGE` with the printed raw path.
Resume dispatches on the frozen protocol. The original site launcher remains
available with `--legacy-sites`.

JOINT (joint_probs) regresses softmax of the frozen final logits at temperature
one. JOINT_logits (joint_logits) regresses the full signed logits. Both use the
schema-4 joint family with one BatchTopK encoder and two independent affine
heads. The reconstruction target is x or the input to W2, depending on site.
Both heads use their own FIT population variance. The probability suffix applies
softmax only to teacher output, including preservation diagnostics. The direct
decoder remains unconstrained. DNF retains beta 4 and alternating ridge.
MNIST retains beta 1 and unit normalization.

The original site locks identify the teachers, splits, controls, logit encoders,
selected settings and validation-only extra leaf caps. Missing logit exports
trigger fresh fits. Identity mismatches fail closed. Eight short pilots precede
full training. New checkpoints and standalone export manifests include the
method and hashes of FIT and SELECT targets. Every tree is refit on logits.
The combined validation lock precedes TEST. Historical scores are read only
during reporting for a separate parity check. Paired differences match all
tree options and seeds. Review figures, Slurm accounting, parity and the
numerical findings before marking the exploratory bundle complete.
