# Direction 1 — CART Accuracy–Complexity Study

The study uses the frozen v3 teachers, development partitions and selected
encoder states. V3 smoke and calibration-only encoders contribute supplementary
curves. Fully trained variants enter the primary inventory irrespective of
readiness. Matching uses the complete training settings apart from seed.
Adaptive siblings rerun the controller. Other siblings retain the frozen
coefficient. Historical v1/v2 curves remain in their original results because
their selection and regularization protocols differ.

The [frozen plan](../../configs/framework/cart-v1.yaml) schedules controlled
leaf budgets, controlled depth budgets, shared intermediate budgets inferred
from realized development sizes, and a separate bounded regularization arm.
Every tree fits the full frozen logit vector on FIT with the same CART seed.
TEST evaluation of existing trees is held behind both dataset locks when
submitted together. Each dataset's lock records evidence for its configuration
and FIT/SELECT tree choices. TEST is exploratory given prior exposure.

Full eager features are memory-mapped per encoder and split. The saved
quality records retain trained decoder fidelity and FIT ridge diagnostics.
Path structure counts repeated and distinct feature references exactly.
Full, globally selected, and path-adaptive affine MAC estimates are reported
for independent gates. Competitive TopK retains the full extraction cost.

Launch from a clean committed checkout under the repository's Slurm rules.

```bash
source setup.sh
python scripts/slurm/submit-cart-study.py
```

After an interrupted array has stopped, resume the existing raw run with
`python scripts/slurm/submit-cart-study.py --resume RAW`. Existing fits,
caches and dictionary states are reused. When both datasets are unfinished,
finish their development locks before launching any resumed TEST stages.
The pool results index links registered runs, logs, fit metrics, and figures.
