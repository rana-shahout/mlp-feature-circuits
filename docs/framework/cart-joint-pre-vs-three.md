# Does postactivation supervision simplify CART?

From the checkout, run `source setup.sh` and
`PYTHONPATH=. python scripts/slurm/submit-cart-sites.py submit --joint`.
This registers the committed plan and snapshot. The printed raw path is RAW.
Use the same launcher with `status RAW` to reconcile Slurm and
`resume RAW --start STAGE` after all active jobs finish. Keep the original
snapshot, identity files and checkpoints. Complete publication after reviewing
the figure pairs, source identities, numerical tables and accounting.

This exploratory study reuses the locked development splits, validation-only
extra leaf caps, teachers and unmodified Raw, SAE, TC and output-aware SAE
definitions from the paired site study. It refits all trees and recomputes
validation choices. The original x TC retains its final-logit target.
No historical TEST scores enter the report.

At x, JOINT_pre reconstructs x and the signed output of W1. JOINT_three
reconstructs x and splits the auxiliary weight equally between signed W1
and its ReLU output. At h1 only JOINT_pre is defined. It reconstructs h1 and
predicts W2 logits. All targets have separate affine heads, FIT mean biases
and fixed FIT population variances. One weighted unit constraint spans each
atom's heads. The same weights scale detached AuxK residuals. These definitions
adapt the named heads of revision 888fd9c. No local replacement code is needed.

Each dataset inherits its v1 Joint batch size, activity target, draw count,
learning schedule, recovery and schema-4 selection. DNF drops alternating ridge
and the old logit weight. Reconstruction alignment precedes normalization to
give bit-identical paired initial encoders. Hash checks compare those encoders,
shared targets and final sampler states. Six isolated pilots precede the 30
fits. Five replicas share each teacher. Report sample SDs across replicas.

For each of the 110 sweeps the encoder runs on a single site. Its FIT
quantile cutoff uses strict greater-than deployment with 2048-row CPU feature
batches. Each tree learns the full teacher logits. The independent depth and
leaf sweeps share the constant FIT mean. Separate regularization settings
remain outside the main plots. A combined validation lock covers both sites
before TEST. For inference use cart.site_study.predict with the tree record,
FIT mean, encoder export for learned families and the stored W1 prefix at h1.
Only trusted local exports and joblib trees should be deserialized.
