# Corrected BatchTopK CART at x and h1

This opt-in exploratory comparison reuses the locked DNF and official MNIST
x cohort. Both TEST sets were previously assessed. The plan pins the original
CART configuration, lock and source manifest plus the quality configuration
and manifest by SHA-256. No archive is a write destination. The archive audit
requires 25 complete validation sweeps per dataset. A changed or missing
artifact stops the run for investigation.

From the checkout under Bash, use `source setup.sh` and
`PYTHONPATH=. python scripts/slurm/submit-cart-sites.py submit`.
The first printed path is RAW. Slurm runs the committed snapshot. After the
audit and isolated short Joint pilot, CPU workers profile full FIT. The
40 CUDA fits use the x-selected settings in order. Each starts fresh
and uses only its own continuation checkpoints. The frozen W2 maps
reconstructed h1 to logits with the original bias. FIT supplies the
calibration rows and both variance scales. BatchTopK competition is for
training. Deployment uses strict score > cutoff. Float32 dot products near
the cutoff can round differently across kernels. Use the recorded CPU
batching of 2048 rows to reproduce the cached features.

Each of 50 h1 sweeps uses the original CART seed and grid plus the archived
validation refinements. The combined lock binds the x lock, new source
records, caches, tree checksums and separate five-replica validation choices.
Only the report imports archived TEST measurements. Negative h1 minus x
NMSE and positive accuracy favor h1. Within-site deltas subtract that site's
raw tree. Operation estimates count dense prefix and encoder work separately
from traversal. No speedup follows from node counts alone.

For trusted local artifacts, call `site_study.predict` with preprocessed
float32 x, a per-tree record from the raw directory (add site x on an
archived copy), and the FIT mean from source.json. For h1 supply the
deserialized banks/DATASET/prefix.pt linear layer. For learned models pass
the standalone encoder from load_encoder. Neither decoder nor W2 is needed.

Use `PYTHONPATH=. python scripts/slurm/submit-cart-sites.py status RAW`
to reconcile accounting. After jobs stop, resume with the same launcher
using `resume RAW --start STAGE`. Preserve the frozen snapshot and log
history. Numerical failures retain the seed and block TEST. Collection leaves
the bundle incomplete until manual summary, accounting and figure review.
