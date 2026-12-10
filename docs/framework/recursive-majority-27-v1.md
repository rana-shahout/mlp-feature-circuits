# Direction 1 recursive majority on 27 bits

This isolated campaign studies whether earlier affine inputs improve sparse
output-supervised representations at a fixed remaining nonlinear suffix.
The primary pair shares the T4 prefix through h2. Raw controls pass the
same ordered views directly to multi-output CART. The width-245 sensitivity
approximately matches the width-512 h2 model in learned parameter count.

The frozen YAML defines the ordered split generator, paired teacher,
dictionary and CART seeds, and independent depth and leaf budgets. Teachers
optimize final labels. The crosscoders optimize detached logits. Intermediate
oracle gates are computed separately for threshold probes after validation
trees and dictionary choices are frozen. TEST requires a complete lock for
the relevant teacher depth. Both teacher depths use the same split IDs.

Activate the repository research environment and run
`PYTHONPATH=. python scripts/slurm/submit-recursive-majority.py register`.
Pass the printed raw run directory to the same launcher with `pilot RAW`.
The CPU audit, CUDA smoke, teacher arrays, full-FIT CART profile, and
dependent launcher run through Slurm. The launcher sizes the CART wall time
from the unrestricted pilot bound and limits array concurrency. All outputs
use the registered run, with code and configuration snapshotted by commit.
