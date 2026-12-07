# BatchTopK dictionary quality recovery

The campaign uses the existing canonical trainer and schema-4 loading.
The protocol field is part of the checkpoint identity, so changed training
interventions cannot silently resume a historical job. Development uses
only FIT and SELECT, with the same frozen teachers and target hashes as
the existing campaigns.

The [upstream implementation](https://github.com/bartbussmann/BatchTopK)
uses ReLU, one global batch budget and positive-only auxiliary features.
Both implementations can select zero when the positive supply is too
small. Upstream centers on the reconstruction bias, uses a tied initial
direction and counts inactive batches. This project uses FIT centering,
objective-specific independent heads, normalized losses, a processed-draw
dead window and an independently deployed FIT-quantile threshold.

Recovery compares the old gate and initialization with a positive initial
bias, larger AuxK and residual-based reseeding. TC chooses difficult FIT
examples using direct output residual energy. The input direction comes
from the centered exemplar. Heads are seeded from their own residuals.
Adam moments reset for the replaced rows and columns. Actual gate firing
updates the dead timer. The gate still emits only positive values.

TC and Joint compare a normalized reference, unconstrained geometry,
and an unconstrained periodic ridge readout. The ridge update fits
standardized deployed FIT codes in double precision, with fixed ridge
strength and a reset of readout moments. Joint retains independent heads
and the normalized reference retains their combined norm. An extra
fixed-threshold fine-tuning diagnostic is eligible when SELECT competitive
and deployment fidelity differ by more than 0.02 weighted NMSE.

The frozen plan caps the development study at five training recipes at
one anchor, two additional weight choices for OA and Joint, two paths over
at most four activity targets, and one optional threshold diagnostic.
Final evaluation uses the common predeclared anchor with five fresh
paired seeds. Direct runs at each K match the cumulative update cap of the
progressive path. Continuation stages each retain a best state and record
their parent digest. The continuation only advances if the stage meets its
activity band and the relaxed per-objective development fidelity limits.
Fresh optimizer states are used at transitions. Controls include learned
ReLU and FIT PCA, and the native-weight ReLU TC algebra check.

From the checkout, source setup.sh and run
`PYTHONPATH=. python scripts/slurm/submit-batchtopk-quality.py` to register
a new run and submit the historical audit and CUDA smoke. From the same
committed checkout use `--launch RAW_PATH` after those finish. Resume an
individual shard via its logged Slurm invocation with the original raw
path and array index. The report is a CPU dependency of the final stages.
The raw directory contains resumable checkpoints and standalone encoders.
The browsable bundle contains metadata, metric tables, and figures.


A divergent development candidate is recorded in `failed-fits.json`.
Completed candidates remain available for selection from the same frozen
grid. A numerical failure in an evaluation seed leaves that seed recorded
and the cohort incomplete. The `--continue-from RAW_PATH` launcher can
import a completed MNIST cohort and its CUDA smoke validation to resume
DNF and Digits8x8 under a fresh bundle. The imported metrics keep their
original source revision and checkpoint references.
