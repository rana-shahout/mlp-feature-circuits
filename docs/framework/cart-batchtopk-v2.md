# Direction 1 — CART with Corrected BatchTopK

The frozen plan pins completed dictionary source bundles. For DNF and MNIST it
checks the selected recipe and continuation history, including the imported
MNIST checkpoint revision. For standard absolute value it checks the
five-replica FIT/SELECT selection file. The primary cohorts use K=64 for DNF
and MNIST and K=16 for absolute value. The K=8 and K=32 absolute-value cohorts
have their own supplementary curves. Each representation predicts the frozen
teacher's full output vector with a single CART. Mean output at depth zero
is a separate baseline. The decoder is used only in the dictionary-quality
diagnostics from the source cohort.

MNIST uses its reserved tree validation partition. DNF and absolute value
use their established SELECT splits. NMSE uses the mean of FIT population
variance over output coordinates. Absolute-value task NMSE uses the same
calculation on FIT mathematical targets. The combined lock binds source and
refinement identities and validation choices before reading TEST. Historical
TEST exposure is recorded by dataset in the frozen plan and report.

Register the committed plan with
`python scripts/slurm/submit-cart-batchtopk.py register configs/framework/cart-batchtopk-v2.yaml`.
Use the printed bundle with the launcher's `pilot` action. Pilot jobs validate
the source and time shallow, leaf-limited and unrestricted trees on full FIT
on the raw and one learned representation per dataset. After they finish,
use `launch BUNDLE`. This records observed pilot times and a bounded CPU
array resource plan, then submits the base, refinement, additional FIT
points, global lock, TEST and collection stages. Each worker uses one CPU.
Raw CART uses the same five paired random states. The run is resumable
using the recorded command after active jobs stop. The report records
invalid dictionaries and incomplete fits, including partially completed
campaigns, with source hashes and serialized model sizes.
