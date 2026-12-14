# Single-site vector CART extension

From the committed checkout on Engaging, source setup.sh, export PYTHONPATH=$PWD
and run `python scripts/slurm/submit-cart-sites.py submit --vector`. Keep the
printed raw directory. This first phase checks the pinned archives, runs 18
development pilots, trains missing encoders and profiles two full-row forest
trees for each extreme leaf cap, site and Raw or JOINT representation.
Review profile JSON files before running
`python scripts/slurm/submit-cart-sites.py resume RAW --start base`.
The launcher uses the slowest two-tree measurement to size the forest jobs.
The base CART and forest arrays run independently. Use the same launcher with
`status RAW` to reconcile Slurm after execution. Resume a failed stage by name
once all earlier writers have exited. Review numerical, link and figure
checks and complete publication in the reserved bundle.

The absolute-value teacher, standard space and selected width-256 K=16
margin-calibrated recipes are pinned to the corrected archive. Its one JOINT
target is the 64-coordinate continuous teacher output. The T2 teacher path
checks the training contract, state hash, ordered IDs, cached activations and
labels. Majority dictionaries inherit the locked DNF recipes at width 512
and K=64. One JOINT predicts softmax probabilities at temperature 1 and one
predicts logits. Both regress with an affine head and share the same DNF
settings and sampler seed. Neither task uses oracle features.

All trees predict full teacher vectors. The first ReLU and the encoder
are exported separately. For trusted artifacts load the prefix from
banks/DATASET/TEACHER/prefix.pt at h1 and apply ReLU, then load the encoder
from the source manifest unless using Raw. Load the joblib predictor. For a
forest use vector_tree.prefix_model with the recorded tree count. The
constant uses the FIT mean in development.json. A forest prefix stores
its actual serialized size and sums node counts, leaves, parameters and
path lengths over trees. The stable seed and ordered estimator list
allow exact replay from one 128-tree artifact per leaf cap.

The shared validation refinements use only finite base leaf points. Choices
minimize realized depth or total nodes at each fidelity target. For a total
node limit choose the lowest mean teacher NMSE on validation among eligible
leaf points and the constant or among eligible forest prefixes. Comparisons
pair all five seeds. TEST is exploratory. A separate combined lock binds both
learners and both datasets. The old recursive-majority depth lock is still
required for calls using the historical protocol.
