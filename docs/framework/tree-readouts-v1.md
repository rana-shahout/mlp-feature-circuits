# Frozen tree readouts v1

Run from the tree-readouts-v1 worktree with the research venv. The launcher
archives the published Git revision. The first wave rebuilds the historical
index, checks every cell and profiles bounded pilot fits. The second wave is
submitted by the advance job only after a complete pilot. Use the training
partition authorized for the campaign.

```bash
source setup.sh
PYTHONPATH="$PWD" python scripts/slurm/submit-tree-readouts.py launch mit_normal
```

The original two-layer inputs are the locked decoder-check parents. A cell is
one dataset, one post-ReLU h1 or input x site, and one representation. RAW
has no encoder. SAE reconstructs the site, TC targets the teacher output, and
OA uses output-aware reconstruction. JOINT predicts the site plus softmax
probabilities for classification or the continuous teacher vector for
absolute value. JOINT_logits uses logits. All primary readouts regress
unmodified final teacher vectors. Prior TEST exposure makes results exploratory.

T4 uses the completed distillation source stages only. A pinned digest covers
all 72 relevant cache manifests, including development. The first paired T2
replica doubles as development because the historical inventory lacks a
separate matched development set for every method. T4 uses its independent
development pair. No source is refitted. A mismatch blocks subsequent work.
Replay uses the compatible CPU list and exact encoder values with 2048-row
chunks. Model fitting reads the same verified arrays across families.

The grid specifies two ridge and three configurations per tree family.
All are eligible for paired fitting through the low-cost, minimum validation
NMSE and two nearest remaining points to NMSE 0.10 and 0.01 rule. This small
grid keeps all points. The second selection uses five-pair validation means
and breaks ties by readout bytes, nodes and configuration hash. The archived
primary-only choices are retained separately. Class and centered-logit
diagnostics inherit the distinct CART configurations chosen by the three
validation objectives. They do not enter the primary ranking.

Each trial has one durable joblib model and an atomic receipt tied to the
source, seed and configuration. Slurm requeue resumes from these receipts.
Each stage has a single writer per cell, takes a file lock and records
exceptions. Never replace an archived cache. The collector reconciles
accounting, runs the Markdown and PDF checks and calls the shared gallery
publisher. Recover a completed upstream report with the frozen launcher
using the collect action and its absolute raw directory.

For later transformer work the output contract is an N by q array even
when q is one. The selected MLP output is the target. Neither class
diagnostics nor row centering apply to arbitrary hidden vectors.
