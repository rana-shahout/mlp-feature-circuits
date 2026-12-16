# Submission dashboard

[Latest verified figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures) · [Team instructions](TEAM.md) · [Research commits](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/) · [Dashboard history](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/DASHBOARD.md)

**Checked 2026-12-16 16:50 UTC** · Ready for specifications. Both assignments await Task 1 completion and Rana’s instructions. No launch authorization.

## Current submission experiments

| Task | Owner | Dependency and status | Source | Slurm | Review and tests | Next action |
| --- | --- | --- | --- | --- | --- | --- |
| 1 · minimal-teachers-v1 | Experiment owner | Implemented, report complete | 662f006 | Pilot 33271180, train 33271469, audit 33271471, report 33271474, publish 33271477 | Independent verdict pending. Pilot and audits passed | Owner finishes chain. Coordinator verifies publication |
| Repository cleanup and historical audit | Audit owner | Complete | Reviewed 662f006 | No rerun | Six studies checked | Preserve evidence and storage |
| 2 · transformer-mlp-trees-v1 | Coordinator pending assignment | Blocked on 1 and specification | Staged 662f006 | None | Implementation, review and tests pending | Lock site, token alignment, masks and tree complexity |
| 3 · minimal-feature-mlp-v2 | Coordinator pending assignment | Blocked on 1 and specification | Staged 662f006 | None | Implementation, review and tests pending | Lock affine baseline, width grid, fidelity criterion and deployed cost |

Task 1 run `20261216t154540z-55eff577-d209-4d2a-8279-8bd77d3fd59d` has incomplete metadata pending finalization. Smoke 33164764, pilot, training 0–7, audit 0–7 and report completed with exit 0:0. Publication pending. Preparation allocation 33247812 is separate. Unrelated 32559974_37 was held by an administrator. Leave recovery to the experiment owner.

## Decisions for Rana

No current gallery rerun is indicated by the checkpoint issue. Legacy repaired-policy estimates may require reruns. After Task 1, supply the two specifications and define whether fidelity means decisions, logits or both. No campaign is authorized.

## Resume management

Follow [the recovery checklist](TEAM.md#resume-on-engaging). Use main only. Reconcile the staged worktrees with current main before editing. Verify the publisher, then independently review Task 1 sealed evidence before paper inclusion. Refresh the local workspace and update this page after each transition.

## Acceptance checks for both specifications

- Freeze teacher, encoder, split hashes, paired seeds and validation-only selection. Prior repeated test evaluation and reused selection data limit historical claims. Count shared controls once. Check FIT-only scaling on rare and zero coordinates following fix 0de19c4.
- Capture loss inputs independently. Logits [0, ln(3)] imply probabilities [0.25, 0.75]. Use conflicting labels and a separate continuous vector. Check frozen weights after optimization. Report accuracy, agreement and logit RMSE separately.
- For Task 2 use distinct token and layer sentinels, hand-derived predictions and realized depth. For Task 3 use a known affine solution, distinguish one ReLU from a linear head and perturb test labels to check selection invariance. Report only the smallest tested qualifying model.
- Reject missing or duplicate replicas. Recompute metrics and uncertainty independently. Require separate review and CPU regression results on the same frozen candidate, then verify the pushed revision and follow authorization and Slurm preflight rules.

## Historical exploratory studies

The December 16 audit verified the six studies below for their stated comparisons. Reranking changed 198 of 273 legacy Digits8x8 choices. Keep old Digits and DNF estimates under review for repaired-policy claims. The gallery used 240 distinct schema-4 evaluation pairs and 125 separately verified fixed-budget local replacement pairs. No selection-related rerun is warranted.

Five Direction 1 studies reused TEST data. Architecture shortlists differed. Report requested K and achieved L0 separately. Of 240 fits, 21 missed the activity band. Four MNIST h1 JOINT fits achieved 49.48–55.08 against K=64. Local replacement used one DNF teacher. Neither high accuracy nor teacher fidelity establishes mechanistic recovery.

### T4 findings

In the [December 15 report](figures/direction1/feature-mlp-distillation/README.md), TC [1] reached 99.994% accuracy with logit RMSE 6.56. RAW [64, 16] reached 99.646% with RMSE 4.48. The accuracy and RMSE rankings differ. The SAE sweep omitted single-hidden-layer students. Treat missing widths as unmeasured.

## Latest verified exploratory figures

Input x, five paired replicas, mean and sample SD. Compare task accuracy (%) with teacher-logit RMSE (lower is better). Tree cells use validation-selected settings. Read the panels together.

### Recursive majority T4 · Small MLPs on x

![Student accuracy and logit error](figures/direction1/feature-mlp-distillation/recursive-majority-x.png)

### Recursive majority T4 · Tree readouts on x

![Tree task accuracy](figures/direction1/tree-readouts/majority-t4-task-x.png)

![Tree teacher-logit RMSE](figures/direction1/tree-readouts/majority-t4-rmse-x.png)

## Audited gallery inventory

| Study | Datasets | Completed (UTC) | Status |
| --- | --- | --- | --- |
| [Tree readouts](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/tree-readouts/) | DNF, MNIST, absolute value and majority T2/T4 | 2026-12-15 | Completed |
| [Frozen features and small MLPs](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/feature-mlp-distillation/) | DNF, MNIST and recursive majority (T4) | 2026-12-15 | Completed |
| [Decoder versus CART](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/decoder-check/) | DNF, MNIST, absolute value and recursive majority | 2026-12-14 | Completed |
| [Final-output CART](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/cart-final/) | Signed DNF and MNIST | 2026-12-13 | Completed |
| [Vector regression and majority CART](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/cart-vector-majority/) | Absolute value and recursive majority | 2026-12-14 | Completed |
| [Local replacement](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction2/local-replacement/) | Signed DNF | 2026-12-12 | Completed |

The plots and study links follow main. The status table is a coordinator snapshot. Check its timestamp before relying on it. Only mark publication verified after checking the remote gallery.
