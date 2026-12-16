# Submission dashboard

[Latest verified figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures) · [Team instructions](TEAM.md) · [Research commits](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/) · [Dashboard history](https://github.com/rana-shahout/mlp-feature-circuits/commits/submission-team/DASHBOARD.md)

**Checked 2026-12-16 16:14 UTC** · Ready for specifications. Both assignments await Task 1 completion and Rana’s instructions. No launch authorization.

## Sprint queue

| Task | Owner | Dependency and status | Source | Slurm | Review and tests | Next action |
| --- | --- | --- | --- | --- | --- | --- |
| 1 · minimal-teachers-v1 | Existing experiment session | Running | 662f006 | Pilot 33271180, train 33271469, audit 33271471, report 33271474, publish 33271477 | Independent verdict unknown. Pilot passed | Owner finishes chain. Coordinator verifies publication |
| Repository cleanup and historical audit | Existing audit session | In progress per Rana | Unknown | Unknown | Unknown | Await owner handoff. Avoid overlapping edits |
| 2 · transformer-mlp-trees-v1 | Coordinator pending assignment | Blocked on 1 and specification | Staged 662f006 | None | Design only, untested | Lock site, token alignment, masks and tree complexity |
| 3 · minimal-feature-mlp-v2 | Coordinator pending assignment | Blocked on 1 and specification | Staged 662f006 | None | Design only, untested | Lock affine baseline, width grid, fidelity criterion and deployed cost |

Task 1 run `20261216t154540z-55eff577-d209-4d2a-8279-8bd77d3fd59d` has running metadata. Smoke 33164764, pilot and training elements 0–5 completed with exit 0:0. Elements 6–7 were running. Audit 0–7, report and publication awaited successful dependencies. Preparation allocation 33247812 is separate. Unrelated 32559974_37 was held by an administrator. Leave both sessions and their jobs to their owners.

## Resume management

1. Read [TEAM.md](TEAM.md) and current repository instructions. Fetch submission-team and check its clean dedicated worktree against the remote. Use Git worktree listings to locate the three sibling checkouts named with the mlp- prefix and the branch or task name. Check owner handoffs before changing any scope.
2. Refresh on session start, stage changes, blockers and handoff. Join run metadata to live squeue and sacct -X records by job and array index. Missing accounting stays unknown. Flag failed elements and unsatisfied dependencies separately. Never resubmit from a queue disappearance.
3. Track execution and publication separately. Require all expected jobs through publication completed with 0:0, validated bundle metadata, and the remote main study README matching run, protocol and source SHA with every expected PNG. Link the verified revision and retain previous links on failure. One coordinator updates changed rows and verifies the remote dashboard SHA. These are session-driven checks. No polling daemon runs.
4. Both experiment worktrees are clean detached snapshots. On assignment, reconcile the base with updated main and the cleanup owner, then create each named branch before editing. Use the shared Python 3.12 environment read-only. Source setup.sh from the assigned root and set PYTHONPATH to that root. Pin Slurm working directory and verify actual entry point origins in every job because editable imports can resolve to main. Use separate run IDs, logs and frozen configurations. Register branch-aware publisher checks before launch.

## Acceptance checks for both specifications

- Freeze teacher, encoder, split hashes, paired seeds and validation-only selection. Prior repeated test evaluation and reused selection data limit historical claims. Count shared controls once. Check FIT-only scaling on rare and zero coordinates following fix 0de19c4.
- Capture loss inputs independently. Logits [0, ln(3)] imply probabilities [0.25, 0.75]. Use conflicting labels and a separate continuous vector. Check frozen weights after optimization. Report accuracy, agreement and logit RMSE separately.
- For Task 2 use distinct token and layer sentinels, hand-derived predictions and realized depth. For Task 3 use a known affine solution, distinguish one ReLU from a linear head and perturb test labels to check selection invariance. Report only the smallest tested qualifying model.
- Reject missing or duplicate replicas. Recompute metrics and uncertainty independently. Require separate review and CPU regression results on the same frozen candidate, then verify the pushed revision and follow authorization and Slurm preflight rules.

## Deferred T4 questions

The following proposals are parked pending the audit owner’s handoff.

Proposed first check for recursive majority T4 at input x. Does the smallest student preserve the decisions, the teacher logits, or both? Report these separately. Decide which fidelity criterion supports the paper’s claim before selecting a winner.

### Earlier proposals

| Question | Owner | Review | Tests | Run | Next action |
| --- | --- | --- | --- | --- | --- |
| T4 small MLP comparison | Coordinator | Proposed | Unverified | Existing gallery | Trace targets and compare tested widths |
| T4 trees vs small MLPs | Coordinator | Proposed | Unverified | Existing gallery | Check teacher, split, seeds and metrics match |

## Evidence to check first

In the [December 15 report](https://github.com/rana-shahout/mlp-feature-circuits/blob/submission-team/figures/direction1/feature-mlp-distillation/README.md), TC [1] reached 99.994% accuracy with logit RMSE 6.56. RAW [64, 16] reached 99.646% with RMSE 4.48. The accuracy and RMSE rankings differ. The SAE sweep omitted single-hidden-layer students. Treat missing widths as unmeasured.

## Latest plots from main

### Recursive majority T4 · Small MLPs on x

![Student accuracy and logit error](https://github.com/rana-shahout/mlp-feature-circuits/blob/main/figures/direction1/feature-mlp-distillation/recursive-majority-x.png?raw=true)

### Recursive majority T4 · Tree readouts on x

![Tree task accuracy](https://github.com/rana-shahout/mlp-feature-circuits/blob/main/figures/direction1/tree-readouts/majority-t4-task-x.png?raw=true)

## Gallery inventory at first check

| Study | Datasets | Completed (UTC) | Status |
| --- | --- | --- | --- |
| [Tree readouts](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/tree-readouts/) | DNF, MNIST, absolute value and majority T2/T4 | 2026-12-15 | Completed |
| [Frozen features and small MLPs](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/feature-mlp-distillation/) | DNF, MNIST and recursive majority (T4) | 2026-12-15 | Completed |
| [Decoder versus CART](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/decoder-check/) | DNF, MNIST, absolute value and recursive majority | 2026-12-14 | Completed |
| [Final-output CART](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/cart-final/) | Signed DNF and MNIST | 2026-12-13 | Completed |
| [Vector regression and majority CART](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction1/cart-vector-majority/) | Absolute value and recursive majority | 2026-12-14 | Completed |
| [Local replacement](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures/direction2/local-replacement/) | Signed DNF | 2026-12-12 | Completed |

The plots and study links follow main. The status table is a coordinator snapshot. Check its timestamp before relying on it. Only mark publication verified after checking the remote gallery.
