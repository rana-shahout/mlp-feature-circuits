# Submission dashboard

[Latest verified figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures) · [Team instructions](TEAM.md) · [Research commits](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/) · [Dashboard history](https://github.com/rana-shahout/mlp-feature-circuits/commits/submission-team/DASHBOARD.md)

**Last check 2026-12-16** · GitHub gallery inspected · ORCD queue unverified · Team awaiting first CLI session

## Needs Rana’s decision

Proposed first check for recursive majority T4 at input x. Does the smallest student preserve the decisions, the teacher logits, or both? Report these separately. Decide which fidelity criterion supports the paper’s claim before selecting a winner.

## Work in progress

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
