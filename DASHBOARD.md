# Submission dashboard

[Latest verified figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures) · [Team instructions](TEAM.md) · [Research commits](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/) · [Dashboard history](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/DASHBOARD.md)

**Checked 2026-12-17 01:55 UTC** · Tasks 1 and 1.5 are complete. Rana authorized only Phase 1.6 through publication. Phase 2 and all later phases remain on hold.

## Current submission experiments

| Task | Owner | Dependency and status | Source | Slurm | Review and tests | Next action |
| --- | --- | --- | --- | --- | --- | --- |
| 1 · [minimal-teachers-v1](figures/direction1/minimal-teachers/) | Experiment owner | Complete, validation only | Training 662f006, recount dc2246b, gallery f0a30e9 | Pilot 33271180, train 33271469, audit 33271471, report 33271474, publish 33271477 all completed | Independent recount and testing passed. 43 CPU tests, 16 smoke tests, 3 CUDA controls and 21 recount checks passed | Use the corrected handoff. Keep TEST sealed |
| 1.5 · [CART on minimal teachers](figures/direction1/minimal-teachers-cart/) | Research manager with independent scientific, testing and figure review | Published, validation only. TEST sealed | [Source 0d2cb29](https://github.com/rana-shahout/mlp-feature-circuits/commit/0d2cb29dfd31cff827a039a81aa8b13c35eafe80) · Gallery 2365869 | Smoke 33284856, pilots 33284868 and 33284884, accounting 33284993, arrays 33305955 and 33305997, report 33306001 and audit 33328512 completed | 130 CPU and 3 CUDA tests passed. Independent review, 448 locks, 56 figure pairs and remote replay verified | Reviewed by Rana. Preserve frozen inputs |
| 1.6 · [Ensembles on minimal teachers](docs/minimal-teachers-ensembles-v1.md) | Research manager, implementation, independent science and tests, reporting | Authorized. Reuse Phase 1.5 at matched total leaf budgets | [Plan](configs/framework/minimal-teachers-ensembles-v1.yaml) | Frozen at 2114723. Source verification 33347121 passed. OR pilot 33348271 passed. CPU array 33349475 and dependent report 33349519 submitted | Independent scientific review and 61 CPU tests passed on 2114723 | Monitor indices 1–39 and verify the report before publishing |
| Repository cleanup and historical audit | Audit owner | Complete | Reviewed 662f006 | No rerun | Six studies checked | Preserve evidence and storage |
| 2 · transformer-mlp-trees-v1 | Coordinator pending assignment | Awaiting specification | Staged 662f006 | None | Implementation, review and tests pending | Lock site, token alignment, masks and tree complexity |
| 3 · minimal-feature-mlp-v2 | Coordinator pending assignment | Awaiting specification | Staged 662f006 | None | Implementation, review and tests pending | Lock affine baseline, width grid, fidelity criterion and deployed cost |

Training run `20261216t154540z-55eff577-d209-4d2a-8279-8bd77d3fd59d` completed all 19 scheduled tasks. CPU allocation 33247812 produced corrected report `20261216t170630z-f5004e31-db9c-4fc6-a5c5-724236cfcc97`. Inclusive accuracy ties change MNIST pass counts without changing the chosen weights. Six cohorts met the reliability rule. Both exactly-one cohorts remain exploratory. Decoder results use one development seed and often fall short of the requested activity. No held-out claims.

## Phase 1.6

Run `20261217t012959z-286eced2-6d68-40ab-8a45-a83184f76791` compares four-tree forests and separate output trees against the verified CART and linear references. Five common leaf caps span 4 to 1,024. The OR pilot verified 104 models and 16 infeasible cells in 8m53s with under 2 GiB peak memory. The remaining array excludes index 0. The parent replay matched the ordered feature manifest, validation locks and metrics. Keep TEST and challenges sealed. No later phase is authorized.

## Task 1.5 scientific handoff

**Learned features improved fidelity without producing a reliable CART replacement.** Run `20261216t173350z-8241384f-546a-4ab5-bfde-6725b93a4aa3` evaluated five paired teachers per cohort. All 40 GPU and 40 CPU workers completed. The [gallery](figures/direction1/minimal-teachers-cart/) covers 7,670 trees and 565 diagnostic rows on STUDENT_VAL. The independent audit checked every plot against the numerical records. Audit 33328512 replaced 33321743 before execution to correct a rounding discrepancy in the checker.

- Neither RAW nor any learned or random representation passed a complete criterion on four of five replicas at one budget. Both exploratory exactly-one cohorts also missed every criterion. No strict classification or regression lock passed.
- Only the privileged clause oracle reached behavioral reliability on the two OR cohorts. Both needed a leaf cap of 64 (127 realized nodes) or a separate depth cap of 12. Signed OR reached 5/5 at 128 leaves or depth 12. Oracle ridge already passed on 5/5 signed and 4/5 higher-overlap replicas.
- TC reduced mean teacher NMSE versus RAW at all 26 settings on every qualified classification task. The two unrestricted settings repeat a fit. On absolute value, continuous JOINT ridge reached 0.00125 ± 0.00037 teacher NMSE versus 0.917 ± 0.00285 for unrestricted CART. Only two ridge replicas also met the ground-truth tolerance.
- On MNIST, unrestricted TC took 0.48 µs per example with cached features, 35.1 µs including dense encoding and 25.6 µs lazily, versus 1.71 µs for the teacher. Full storage averaged 60.2 times teacher storage. These batch-256 implementation timings establish no reliable cost savings.
- Of 195 learned dictionaries, 165 used the activity fallback. Historical wide-teacher studies also had activity misses and readout-dependent results. The data, search and evaluation policies differ, so width alone cannot explain differences. Keep TEST and held-out challenges sealed.

**Recommended decision for Rana.** Retain the fidelity criteria and treat the result as evidence that readout choice matters. Review the absolute-value affine gap before deciding whether to authorize any further study. Local approval covers validation evidence only. No successor is scheduled.

## Resume management

Follow [the recovery checklist](TEAM.md#resume-on-engaging). Use main only. Reconcile the staged worktrees with current main before editing. Task 1 approval covers validation evidence only. Refresh the local workspace and update this page after each transition.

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
