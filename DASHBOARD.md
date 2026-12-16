# Submission dashboard

[Latest verified figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures) · [Team instructions](TEAM.md) · [Research commits](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/) · [Dashboard history](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/DASHBOARD.md)

**Checked 2026-12-16 22:47 UTC** · Task 1 is complete. Task 1.5 is authorized through publication. Phase 2 and all later phases remain on hold.

## Current submission experiments

| Task | Owner | Dependency and status | Source | Slurm | Review and tests | Next action |
| --- | --- | --- | --- | --- | --- | --- |
| 1 · [minimal-teachers-v1](figures/direction1/minimal-teachers/) | Experiment owner | Complete, validation only | Training 662f006, recount dc2246b, gallery f0a30e9 | Pilot 33271180, train 33271469, audit 33271471, report 33271474, publish 33271477 all completed | Independent recount and testing passed. 43 CPU tests, 16 smoke tests, 3 CUDA controls and 21 recount checks passed | Use the corrected handoff. Keep TEST sealed |
| 1.5 · [minimal-teachers-cart-v1](docs/minimal-teachers-cart-v1.md) | Research manager with independent review, testing and figures | All 40 dictionary workers and 39 of 40 CART workers complete. Only higher-overlap exactly-one replica 1 running. TEST sealed | [0d2cb29](https://github.com/rana-shahout/mlp-feature-circuits/commit/0d2cb29dfd31cff827a039a81aa8b13c35eafe80) | CUDA smoke 33284856 completed on L40S. GPU 33284868 and CPU 33284884 completed. Accounting 33284993 and full GPU 33305955 completed. CPU 33305997_36 running. Report 33306001 and figure audit 33328512 pending | Independent pilot review passed. All 40 teacher hashes and open-split parity checks passed. 130 CPU tests passed on the same revision. Three CUDA checks passed | Independent review and tests passed for scaling. Monitor paired jobs and verify report before publication |
| Repository cleanup and historical audit | Audit owner | Complete | Reviewed 662f006 | No rerun | Six studies checked | Preserve evidence and storage |
| 2 · transformer-mlp-trees-v1 | Coordinator pending assignment | Awaiting specification | Staged 662f006 | None | Implementation, review and tests pending | Lock site, token alignment, masks and tree complexity |
| 3 · minimal-feature-mlp-v2 | Coordinator pending assignment | Awaiting specification | Staged 662f006 | None | Implementation, review and tests pending | Lock affine baseline, width grid, fidelity criterion and deployed cost |

Training run `20261216t154540z-55eff577-d209-4d2a-8279-8bd77d3fd59d` completed all 19 scheduled tasks. CPU allocation 33247812 produced corrected report `20261216t170630z-f5004e31-db9c-4fc6-a5c5-724236cfcc97`. Inclusive accuracy ties change MNIST pass counts without changing the chosen weights. Six cohorts met the reliability rule. Both exactly-one cohorts remain exploratory. Decoder results use one development seed and often fall short of the requested activity. No held-out claims.

Task 1.5 run `20261216t173350z-8241384f-546a-4ab5-bfde-6725b93a4aa3` uses five paired teachers per cohort. Six cohorts qualified and both exactly-one cohorts remain exploratory. The pilot covers replica zero at indices 0 and 25. Continue with the existing registration. All 364 pilot tree hashes passed. Four of five signed OR learned dictionaries missed their SELECT activity band. Preserve these selections. The remaining arrays exclude both pilot indices.

## Task 1.5 validation checkpoint

The source archive, protocol and configuration match the registration. Independent scientific review passed on 0d2cb29 and testing confirmed the existing verdict on that tree. GPU pilots took 31 s for OR and 21 s for absolute value. Neither provides a paired CART comparison.

Both CPU pilots completed on `mit_normal` in 16m50s and 21m01s. Peak RSS stayed below 3 GiB. The two pilots saved 0.35 and 1.63 GB. We budgeted 60 GB, 0.4–0.8 GPU hours and 30–55 allocated CPU hours for the study. The [publisher](scripts/publish_figures.py) requires successful CPU accounting for all CART indices.

All 295 feature records, 235 encoder hashes and 195 learned dictionary hashes were checked. Of the 195 fits, 165 used the activity fallback. Avoid matched-sparsity claims. The independent prepublication audit checked 6,005 rows across the six qualified cohorts. The pending audit replaces 33321743, cancelled before execution to correct the audit’s rounding of a half-way value.

Preliminary STUDENT_VAL results await locked replay and figure verification. No learned CART met the full 4/5 rule on a qualified cohort. Only the privileged DNF clause oracle reached behavioral reliability, at a 64-leaf cap on both OR tasks. TC lowered mean teacher NMSE versus RAW at all 26 tested settings on the five qualified classification tasks. The two unrestricted settings repeat the same fit. On absolute value, continuous JOINT ridge had mean teacher NMSE 0.00125 but only two replicas met the joint task and fidelity criterion. These data establish no end-to-end savings at the prescribed reliability.

Continue from the existing jobs and the full recovery note in the bundle logs. Verify both exploratory cohorts, selection locks, report, independent figure audit and gallery before final scientific handoff. Keep TEST and held-out challenges sealed. After verified publication, return the [scientific review](docs/CODEX_PROMPT_DIRECTION1.md#scientific-review-and-stop) and stop for Rana’s decision.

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
