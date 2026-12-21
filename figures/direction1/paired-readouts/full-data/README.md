# Recursive Majority T2 · Phase 3 and Phase 4 data

| File | Rows | Unit |
| --- | ---: | --- |
| [Phase 3 metrics](phase3/metrics.csv) | 515 | One encoder configuration and seed, evaluated on WIDTH |
| [Encoder pairs](encoder-pairs.csv) | 515 | One link between phases, with eligibility and activity |
| [Phase 4 width selection](phase4/width-selection.csv) | 3,914 | One candidate MLP width and development pair |
| [Phase 4 metrics](phase4/metrics.csv) | 21,145 | One confirmed readout setting and seed pair |

Download the raw CSV if GitHub truncates the preview. Accuracies are fractions
from 0 to 1. Blank fields are unavailable or inapplicable. SD is sample SD
across five seeds. Group statistics repeat on individual rows. Both validation
splits have prior exposure. These files contain no TEST results.

## Joining the tables

Use `method,width,k,seed` in Phase 4 and the pair table. Use
`phase3_method,width,k,seed` from the pair table to match
`method,width,k,seed` in Phase 3. For example, Phase 4 calls the Phase 3
control “Random matched to SAE” by the name “Matched-SAE”.
The five encoder seeds 91201, 91207, 91213, 91219 and 91229 pair respectively
with `readout_seed` 94103, 94109, 94111, 94117 and 94121.

- `width` is representation width. SAE reconstructs inputs, TC predicts labels,
  JOINT does both and Random uses frozen projections. Each covers widths
  9, 11, 23, 34 and 512. Width 512 is diagnostic. For these encoders,
  `k=0` denotes dense ReLU and positive K targets 25%, 50% or 75% activity
  rounded to units. Phase 4 `gate` is round(4K/width).
- The remaining configurations include dense activity-matched random
  controls, RAW inputs, oracle L1 and L2 bits and Misaligned1–5 controls.
  `supervision` records the Phase 3 training signal.
- `l0` is the observed mean number of nonzero features per WIDTH example.
  `dead` is the fraction never active. `target_l0`, `activity_drift` and
  `random_activity_mismatch` give the saved target and activity checks where
  applicable. `eligible` records checkpoint eligibility (10% relative
  tolerance for positive K on SELECT). `fallback` flags fallback selection.
  `converged` tracks convergence separately. All outcomes are included.
- `macs` counts multiply-accumulates. `reconstruction_mse` measures mean
  squared input reconstruction error. `ceiling` gives empirical majority
  accuracy within identical discrete codes.

## Phase 3 · WIDTH

`native` scores the existing head. `ridge` and `logistic` score fresh affine
classifiers. `fresh_route` identifies the TUNE-selected route and `fresh`
its WIDTH accuracy. In the pair table, route-specific `_alpha` and `_ok`
give penalties and solver checks. `linear_ok` records the overall fit check.
`linear_status` in both Phase 3 tables reports whether one route reached
99% on at least four seeds. Without a pass, failed fit checks or fewer
than four eligible seeds make the result inconclusive.

For `l1_*` and `l2_*`, the targets are nine first-level and three second-level
oracle bits. `mean` and `worst` summarize best single-feature recovery across
bits. `matched` enforces one-to-one assignment and `distributed` uses the
full code. `correlation` and `worst_correlation` summarize alignment.
`count90/95/99` count recovered bits at those percentage thresholds and
`matched_count*` applies the assignment constraint. `matched_l1/l2` repeat
the assigned scores. Appended `_mean` and `_sd` on activity, reconstruction,
classifier and matched scores summarize seeds.

## Phase 4 · selection and confirmation

The selection file covers 19 `mlp_width` candidates per configuration on
two development seeds (`dev_seed` 94001 and 94003). `width_accuracy` is
the screening score. `confirmed` marks inclusion in the locked five-seed
evaluation. `tune_accuracy`, `best_epoch`, `lr` and `converged` describe the
selected checkpoint. Development fits have no STUDENT_VAL score.

In the metrics file, add `family,setting` to the join key for a unique row.

- `family=mlp` uses hidden width as `setting` (5,495 rows). CART (14,420)
  includes unrestricted trees, 15 depth caps and 12 leaf budgets separately.
  `readout_depth_cap/leaf_cap` give requested limits. `readout_depth/leaves/nodes`
  are realized depth, leaves and total nodes. Linear families are ridge
  (515), logistic (515) and native (200).
- `readout_accuracy` is ground-truth STUDENT_VAL accuracy.
  `readout_screening` is WIDTH accuracy and `readout_tune` is TUNE accuracy.
  Native rows lack those two scores. `readout_domain_accuracy` covers the
  reduced oracle domain where applicable. `readout_exact` requires perfect
  validation and, when available, perfect domain accuracy.
- Under `readout_`, `alpha` is the penalty, `converged/grid_converged` are
  selected and grid fit checks, `params/macs/dead` measure parameters,
  computation and inactive units, and `comparisons/distinct` summarize
  tree path comparisons and distinct features. `encoder_*` gives per-seed
  encoder activity, convergence and costs including additions and comparisons.
  `seed_l1_*` and `seed_l2_*` carry Phase 3 recovery. Unprefixed encoder
  and recovery fields summarize the configuration across seeds.
- `ok` flags a 99% pass, requiring convergence for linear routes.
  `mean/sd` summarize setting accuracy, `passes/perfect` count passing
  and exact seeds, and `node_mean/sd` and `depth_mean/sd` summarize tree size.
  Phase 4 `linear_status` uses STUDENT_VAL and one common route on four
  of five seeds. Unresolved convergence without a pass is inconclusive.
  `failed_linear` marks a seed where all linear routes converged and missed.
  `linear_failures` counts these seeds and `on_failed` counts passes among them.
- `mlp/cart` give the smallest qualifying hidden width or mean node count
  across settings with at least four passes. `depth_cap` summarizes qualifying
  depth budgets separately. `_exact` applies the exact criterion.
  `_setting` identifies the selected setting, `_on_failed` its passes on
  linear misses, `_best_mean` the highest setting mean and `untested` the
  gaps in MLP widths 1–64. These are minima over tested settings only.
- `_fixed` uses MLP width 8, CART leaf cap 64 or logistic classification.
  `_delta` is the paired fixed-score difference from the corresponding
  random control, using activity matching for dense encoders. Associated
  `_sd` columns describe seed variation.

## Provenance and verification

- Phase 3 · `20261218t004027z-c08a61ce-ee29-4a0b-91d1-4280ee778fa8`
  at `31655b524c58ba0d4060df0d16b0bf54f97dca70`
- Phase 4 · `20261218t135123z-d3cebbde-916f-4fb0-8a66-dda882cbffe3`
  at `5421b054abce43c38fd17acd757c86596718376e`

Both metrics files matched byte-for-byte after rebuilding the tables from
the original records, including the 75 matched controls. Checks covered
the frozen configuration and parent export hashes, all 103 configurations
and five seed pairs, both oracle levels, eligibility, activity, every CART
grid, MLP width locks and the ledger hashes of all 206 development files.
