# Submission dashboard

[Latest verified figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures) · [Team instructions](TEAM.md) · [Research commits](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/) · [Dashboard history](https://github.com/rana-shahout/mlp-feature-circuits/commits/main/DASHBOARD.md)

**Checked 2026-12-23 17:05 UTC** · Rana reviewed VR1. SDV1 published and awaiting Rana’s scientific review. All further work on hold.

## Current submission experiments

| Task | Owner | Dependency and status | Source | Slurm | Review and tests | Next action |
| --- | --- | --- | --- | --- | --- | --- |
| 1 · [minimal-teachers-v1](figures/direction1/minimal-teachers/) | Experiment owner | Complete, validation only | Training 662f006, recount dc2246b, gallery f0a30e9 | Pilot 33271180, train 33271469, audit 33271471, report 33271474, publish 33271477 all completed | Independent recount and testing passed. 43 CPU tests, 16 smoke tests, 3 CUDA controls and 21 recount checks passed | Use the corrected handoff. Keep TEST sealed |
| 1.5 · [CART on minimal teachers](figures/direction1/minimal-teachers-cart/) | Research manager with independent scientific, testing and figure review | Published, validation only. TEST sealed | [Source 0d2cb29](https://github.com/rana-shahout/mlp-feature-circuits/commit/0d2cb29dfd31cff827a039a81aa8b13c35eafe80) · Gallery 2365869 | Smoke 33284856, pilots 33284868 and 33284884, accounting 33284993, arrays 33305955 and 33305997, report 33306001 and audit 33328512 completed | 130 CPU and 3 CUDA tests passed. Independent review, 448 locks, 56 figure pairs and remote replay verified | Reviewed by Rana. Preserve frozen inputs |
| 1.6 · [Ensembles on minimal teachers](figures/direction1/minimal-teachers-ensembles/) | Research manager with independent review, testing and reporting | Published, validation only. TEST and challenges sealed | [Protocol](docs/minimal-teachers-ensembles-v1.md) · Source 2114723 · Gallery 5f6eb1b | Verification 33347121, pilot 33348271, array 33349475, report 33349519 and audit 33349620 completed | Independent scientific review and 61 tests passed. All 40 shards, 55 figure pairs, locked replay and remote hashes verified. Publication allocation 33346246 | Reviewed by Rana |
| Phase 2 · [Controlled feature quality](figures/direction1/majority-controls/) | Research manager with independent science, testing and reporting | Recursive Majority T2, published validation evidence only | [Protocol](docs/majority-controls.md) · Fit 631d44f · Plot spacing cd9ccf5 · Gallery e0f14cd | Verification 33418695, L1 pilots 33419299, array 33420431 and report 33420436 completed. Review and publication allocation 33415045 | Science and 91 CPU tests passed on the frozen revision. Independent evidence review, spacing regression, all 17 figure pairs and remote hashes passed | Reviewed by Rana |
| Phase 2.1 · [Training validation](figures/direction1/majority-training-validation/) | Research manager | Published T2 validation only | [Protocol](docs/majority-training-validation.md) · Code 767d580 · Gallery 883b15e | Pilot 33491292, screen 33491838, confirmations 33491851 and report 33491860 completed. Publication allocation 33472314 | Independent science, eight tests, sealed review, five figure pairs and remote hashes passed | Reviewed by Rana |
| Phase 3 · [Budgeted encoders](figures/direction1/budgeted-encoders/) | Research manager | Published T2 validation only | [Protocol](docs/budgeted-encoders.md) 31655b5 · [Matched controls](docs/budgeted-matched.md) 13335a8 · [Replay](docs/budgeted-replay.md) f042e30 · Gallery bd222c2 | Pilot 33499900, training 33500941, assessment 33500945 with recovery 33507617, matched 33502277 and final report 33511760 completed | Independent science, 10 tests, sealed audit, 1,545 matrices, ten figure pairs and remote hashes passed | Reviewed by Rana |
| Phase 4 · [Paired readouts](figures/direction1/paired-readouts/) | Research manager | Published T2 validation only | [Protocol](docs/paired-readouts.md) · Frozen 5421b05 · Gallery 75c0bcc | GPU pilot 33578900, CPU recovery 33582661 after startup timeout 33578904, GPU 33583050, CPU 33583056, report 33583058 completed. Audit and publication 33575172 | Independent science, 15 tests, all 21,145 rows, checkpoint samples, 12 figure pairs and remote hashes passed | Reviewed by Rana |
| Phase 5 · [Full cost](docs/full-cost.md) | Research manager | Frozen T2 controls, Rana authorized Phase 5 only | c13336a | GPU pilot 33640148 passed. Training 33640481, CPU 33640493, GPU 33640496 and report 33640507 all completed 0:0 | Independent science and 22 CPU tests passed on the committed tree. All 40 historical predictions replayed on CPU | Gallery 7e53c06 verified. Reviewed by Rana |
| Repository cleanup and historical audit | Audit owner | Complete | Reviewed 662f006 | No rerun | Six studies checked | Preserve evidence and storage |
| 2 · [transformer-mlp-trees-v1](docs/transformer-mlp-trees-v1.md) | Research manager | Phase 6 only, 30 layers screened | Frozen 45c50b7 · scheduling a370f0e | Pilot 33645181 and screen 33645849 complete. Lock 33645864, confirmation 33648585, timing 33648591, report 33648597, audit and managed publication 33648612 completed 0:0 | Science and 32 tests passed. All 510 fresh affine screen fits converged. SAE and width-8 outcomes optimization-limited | Verified gallery e1b4236. Reviewed by Rana |
| 6.1A · [transformer-data-scaling](figures/direction1/transformer-data-scaling/) | Research manager | Validation only | 62e7308 | 33737754,33738622,33738640,33738645,33738648,33738651,33738677 completed | Independent audits and gallery 4321c67 verified | Reviewed by Rana |
| 6.1B · [transformer-feature-scaling](figures/direction1/transformer-feature-scaling/) | Research manager | Complete | Frozen b95ca90 | 33832078, 33832438, 33832453, 33832482, 33832532 and publication 33832621 completed | 44 successful records and 31 images verified. Handoff 33832626 expected an obsolete audit message. Reconciled the actual passing verdict | Reviewed by Rana |
| 6.2A · [transformer-local-mlp-l13](docs/transformer-local-mlp-l13.md) | Research manager | Layer 13 only | Frozen 98e9959 | [Published](figures/direction1/transformer-local-mlp-l13) at aeee58c | Independent science, testing, audit and replay passed | Reviewed by Rana |
| SD1 · [sd1-layer13-token-trees](docs/sd1-layer13-token-trees.md) | Research manager | Layer 13 only | Frozen 03c13d8 | [Published](figures/direction1/sd1-layer13-token-trees) at 94bcd55e | Independent science, testing, audit and gallery replay passed | Reviewed by Rana |
| SD1.1 · [Temporal history](figures/direction1/sd11-layer13-temporal-history/) | Research manager | Layer 13 only | [Protocol](docs/sd11-layer13-temporal-history.md) · f4e662d · Gallery a83d3c7 | [Completed jobs and evidence](#sd11-scientific-handoff) | Science PASS, 112 tests, sealed audit and gallery verified | Reviewed by Rana |
| SD1.2 · [Candidate trees](figures/direction1/sd12-layer13-candidate-trees/) | Research manager | Layer 13 only | [Protocol](docs/sd12-layer13-candidate-trees.md) · 4125954 · Gallery 45a28fd | [Completed jobs and evidence](#sd12-scientific-handoff) | Science PASS, 136 tests, sealed audit and gallery verified | Reviewed by Rana |
| SD1.3 · [Candidate scoring](figures/direction1/sd13-layer13-candidate-scoring/) | Research manager | Layer 13 only | [Protocol](docs/sd13-layer13-candidate-scoring.md) · 3637570 · gallery d877d02 | [Completed jobs and evidence](#sd13-scientific-handoff) | Science PASS, 144 tests, audit and remote hashes verified | Reviewed by Rana |
| SDV1 · Transformer drafter | Research manager | Published at f9bbbcc, awaiting Rana’s scientific review | [Protocol](docs/sdv1-transformer-raw.md) · 402d891 | 34261479.1, 34274813, 34275669, 34278108, 34282242, 34284495, 34286216, 34287277 | Science PASS, 112 tests, independent audit and gallery verified | [Scientific handoff](#sdv1-scientific-handoff) · STOP |
| VR1 · [Verification and reuse](figures/direction1/vr1-verification-reuse/) | Research manager | Both endpoints complete, five paired seeds | [Protocol](docs/vr1-verification-reuse.md) · 509a964 · gallery 18cbd2b | [Evidence](#vr1-scientific-handoff) | Science PASS, 105 tests and independent sealed audit | Reviewed by Rana |
| SD1.4 · [Site and width scoring](figures/direction1/sd14-layer-width-scoring/) | Research manager | Five sites screened, four confirmed | [Protocol](docs/sd14-layer-width-scoring.md) · f84ff31 · gallery e2eddc2 | [Completed jobs and evidence](#sd14-scientific-handoff) | Science PASS, 156 tests, independent audit and gallery verified | Reviewed by Rana |
| 3 · minimal-feature-mlp-v2 | Coordinator pending assignment | Awaiting specification | Staged 662f006 | None | Implementation, review and tests pending | Lock affine baseline, width grid, fidelity criterion and deployed cost |

Training run `20261216t154540z-55eff577-d209-4d2a-8279-8bd77d3fd59d` completed all 19 scheduled tasks. CPU allocation 33247812 produced corrected report `20261216t170630z-f5004e31-db9c-4fc6-a5c5-724236cfcc97`. Inclusive accuracy ties change MNIST pass counts without changing the chosen weights. Six cohorts met the reliability rule. Both exactly-one cohorts remain exploratory. Decoder results use one development seed and often fall short of the requested activity. No held-out claims.

## SDV1 scientific handoff

**Awaiting Rana’s scientific review.** [Gallery](figures/direction1/sdv1-transformer-raw/) · [Protocol](docs/sdv1-transformer-raw.md) · ORCD run `20261223t153301z-29103680-e25f-4e84-9b89-6ca2aa2ff936`.

SmolLM2-135M drafted up to four tokens. SmolLM2-1.7B verified each prefix. All 2,848 outputs matched target-only greedy decoding token for token, including the smoke test. Independent checks covered all 89 shards and 68,801 proposal positions, including masked tails. The cache preserves normalized MLP inputs and writes from all 30 layers, final states and aligned proposal records. TEST stayed sealed.

Across 1,024 evaluation stories, 10,259 of 15,307 eligible proposals matched. Conditional agreement at steps 1–4 was 67.33%, 65.75%, 67.07% and 68.98%. The target accepted 1.521 draft tokens per round across 6,743 rounds, excluding corrections and bonuses.

Layer 1 won the 30-layer TUNE screen at width 16. One development round adjusted group scaling and regularization after wide inputs overfit. Mean all-input width-16 TUNE binary cross-entropy fell from 0.5816 to 0.4977. Selection preceded calibration. A single screening seed limits claims about layer ranking.

| Verifier | Wrong filtered per 100 eligible | Correct retained | Seeds at ≥95% |
| --- | ---: | ---: | ---: |
| Confidence | 7.54 | 95.29% | Fixed |
| Common fields CART | 8.12 | 95.17% | One fit |
| Layer 1 MLP 16 | 8.11 ± 0.28 | 94.78% | 1/5 |
| All inputs MLP 16 | 7.96 ± 0.18 | 95.02% | 3/5 |
| All writes MLP 64 | 8.12 ± 0.17 | 95.16% | 4/5 |

Values after ± are sample SD across seeds. At width 16, all inputs filtered 0.154 fewer mistakes per 100 than layer 1 (paired 95% document bootstrap interval −0.447 to +0.128 for all minus single). The difference from confidence was +0.418 [−0.069, +0.863]. Neither comparison establishes a reliable gain.

Only the width-64 all-write MLP reached the retention target in four seeds. It removed about 24.6% of wrong proposals, lost 3.24 correct proposals per 100, forwarded 88.64% and achieved 71.95% precision. Common fields alone matched its filtering rate to two decimals. Fixed-round accepted length fell to 1.385 with this MLP and 1.395 with confidence. Offline replay cannot establish generation speed or generalization beyond short TinyStories continuations.

The baselines are ready for a controlled feature comparison if authorized. Require any simpler program to compete with common fields and scaled RAW controls while preserving retention across seeds and accepted length. Stop here for Rana.

## VR1 scientific handoff

**Reviewed by Rana.** [Verification](figures/direction1/vr1-verification-reuse/verifier.png) · [Reuse](figures/direction1/vr1-verification-reuse/reuse.png) · [Protocol](docs/vr1-verification-reuse.md) · [Configuration](configs/framework/vr1-verification-reuse.yaml) · ORCD run `20261223t032425z-293b1f88-c46a-4786-aed9-5944b0ca4ea5`

**Finding.** The layer 13 JOINT code preserved more information than TC for all three unseen tasks at width 16. Only Repeat reached 80% reliably, and logistic regression solved it on every representation. No representation supported a qualifying three-program collection. Summing its complexity would be misleading. RAW alone qualified with CART on Repeat (128-leaf cap). Every representation also qualified with a width-4 MLP there.

### Fixed width 16

Each row uses a separate program per task. V filters incorrect first proposals per 100 prefixes at the tune threshold for 90% correct-draft retention. The three reuse scores are equally weighted four-cell accuracies in percent. Values are means over five paired seeds. Matched RAW received the additional TRAIN opportunity only for verification.

| Input | V filtered | V recall (%) | Seeds ≥90% | Repeat | Pronoun | Exactly one |
|---|---:|---:|---:|---:|---:|---:|
| RAW | 22.18 | 90.11 | 3 | 88.07 | 73.77 | 56.20 |
| Random | 21.89 | 90.03 | 2 | 85.73 | 70.40 | 54.74 |
| TC | 23.67 | 90.35 | 4 | 84.06 | 70.41 | 54.90 |
| JOINT | 22.89 | 90.31 | 5 | 87.26 | 73.63 | 55.82 |
| Matched RAW | 27.92 | 90.10 | 3 | — | — | — |

**Transfer.** JOINT minus TC was +3.20 [2.78, 3.59] percentage points on Repeat, +3.22 [2.56, 3.90] on Pronoun and +0.92 [0.43, 1.41] on Exactly one. RAW means were higher on all three. These are pointwise 95% paired intervals from 1,000 whole-document resamples. The small composition gain did not close the gap to 80%. Limited pronoun access complicates any attribution to composition alone. Four width-4 Repeat fits failed the convergence heuristic and remain included. Both primitive-bit oracles were exact.

**Verification.** At width 16 TC filtered 1.48 [1.21, 1.77] more errors per 100 than ordinary RAW and 4.26 [3.92, 4.57] fewer than matched RAW. Matched RAW missed the four-seed recall rule at every tested width. Its TRAIN proposals were document-cross-fitted with smaller generator folds. Its binary supervision differs from the encoders’ vocabulary and reconstruction objectives.

Among programs reaching 90% recall in at least four seeds, the native JOINT vocabulary decoder filtered the most errors (30.12 ± 0.54 per 100, mean ± sample SD). It lost 4.56 correct drafts per 100, forwarded 65.31%, and achieved 63.68% precision and 90.11% recall. Among fresh small programs TC width 32 led with 24.21 ± 0.49 filtered, 4.44 lost, 71.34% forwarded, 58.46% precision and 90.37% recall. These rankings are descriptive.

**Linear and size checks.** No verifier reached 74% precision at half forwarding. All minimum sizes are unmet. Native TC averaged 73.00 ± 0.44%, while TC binary logistic reached 67.75 ± 0.22%. The historical SD1.4 layer 13 TC token-specific linear head achieved 74.636 ± 0.140% on a different population. This pilot never reused those FIT-trained scores. There is no demonstrated nonlinear simplification or decoding speed gain.

**Evidence and stop.** Frozen 509a964, gallery 18cbd2b. Smoke 34181573.2, first seed and preview 34181573.3–4, array 34186877 and final report 34261479.0 completed successfully. Monitoring was interrupted after 04:00 UTC and resumed at 14:00 UTC after fitting ended. Independent science and 105 CPU tests passed before execution. The sealed audit verified 670 rows, 66 paired contrasts and both figures. Evaluation used 16,388 positions in 964 documents drawn from historical FIT with at least 191 distinct documents per cell across all roles. TEST stayed sealed. Detailed results and checkpoints remain on ORCD.

**Recommendation.** Prioritize understanding why the information needed for Pronoun is weakly accessible before attributing Exactly one failures to nonlinear reasoning. Stop for Rana. No subsequent study is authorized.

## SD1.4 scientific handoff

**Reviewed by Rana.** [Gallery](figures/direction1/sd14-layer-width-scoring/) · [Protocol](docs/sd14-layer-width-scoring.md) · Run 20261222t204318z-cb43b002-6aad-4669-bb5b-6d1925ec7d1d · Frozen f84ff31 · Gallery e2eddc2abeb83d66d4baede98b7ee5fe8ea3a3c9

### Paper summary

We tested whether token-supervised features reduce the hidden width needed to predict the first unknown greedy token of frozen SmolLM2-135M. In a ten-candidate task on 100,000 fresh TinyStories prefixes, a 512-unit transcoder reduced the smallest reliably qualifying reranking MLP from 64 to 32 hidden units at layer 24 and at the final normalized residual, even against supervision-matched RAW. At layer 29 the matched RAW control closed this width gap. A fresh token-specific linear head on TC features passed both criteria at every confirmed site. The result supports a conditional reduction in MLP width. It leaves nonlinear necessity and total computational savings unestablished.

### Smallest qualifying widths

R requires 53% agreement on all lists. V requires 74% precision at 50% forwarding of the original top proposal. Each width must pass on at least four of five paired seeds. A dash denotes an unmet target. These are tested widths under a bounded training schedule.

| Site | Endpoint | RAW FIT | RAW matched | Random | TC | JOINT |
|---|---|---:|---:|---:|---:|---:|
| 13 | R | 128 | 128 | — | 128 | 128 |
| 13 | V | 128 | 128 | — | 64 | 128 |
| 24 | R | 64 | 64 | 128 | 32 | 64 |
| 24 | V | 32 | 32 | 128 | 32 | 32 |
| 29 | R | 64 | 32 | 128 | 32 | 32 |
| 29 | V | 64 | 32 | 128 | 32 | 32 |
| final | R | 64 | 64 | 128 | 32 | 64 |
| final | V | 64 | 64 | — | 32 | 64 |

### Site, supervision and readout

- **Selection.** One development seed on all five sites selected the final site for peak MLP quality, layer 24 TC width 8 for the largest R advantage and layer 29 JOINT width 32 for V. Retain layer 13 as reference. Layer 19 appears only in screening. The original lists covered 81.848% of targets and achieved 46.481% agreement in draft order.
- **Absolute quality.** Among confirmed settings the highest observed R was 57.645 ± 0.169% at layer 29 and the highest V was 77.512 ± 0.031% at layer 24, both fresh TC linear. Within MLPs, matched RAW at layer 29 led R at 56.442 ± 0.238% and TC at layer 24 led V at 76.452 ± 0.115%, both width 128. These rankings are descriptive, with sample SD across seeds.
- **Paired evidence.** At layer 24, TC width 8 beat supervision-matched RAW on R by 0.666 percentage points [0.586, 0.747], five positive pairs. At layer 29, JOINT width 32 minus matched RAW on V was −0.013 [−0.108, 0.086], two positive pairs. Thus only the R advantage finalist replicated. Intervals are pointwise 95% paired bootstrap estimates across 5,883 documents with forwarding ranks recomputed.
- **Width dependence.** At layer 24 TC minus matched RAW for R was approximately zero at width 1, +0.69 points at 16 and +0.34 at 128. Gains concentrated in intermediate widths. At the final site V at width 32 was 74.219% versus 73.976% matched RAW. A small difference near the threshold can change the reported width by a factor of two.
- **Interactions.** The additive context term cancels within lists. At layer 29 TC agreement rose from 46.476% additive to 53.062% with a rank-32 bilinear term. Rank 32 won every development comparison. Layer 29 TC bilinear reached R in four seeds and missed V. The full token-specific linear head has a separate weight vector per vocabulary item and a much larger parameter budget. This comparison tests linear sufficiency with unequal parameter counts.
- **Trees and features.** TC forests reached at most 48.062% R and 70.699% V. Their eight trees used 32,760 total nodes and reached depth 20. Mean active coordinates out of 512 were 202 TC, 429 JOINT and 256 random. None had a dead coordinate on FIT. Supervision mattered more than activity alone.
- **Training.** RAW with document-cross-fitted TRAIN proposals and FIT experience narrowed several gaps. Exposure and maximum steps were matched, while losses, generator training sizes and checkpoint selection differ. Development showed continuing improvement at small widths. The fivefold larger training splits provided more updates per epoch in confirmation. Of 800 width fits, 752 met the convergence heuristic. No hidden unit was inactive on the TUNE diagnostic sample. Keep missed criteria distinct from capacity bounds. No optional optimization rounds or validation-driven refits.
- **Recursive majority.** In Phase 2.1 the known first-level majority representation preserved the target while leaving a provably nonlinear problem. Here token-specific affine classifiers already met both targets on TC at every site, and on RAW at the three later sites. Candidate scoring also exposes token identity and draft statistics. No inference about decoder speed, mathematical minimum width or transfer follows.

### Selected controls

Percentages are mean ± sample SD. R and V pass counts are out of five.

| Site | Route | Agreement (%) | Precision (%) | R passes | V passes |
|---|---|---:|---:|---:|---:|
| 13 | RAW-linear | 51.802 ± 0.284 | 72.984 ± 0.172 | 0 | 0 |
| 13 | TC-linear | 53.375 ± 0.251 | 74.636 ± 0.140 | 5 | 5 |
| 13 | JOINT-linear | 52.578 ± 0.258 | 73.708 ± 0.143 | 0 | 0 |
| 13 | TC-native | 51.840 ± 0.227 | 72.996 ± 0.268 | 0 | 0 |
| 13 | JOINT-native | 51.084 ± 0.502 | 72.535 ± 0.310 | 0 | 0 |
| 13 | RAW-mlp-128 | 53.203 ± 0.079 | 74.109 ± 0.097 | 5 | 4 |
| 13 | MATCHED-mlp-128 | 53.431 ± 0.180 | 74.218 ± 0.094 | 5 | 5 |
| 13 | TC-mlp-128 | 53.829 ± 0.112 | 74.613 ± 0.111 | 5 | 5 |
| 13 | JOINT-mlp-128 | 53.272 ± 0.188 | 74.134 ± 0.073 | 4 | 5 |
| 13 | TC-affine | 46.477 ± 0.029 | 67.783 ± 0.019 | 0 | 0 |
| 13 | TC-bilinear-32 | 51.035 ± 0.074 | 72.386 ± 0.195 | 0 | 0 |
| 13 | TC-forest | 47.819 ± 0.030 | 70.393 ± 0.066 | 0 | 0 |
| 24 | RAW-linear | 56.469 ± 0.967 | 76.451 ± 0.586 | 5 | 5 |
| 24 | TC-linear | 57.355 ± 0.285 | 77.512 ± 0.031 | 5 | 5 |
| 24 | JOINT-linear | 56.930 ± 0.186 | 77.014 ± 0.157 | 5 | 5 |
| 24 | TC-native | 55.252 ± 0.115 | 75.660 ± 0.318 | 5 | 5 |
| 24 | JOINT-native | 55.093 ± 0.453 | 75.438 ± 0.363 | 5 | 5 |
| 24 | RAW-mlp-128 | 55.543 ± 0.178 | 76.080 ± 0.037 | 5 | 5 |
| 24 | MATCHED-mlp-128 | 55.782 ± 0.285 | 76.222 ± 0.161 | 5 | 5 |
| 24 | TC-mlp-128 | 56.124 ± 0.119 | 76.452 ± 0.115 | 5 | 5 |
| 24 | JOINT-mlp-128 | 55.626 ± 0.019 | 76.161 ± 0.052 | 5 | 5 |
| 24 | TC-affine | 46.477 ± 0.025 | 67.780 ± 0.125 | 0 | 0 |
| 24 | TC-bilinear-32 | 52.634 ± 0.128 | 73.857 ± 0.084 | 0 | 0 |
| 24 | TC-forest | 48.028 ± 0.035 | 70.699 ± 0.082 | 0 | 0 |
| 29 | RAW-linear | 57.206 ± 0.765 | 76.462 ± 0.647 | 5 | 5 |
| 29 | TC-linear | 57.645 ± 0.169 | 77.225 ± 0.093 | 5 | 5 |
| 29 | JOINT-linear | 57.631 ± 0.112 | 76.990 ± 0.141 | 5 | 5 |
| 29 | TC-native | 55.738 ± 0.212 | 75.581 ± 0.332 | 5 | 5 |
| 29 | JOINT-native | 55.996 ± 0.374 | 75.576 ± 0.164 | 5 | 5 |
| 29 | RAW-mlp-128 | 56.072 ± 0.053 | 76.048 ± 0.064 | 5 | 5 |
| 29 | MATCHED-mlp-128 | 56.442 ± 0.238 | 76.191 ± 0.194 | 5 | 5 |
| 29 | TC-mlp-128 | 56.415 ± 0.041 | 76.214 ± 0.084 | 5 | 5 |
| 29 | JOINT-mlp-128 | 56.147 ± 0.163 | 76.002 ± 0.102 | 5 | 5 |
| 29 | TC-affine | 46.476 ± 0.024 | 67.756 ± 0.079 | 0 | 0 |
| 29 | TC-bilinear-32 | 53.062 ± 0.090 | 73.697 ± 0.201 | 4 | 0 |
| 29 | TC-forest | 48.062 ± 0.058 | 70.557 ± 0.076 | 0 | 0 |
| final | RAW-linear | 57.304 ± 0.917 | 76.604 ± 0.650 | 5 | 5 |
| final | TC-linear | 57.090 ± 0.141 | 76.834 ± 0.098 | 5 | 5 |
| final | JOINT-linear | 57.552 ± 0.299 | 76.960 ± 0.264 | 5 | 5 |
| final | TC-native | 55.113 ± 0.214 | 75.075 ± 0.387 | 5 | 5 |
| final | JOINT-native | 55.754 ± 0.444 | 75.404 ± 0.152 | 5 | 5 |
| final | RAW-mlp-128 | 55.704 ± 0.089 | 75.611 ± 0.104 | 5 | 5 |
| final | MATCHED-mlp-128 | 56.118 ± 0.206 | 75.874 ± 0.129 | 5 | 5 |
| final | TC-mlp-128 | 55.939 ± 0.172 | 75.821 ± 0.048 | 5 | 5 |
| final | JOINT-mlp-128 | 55.864 ± 0.170 | 75.809 ± 0.151 | 5 | 5 |
| final | TC-affine | 46.473 ± 0.025 | 67.755 ± 0.076 | 0 | 0 |
| final | TC-bilinear-32 | 52.674 ± 0.100 | 73.235 ± 0.115 | 0 | 0 |
| final | TC-forest | 47.988 ± 0.028 | 70.347 ± 0.054 | 0 | 0 |


### Review and decision

The initial pilot 34134952 stopped at a missing linear diagnostic forward method. Recovery 34136112 preserved verified partial artifacts. Independent review and 156 tests passed on f84ff31. Capture 34136718, SCREEN 34136725, lock 34139568, validation 34139605, lists 34139622, fits 34139998, report 34140016, initial audit 34140046 flagged CSV null parsing, corrected independent audit 34158887 and managed publication 34158895. TEST remained sealed.

**Recommendation.** If Rana elects to pursue SD1.5, frame it as a replication of the layer 24 width effect with the matched RAW and token-specific linear controls. The present evidence does not support a claim of necessary nonlinear computation. Stop for Rana.

## SD1.3 scientific handoff

**Reviewed by Rana.** [Gallery](figures/direction1/sd13-layer13-candidate-scoring/) · [Protocol](docs/sd13-layer13-candidate-scoring.md) · Run 20261222t153213z-56283c7a-592e-46a7-88f4-59ab081b34e5 · Frozen 363757096ab9756110a7f6ceaf78237d2d0bf141 · Gallery d877d027facbf0e7d266c566bfefae11a38524fe

Pilot 34100170, capture reuse 34100891, development 34100952, targeted round 34102916, lock 34102955, fresh validation 34103045, five fits 34103110, report 34103131, independent audit 34103161 and managed publication 34111654 all completed with exit 0. Review reproduced 34 contrasts and checked 109 rows and three figure pairs.

### Paper summary

On 100,000 fresh TinyStories prefixes with frozen SmolLM2-135M, we used one layer 13 candidate scorer per fit to rerank ten proposals and screen the original proposal. TC forest agreement rose from 46.912% in draft order to 48.186%. Access to individual lower-ranked identities explained a small paired gain of 0.178 percentage points (95% document interval 0.135–0.223). At 50% forwarding, the shared TC forest reached 70.764% precision, 0.346 points below a dedicated gate. The TC neural scorer reached 54.053% agreement and 75.061% precision. The results support modest, task-dependent feature value. They establish neither an advantage for tree scoring over neural scoring nor a decoding speedup.

### Matched confirmation

The input was the normalized MLP input at the last processed position plus two token IDs and the known dense emission. The target was the first unknown dense greedy token. The generator and ordered lists were fixed within each pair. Results are percentages, mean ± sample SD over five fresh paired seeds. Verification always scores the original proposal.

| Method | R agreement | V precision at 50% | V recall |
|---|---:|---:|---:|
| Original order and confidence | 46.912 ± 0.057 | 67.964 ± 0.062 | 72.439 |
| SD1.2 TC rank and dedicated gate refits | 47.994 ± 0.048 | 71.110 ± 0.112 | 75.792 |
| History forest | 47.505 ± 0.031 | 69.043 ± 0.045 | 73.588 |
| RAW forest | 47.995 ± 0.065 | 70.176 ± 0.047 | 74.796 |
| Forest with random projection | 47.875 ± 0.098 | 70.096 ± 0.043 | 74.711 |
| Masked TC forest | 48.008 ± 0.022 | 70.791 ± 0.075 | 75.452 |
| TC forest | 48.186 ± 0.032 | 70.764 ± 0.031 | 75.422 |
| Masked JOINT forest | 47.812 ± 0.051 | 70.220 ± 0.100 | 74.843 |
| JOINT forest | 47.932 ± 0.102 | 70.210 ± 0.106 | 74.833 |
| TC affine | 46.909 ± 0.054 | 68.034 ± 0.122 | 72.513 |
| JOINT affine | 46.905 ± 0.051 | 68.044 ± 0.076 | 72.524 |
| TC MLP | 54.053 ± 0.097 | 75.061 ± 0.146 | 80.003 |
| JOINT MLP | 53.593 ± 0.040 | 74.630 ± 0.181 | 79.543 |

Intervals below use 2,000 paired document draws, with rankings recomputed. They condition on fitted seeds and are pointwise across comparisons. Claims require a positive lower bound and at least four positive seeds. All contrasts below are percentage points.

- **Coverage and ranking.** The lists contained the target 82.111% of the time. The TC tree selected 58.684% of covered answers, correcting 2.277 and spoiling 1.003 per 100 prefixes. Versus the paired TC rank refit, agreement improved 0.192 [0.133, 0.251]. This changes the loss and split opportunities too. Only the matched masks isolate access to lower-ranked identities. JOINT gained 0.120 [0.076, 0.164] from identities. Neither verifier gained reliably from identities.
- **Objective.** JOINT minus TC was −0.254 [−0.300, −0.210] for R and −0.553 [−0.628, −0.478] for V. TC won both in all five forest pairs. The shared TC forest beat RAW by 0.191 and 0.588, random by 0.311 and 0.668, and history by 0.680 and 1.721. JOINT lost to RAW on R and was unresolved on V. Both dictionaries received supervised TRAIN examples unavailable to fixed features.
- **Screening.** Shared TC minus dedicated TC was −0.346 [−0.446, −0.251]. The shared model has different draft information and split sampling. Its ten-bin calibration error was 1.427 points against 3.671 for the gate. Per 100 prefixes it forwarded 35.382 correct and 14.618 wrong, losing 11.530 correct. At 25% forwarding precision rose to 86.033% and recall dropped to 45.848%. A threshold set on TUNE forwarded 50.379% with 70.554% precision.
- **Mechanism and optimization.** One development round increased candidate coordinates per split from four to eight and reduced representation coordinates from eight to four. The prespecified SCREEN average increased from 55.225% to 55.280%. Candidate and dictionary coordinates contributed 1.47% and 3.52% of TC split gain on average. These importances are descriptive. The neural scorer corrected 10.249 and spoiled 3.108 per 100. Some MLP fits selected the epoch cap. Optimization ceilings remain unknown.
- **Worked example.** The first validation prefix in seed 715221 ended “sent it to the toy doctor. After a few days,” followed by the known emission “the”. The target “doctor” was absent. Both forests kept “bird” first (TC 0.18032, JOINT 0.24406) and screened it out at half forwarding. R could not recover the target, while V correctly rejected the draft.

### Research decision

SD1 found no clear TC drafting advantage over RAW (49.359% versus 49.335%). SD1.1 showed a gain over token history but lost 0.206 points to current features with the same IDs. SD1.2 found modest reranking gains and a stronger verification signal. SD1.3 replicates the usefulness of TC for screening while neural scoring leads both tasks. These are within-study contrasts on different prefix populations. Different exposure, one model and one corpus limit generalization. No TEST access.

**Recommendation.** Close the tree-only direction here. Keep the TC neural scorer as a research reference. Evidence for advancing to SD2 on the strength of tree-based decisions remains insufficient. Await Rana. No further phase authorized.

## SD1.2 scientific handoff

**Reviewed by Rana.** [Verified gallery](figures/direction1/sd12-layer13-candidate-trees/) · [Protocol](docs/sd12-layer13-candidate-trees.md) · Run 20261222t035908z-f9aefd20-dd29-4487-abc6-1aebce27fb12 · Frozen 4125954 · Gallery 45a28fd702e633b0cef3df0e3f0c44db5abb9d55.

At zero-based layer 13 of frozen SmolLM2-135M, predict the first unknown greedy token after the known emission on TinyStories. Five paired seeds shared 100,000 fresh validation positions. Estimates show sample SD across seeds. Differences use 95% intervals from 2,000 paired document resamples, recomputing verifier rankings within each draw. TEST stayed sealed.

**R · Ranking.** On SCREEN the forest beat suffix counts on first choice (43.52% versus 41.99%) and coverage at all four list sizes. The top-one ordering reversed on VAL (46.731% versus 47.327%). The locked ten-token forest list covered 81.998%. The current transcoder (TC) tree picked 58.298% of covered targets for 47.803 ± 0.040% overall agreement. It corrected 1.331% of prefixes and spoiled 0.259%. The direct full-vocabulary MLP reached 53.558%. The gain over the strongest locked token-only control missed the one-point goal.

**V · Forwarding.** The gate retained the original forest proposal or abstained. At half forwarding it reached 71.031 ± 0.143% precision and 75.999% recall. Per 100 prefixes it forwarded 35.516 correct and 14.484 incorrect proposals, discarding 11.216 correct and 38.784 incorrect ones. The TUNE median threshold forwarded 50.207% on VAL at 70.913% precision. Ten-bin calibration error was 3.506 points versus 0.396 for the history gate. Matched TC MLP precision reached 75.109%.

| Locked tree contrast | Difference (pp) | 95% interval (pp) | Positive pairs |
|---|---:|---:|---:|
| R vs original ranking | +1.072 | +1.006 to +1.135 | 5/5 |
| R vs history reranker, K=50 | +0.379 | +0.295 to +0.463 | 5/5 |
| R vs matched RAW | +0.140 | +0.105 to +0.174 | 5/5 |
| R vs matched random | +0.234 | +0.199 to +0.270 | 5/5 |
| V vs confidence | +3.200 | +3.062 to +3.333 | 5/5 |
| V vs history gate | +1.807 | +1.677 to +1.940 | 5/5 |
| V vs matched RAW | +0.824 | +0.735 to +0.919 | 5/5 |
| V vs matched random | +1.078 | +0.993 to +1.177 | 5/5 |

**Development.** Additional TRAIN frequency estimates helped both V and its history control, narrowing the margin. Repeating score and support columns increased the chance of testing them at a split and raised V precision from 65.161% to 66.748%. Extra reranker corrections came with more regressions. Eight-example minimum leaf support failed to improve either winner. The selection lock retained the initial R tree and the second-round V tree.

**Example.** After “Why don't you tell me what you found inside” and the known “ the”, the dense target was “ box”. The reranker kept “ house” at rank one despite the target being present. The verifier gave “ house” a score of 0.1914 and discarded it.

**Recommendation.** Prioritize studying the verifier’s precision versus correct proposals lost. Keep later stages on hold. TC beat RAW and random under the matched tree criteria. TC also received supervision on TRAIN, and only the first candidate’s identity reached the selected rank predictor. This single-model offline comparison cannot establish a speedup or exact decoding. Forwarded tokens still need a dense check.

**Provenance.** Pilot 34025453 (6d03191), capture 34029256, SCREEN 34029264, improvements 34032706, 34033036 and 34033576, lock 34034982, validation 34034992, confirmation array 34035015, report 34035025, audit 34035029 and publication 34044053 completed. Independent science and 136 tests passed on the identical frozen revision. Sealed replay verified 356 records and all three figure pairs.

## SD1.1 scientific handoff

**Reviewed by Rana.** [Figures](figures/direction1/sd11-layer13-temporal-history/) · [Protocol](docs/sd11-layer13-temporal-history.md) · Run 20261222t010403z-3436e780-277c-4c4b-9525-65fcf17aa2be · Gallery a83d3c714931070093f9f7c15910a0ebbd941381. Pilot a1d6ca5 jobs 34002152, 34002155, 34002159 verified 99 records. Frozen f4e662d passed independent science and 112 tests. Capture 34004056, grid 34004084, heads 34004086, controls 34004090, improvements 34008728 and 34009795, lock 34011626, validation 34011628, paired arrays 34011632 and 34011636, report 34011641, audit 34011645 and publication 34011648 completed.

Development selected two positions. Combined agreement fell from 45.81% to 41.50% as history grew from two to sixteen. More split candidates raised the two-position result to 46.19%. Increasing the total leaf budget to 65,536 raised it to 47.84% and met the development stop. No third round.

On 100,000 fresh positions, agreement with the first unknown greedy token averaged 50.545 ± 0.102% across five paired fits (sample SD), versus 47.516 ± 0.077% for pooled token history and 50.751 ± 0.071% with current features and the same IDs. Earlier codes accounted for 7.95% of visited splits. Corrections covered 7.26% of positions and regressions 4.23%.

| Contrast | Difference (pp) | 95% document bootstrap (pp) | Positive pairs |
|---|---:|---:|---:|
| Primary vs history | +3.029 | [+2.857, +3.198] | 5/5 |
| Primary vs current | -0.206 | [-0.289, -0.122] | 0/5 |
| Primary vs raw | +0.718 | [+0.635, +0.808] | 5/5 |
| Primary vs pooled | -0.321 | [-0.414, -0.223] | 0/5 |
| Primary vs matched random | +1.285 | [+1.197, +1.375] | 5/5 |
| Primary vs direct RAW MLP | -3.016 | [-3.200, -2.853] | 0/5 |
| Primary vs pooled RAW MLP | -3.578 | [-3.745, -3.406] | 0/5 |
| A vs B | +1.495 | [+1.398, +1.593] | 5/5 |
| C vs A | -0.206 | [-0.289, -0.122] | 0/5 |
| B vs Current | -0.540 | [-0.627, -0.452] | 0/5 |

- Temporal evidence unmet.
- Dictionary advantage unmet.
- One percentage point over token history met.

One model, one layer and one corpus. The paired intervals resample documents conditional on five seeds. Offline agreement cannot establish generation gains. TEST stayed sealed. Hold SD2. The evidence falls short of a one-point gain with reliable temporal and dictionary benefits together. All later work remains on hold.

## SD1 scientific handoff

**Reviewed by Rana.** [Verified figures](figures/direction1/sd1-layer13-token-trees) · [Protocol](docs/sd1-layer13-token-trees.md) · Run `20261221t200748z-6b7bd6d3-f6a0-482a-af51-60c5bbba34d2`. Source `03c13d8`, gallery `94bcd55e`. Pilot 33968368, 33968372 and 33968381 passed. Capture 33971316, encoder screening 33971321, tree scaling 33971327, lock 33971338, validation 33971347, neural 33971411, trees 33971419, report 33971423 and audit 33971447 completed. Publication 33971454 failed on an array ID lookup and Slurm canceled dependent handoff 33988318. Publisher fix 4d09b6f passed 37 tests. The recovery replay and publication ran under CPU allocation 33995039. Rana approved moving only the two pending CPU tree arrays to mit_preemptable. Independent reviewers checked the identical source, 77 tests and sealed evidence.

- Direct diagnostic A reached 46.31% greedy agreement with the TC forest. Observed-label training gave 36.14% agreement and improved story accuracy from 25.62% to 28.91%. The arms selected different forest sizes. Direct agreement earns no proposal credit.
- On 100,000 fresh positions, the locked first-unknown-token TC 512 forest (8 trees, 16,384 total leaf cap) reached 49.359% ± 0.180 pp across five paired seeds and 74.046% top-five coverage. RAW scored 49.335%, pooled RAW 49.501% and the locked three-token history 54.031%. Paired document 95% intervals for TC minus RAW and history were -0.047 to +0.096 and -4.933 to -4.416 pp. Wins were 3/5 and 0/5. The feature advantage criterion failed.
- Removing the known emission reduced TC forest agreement to 33.17%. Direct pooled MLP reached 58.35%. The neural and history controls beat the forest. A single offline proposal says nothing about accepted lengths or generation speed. TEST stayed sealed.

**Recommendation** Defer expansion of the tree approach. Retain the direct MLP and token history as comparators if Rana authorizes SD2. SD2 remains on hold.

## Phase 6.2A scientific handoff

**Reviewed by Rana.** [Verified gallery](figures/direction1/transformer-local-mlp-l13) · [Protocol](docs/transformer-local-mlp-l13.md) · ORCD run `20261221t153824z-a2efbb77-ee35-4714-9b84-dbd888f6235d`. Source `98e9959`, gallery `aeee58c`. Initial pilot 33939583 failed before fitting. Recovery pilot 33940182, 33940184, 33940187, capture 33941678, train 33941684, CART 33941695, lock 33941700, assessment 33941702, report 33941705 and independent audit 33941721 passed. Publication 33949681 passed. The audit checked all 360 rows and six figure pairs.

- On 100,000 fresh TinyStories positions, intact and replay scored 37.971%. Zeroing the write lost 1.188 pp. Even the constant mean lost only 0.849 pp. Preserving aggregate accuracy alone is a weak fidelity test.
- The local TC with fresh ridge achieved the lowest write NMSE, 0.1760 ± 0.0006 across five seeds, versus 0.3358 RAW. Accuracy was 37.9392 ± 0.0257%, paired document 95% interval for loss −0.048 to +0.113 pp. Agreement was 93.891%. No replacement reached NMSE 0.10 on any seed.
- At 512 leaves RAW and TC scored 0.7810 and 0.7914 NMSE on trees fit to 8,192 positions. Width-256 TC improved on direct MLP (0.2372 vs 0.3193), yet fresh TC ridge did better. All minimum sizes remain unmet. Native TC and JOINT convergence was unresolved on every seed, so linear insufficiency and nonlinear necessity are unproven.
- Five single-seed TC cues showed held-out enrichment. F156 tracked “said” and correlated strongly with SwiGLU unit 1311. Ablation measures dependence of the replacement only. TEST remained sealed.

**Recommendation** Resolve local TC convergence and the remaining write error at layer 13 before deciding on replication. Further local replacement work remains on hold.

## Phase 6.1B scientific handoff

Scientifically reviewed by Rana. [Overview and 30 layer profiles](figures/direction1/transformer-feature-scaling/). True next-token validation only. TEST stayed sealed. Differences are percentage points averaged over 30 layers within each seed, then mean ± sample SD across five paired seeds. Layer results share documents.

1. **Rank and activation.** At widths 8, 32, 64, 128, 256 and 576, unrestricted minus factorized affine gave +6.989 ± 0.165, +0.904 ± 0.220, -0.101 ± 0.159, -0.048 ± 0.059, +0.599 ± 0.096, +1.996 ± 0.082. Factorized affine minus ReLU gave +0.633 ± 0.105, +0.672 ± 0.137, +0.307 ± 0.041, -0.524 ± 0.056, -1.379 ± 0.138, -2.565 ± 0.181. Full rank permits an equivalent map. A residual gap can reflect optimization.
2. **Dictionary width.** Single-seed SCREEN estimates only for items 2–4, in SAE, TC and JOINT order. With a fresh width-32 MLP, dense 512 minus 32 gave +5.214, +1.681, +2.291.
3. **Overcomplete features.** Dense 1024 minus 512 gave +0.332, +0.259, +0.335.
4. **Sparsity.** Sparse minus dense gave at width 256 (-0.881, -0.154, -0.409) and at width 1024 (-0.205, -0.144, +0.026).
5. **Readout width.** Width 256 minus 32 gave +2.356 ± 0.203 on RAW and +0.876 ± 0.253 on selected features. At 256, selected minus unrestricted RAW affine gave +0.163 ± 0.058.
6. **Pretrained projection.** At width 32, aligned pretrained minus learned gave -0.687 ± 0.207 on RAW and -0.703 ± 0.127 on selected features. Alignment and normalization also change the predictor.
7. **Transfer.** Nonlinear-decoder JOINT minus standard JOINT at dictionary width 256 gave -1.372 ± 0.371 for native predictions, -0.429 ± 0.038 for fresh affine, +0.197 ± 0.056 for fresh MLP 8 and +0.088 ± 0.031 for fresh MLP 32. A native-only improvement could reflect co-adaptation.
8. **Matched controls.** Selected MLP 32 minus direct MLP 32 gave +0.863 ± 0.160 and minus the jointly trained twin gave -0.869 ± 0.110. Layers with positive lower bounds for both paired 95% document intervals were 0. Exploratory only, conditional on fits and without multiplicity correction.
9. **Reliable widths.** Within one point on four seeds, selected features reached a smaller tested width on layers 13, 18, 19. Features qualified with RAW unmet on none. At the smallest qualifying feature width, adequate affine routes failed with four paired nonlinear-only successes on 13. Unmet endpoints and unresolved fits cannot establish mathematical necessity.
10. **Decision.** The most frequent SCREEN choice was TC width 1024 dense (18/30 layers). Retain the per-layer SCREEN choices as comparison references alongside RAW. Review paired transfer and optimization before attributing an advantage to dictionary learning.

## Phase 6.1A scientific handoff

Scientifically reviewed by Rana. [Overview and individual profiles](figures/direction1/transformer-data-scaling/). Validation only. TEST stayed sealed. Values below average 30 layers within each seed and show mean ± sample SD across five seeds. Layers share documents. The local summary reports paired 95% document intervals by layer.

**Direct affine**

Selected checkpoints at 8,192, 100k, 500k and 1M targets per stage gave 30.62 ± 0.04%, 37.14 ± 0.06%, 39.24 ± 0.05%, 39.84 ± 0.04%. The last increment was 0.60 ± 0.06 pp.

Equal updates at 8,192, 100k, 500k and 1M targets per stage gave 28.68 ± 0.01%, 37.08 ± 0.04%, 38.75 ± 0.05%, 38.86 ± 0.04%. The last increment was 0.11 ± 0.08 pp.

Opening minus random training on opening validation gave 7.26 ± 0.05 pp and on random validation gave -7.06 ± 0.15 pp. Opening validation minus random validation after opening training gave 26.25 ± 0.13 pp.

With matched targets at 32, 128 and 512 tokens, accuracy was 45.82 ± 0.07%, 47.91 ± 0.06%, 49.08 ± 0.06%.

**Direct mlp**

Selected checkpoints at 8,192, 100k, 500k and 1M targets per stage gave 28.36 ± 0.09%, 33.60 ± 0.06%, 35.73 ± 0.05%, 36.46 ± 0.03%. The last increment was 0.72 ± 0.06 pp.

Equal updates at 8,192, 100k, 500k and 1M targets per stage gave 26.29 ± 0.04%, 33.96 ± 0.03%, 34.48 ± 0.06%, 34.47 ± 0.05%. The last increment was -0.01 ± 0.02 pp.

Opening minus random training on opening validation gave 8.46 ± 0.13 pp and on random validation gave -6.28 ± 0.11 pp. Opening validation minus random validation after opening training gave 25.82 ± 0.13 pp.

With matched targets at 32, 128 and 512 tokens, accuracy was 41.58 ± 0.07%, 43.03 ± 0.08%, 43.90 ± 0.08%.

At 1M the affine minus MLP difference was 3.38 ± 0.07 pp. Persists on 30 layers.

| Layer | Affine advantage | TC MLP minus direct MLP (pp) | TC MLP minus direct affine (pp) |
|---:|---|---:|---:|
| 0 | Persists | -0.47 ± 0.15 | -0.73 ± 0.16 |
| 1 | Persists | -0.72 ± 0.13 | -2.16 ± 0.18 |
| 2 | Persists | -0.94 ± 0.12 | -2.95 ± 0.13 |
| 3 | Persists | -0.93 ± 0.09 | -3.20 ± 0.15 |
| 4 | Persists | -0.96 ± 0.15 | -3.57 ± 0.17 |
| 5 | Persists | -0.93 ± 0.16 | -3.70 ± 0.12 |
| 6 | Persists | -0.93 ± 0.09 | -3.78 ± 0.17 |
| 7 | Persists | -0.80 ± 0.10 | -3.53 ± 0.09 |
| 8 | Persists | -0.90 ± 0.15 | -3.62 ± 0.10 |
| 9 | Persists | -0.80 ± 0.19 | -3.59 ± 0.19 |
| 10 | Persists | -1.06 ± 0.06 | -4.14 ± 0.15 |
| 11 | Persists | -1.05 ± 0.15 | -4.21 ± 0.17 |
| 12 | Persists | -1.19 ± 0.17 | -4.43 ± 0.17 |
| 13 | Persists | -1.21 ± 0.17 | -4.65 ± 0.07 |
| 14 | Persists | -1.27 ± 0.11 | -5.02 ± 0.07 |
| 15 | Persists | -1.25 ± 0.13 | -5.19 ± 0.10 |
| 16 | Persists | -1.28 ± 0.20 | -5.17 ± 0.22 |
| 17 | Persists | -1.24 ± 0.18 | -5.23 ± 0.21 |
| 18 | Persists | -1.20 ± 0.11 | -5.22 ± 0.14 |
| 19 | Persists | -1.21 ± 0.20 | -5.26 ± 0.18 |
| 20 | Persists | -1.28 ± 0.06 | -5.16 ± 0.08 |
| 21 | Persists | -1.13 ± 0.25 | -5.25 ± 0.24 |
| 22 | Persists | -1.17 ± 0.17 | -5.26 ± 0.21 |
| 23 | Persists | -1.12 ± 0.18 | -5.41 ± 0.24 |
| 24 | Persists | -1.11 ± 0.15 | -5.42 ± 0.22 |
| 25 | Persists | -1.06 ± 0.15 | -5.42 ± 0.38 |
| 26 | Persists | -1.02 ± 0.23 | -5.27 ± 0.26 |
| 27 | Persists | -1.01 ± 0.19 | -5.18 ± 0.23 |
| 28 | Persists | -0.98 ± 0.29 | -5.33 ± 0.28 |
| 29 | Persists | -1.06 ± 0.28 | -5.62 ± 0.27 |

These are descriptive differences. Inspect paired intervals, convergence and jointly trained controls before attributing gains to feature learning. The long-history cohort is selective. Gains beyond 1M remain unknown. For the next scientific decision, favor random windows and matched TRAIN plus FIT exposure. Review the final scaling increment alongside the equal-update comparison before fixing a training budget.

## Phase 6 scientific handoff

[Verified gallery](figures/direction1/transformer-mlp-trees-v1/) · Full SmolLM2-135M reached 48.657% and unigram 7.446% on 4,096 next tokens from 128 TinyStories validation documents. Target levels were 47.657%, 46.657% and 43.657% with four of five seeds at one setting. Layer numbers start at zero. TEST stayed sealed.

The table averages the same 30 layers within each seed, then gives mean ± sample SD in percent. Fixed panels use dense 32-dimensional features, width 32 and 64 leaves. Intervals of layers list reliable primary successes.

| Input | Fresh affine | CART | MLP | MLP layers | CART layers |
|---|---:|---:|---:|---|---|
| RAW | 47.876 ± 0.210 | 36.911 ± 0.000 | 44.602 ± 0.271 | 25–29 | UNMET |
| SAE | 41.939 ± 0.143 | 36.540 ± 0.192 | 40.172 ± 0.170 | UNMET | UNMET |
| TC | 45.313 ± 0.120 | 38.114 ± 0.160 | 43.091 ± 0.096 | UNMET | UNMET |
| JOINT | 45.042 ± 0.085 | 37.487 ± 0.122 | 42.497 ± 0.081 | UNMET | UNMET |
| RANDOM | 37.306 ± 0.237 | 29.821 ± 0.283 | 36.180 ± 0.168 | UNMET | UNMET |

Direct affine qualified at layers 16–29. The next table gives paired differences in percentage points. Joint fit matches depth and gate. Budget match trains a direct MLP with the same label access.

| Method | MLP vs direct | CART vs direct | MLP vs joint fit | MLP vs budget match |
|---|---:|---:|---:|---:|
| SAE | -4.430 ± 0.135 | -0.371 ± 0.192 | -5.342 ± 0.221 | -6.285 ± 0.172 |
| TC | -1.511 ± 0.245 | 1.203 ± 0.160 | -2.423 ± 0.176 | -3.366 ± 0.246 |
| JOINT | -2.104 ± 0.295 | 0.577 ± 0.122 | -3.016 ± 0.155 | -3.960 ± 0.268 |
| RANDOM | -8.421 ± 0.344 | -7.089 ± 0.283 | -9.333 ± 0.089 | -10.277 ± 0.188 |

Descriptive widths below use all prespecified gates and budgets. Counts do not identify independent winning layers.

- RAW reached the primary goal at layers 23–29. Smaller than qualifying RAW at 0 layers, including 0 with converged linear failure.
- SAE reached the primary goal at layers UNMET. Smaller than qualifying RAW at 0 layers, including 0 with converged linear failure.
- TC reached the primary goal at layers 25–29. Smaller than qualifying RAW at 0 layers, including 0 with converged linear failure.
- JOINT reached the primary goal at layers 25–29. Smaller than qualifying RAW at 0 layers, including 0 with converged linear failure.
- RANDOM reached the primary goal at layers UNMET. Smaller than qualifying RAW at 0 layers, including 0 with converged linear failure.

At context 32, full decode costs 135,585,792 MACs. Full median prefill and decode took 11324.4 and 8934.5 µs. Of 6 timed settings meeting primary reliability, 6 used fewer decode MACs and were faster in both modes on the timed seed. The dense 32 → 32 pipeline charges 18,432 encoder MACs, 1,024 hidden MACs and 1,572,864 vocabulary MACs, plus the prefix, scaling, gates and selection.

- RAW met those cost and timing checks at layers 29.
- TC met those cost and timing checks at layers 29.
- JOINT met those cost and timing checks at layers 29.
- DIRECT met those cost and timing checks at layers 29.
- COMPUTE met those cost and timing checks at layers 29.

One timing sequence and one replica cannot establish generation speedups. Short story openings can favor frequent templates. SAE and narrow MLP optimization remained unresolved in development. Apparent differences cannot isolate dictionary learning without paired gains over equally supervised controls. Review those controls and optimization sensitivity before deciding whether the evidence warrants a dictionary-specific claim. Reviewed by Rana. Only Phase 6.1A authorized.

## Phase 5 scientific handoff

[Six verified figures](figures/direction1/full-cost/) · Ground-truth T2 on reused STUDENT_VAL. Independent checks covered all 65 models, 1,360 timing series, both figure formats and remote hashes. TEST and challenges stayed sealed. All five replicas retained.

Only TC 23 K17 → 3 reduced total MACs against RAW 28 (696 versus 812). It beat RAW 24 by 2.116 ± 1.565 percentage points at equal MACs. It qualified 4/5, including two of three linear misses. The corresponding gated joint fit passed 3/5 with higher mean accuracy (99.307% versus 99.043%). One joint fit used activity fallback. Dense TC and JOINT required 821 and 1,278 MACs. Both lost to corresponding jointly trained networks on all five seeds. No consistent dictionary-specific advantage. All frozen pipelines took longer on average than RAW 28 and the historical teacher at every measured CPU and GPU batch size.

Selection and repeated validation, unequal RAW training access and small eager kernels limit interpretation. Recommend deciding whether the 696-MAC reliability difference warrants fresh confirmation before treating it as a dictionary benefit. Stop pending review.

## Phase 4 scientific handoff

On reused STUDENT_VAL the smallest tested scratch widths at 99% in four of five pairs were RAW 28 and Oracle L1 6. The corresponding 100% widths were 47 and 6, with exhaustive oracle verification. Five constrained settings reduced width and missed the linear criterion. TC 23 K17 reached width 3, including two successes on three all-linear misses. Dense TC 23 and TC 34 K9 reached width 8, JOINT 34 K26 reached 10, all three succeeding on all five linear misses. Dense JOINT 34 reached 24 on four of five. Stable TC 11 K8 remained unmet. No learned or RAW CART qualified. L1 needed 231 nodes and depth cap 9. L2 was linearly solvable.

Among 48 constrained learned settings, matched random comparisons favored learned features on 47 at MLP width 8 and all 48 at 64 CART leaves. Among 13 MLP qualifiers, L1 recovery correlated with smaller width (Spearman −0.70), weakening to −0.22 after controlling for logistic accuracy and width × gate. No independent causal effect established. Linear TC successes at width 34 and all diagnostic TC and JOINT settings at 512 are separate. Repeated validation, untested widths, paired optimization variability and incomplete encoder convergence limit interpretation. TEST and challenges stayed sealed.

Recommended decision for Rana is whether to prioritize dense TC 23 and TC 23 K17 alongside JOINT 34 K26 for a separately authorized full-cost comparison. No end-to-end savings established and no successor launched or prepared.

## Phase 3 scientific handoff

The strongest constrained L1 recovery with the final linear criterion unmet came from supervised TC at width 23, K=17 (621 dense extraction MACs plus gate). Mean one-to-one L1 accuracy was 97.34% ± 2.55 pp over five seeds. The paired advantage over random was 33.38 ± 3.11 pp. Fresh linear task accuracy was 98.45% ± 1.58 pp. Only two seeds passed per route. JOINT 34 K=26 reached 89.47% matched L1 and 97.11% fresh task accuracy. Only one seed per setting met the encoder convergence heuristic. TC 11 K=8 was stable across all five with 82.14% matched L1 and 87.24% fresh task accuracy.

Only TC 34 with ReLU, K=17 or K=26 met the reliable linear target among constrained encoders. All diagnostic width-512 TC and JOINT settings also passed. SAE preserved distributed information at larger budgets but no constrained SAE matched a single L1 bit at 90%. No learned activity fallbacks. Dense random controls include paired bias calibration. All five seeds and all budgets retained. No TEST, challenges or downstream validation used.

Two CPU timeouts canceled report 33500949. Resume completed missing assessments only. Report 33507634 rejected cross-CPU feature drift. Allocation 33472314 preserved originals and reassessed 232 affected records with identical checkpoints. A single native prediction changed, with no changed decision. Canonical replay, independent review and publication succeeded. Sixty of 300 learned fits missed the loss stability heuristic. All selected logistic fits converged, though 21 grids had incomplete convergence. No claim of nonlinear simplification or full cost savings.

Recommended decision for Rana is whether to prioritize TC 23 K=17 alongside stable TC 11 K=8 and JOINT 34 K=26 in a separately authorized comparison. Keep linear successes separate. No later phase authorized.

## Phase 2.1 scientific handoff

Across five fresh seeds the smallest tested scratch widths passing 99% on reused STUDENT_VAL at least four times were RAW 48 and Oracle L1 10. Seven deletion and refit steps yielded qualifying widths 46 and 11 respectively. The historical RAW 50→43 route reproduced 99.585% on original seeds but passed only twice on fresh seeds. Direct original-seed training at 43 averaged 98.402% versus 84.693% under the shorter Phase 2 recipe. Changes in data, optimizer, duration and selection are confounded.

Oracle L1 admits an exact analytical width-four solution. Removing the inactive Phase 2 neuron preserved all 512 margins. An independent width-five scratch fit also solved all 512 cases once in three extra attempts. Reliable scratch perfection first appeared at 14. No reliable RAW perfection. Unconfirmed scratch gaps include RAW 44–47 and L1 7–9. These results support a simpler remaining program at the threshold. They establish neither necessity nor total cost savings. TEST and challenges stayed sealed.

Recommended decision for Rana is whether to adopt the matched ground-truth recipe and fresh-seed criterion for future comparisons. No successor authorized.

## Phase 2 scientific handoff

**Nine correct majority bits leave a simpler nonlinear task under the tested training budget.** They preserve labels exactly and discard teacher-specific logit information. Full prediction showed no reliable speedup. Run `20261217t134517z-093cf864-2054-46b6-941b-27b970c57bad` completed all 80 jobs, including both pilots. All 9,435 readout records replayed. TEST and challenges remain sealed.

### Minimum qualifying programs

Require four of five at one setting. A predicts ground truth at ≥99% accuracy. B requires ≥99% teacher agreement with ≤0.5 percentage points accuracy loss. Each listed A minimum for L1 and L2 also passed the separate exact criterion on validation and the entire reduced domain. B strict additionally requires teacher NMSE ≤0.01 and was unmet everywhere. Linear entries show ridge and logistic performance. Widths count one hidden layer. Tree sizes are mean total nodes. Latency includes extraction for the qualifying MLP.

| Input | Bits | Gates, adds, thresholds | A linear accuracy | A width / CART | B linear agreement | B width / CART | A / B full µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RAW | 27 | 0, 0, 0 | 80.770 / 80.770% | Unmet | 80.848 / 80.857% | Unmet | — |
| Oracle L1 | 9 | 9, 18, 9 | 89.875 / 89.875% | 13 / 231 | 89.740 / 89.740% | 22 / 511 | 0.217 / 0.168 |
| Five shuffles | 9 | 9, 18, 9 | All unmet | Unmet | All unmet | Unmet | — |
| Oracle L2 | 3 | 12, 24, 12 | 100 / 100% | 1 / 11 | 99.585 / 99.585% | 2 / 15 | 0.126 / 0.141 |

- [Width](figures/direction1/majority-controls/mlp-accuracy.png) and [tree complexity](figures/direction1/majority-controls/cart-accuracy.png). L1 width 13 averaged 99.79% with four exact fits. Its paired advantage over RAW at the same width was 18.19 ± 0.76 percentage points. L1 CART was exact on all five, averaging 6.16 comparisons. RAW missed through width 64 and unrestricted CART. The [forest](figures/direction1/majority-controls/forest-accuracy.png) needed 1,020 nodes for 99% on L1. Two hidden layers of 11 qualified in A and two of 14 in B, using more MACs than the qualifying shallow programs.
- [Linear controls](figures/direction1/majority-controls/readouts-a.png). The 26 disjoint midpoint witnesses force affine accuracy ≤94.922% uniformly over L1 and ≤95.725% on validation. L2 has an exact affine solution. The six-ReLU construction solved 512/512 L1 vectors. No primary width-six fit solved all 512. One of five extended fits did, with one unit inactive throughout and minimum signed margin 4.53. This gives a five-active-unit example without establishing minimality.
- [Information](figures/direction1/majority-controls/ceilings.png). Shuffled triples retained one to three correct pairs out of 27 and no whole correct triples. Their observed accuracy ceilings were 75.565–76.185%. RAW and both oracles permit 100% on the sample. RAW is injective. The L1 advantage over RAW cannot be attributed to preserving more labels. Only 14/320 shallow RAW fits in A reached the plateau or perfect-accuracy flag. The original width-43 teacher averaged 99.585% with a different training recipe. A RAW minimum remains unresolved.
- [Distillation](figures/direction1/majority-controls/minimum-b.png). L1 width 22 matched the mean empirical decision ceiling of 99.585%, passing on four replicas. Its paired advantage over RAW was 17.45 ± 0.89 points. The [logit NMSE floor](figures/direction1/majority-controls/floor.png) averaged 0.05454 on L1 and 0.09607 on L2. Every oracle replica exceeded 0.01. The floor is sample-specific.
- [Full cost](figures/direction1/majority-controls/cost-agreement.png). A and B shallow L1 programs use 143 and 242 MACs, 158 and 266 parameters, and 13 and 22 ReLUs, plus nine majority gates. The teacher uses 1,247 MACs, 1,292 parameters and 43 ReLUs. Paired latency differences versus teacher were +0.0268 ± 0.0509 and +0.0177 ± 0.0432 µs per example at batch 256. No qualifying RAW fit supplied a matched speed comparison. These implementations and Boolean versus floating-point counts do not establish a deployment saving.

Differences report mean ± sample SD over five pairs. The same STUDENT_VAL examples drove tuning and reporting. Deterministic fits can repeat. Local approval covers validation only.

**Decision for Rana.** Accept the finding as evidence that correct intermediate features simplify learning a nonlinear decision rule under fixed optimization budgets. Leave architectural minimality, strict teacher reproduction and end-to-end savings unclaimed. No successor is scheduled.

## Phase 1.6 scientific handoff

**No ensemble on RAW, random or learned features met a complete replacement criterion.** Only the privileged OR clause features met the behavioral rule. Ridge already succeeded there. No strict classification or regression setting passed, including the exploratory exactly-one cohorts.

Run `20261217t012959z-286eced2-6d68-40ab-8a45-a83184f76791` reused all five Phase 1.5 pairs in each of eight cohorts. The pilot supplied index 0. The remaining 39 replicas completed with no missing runs. The [five total leaf caps](configs/framework/minimal-teachers-ensembles-v1.yaml) yielded 3,675 fitted models and 750 infeasible cells. The 5,560 rows include verified CART, ridge and applicable native outputs. The audit checked 5,020 plotted points.

| Comparison | Evidence on STUDENT_VAL | Interpretation |
| --- | --- | --- |
| [Signed OR](figures/direction1/minimal-teachers-ensembles/or-smallest.png) and [higher overlap](figures/direction1/minimal-teachers-ensembles/overlap-or-smallest.png) | Clause ridge passed 5/5 and 4/5. CART needed 64 leaves (127 nodes), forest 256 (508), separate trees 256 (510). Extra Trees needed 1,024 and 256 respectively. | Linear sufficiency. No smaller qualifying ensemble. |
| [Absolute value](figures/direction1/minimal-teachers-ensembles/absolute-readouts.png) | RAW separate trees at 1,024 leaves reduced teacher NMSE from 0.73643 to 0.00537 versus CART, paired change −0.73107 ± 0.00032. Ground-truth NMSE rose 0.00520 ± 0.00015 over teacher, above 0.001. JOINT ridge passed jointly on 2/5. | Output separation helped most, but every RAW pair missed the task tolerance. Learned features lost to RAW in all eight matched separate-tree comparisons. |
| [Majority T2](figures/direction1/minimal-teachers-ensembles/majority-t2-error.png) | At 1,024 leaves, TC reduced random forest NMSE versus RAW by 0.2874 ± 0.0330. On TC the forest increased NMSE versus CART by 0.0559 ± 0.0375. | Better features helped the forest without beating the same-feature single tree. |
| [MNIST](figures/direction1/minimal-teachers-ensembles/mnist-task.png) | RAW forest accuracy reached 85.95% versus 85.64% for CART at 1,024 leaves. Forest agreement was 85.84%. | A small accuracy gain leaves a large fidelity gap. |

At 1,024 leaves, [RAW separate trees on absolute value](figures/direction1/minimal-teachers-ensembles/absolute-error-cost.png) used 1,984 nodes versus 2,047 for CART, but averaged 371 comparisons versus 38. They queried 64 distinct coordinates and took 19.92 µs per example versus 0.385 µs for the paired teacher, with 158,077 versus 66,304 bytes. [TC forest on T2](figures/direction1/minimal-teachers-ensembles/majority-t2-error-cost.png) averaged 70 comparisons and 51 distinct rows, with 1.40 µs cached and 3.00 µs including dense encoding versus 0.116 µs for the teacher. No reliable full-cost advantage.

Uncertainty is sample SD across five paired differences. Validation was reused. Four-tree forests and five caps leave other allocations unmeasured. Activity fell back for 165 of 195 learned dictionaries. A fixed ridge penalty cannot exclude better linear fits. Timings reflect batch-256 implementations and hosts vary across families. MNIST has historical test exposure.

**Decision for Rana.** Retain the joint fidelity rule and classify the absolute-value improvement as evidence for output-specific readouts only. The task loss excludes it as a replacement. Local approval covers validation evidence only. No successor is scheduled.

## Task 1.5 scientific handoff

**Learned features improved fidelity without producing a reliable CART replacement.** Run `20261216t173350z-8241384f-546a-4ab5-bfde-6725b93a4aa3` evaluated five paired teachers per cohort. All 40 GPU and 40 CPU workers completed. The [gallery](figures/direction1/minimal-teachers-cart/) covers 7,670 trees and 565 diagnostic rows on STUDENT_VAL. The independent audit checked every plot against the numerical records. Audit 33328512 replaced 33321743 before execution to correct a rounding discrepancy in the checker.

- Neither RAW nor any learned or random representation passed a complete criterion on four of five replicas at one budget. Both exploratory exactly-one cohorts also missed every criterion. No strict classification or regression lock passed.
- Only the privileged clause oracle reached behavioral reliability on the two OR cohorts. Both needed a leaf cap of 64 (127 realized nodes) or a separate depth cap of 12. Signed OR reached 5/5 at 128 leaves or depth 12. Oracle ridge already passed on 5/5 signed and 4/5 higher-overlap replicas.
- TC reduced mean teacher NMSE versus RAW at all 26 settings on every qualified classification task. The two unrestricted settings repeat a fit. On absolute value, continuous JOINT ridge reached 0.00125 ± 0.00037 teacher NMSE versus 0.917 ± 0.00285 for unrestricted CART. Only two ridge replicas also met the ground-truth tolerance.
- On MNIST, unrestricted TC took 0.48 µs per example with cached features, 35.1 µs including dense encoding and 25.6 µs lazily, versus 1.71 µs for the teacher. Full storage averaged 60.2 times teacher storage. These batch-256 implementation timings establish no reliable cost savings.
- Of 195 learned dictionaries, 165 used the activity fallback. Historical wide-teacher studies also had activity misses and readout-dependent results. The data, search and evaluation policies differ, so width alone cannot explain differences. Keep TEST and held-out challenges sealed.

**Review outcome.** Rana retained the fidelity criteria and authorized Phase 1.6 to test the readout explanation.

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
