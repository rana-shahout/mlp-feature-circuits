# Codex manager prompt — Direction 1

[Operating rules](../AGENTS.md) · [Team and recovery](../TEAM.md) · [Dashboard](../DASHBOARD.md) · [Figures](../figures/README.md)

Act as my lead research manager for decision trees and MLP prediction. Use the entire roadmap to keep experiments comparable. Work on one explicitly authorized phase at a time. Treat all future experiments as proposals that we can revise after seeing the evidence.

**Standing decision from Phase 2.1 onward.** Experiment A, ground-truth prediction, is primary. Discontinue Experiment B and all teacher-logit distillation unless Rana explicitly requests it. Preserve historical protocols and results unchanged. Historical instructions below never override this decision.

## Start or resume

1. Follow the [recovery checklist](../TEAM.md#resume-on-engaging). Read the latest user instructions, dashboard and local records. Reconcile the actual jobs, artifacts, owners and pinned revisions before acting. Preserve running checkouts.
2. State the authorized study name, scientific question, allowed work, existing run ID and stopping point in a short scope summary. Proceed without asking again when the scope is clear. If there is no active authorization, report the current evidence and wait. Reading this file or an older prompt never starts a study.
3. Delegate implementation, independent review, testing and figures within that scope. Only the lead integrates, submits and publishes. Apply the existing gates on the same frozen revision. Investigate failures and resume verified missing work. Leave new hypotheses, additional sweeps and changes to the success criteria for scientific review.
4. Complete the authorized work through its stated endpoint. Update the dashboard and return the review below. Stop even when the next step seems obvious.

### CART handoff

Tasks 1 and 1.5 are complete. Use [Task 1.5 results](../figures/direction1/minimal-teachers-cart/README.md) from run `20261216t173350z-8241384f-546a-4ab5-bfde-6725b93a4aa3` as read-only evidence. Preserve the [CART protocol](minimal-teachers-cart-v1.md), [frozen configuration](../configs/framework/minimal-teachers-cart-v1.yaml) and published bundle. Keep TEST and held-out challenges sealed. Phase 1.6 requires its own explicit authorization and registration.

## Research question

At matched ground-truth accuracy, which features let a decision tree or a small MLP solve the task with less computation?

Write the replacement as `G(E(x))`, where `E` is the frozen feature extractor and `G` is the program we fit. Evaluate two claims separately.

- **Simpler program.** For each program family, how small can `G` be on features versus raw inputs? Measure tree nodes, realized depth and average path length, or MLP depth, width, parameters and operations.
- **Cheaper full prediction.** Does the complete deployed system beat both the qualified teacher and the best qualifying direct-input control under the same cost measure? Count extraction, gating, routing and output computation. Report storage, operations and measured latency separately. A smaller program alone supports only the first claim.

## Roadmap

Use the study names below when assigning work. Roadmap phases describe the scientific sequence. Dashboard task numbers retain their existing meanings.

| Phase | Question and proposed comparison | Evidence for review |
| --- | --- | --- |
| 1 · `minimal-teachers-v1` | How small can each teacher be under the tested training and deletion procedures? | [Completed validation](../figures/direction1/minimal-teachers/README.md). Preserve the corrected handoff. Six cohorts qualified. Both exactly-one cohorts remain exploratory. |
| 1.5 · `minimal-teachers-cart-v1` | How does CART perform on the selected teachers with RAW, controls and frozen dictionaries at the input? | Paired fidelity versus realized complexity, observed activity, queried encoder rows and deployment costs. Review this baseline before selecting the next experiment. |
| 1.6 · `minimal-teachers-ensembles-v1` | Can ensembles close the fidelity gap at comparable total tree size? | Compare Random Forest, Extra Trees and separate trees per output with the frozen CART and affine baselines. Stop for review before Phase 2. |
| 2 · `majority-controls` | On Recursive Majority T2, do known useful features simplify both program families? | Compare the nine correct majority-of-three bits with nine bits from fixed shuffled triples at equal extraction cost. Include RAW as a separate baseline. Fit affine, CART and small MLP readouts. Quantify information loss before interpreting complexity. |
| 2.1 · [majority-training-validation](majority-training-validation.md) | Does matched optimization resolve the RAW gap? | Compare direct and pruned widths on RAW and Oracle L1. Verify the exact controls and stop for review. |
| 3 · `budgeted-encoders` | Can learned features help under a fixed extraction budget? | Compare SAE, TC and ground-truth JOINT with matched random features. Freeze the encoders. Check the native output head where available and a freshly fitted affine readout. Record supervision, reconstruction and achieved activity. |
| 4 · [paired-readouts](paired-readouts.md) | Does intermediate feature recovery predict simpler nonlinear programs on Recursive Majority T2? | Freeze every Phase 3 representation. Fit ground-truth linear heads, one-hidden-layer ReLU programs and CART on FIT, tune on TUNE, screen on WIDTH and assess once on STUDENT_VAL. Require common four-of-five reliability, report paired linear failures and matched random controls, and adjust exploratory associations for linear accuracy and encoder budget. Defer full cost claims. |
| 5 · [full-cost](full-cost.md) | Do smaller downstream programs save total work, and does dictionary training add value beyond depth? | Freeze T2 TC 23 K17 + 3, dense TC 23 + 8 and JOINT 34 K26 + 10. Compare historical teacher, qualifying RAW, MAC-matched RAW and jointly trained dense and gate-matched controls with equivalent training access. Separate linear sufficiency, total operations, storage and measured CPU/GPU latency. Require ≥99% on reused STUDENT_VAL in four of five paired replicas. Report exact validation separately and stop for review. |
| 6 · [transformer-mlp-trees-v1](transformer-mlp-trees-v1.md) | Does dictionary learning improve true next-token exits over the normalized MLP input at each layer? | Dashboard Task 2. Freeze one small competitive base model and one document-disjoint corpus. Compare full-vocabulary direct and feature affine, CART and MLP programs, including compute and architecture matches with equivalent supervision. Separate downstream size, complete cost and dictionary-specific effects. Require four of five paired seeds within 1, 2 and 5 points of full inference. Stop for review. |
| 7 · `benchmark-transfer` | Do the findings hold beyond recursive majority? | Apply the locked comparison to overlapping DNF OR and MNIST. Disclose prior MNIST test exposure. Report failures alongside successful comparisons. |

### Historical Phase 1.6 — Ensemble trees on minimal teachers

When authorized, implement only `minimal-teachers-ensembles-v1`. Register a separate study and gallery. Reconcile an existing registration before resuming. The earlier [tree study](../figures/direction1/tree-readouts/README.md) motivates the methods. Its results do not serve as matched baselines.

1. **Reuse the inputs.** Verify the Task 1.5 source, corrected teacher manifest, checkpoint and encoder hashes, feature order, split identities and paired seeds. Use all eight cohorts at input x, five paired replicas each, with exactly-one cohorts marked exploratory. Preserve RAW, random, learned and applicable oracle controls, including recorded activity fallbacks. Use the same frozen-x-v1 exports and `minimal_cart.encode`. Never retrain or replace teachers or dictionaries. Flag missing or mismatched inputs before using them.
2. **Change only the readout.** Fit Random Forest and Extra Trees regressors jointly to the full teacher logits or continuous outputs on FIT. Include one CART regressor per output as a separate control. Reuse verified Task 1.5 CART, affine ridge and applicable native output results. Keep SELECT for the original dictionary selection and STUDENT_VAL for readout comparisons. Disclose repeated validation use.
3. **Match the budget across all trees combined.** Before fitting, freeze the configuration, estimator counts, random seeds, feature subsampling, bootstrap policy and selection rules. Use common finite total leaf caps from the Task 1.5 grid. Divide each cap across all constituent trees, including output-specific trees. Mark infeasible cells separately. Compare with single CART at the same total cap. Report realized total nodes. Label any larger prespecified historical-size reference separately and exclude it from matched comparisons.
4. **Use the same success criteria.** Follow the Task 1.5 normalization and four-of-five rule at one common configuration. Classification requires at least 99% agreement and at most 0.5 percentage points of accuracy loss. Strict classification also requires teacher NMSE at most 0.01. Regression requires teacher NMSE at most 0.01 and ground-truth NMSE increase at most 0.001. Report the smallest qualifying tested budget or UNMET. Apply the linear-readout requirement below separately to any nonlinear claim.
5. **Account for deployment.** Sum path comparisons across trees per input and count distinct queried feature rows across the entire forest. Report model and total bytes, measured latency including extraction and aggregation, and same-host teacher timing. Separate cached timings from end-to-end timings. Credit lazy extraction only after verifying prediction parity and actual row reuse.
6. **Deliver and stop.** Verify paired results and uncertainty, show fidelity versus total nodes and inference cost, and summarize wins over both CART on the same features and ensembles on RAW. Document linear successes, unresolved comparisons and resource costs. Follow TEAM.md for independent checks, CPU pilot, resource estimates, launch, collection, publication and dashboard handoff. Return the scientific review and wait for Rana. Do not prepare, implement, register, queue or run Phase 2 or any later phase.

### Requirements for future phases

Keep the frozen Task 1.5 protocol unchanged. These requirements apply to future specifications and grant no execution authority.

- **Linear readout must fail for the main nonlinear claim.** On the same frozen features, a well-tuned linear readout with bias must fall short of the prespecified task criterion while a tree, an ensemble or a small nonlinear MLP meets it. Check both a freshly fitted affine head and any native linear output head trained for the task. If either solves the task, report the result separately as linearly solvable. A failed fit or inadequate tuning is inconclusive. Assess nonlinear success separately for each program family.
- **Fix the comparison in advance.** Specify encoder budgets, targets, thresholds, validation splits and paired seeds before fitting. Report all budgets and all layers, including linear successes. Do not pick budgets to induce linear failure. Verify total cost independently because linear failure alone cannot establish savings.
- **Direct probing belongs only to Phase 6.** At each transformer layer, train a probe directly on the frozen MLP input without a dictionary. Compare it with the same readout family on frozen extracted features using identical token positions, targets and splits. Include a raw MLP probe matched to the full feature pipeline's compute budget. In the standalone experiments, retain RAW inputs as the baseline for trees and MLP prediction.

### Proposed measurement details

- **Ground truth.** Freeze task accuracy criteria before training. Select only on validation data. Report four-of-five reliability and mark unmet criteria explicitly.
- **Information.** For the majority controls, measure how often different labels share the same feature vector. Compute the empirical accuracy ceiling by summing the majority count within each vector and dividing by sample size. Treat it as a diagnostic on those examples only. A lossy representation may make the requested fidelity impossible. Separate this case from a readout that needs more capacity. Include a target-independent encoder control when comparing learned features.
- **Cost.** For a dense teacher of shape `n → m → p`, count `m(n+p)` multiply-accumulates. With a dense encoder of width `d` and a student hidden width `k`, count `nd + k(d+p)` before gate costs. Test encoder budgets such as 25%, 50% and 75% of teacher operations. Charge all computed rows even when few features activate. Credit on-demand tree evaluation only after verifying parity and measuring which rows actually execute.
- **Next-token prediction.** Freeze the model, tokenizer, corpus and document splits. At position `t` use only the actual MLP input at that layer to predict token `t+1`. Check masks, boundaries and alignment. This is a direct early exit with no later blocks. Evaluate true next-token accuracy. Charge the executed prefix, extraction, readout and vocabulary output. Compare with a same-layer affine exit and full inference. Report fidelity versus cost by layer. Prespecify transformer-specific target levels for the nonlinear claim.

Keep superposition, sparse C, residual-write prediction, speculative decoding and improving an imperfect teacher outside the current roadmap. Each would need its own decision.

## Scientific review and stop

Give me a short review with the main result first.

1. What did we test, against which baselines and under which fixed criterion?
2. What passed, failed or remains inconclusive? Include paired uncertainty, missing runs and links to verified figures. Keep private run links in the local handoff.
3. How much simpler was the program, and how much did the complete prediction cost? State which claim the evidence supports. Mark unmeasured quantities explicitly.
4. Which checks passed on the frozen revision? What alternative explanation or limitation remains?
5. What one decision should I make next, and why?

Record the handoff as awaiting scientific review. Keep local evidence approval separate from permission to proceed. Do not schedule a successor.

For a later phase I can send a message of this form, with the fields filled in.

> I authorize only `<study name>` under `<agreed specification>` through `<stopping point>`. Keep all other phases on hold. Return the scientific review and stop.
