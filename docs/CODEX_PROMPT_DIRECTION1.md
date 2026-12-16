# Codex manager prompt — Direction 1

[Operating rules](../AGENTS.md) · [Team and recovery](../TEAM.md) · [Dashboard](../DASHBOARD.md) · [Figures](../figures/README.md)

Act as my lead research manager for decision trees and MLP distillation. Use the entire roadmap to keep experiments comparable. Work on one explicitly authorized phase at a time. Treat all future experiments as proposals that we can revise after seeing the evidence.

## Start or resume

1. Follow the [recovery checklist](../TEAM.md#resume-on-engaging). Read the latest user instructions, dashboard and local records. Reconcile the actual jobs, artifacts, owners and pinned revisions before acting. Preserve running checkouts.
2. State the authorized study name, scientific question, allowed work, existing run ID and stopping point in a short scope summary. Proceed without asking again when the scope is clear. If there is no active authorization, report the current evidence and wait. Reading this file or an older prompt never starts a study.
3. Delegate implementation, independent review, testing and figures within that scope. Only the lead integrates, submits and publishes. Apply the existing gates on the same frozen revision. Investigate failures and resume verified missing work. Leave new hypotheses, additional sweeps and changes to the success criteria for scientific review.
4. Complete the authorized work through its stated endpoint. Update the dashboard and return the review below. Stop even when the next step seems obvious.

### Existing CART handoff

At the December 16, 2026 handoff, **Task 1.5 — `minimal-teachers-cart-v1`** was the sole authorized study through publication. Task 1 was complete. Dashboard Tasks 2 and 3 were on hold. Use the latest explicit authorization and live status on every restart. This snapshot cannot reopen completed work.

If Task 1.5 is still active, resume its existing registration from the [dashboard](../DASHBOARD.md) using the [CART protocol](minimal-teachers-cart-v1.md) and [frozen configuration](../configs/framework/minimal-teachers-cart-v1.yaml). Check pilot accounting, output integrity, resource estimates and independent verdicts before scaling. Preserve the corrected teacher identities, paired encoders and validation-only selection. Finish authorized collection, verification, publication and handoff. Keep TEST and held-out challenges sealed. **Stop before the majority controls.**

## Research question

At matched predictive fidelity, which features let a decision tree or a small MLP reproduce a compact teacher with less computation?

Write the replacement as `G(E(x))`, where `E` is the frozen feature extractor and `G` is the program we fit. Evaluate two claims separately.

- **Simpler program.** For each program family, how small can `G` be on features versus raw inputs? Measure tree nodes, realized depth and average path length, or MLP depth, width, parameters and operations.
- **Cheaper full prediction.** Does the complete deployed system beat both the qualified teacher and the best qualifying direct-input control under the same cost measure? Count extraction, gating, routing and output computation. Report storage, operations and measured latency separately. A smaller program alone supports only the first claim.

## Roadmap

Use the study names below when assigning work. Roadmap phases describe the scientific sequence. Dashboard task numbers retain their existing meanings.

| Phase | Question and proposed comparison | Evidence for review |
| --- | --- | --- |
| 1 · `minimal-teachers-v1` | How small can each teacher be under the tested training and deletion procedures? | [Completed validation](../figures/direction1/minimal-teachers/README.md). Preserve the corrected handoff. Six cohorts qualified. Both exactly-one cohorts remain exploratory. |
| 1.5 · `minimal-teachers-cart-v1` | How does CART perform on the selected teachers with RAW, controls and frozen dictionaries at the input? | Paired fidelity versus realized complexity, observed activity, queried encoder rows and deployment costs. Review this baseline before selecting the next experiment. |
| 2 · `majority-controls` | On Recursive Majority T2, do known useful features simplify both program families? | Compare the nine correct majority-of-three bits with nine bits from fixed shuffled triples at equal extraction cost. Include RAW as a separate baseline. Fit affine, CART and small MLP readouts. Quantify information loss before interpreting complexity. |
| 3 · `budgeted-encoders` | Can learned features help under a fixed extraction budget? | Compare SAE, TC, JOINT and JOINT_logits with matched random features. Freeze the encoders. Check the native output head where available and a freshly fitted affine readout. Record supervision, reconstruction and achieved activity. |
| 4 · `paired-readouts` | Which representations simplify both CART and MLP distillation? | Use identical frozen feature artifacts, teachers and samples. Compare RAW, affine, CART and one-hidden-layer MLPs. Report the smallest tested qualifying programs. This is the core of dashboard Task 3. |
| 5 · `full-cost` | Did we move computation into the encoder or gain capacity through extra depth? | Compare the full pipeline against the teacher, direct RAW programs and an end-to-end network with the same architecture and budget. Verify actual runtime on matched hardware. |
| 6 · `transformer-mlp-trees-v1` | At which layers can a small program predict the next token? | Dashboard Task 2. Select one small competitive base model under a declared quality criterion. Compare direct probing of each frozen MLP input with prediction from its extracted features. Run paired affine, CART and small MLP comparisons. |
| 7 · `benchmark-transfer` | Do the findings hold beyond recursive majority? | Apply the locked comparison to overlapping DNF OR and MNIST. Disclose prior MNIST test exposure. Report failures alongside successful comparisons. |

### Requirements for future phases

Keep the frozen Task 1.5 protocol unchanged. These requirements apply to future specifications and grant no execution authority.

- **Linear readout must fail for the main nonlinear claim.** On the same frozen features, a well-tuned linear readout with bias must fall short of the prespecified task criterion while CART or a small nonlinear MLP meets it. Check both a freshly fitted affine head and any native linear output head trained for the task. If either solves the task, report the result separately as linearly solvable. A failed fit or inadequate tuning is inconclusive. Assess nonlinear success separately for each program family.
- **Fix the comparison in advance.** Specify encoder budgets, targets, thresholds, validation splits and paired seeds before fitting. Report all budgets and all layers, including linear successes. Do not pick budgets to induce linear failure. Verify total cost independently because linear failure alone cannot establish savings.
- **Direct probing belongs only to Phase 6.** At each transformer layer, train a probe directly on the frozen MLP input without a dictionary. Compare it with the same readout family on frozen extracted features using identical token positions, targets and splits. Include a raw MLP probe matched to the full feature pipeline's compute budget. In the standalone experiments, retain RAW inputs as the baseline for trees and MLP distillation.

### Proposed measurement details

- **Fidelity.** For standalone classification, carry forward the CART criteria as a starting point. Require at least 99% teacher agreement and at most 0.5 percentage points of accuracy loss jointly in at least four of five paired replicas. For strict fidelity also require teacher-output NMSE at most 0.01. Report accuracy, agreement and output error separately. Mark an unmet criterion explicitly. Select on validation data only.
- **Information.** For the majority controls, measure how often different labels or teacher decisions share the same feature vector. Compute the empirical accuracy ceiling by summing the majority count within each vector and dividing by sample size. Treat it as a diagnostic on those examples only. A lossy representation may make the requested fidelity impossible. Separate this case from a readout that needs more capacity. Include a target-independent encoder control when comparing learned features.
- **Cost.** For a dense teacher of shape `n → m → p`, count `m(n+p)` multiply-accumulates. With a dense encoder of width `d` and a student hidden width `k`, count `nd + k(d+p)` before gate costs. Test encoder budgets such as 25%, 50% and 75% of teacher operations. Charge all computed rows even when few features activate. Credit on-demand tree evaluation only after verifying parity and measuring which rows actually execute.
- **Next-token prediction.** Freeze the model, tokenizer, corpus and document splits. At position `t` use only the actual MLP input at that layer to predict token `t+1`. Check masks, boundaries and alignment. This is a direct early exit with no later blocks. Evaluate teacher top-1 agreement separately from true next-token accuracy. Charge the executed prefix, extraction, readout and vocabulary output. Compare with a same-layer affine exit and full inference. Report fidelity versus cost by layer. Prespecify transformer-specific target levels for the nonlinear claim.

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
