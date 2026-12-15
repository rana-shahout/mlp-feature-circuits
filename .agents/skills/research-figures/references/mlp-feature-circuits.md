# MLP feature circuits: figure conventions

## Current presentation priorities

Lead with task accuracy, then teacher-logit RMSE, for the MLP-as-program study. Keep efficiency linked separately unless the user requests it. These are presentation defaults, not changes to training targets or qualification thresholds. Retain existing NMSE and cost records.

Use the following display names without changing internal method IDs:

| Internal ID or concept | Display name |
| --- | --- |
| `raw` | RAW |
| `sae` | SAE |
| `tc` | TC |
| `joint_probs` | JOINT |
| `joint_logits` | JOINT_logits |
| `oa` | Output-aware SAE |
| `random` | Random |
| Empty hidden-width list / affine | Linear |
| `x` | Input x |
| `h1` | First hidden activation h1 |

Explain that a linear readout is freshly fitted `G(z) = Az + b`; the overall encoder-plus-readout can still be nonlinear. JOINT reconstructs the activation and predicts probabilities; JOINT_logits reconstructs the activation and predicts logits. Every freshly fitted G in the current distillation study targets full teacher logits. Verify these targets against the source protocol when plotting a different study.

## Route separation

For MLP-as-program main plots, select `route == student` only. Include the teacher accuracy line, but move these diagnostic routes to a separate figure or table:

| Route | Label | Meaning |
| --- | --- | --- |
| `native` | Existing output decoder | Feature codes pass through the dictionary's trained output decoder. |
| `suffix` | Original teacher remainder | The original activation passes through the unchanged teacher suffix; no dictionary. |
| `reconstruction` | Reconstruction + teacher remainder | Decode feature codes to an activation, then use the original teacher suffix. |

At x, the suffix is the whole teacher; at h1 it is the remaining network after the first post-ReLU activation. Do not present the retained suffix as a newly fitted small G. Plot the original teacher reference only once per dataset/site. Some dictionaries have no native output head; show N/A rather than zero. Probability heads have task accuracy but no directly comparable raw logit RMSE.

## Architecture views

- Publish exactly six feature-MLP overviews, one per dataset and site. Lead with DNF, MNIST and recursive majority at x. Put h1 in a separate collapsed section. Keep numerical details, diagnostics, efficiency and provenance collapsed or linked.
- Stack accuracy above raw teacher-logit RMSE on the same categorical axis labeled “G architecture (hidden-layer widths)”. Include the teacher accuracy line once at the top. Show one mean and sample SD per student and architecture. Keep accuracy within 0–100%, mark truncated bars and retain full uncertainty in the tables.
- Group Linear, ascending single widths, exact pairs and exact triples by hidden depth. Omit empty groups. Offset methods consistently. Connect only within one method’s one-hidden-layer series and explain categorical spacing. Keep linear and deeper results as isolated points. Preserve unstable configurations and disclose missing coverage, including absent one-layer SAE on recursive-majority x in the current study.
- Include every evaluated shortlist point. Only verified ancillary RAW cost matches may be deferred to the numerical details, with explicit disclosure. Reuse locked validation choices when describing how much G qualified. Pair each main figure with two brief observations about required capacity and how accuracy compares with logit error. Never select winners on TEST.
- Name the site and dataset in each title and verify teacher depth from the source configuration. Equal widths can have different parameter counts and encoder costs.

## RMSE definition and conversion

For each replica r, calculate raw teacher-logit RMSE as:

`RMSE_r = sqrt(mean_(i,c)((prediction[i,c] - teacher_logit[i,c])**2))`.

Undo any target normalization first. Aggregate the replica RMSE values with their mean and sample SD. This is neither the square root of mean NMSE nor a classification-error percentage. Interpret raw RMSE within a dataset and teacher scale; avoid cross-dataset rankings.

The current `src/framework/direction1/feature_distillation/core.py` defines:

`NMSE_r = mean_i(sum_c(error[i,c]**2)) / V_r`,

where `V_r` is the sum of per-output FIT teacher-logit variances. If the exact per-replica V_r and output dimension C are available, recover:

`RMSE_r = sqrt(NMSE_r * V_r / C)`.

Recheck the metric implementation for a different protocol/version. If sufficient statistics are absent, use saved predictions or an authorized evaluation-only replay of the frozen model. Do not infer raw RMSE from the published aggregate NMSE. Preserve original sealed records and record the derivation in a new report bundle.

## Captions and publication

State which replicas vary teacher, dictionary, and student seeds. The current DNF/MNIST distillation results share a teacher within each dataset; recursive majority varies T4 teachers. Disclose Random's smaller search budget and the exploratory/reused TEST split. Distinguish predictive agreement/logit error from mechanistic faithfulness.

For efficiency when requested, count encoder plus G at x, and teacher prefix plus encoder plus G at h1. A small G alone does not establish full-model compression; dense MAC counts do not establish measured latency savings.

Use the source gallery/protocol and `scripts/publish_figures.py` to resolve the latest completed run. Keep generated PNG/PDF and metrics on ORCD under the existing report rules. Publish only managed PNG files and their README pages under `figures/`; keep PDFs, arrays, checkpoints, and raw metrics out of GitHub. Update publisher registration when changing managed filenames. Follow the source branch and shared-gallery workflow in `AGENTS.md`; do not replace it with an ad hoc result upload.

## Tree readouts

Use one annotated heatmap pair per cohort and metric, with Input x on the left and First hidden activation h1 on the right. Keep Majority T2 and T4 separate. Use CART, Random forest, Extra Trees, Separate tree per output and a separated Linear readout (ridge) row. Order columns RAW, SAE, TC, Output-aware SAE, JOINT and JOINT_logits. Absolute value uses JOINT for joint_vector and omits JOINT_logits.

Freeze the validation-NMSE configuration hash per cell for both views. Lead with TEST task accuracy in percent (SD in percentage points, teacher accuracy in the header) or function RMSE against |x|. Follow with teacher-logit or continuous teacher-output RMSE. Take each replica’s square root of raw mse or function_mse before computing the five-pair mean and sample SD. Keep every replica regardless of qualification or latency and disclose qualification and TEST reuse.

Use the shared style, horizontal wrapped labels, one scale per pair and gray N/A. Show mean above SD, keep near-perfect accuracy distinct from 100%, and link larger single-site exports. Put FIT gaps, costs, latency and configurations in Diagnostics and efficiency. Keep the training bundle immutable and replay both training and plotting revisions through the shared publisher.
