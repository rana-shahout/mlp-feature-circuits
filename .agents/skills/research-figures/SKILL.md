---
name: research-figures
description: Create, revise, review, and publish clear scientific result figures with readable fonts, trustworthy metrics, uncertainty, and reproducible source data. Use for experiment plots, paper figures, and research galleries; skip decorative illustrations and model-training changes.
---

# Research Figures

Turn numerical results into figures that answer a specific research question. Preserve the experiment while improving its presentation. Follow the user's latest priorities and the repository's `AGENTS.md`.

## Establish what the figure must explain

1. Identify the research question, intended audience, and viewing size. State what each axis means and what one point represents before choosing a layout.
2. Read the metric-producing code and source records. Confirm targets, units, normalization, split, seed/replica pairing, architecture, and evaluation route. Keep run IDs and original training/evaluation commits separate from plotting revisions.
3. For this repository, read [the project guide](references/mlp-feature-circuits.md) before plotting dictionary, CART, or MLP-as-program results.
4. Reuse completed runs for presentation changes. Do not alter weights, fit new models, change selection rules, or choose winners on TEST to improve a figure. Use an already-authorized frozen evaluation replay only when a requested metric cannot be recovered from sufficient statistics. Keep original sealed records intact.
5. If only a PDF/image is available, use it to review the design. Do not invent precise data or reconstruct missing metrics from plotted averages. Identify the exact source records needed and finish any layout/style work that does not depend on them.

## Choose a readable comparison

- Make one main comparison per figure. Default to at most two main panels; split datasets, metrics, or architecture families before reducing text size. Keep supporting detail accessible through a small index.
- Separate newly fitted models from native heads, retained model components, reconstruction routes, and other diagnostics. Show references with descriptive labels rather than a large symbol dictionary.
- Use curves for an ordered, comparable sweep; categorical dot plots for methods or architecture tuples; tables when exact values or N/A entries matter. Connect only compatible points and disclose gaps or shortlisted coverage. Never manufacture missing points or draw a TEST-selected envelope.
- Use one consistent color per method. Preserve the project's established palette; add redundant labels or line styles when needed for accessibility. Avoid encoding method, depth, route, and split together in the same panel.
- Use full, understandable names. Define abbreviations, extraction sites, and unfamiliar terms once. Label metric units and whether higher or lower is better. Distinguish the varying architecture dimension from deployment cost.
- Keep all evaluated results available, including unstable or failed fits. Focus a main view by scientific purpose, not by favorable TEST outcomes.

## Apply a shared style

Use [the Matplotlib style](assets/research.mplstyle) with `plt.style.context(...)` so styling does not leak into unrelated plots. Resolve the asset from this skill's actual location rather than a user-specific absolute path. Reuse the project's plotting helpers where available.

Default to a 14-by-6.5-inch two-panel gallery figure, panel titles at 24 pt, axis labels at 22 pt, ticks and legends at 18 pt, and necessary notes at 16 pt. Adapt the canvas to the target medium while keeping text readable at its final displayed size. Increasing DPI alone does not enlarge text.

Use a light grid, clear markers, generous spacing, and one external shared legend. Wrap a long legend instead of shrinking it. Put longer qualifications in the caption. Use plain axis ticks where possible; explicitly label logarithmic scales, axis breaks, and zooms.

## Preserve numerical meaning

- Calculate each nonlinear metric separately for each replica, then aggregate the replica metrics. Do not silently replace mean RMSE with square root of mean MSE/NMSE. State weighting and aggregation explicitly.
- Report the actual number of independent runs and what varies across them. Define uncertainty (for example, mean plus/minus sample SD); do not label SD as a confidence interval or call dependent repetitions independent seeds.
- Show missing metrics as missing. Keep probabilities, logits, regression outputs, and normalized errors distinct. Use the same target space for any comparison.
- Retain poor means and real variance. If intervals exceed physical bounds, mark or disclose display clipping without changing the underlying values. Label any near-ceiling zoom and retain a full-range view.
- Handle zero values explicitly on logarithmic axes. State a display floor and preserve exact values in supporting records; do not imply that floor-censored points are distinguishable.
- Keep validation-selected operating points fixed. Report exploratory/reused TEST status, unequal search budgets, and other comparison qualifications in the caption or accompanying text.

## Render, inspect, and publish

1. Export vector PDF and 300-dpi PNG at the intended size. Keep source data and a repeatable plotting command with the report, following repository storage rules.
2. Open the rendered files at normal viewing size. Check clipped labels, legend collisions, font size, contrast, axis interpretation, and whether the main comparison is immediately clear. Revise the layout before declaring completion.
3. Reconcile representative plotted points, uncertainty, route filters, missing entries, and derived metrics against source records. Use focused checks for concrete risks; avoid unnecessary training or broad test reruns for cosmetic edits.
4. Write a short caption covering question, axes/units, evaluation scope, uncertainty, and key limitations. Add only observations supported by the numbers; distinguish a suspected cause from a demonstrated bug.
5. Follow the existing managed publisher and authorization. Use stable filenames and one current set per study; preserve historical runs in their established storage. Publish only permitted figure/README outputs, never checkpoints or raw arrays.
6. Report what changed, the source run, validation performed, and verified figure links. Do not claim models were retrained or publication succeeded unless verified.
