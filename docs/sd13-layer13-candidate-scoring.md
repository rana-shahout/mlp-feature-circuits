# SD1.3 · One candidate scorer for two decisions

Rana authorized only this offline study at zero-based layer 13 on December 22. Follow [roadmap 10f4172](CODEX_PROMPT_DIRECTION1.md) and [SD1.2](sd12-layer13-candidate-trees.md). Keep TEST sealed. No rollout or speed claims.

## Populations and supervision

Reuse five non-VAL splits after checking SD1.2 manifest, windows, captures, frozen SmolLM2-135M revision and TinyStories assets. Exclude earlier documents, normalized duplicates and repeated windows from fresh VAL. Keep one random 33-token window per document, positions 16–32, skip terminal emissions b, retain divergences. Check the actual normalized input h at model.layers[13].mlp, greedy b = D(P) and unknown y = D(P + [b]). Only h at P, two processed IDs and b can enter the predictors. Dense predictions supply labels. No future observations or scores.

Pilot on 2,048 TRAIN and FIT each, 512 per development evaluation split. Development uses 100,000 TRAIN and FIT each. SELECT, TUNE and SCREEN each have 8,192 positions. Confirm once at 500,000 TRAIN and FIT each on the same 100,000 fresh VAL prefixes across five paired seeds. Development and training share historical exposure. Historical validation percentages are descriptive only.

Refit the SD1.2 eight-tree token generator on TRAIN per seed. Freeze the first ten distinct proposals, scores and forest support for FIT, TUNE and evaluation. Coverage can fail. Do not add y. TC and JOINT use paired 512-unit ReLU encoders on standardized h alone. Supply b to the token head separately. TC predicts y by cross entropy and JOINT averages cross entropy divided by log(49152) with standardized input reconstruction MSE. Use the same optimizer opportunities and SELECT checkpoint rule by objective. Freeze before scoring. Random uses a fixed matched projection.

## Paired comparisons

Use FIT only for scorer fitting. Represent processed IDs, b and each proposed token through fixed 32-dimensional embedding projections. Include ordered draft scores, log support, candidate rank and own score. Add history alone or history with RAW, random, TC or JOINT. A covered list has exactly one positive, otherwise keep all ten negatives. Bootstrap whole prefixes. Eight trees each allow 2,048 leaves and depth 20, using Gini gain, observed cuts, rank boundaries, common score variables, four history and four candidate embedding coordinates and eight representation coordinates where available. Tune probability shrinkage toward FIT prevalence on TUNE log loss over 0, .01, .05 and .1. Compare fresh affine and 128-unit ReLU scorers for each dictionary using FIT normalization and TUNE loss. Include SD1.2 rank forest and dedicated focus gate refits for both. Mask only candidate embeddings below rank one in paired ablations. Preserve all draft statistics.

R takes the highest binary score with earliest-rank ties. Measure agreement across all prefixes, coverage, conditional agreement and corrections and regressions against original order. V uses exactly the same fit's original top score regardless of R. Evaluate precision at 50% forwarding against confidence and dedicated gates. Report 25/75/100%, recall, correct drafts lost per hundred, calibration and a separate TUNE median threshold. Use SD1.2 document-position hash tie breaks.

## Selection and decision

Before opening VAL, choose a single shared forest recipe maximizing the unweighted mean of SCREEN agreement and 50% precision over TC and JOINT. Prefer base on ties. Allow one optional matched round if candidate information appears underused and time permits. Prelog weakness, hypothesis, change, controls, budget and decision rule. Shift four representation split opportunities to candidate identities where available. Keep all other choices fixed. Lock both learned arms and every control, including the TUNE selection algorithms. No VAL selection.

Report five paired differences and 2,000 paired document bootstrap draws with fixed-rate rankings recomputed. Test JOINT minus TC, masked identity effects, dictionary versus history, RAW and random, rank controls and dedicated gate comparisons. Claim a win only with four or more positive seeds and positive 95% lower bound. Treat intervals as pointwise and conditional on fitted seeds. Distinguish small effects from useful gains. Document supervised training exposure. Retain failures. Require independent review and tests of the same revision, pilot, sealed audit and managed publication. Stop for Rana.
