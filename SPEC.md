# Shared-teacher framework for decision trees, sparse native C, and feature programs

**SPEC: framework-v1.0.0 — implementation and bounded pilot specification**  
**Prepared:** 2026-12-03  
**Repository:** <https://github.com/rana-shahout/mlp-feature-circuits>  
**Inspected revision:** `8712fe32331caafb9e139ffc43bb204e85ad7ef5`

The active [Direction 1 specification](docs/framework/direction1.md) supersedes
conflicting defaults below for the signed DNF final-logit campaign.

The versioned [Direction 1 dictionary-learning v2 specification](DICTIONARY_LEARNING.md)
adds a separate frozen-teacher validation campaign. Earlier procedures below
remain the historical reference.

[Dictionary Learning v3](docs/framework/dictionary-v3.md) defines a separate
FIT/SELECT-only dictionary-quality stage before further Direction 1 program learning.

## 0. Goal, scope, and relationship to existing work

Build one reusable experimental framework around frozen teachers, with three independently selectable methods:

1. **D1 — decision programs:** learn or choose features that let a small decision tree reproduce a teacher's behavior.
2. **D2 — sparse native computation:** learn dictionaries whose induced native affine maps `C = W @ P` are simple, while retaining the teacher's native nonlinearities.
3. **D3 — feature-to-feature programs:** learn input and output feature dictionaries and a restricted executable program between their activation values, replacing a nonlinear region of the teacher.

The shared infrastructure is the scientific contribution of this implementation task. It must make experiments comparable, reproducible, inspectable, and easy to extend. It must not force all three directions into one algorithm or one paper. Paper organization remains a later research decision.

**Shared teacher means one immutable teacher artifact per benchmark and teacher seed, reused by every method in that comparison.** DNF, digits, and transformer benchmarks naturally have different teachers. A method must never retrain its own favorable teacher.

This specification defines a new framework and small pilots. Its methodological choices, default budgets, and new dataset variants are proposed experimental design, not results already established by the repository or Nir's code. A scientifically negative result is a valid completed experiment.

### 0.1 Preserve historical work

The inspected root `SPEC.md` is a **v0.9 shared-hidden-code/two-independent-decoder study**, not the specification of this three-direction framework. Preserve it and the existing root prompt byte-for-byte before installing these documents. Archive under `docs/archive/<actual-source-commit>/`, recording SHA256 values. If already archived, verify identical bytes; never overwrite a different archive. If the checkout has advanced, archive the actual current documents and record that revision.

Use a new `src/framework/` namespace, new configs, new tests, and new run directories. Preserve the original V1/V2 APIs, checkpoints, protected input-key banks, previous reports, and running jobs. Do not weaken historical checkpoint or split checks to make the new benchmarks fit.

This new scope supersedes incompatible scientific restrictions in older pilot documents **for these new framework experiments only**. It does not reopen historical protected-final banks or authorize rerunning unrelated experiments. Current operational rules in `AGENTS.md` remain in force: Engaging Slurm, appropriate CPU/GPU allocations, persistent pool storage, unique result bundles, and the validated commit/push workflow.

Some old runners inspect the literal text of root SPEC/prompt files. Preserving their source does not guarantee arbitrary historical replay. Record this in the migration note; do not silently remove their protocol checks. Supporting historical replay is an explicit adapter task, not a prerequisite for unrelated new benchmarks.

### 0.2 Work included in the first implementation

- Generic datasets, teachers, region adapters, feature extractors, method interfaces, result schemas, and CLI.
- Working minimal implementations of all three directions, including exported inference paths.
- CPU correctness tests, optional CUDA correctness tests, installation tests, and meaningful small integration tests.
- Bounded DNF, digits8x8, and true transformer-MLP pilots, with GELU and SwiGLU covered structurally and in the staged pilot plan.
- Common metrics, per-direction figures, editability controls, and browsable reports generated from actual saved results.
- An optional verified adapter for the existing V2 teacher when its assets are available.

Not required for first delivery: custom Triton/CUDA kernels, an unbounded feature search, pretrained-LLM downloads, a distributed sweep engine, or paper-scale confirmation. Provide extension points without implementing speculative subsystems. Do not stop after scaffolding: complete the small executable vertical slices.

## 1. Source audit and reuse map

### 1.1 Existing repository

| Existing component | Reuse boundary |
|---|---|
| `src/models.py::OriginalMLP` | Two affine maps and one ReLU; useful building block, not an arbitrary deep MLP or transformer. |
| `src/models.py::SparseTranscoder` | ReLU input encoder plus output decoder; use as a teacher-imitation baseline and optional D1 feature source through a narrow adapter. |
| `src/runtime.py` | Reuse suitable device, seed, and atomic-write ideas. Its config validator is V1-specific; new configs need a separate validator. |
| `src/data.py`, `src/evaluation.py` | V1 rule/embedding assumptions must remain local to a legacy adapter. |
| `experiments/v2_pairwise_superposition/` | Historical frozen-teacher, canonical export, provenance, and analysis references. Do not import stateful `run.py` modules as framework libraries. |
| `scripts/slurm/`, `scripts/init-results.sh`, `AGENTS.md` | Extend current scheduling and browsable-results conventions. |
| Existing tests | Preserve behavior; add framework tests under `tests/framework/`. |

No reusable decision-tree training/export implementation was found in the inspected source or repository searches for `DecisionTree`, `sklearn.tree`, and decision-tree terms. The implementing agent must recheck its actual checkout; if an implementation exists in a newer branch, adapt it. Otherwise D1 trees are new work. The repository supplies important teacher/analysis infrastructure but is not already a complete D1 benchmark.

The current `pyproject.toml` explicitly packages only `src`. Update package discovery to include `src` and `src.*`, preserving existing imports. Add scikit-learn as a declared compatible dependency for trees and digits; do not rely on ambient packages. Record actual installed versions. Keep the approved ORCD Torch environment unless a concrete incompatibility requires a documented change.

### 1.2 Nir's supplied code

Preserve this file as reference material, never as an automatically imported framework module:

```text
references/nir/dnf_fi_astra_colab.py
SHA256 a7abaa69109478669258d2f958730959c21a54ec8ba7bacdd18b2846a1070b0c
12,874 lines; 756,925 bytes
```

Useful reference functions include:

- `UntiedTopKSAE`, `train_matched_input_sae`, `matched_sae_codes`: dictionary and gate mechanics.
- `run_c_sparsity_trial`: first-affine native-C learning with decoder nullspace projection, dense and pruned controls, and budget-matched refitting.
- `exact_binary_input_sae`, `inverse_c_control`, `bipolar_sae_from_basis`: algebraic controls.
- Boolean parsers, truth-table construction, and selected digits/split utilities after removal of global state.
- `fit_difference_sae`, `fit_edit_rate_sae`: references for representation edits and storage costs, not complete input-to-output replacements.

Port small pure components with attribution and numerical fixtures. Do not copy the monolith into package imports. Its CLI can start training on unrecognized arguments, including ordinary `--help`; its default runner can delete an existing output directory. Its global imports also affect process state. Do not execute its default entry point.

The file dispatches to missing companion modules: `sae_bridge_study`, `sae_jsae_study`, `transformer_sae_study`, `transformer_c1_local_study`, and `cd_cost_study`. They were not present in the inspected repository tree. Record them as missing historical dependencies. Implement the specified D3 baseline independently; do not claim to reproduce those absent implementations or fabricate their historical results.

Its default teacher is `8→8→8→2` with two ReLUs and inputs scaled by 1.5. Its digits variants use scikit-learn's **8×8 digits**, not MNIST. An embedded small attention-plus-tanh token model exists, but it studies a final readout and is distinct from the missing transformer MLP studies. Much of the file measures conditional readout storage bits, not inference time.

## 2. Mathematical and execution contract

Use column-vector notation in documentation; batches are row-major tensors in code. Every artifact records shapes and the batch convention.

### 2.1 Teacher, region, prefix, and suffix

Let the frozen full teacher be `F`. A selected region `M` has actual native input `u` and output `y = M(u)`. The unchanged prefix produces `u`; the unchanged suffix consumes the region output. A replacement implements `M_hat(u)`.

For a two-affine ReLU/GELU MLP region:

```text
a = W_up u + b_up
h = activation(a)
y = W_down h + b_down
```

For SwiGLU:

```text
g = W_gate u + b_gate
v = W_up u + b_up
h = SiLU(g) * v
y = W_down h + b_down
```

Zero biases must be explicitly represented when an architecture omits them. `*` is elementwise multiplication. Capture the **post-gating h** when defining the hidden interface of SwiGLU.

Local fidelity compares `M_hat(u)` with `M(u)` on identical native inputs. System fidelity replaces the region in the real teacher and evaluates its downstream behavior. Multiple replacements require an additional rollout evaluation because later inputs may shift.

Every comparison has a `target_id`: exact region, tensor site, output coordinates, token positions, preprocessing, and reduction. Never put class-only trees, full-vector surrogates, or differently projected outputs on the same fidelity frontier.

### 2.2 Features are values computed by encoders

Canonical dictionary convention:

```text
z = E(u) = gate(W_enc @ (u - center) + b_enc)
u_hat = P @ z + v
W_enc: [n_features, d_in]
P:     [d_in, n_features]
center:[d_in]          v:[d_in]
```

`P[:,j]` is a decoder atom/direction. `z[j]` is the activation value of that feature. The program consumes activation values, not decoder atoms. `P` is not assumed to be `E`'s inverse. Encoder centering and decoder bias are separate parameters.

Avoid ambiguous `D` in public APIs: Nir's file uses it for an encoder in one section and a decoder in another. Use `encoder_weight`, `decoder_weight`, `encoder_center`, `encoder_bias`, and `decoder_bias` in serialization.

Support identity, signed identity, train-fitted PCA, ReLU SAE, and ReLU-TopK SAE. Implement the simple controls and the SAE variants first; adapters may wrap existing transcoder encoders. Explicitly label feature sources requiring native hidden activations and include the prefix needed to compute them in inference costs.

For trainable dictionary atoms, fix their scale using a declared unit-L2-column convention. Handle a projected zero column as an infeasible/dead atom with an explicit policy; never divide by zero or hide rescaling freedom. Do not silently apply incompatible normalization to independently learned prediction heads.

TopK means: apply ReLU, select at most k positive scores, resolve equal scores by increasing feature ID, and leave other values zero. Zero scores do not count as active. Implement and test this policy consistently across training, reference inference, and export. Count sorting/selection cost. A zero-output feature can still compete for TopK slots; it cannot simply be omitted from score computation.

### 2.3 Common loss units

For a vector target `t`, use mean squared error over examples and coordinates. Fit the normalization denominator only on FIT:

```text
V_t = mean_over_coordinates(var_over_FIT_examples(t))
NMSE_fitvar(pred,t) = MSE(pred,t) / max(V_t, epsilon)
```

Report raw MSE, the denominator, and its source split. A constant target has undefined variance-normalized fidelity: report raw error and a `constant_target` flag; do not manufacture a favorable normalized number. Implement a documented numeric floor for optimization only.

Activation sparsity is `mean_examples(sum_features(abs(z)))` when L1 is used, with mean active count reported separately. TopK variants use their fixed activity budget; do not compare nominal lambda values across incompatible reductions. Existing V1 and V2 losses use different reductions, so adapters must convert explicitly.

Interpretability, editability, and runtime are independent outcomes. Low L1, few nonzeros, or few tree nodes alone is not a semantic interpretation or a speedup result.

## 3. Architecture and interfaces

Create a small typed Python implementation; dataclasses plus explicit validation are sufficient. Do not introduce a large service framework.

```text
src/framework/
  __init__.py, __main__.py, cli.py
  config.py, registry.py, artifacts.py, provenance.py
  datasets/           # Boolean, digits8x8, sequence task, legacy adapters
  teachers/           # MLP, tiny transformer, region adapters, imports
  features/           # controls, SAE fitting, normalization, serialization
  methods/            # decision_tree, sparse_c, feature_program, baselines
  programs/           # explicit executable operators and export
  metrics/            # fidelity, cost, semantics, edits, timing
  reporting/          # metric tables, figures, summaries, index publishing
  execution/          # run DAG, resume, limits, scheduler integration
configs/framework/
tests/framework/
scripts/slurm/framework.sbatch
references/nir/
docs/framework/
```

Folder subdivisions can be simplified; preserve clear boundaries and one public CLI. Extend rather than replace existing `src` modules.

### 3.1 Required contracts

| Contract | Required content and behavior |
|---|---|
| `DatasetBundle` | Stable example/group IDs; immutable FIT/SELECT/TEST and optional OOD manifests; labels separate from teacher targets; preprocessing fit on FIT only; fingerprints. |
| `TeacherArtifact` | Architecture config, weights, checkpoint hash, teacher seed, training provenance, task metrics, eval/frozen state, tokenizer/generator identity where relevant. |
| `RegionAdapter` | Named boundaries; `capture`, native `forward`, exported native affine parameters, activation kind, and context-managed replacement; preserve prefix, normalization, residual, suffix, masks, and shapes. |
| `ActivationCache` | Paired inputs, internal states and outputs from one teacher pass; sample/token IDs; teacher/region/data/split/preprocessing/dtype hashes; chunked storage and validation. |
| `FeatureArtifact` | Encoder/decoder config and tensors, feature IDs, normalization, fit seed/data identity, selected checkpoint, gate and tie policy, training cost. |
| `MethodArtifact` | Method and family, parent feature IDs, program parameters, native/approximate map labels, inference boundary, model selection lock, export schema, diagnostics. |
| `CompiledSurrogate` | `predict_region(u)` with no hidden teacher call; deterministic save/load; capability-declared CPU/CUDA backend; explicit operation/cost inventory. |
| `RunRecord` | Frozen config and fingerprints, dependencies, status, failures, scientific outcome, seeds, commands/jobs/environment, metrics/artifact paths. |

Use content hashes for compatibility and stable semantic IDs for readability. A filename match is not compatibility. A teacher key includes dataset/training protocol, architecture, preprocessing and seed; feature keys also include site, loss, gate and training config.

The dependency DAG is: dataset/splits → teacher → paired cache → feature artifacts → method candidates → SELECT locks → TEST evaluation → reports. Shared parents are produced once and reused. Never train a teacher inside a method's fitting function.

Method fit APIs accept only FIT/SELECT views. TEST and OOD loaders are available only to evaluation/reporting after candidate selection is locked. Program export must not rely on cached teacher gates or target features at inference.

### 3.2 Minimal CLI contract

The commands below are **new APIs to implement**, not claims that these commands work in the current repository:

```bash
python -m src.framework --help
python -m src.framework doctor --config configs/framework/pilot.yaml
python -m src.framework plan --config configs/framework/pilot.yaml
python -m src.framework run --config configs/framework/pilot.yaml --run-id RUN_ID
python -m src.framework resume --run-dir RAW_RUN_DIR
python -m src.framework evaluate --run-dir RAW_RUN_DIR
python -m src.framework report --run-dir RAW_RUN_DIR
```

`--help`, `doctor`, and `plan` must not train, submit jobs, load protected data, or require CUDA. `doctor` reports capabilities and missing assets without starting workloads. `plan` resolves the DAG and emits exact candidate counts, dependency reuse, seeds, budgets, expected outputs and unsupported combinations. Unknown options fail with usage; they never trigger a default experiment.

`run` respects explicit device and resource settings. In Engaging it executes within an allocation; Slurm submission is handled by a documented wrapper. Resume validates hashes and restores optimizer, scheduler, all RNG states, sampler position, and counters. Resume interrupted work; do not reinterpret changed configs as continuation.

### 3.3 Config shape

Implement and document a versioned schema with this high-level structure. This is a schema sketch; the resolved YAML must contain all actual defaults and child configurations before training, rather than leaving scientific choices implicit:

```yaml
schema_version: 1
experiment_id: shared_teacher_pilot_v1
profile: pilot
benchmarks:
  - dnf8_nir_style_v1
  - digits8x8_mlp_v1
  - tiny_transformer_lookup_gelu_v1
  - tiny_transformer_lookup_swiglu_v1
directions: [decision_tree, sparse_c, feature_program]
seeds: {teacher: 43, split: 1043, feature: 2043, program: 3043}
execution:
  learned_device: cuda
  reference_device: cpu
  max_concurrent_gpu_jobs: 1
  max_gpu_seconds: 7200
  max_cpu_worker_seconds: 14400
  allow_replication_submission: false
selection:
  split: SELECT
  objective: region_nmse_fitvar
  report_all_validation_candidates: true
  test_access_requires_lock: true
methods:
  decision_tree: {depths: [2, 4, 8], min_samples_leaf: 4}
  sparse_c: {up_densities: [0.90, 0.75], down_densities: [0.75]}
  feature_program: {family: native_bank, max_selected_units: 64}
reporting: {png_dpi: 300, pdf: true, include_failed_candidates: true}
```

Resolve dataset/teacher/cache/feature/method/edit configs into explicit files, with schema validation rejecting unknown keys and contradictory targets. Include cache row limits, widths, loss weights, optimizer settings, rank tolerances, search caps and backend settings in the lock. CLI overrides must appear in the resolved config and fingerprint.

## 4. Benchmarks and shared teachers

### 4.1 Required benchmark registry

| ID | Teacher and data | Main replacement region |
|---|---|---|
| `dnf8_nir_style_v1` | Eight bits scaled by 1.5; fixed three-clause DNF below; new or verified imported `8→8→8→2` ReLU teacher. | First two affine maps plus first ReLU: `8→8→8`; remaining ReLU and final `8→2` map are unchanged suffix. Also support D1 whole-teacher mode separately. |
| `digits8x8_mlp_v1` | `sklearn.datasets.load_digits`; 64 inputs scaled by fixed `/16`; proposed new `64→96→32→10` ReLU teacher. | First two affine maps plus first ReLU: `64→96→32`; remaining ReLU and classifier are suffix. |
| `tiny_transformer_lookup_gelu_v1` | Proposed causal lookup task; one pre-norm attention block, d_model=32, 4 heads, d_ff=128, context=12, vocab=32; GELU MLP. | Actual post-attention, normalized-input `32→128→32` MLP update, before residual addition. |
| `tiny_transformer_lookup_swiglu_v1` | Same task and dimensions; separate frozen teacher with SiLU gate, up branch, product, and down projection. | Same MLP boundary; capture both branches and post-product hidden state. |
| `legacy_v2_canonical` | Optional verified import of existing approved teacher and locked data. | Explicit canonical `20→256→9` region/export; separate from original `12→256→12` outputs. |

Additional optional configs: CNF and parity/multiplexer controls, wider DNF `8→32→16→2`, Nir-style tanh digits imports, and a pinned pretrained transformer adapter. They are extensions, not extra default pilot runs. Do not call digits8x8 MNIST. Do not silently replace an unavailable historical checkpoint with a freshly trained teacher of similar shape.

### 4.2 DNF definition and finite-domain distinction

Use the attachment's variable convention, documented explicitly:

```text
(x7 AND x2) OR (x5 AND x6) OR (x1 AND x4)
The attachment uses x0,...,x7: xi corresponds to zero-based column i.
Clause column IDs: [[7,2],[5,6],[1,4]]; unused inputs: x0 and x3.
```

Add a parity fixture against `dnf_y` over the full cube. Store human names and zero-based column IDs explicitly.

Enumerate all 256 assignments. For the new pilot, create a deterministic stratified **128 FIT / 64 SELECT / 64 TEST** partition for dictionary/program fitting. Labels may stratify the split but must not enter unsupervised representation/program discovery. Save exact keys.

Teacher training may reproduce the original full-cube protocol, with full-domain training/early-stop exposure explicitly recorded. This does not invalidate a held-out student-input evaluation, but it is not teacher generalization to unseen Boolean assignments. Report three separate quantities: teacher-vs-task accuracy, surrogate-vs-teacher agreement, and surrogate-vs-task accuracy. Never require 100% teacher accuracy implicitly.

After locking all choices, an additional 256-input exhaustive audit may establish decision agreement on that finite cube. Label it separately from held-out evaluation and from floating-point vector equality. Do not use exhaustive TEST-inclusive scores to choose a fallback or retry.

### 4.3 Digits separation

Group exact duplicate images by their raw pixel hash, then make an approximately stratified 60/20/20 split of groups with a recorded split seed. Report actual sizes and class counts if grouping changes exact proportions. Preserve both group IDs and original row IDs. Train the teacher only on FIT, use SELECT for checkpoint selection, and never select it with TEST scores. Main surrogate training also uses FIT and SELECT, with the distinction recorded.

Use fixed `/16` scaling in the new benchmark to avoid hidden preprocessing fits. If adapting an older StandardScaler-based model, import its saved FIT statistics and retain that variant's ID. Keep augmented versions of an image in its source split. Shift/contrast OOD tests are separate from clean TEST; do not assume arbitrary transforms preserve labels. Semantic alignment here is a proxy or annotation, not known causal feature truth.

### 4.4 True transformer pilot task

Use a fully specified generated indexed-value lookup task, avoiding downloads for the first pilot:

- Query indices are token IDs 0–7; values 8–23; BOS=24, SEP=25, QUERY=26; IDs 27–31 reserved.
- Sample eight values independently and a query index q uniformly from 0–7. Form the 12-token sequence `[BOS,v0,v1,v2,v3,v4,v5,v6,v7,SEP,QUERY,q]`.
- Predict v_q from the final query-bearing token q. Use cross-entropy at that position; report query accuracy and query NLL. This is not natural-language perplexity. Placing q at the prediction position makes indexed lookup a direct attention task; arbitrary key/value associative lookup can be a later two-block benchmark.
- Use learned token/position embeddings, real causal multi-head attention, pre-norm residual connections, final normalization, and a vocabulary head. Dropout defaults to zero in the controlled pilot.
- Generate and deduplicate 12,000 FIT, 2,000 SELECT and 2,000 TEST sequences using separate seed streams. All token activations from one sequence stay in its split. Cap paired-cache token rows per split in the config and record the sampling policy.
- The sequence key is the full token sequence, not a row number. Deduplicate across all splits using one shared seen-key registry. Store generator version/config, exact split manifests and hashes. An optional query/composition OOD bank must have its own frozen definition.

This is a newly proposed task, not a claimed reproduction of Nir's unavailable transformer scripts. Its purpose is to exercise real attention, normalization, residuals, gating and token-batched MLP replacement. Report teacher quality even if it learns imperfectly; do not silently select only successful teachers. Include a FIT-fitted value-frequency baseline and a context-removed/query-only evaluation. Predeclare SELECT query accuracy of 80% as an engineering usefulness flag for this pilot, not a statistical guarantee: below it, retain the teacher and results but label them structural-framework evidence, not compression of a demonstrated competent task solution. Do not rescue a weak teacher by inspecting TEST or extending its budget.

### 4.5 Legacy adapter

The existing historical checkpoint is documented as `12→256→12`, teacher seed 3105, SHA256:

```text
47a61c86e48e58f09bd1d2da167a5a3a904e8fdb5a39c171bf542b6994d49c70
```

The canonical export folds input embedding `P_legacy` and output projection `Q_legacy`:

```text
W_up_canonical = W_up_legacy @ P_legacy
W_down_canonical = Q_legacy.T @ W_down_legacy
b_down_canonical = Q_legacy.T @ b_down_legacy
```

Verify actual shapes, biases, checkpoint hash, input-key manifests, and hidden/projected-output equality. The export preserves the nine projected semantic scores, not all twelve original output coordinates. Missing assets block this adapter only. Never open historical protected-final activations or labels merely to populate a new report; honor recorded exclusions and prior-exposure labels.

## 5. D1 — features that yield simple decision trees

### 5.1 Main executable method

For a declared target region, fit:

```text
M_hat(u) = T(E(u))
```

Use a multi-output CART regression tree for the common full-vector target. Fit on detached teacher vectors, not ideal task labels. Implement a separate classification-tree mode for teacher decisions; its endpoint and metrics must be visibly different.

Initial feature sources:

1. Raw/native region input, with identity extraction.
2. An input SAE trained on FIT region inputs.
3. An input-to-region-output transcoder encoder trained only on FIT teacher targets.

PCA, the D2-learned dictionary, and native hidden activations are useful subsequent controls. Native-hidden features are privileged/expensive unless the upstream computation is actually replaced. Charge their full dependency cost.

For the first pilot use tree depth budgets `[2,4,8]`, fixed `min_samples_leaf=4` (use 1 only for tiny correctness fixtures), and deterministic random states. Save every candidate; SELECT chooses operating points, not TEST. Add pruning or learned tree-aware feature objectives later behind explicit config IDs. The first implementation must answer how feature choice changes tree complexity; it need not invent an end-to-end differentiable tree learner.

### 5.2 Export and measurements

Export feature IDs, thresholds, child indices, leaf output vectors, node/leaf counts, and feature preprocessing. A reference interpreter must reproduce sklearn predictions including threshold equality semantics and dtype conversion. Report any float32 boundary differences; do not silently evaluate one tree and time another.

Measure full-vector fidelity, task agreement, maximum depth, number of nodes/leaves, unique features used, distribution of nodes visited, encoder cost, interpreter latency, and complete replacement latency. A small tree after an expensive encoder may be interpretable without being fast.

Whole-teacher D1 is a supported second target mode on DNF/digits. Region-level D1 is equally valid and is the matched comparison for the common MLP-region pilots. These modes must have separate `target_id` values.

## 6. D2 — dictionaries that simplify native affine computation

### 6.1 Core invariant

For a native affine operator `a = W u + b` and dictionary `u_hat = P E(u) + v`:

```text
C_native = W @ P
beta_native = b + W @ v
a_hat = C_native @ E(u) + beta_native
```

The exact identity is `W @ u_hat + b == a_hat` up to numerical precision. Equality to `W @ u + b` additionally requires adequate reconstruction or task-relevant fidelity. Never claim the representation approximation itself is an exact factorization of the teacher.

Retain the original activation and suffix. For a first-affine replacement, execute `activation(a_hat)` and the true unchanged downstream operations. Support arbitrary named affine sites through adapters. Evaluate one-at-a-time substitutions before simultaneous layer substitutions.

A baseline learning `W ≈ C @ D` with an independently fitted linear analysis map is a different method family. Likewise a free fitted readout `C_free` is not `C_native`. Label them explicitly if implemented.

### 6.2 Required baseline ladder

1. Original dense native operator/region.
2. Ordinary reconstruction SAE with induced dense C.
3. Dense output-aware SAE with induced C, trained with reconstruction plus native preactivation/region fidelity.
4. Pruned frozen-C control with the same retained coefficient budget; mark `is_induced_readout=false` after independent pruning.
5. Exact constrained native-C dictionary with matched dense-refit training budget.

Add a random-mask control and soft `L1(C_native)` variant after the minimal ladder works. Random/pruned methods are valid controls, not substitutes for the exact method.

A representative differentiable objective is:

```text
L = L_reconstruction + alpha * L_native_preactivation
    + beta * L_region_output + lambda_z * R_activation
    + lambda_C * mean(abs(W @ P))
```

Use the common reductions, fixed teacher weights and decoder norm convention. Record all coefficients. The L1 variant encourages small coefficients; it does not by itself create exact structural zeros. A deployment threshold or quantization rule is a separate, SELECT-locked approximation.

### 6.3 Exact-zero implementation

Port the principle in `run_c_sparsity_trial`, not its hard-coded three-layer NumPy tail. Use Torch autograd for generic region fidelity and a tested small linear-algebra helper for constraints.

For atom j and rows S_j required to be zero, constrain:

```text
W[S_j, :] @ P[:, j] = 0
P[:, j] lies in nullspace(W[S_j, :])
```

Parameterize/project the decoder into that nullspace and normalize nonzero atoms. Compute rank with a saved scale-aware tolerance; audit residuals against that tolerance. Verify both the mathematical induced map and the executed masked map if tiny floating-point residuals are set to literal zero for storage/execution.

Select masks on FIT/SELECT only. The minimal search may greedily propose the smallest normalized induced coefficients with deterministic ties and feasibility checks, then refit. Label this as a new simple search; do not claim it implements Nir's Gauss–Newton ranking unless it actually does. Preserve an optional later port of that ranking.

For each target density, branch from the same frozen output-aware dense warm checkpoint. Its matched dense-refit control branches from that same checkpoint and receives the same realized extra updates/minibatch sequence. Different requested densities do not inherit fitted weights from each other in the pilot. The frozen-pruning control uses the warm checkpoint and no refit. Store requested and achieved density. If the constraint eliminates an atom's entire nullspace, reject that mask proposal; if the requested budget cannot be reached, record `infeasible_geometry` and the feasible frontier. Do not create zero decoder atoms or silently relax an exact-zero claim.

For generic full-spark tall W with shape `m×d`, a nonzero atom can be orthogonal to at most `d-1` rows, so its C column has at least `m-d+1` nonzeros. This is a conditional geometry diagnostic, not an assertion about every trained W. Check actual ranks. For example, 128×32 expansion may permit no more than 31 exact zeros per atom; a 75%-density target may already be infeasible.

For SwiGLU, the same input decoder P induces both `C_gate = W_gate P` and `C_up = W_up P`. Stack the constrained rows of both matrices when computing nullspaces. Requested up-site density applies to the vertically stacked gate/up C matrix; also save both branch densities. Keep SiLU, multiplication and W_down explicit. Never treat the whole gated block as a single affine map.

### 6.4 Generalization and cost

Implement both up-projection and down-projection site selection, with one-at-a-time pilots. In the down case the SAE consumes actual post-activation/post-product h; upstream native work remains in the cost. A simultaneous multi-site mode is an extension with rollout tests, not a sum of isolated local gains.

Save `C_native`, `C_executed`, masks, biases, retained weights, residual norms, rank/nullspace diagnostics, reconstruction fidelity and region fidelity. Count encoder operations and TopK before claiming savings. Include an inverse/teacher-coordinate control demonstrating that sparse C can move work into E.

## 7. D3 — programs between feature activations

### 7.1 Primary hidden-interface formulation

For the selected two-affine region, obtain paired native samples `(u,h,y)` from the same teacher pass. Fit two dictionaries using FIT only:

```text
z_in  = E_in(u)       u_hat = P_in z_in + v_in
z_h   = E_h(h)        h_hat = P_h z_h + v_h
```

Freeze the dictionaries in the first implementation. Fit a restricted program:

```text
z_h_hat = G(z_in)
y_hat   = C_out z_h_hat + beta_out
C_out   = W_down @ P_h
beta_out= b_down + W_down @ v_h
```

**Training targets are `E_h(h)` on actual teacher hidden states.** Using `E_h(activation(W_up(P_in z_in + v_in)+b_up))` as the target changes the problem to a reconstructed-input teacher; that is a separate diagnostic/ablation.

Inference executes only `E_in → G → C_out`. It must not call the original teacher region, obtain its hidden answers, run E_h on true h, read teacher-derived gate masks, or read cached test activations. Explicit serialized program nodes derived from native weights are allowed and fully charged; the native-guided bank below depends on them. Test isolation by making the original teacher region and target encoder raise an exception during compiled inference, while the exported program remains usable.

The output dictionary defines feature identities and their readout; its encoder is needed to produce training/evaluation targets, not in deployment. This is the concrete meaning of obtaining input/output features from two SAEs.

### 7.2 Alternative output interface

Also support an explicit `output_interface=region_output`:

```text
z_y = E_y(y)
z_y_hat = G(E_in(u))
y_hat = P_y z_y_hat + v_y
```

It reconstructs different target features and does not use `W_down P_h`. Keep these variants separate. Implement hidden-interface first; add the output-interface adapter once serialization and metrics work. Never describe both with an ambiguous `D2 C1 D1` expression without specifying nonlinear gates and which matrices are encoders/decoders.

### 7.3 Minimal learnable G and program language

Deliver these real baselines:

1. Linear bridge: `G(z)=target_gate(A z+a)`.
2. A restricted bridge using a shared bank of native-C-guided nonlinear units and a fitted output combiner.
3. A dense small neural bridge as a capacity diagnostic, clearly separated from a simple-program claim.
4. An all-native-bank composed-path control and an exact native program on identity/signed-identity features as compiler controls, not learned discovery.

For the main nonlinear family use:

```text
q(z) = A z + B Psi(z) + a
G(z) = target_gate(q(z))
```

Construct candidates from the input dictionary and actual native weights. For ReLU/GELU, `Psi_r(z) = activation((W_up P_in)[r,:] z + (b_up + W_up v_in)[r])`. For SwiGLU, one candidate is the grouped product of the corresponding SiLU gate and up affine argument, induced by that same P_in. Both affine reads and the multiplication belong to its cost.

A bounded implementable learner greedily adds a shared candidate using FIT residual reduction, refits affine output coefficients with ridge regression on FIT, and selects from the declared candidate budgets on SELECT. Fit to the target encoder's actual pre-gate scores on native h when using linear solves; then apply the true target gate and evaluate pre-gate, code and decoded-output errors separately. The feature-code target remains `E_h(h)`, not a code from reconstructed-input teacher states. A differentiable refit on code/output loss is an explicitly budgeted option, not an invisible extra fit.

Use cached candidate activations and vectorized residual scoring rather than launching a fresh neural fit per candidate. In the pilot allow at most 64 additions and 8,192 candidate-score evaluations per region/seed, with at most one ridge refit per addition. Record the ridge regularization and solver. All candidate evaluations, solves and optional gradient updates count toward the declared resource limits.

Pilot bank budgets are `sorted(unique([min(16,max(1,h_dim//2)), min(64,h_dim)]))`. Thus the tiny DNF gets useful budgets 4 and 8, rather than duplicate oversized budgets. Start with dense parent reads for selected candidates and account for them honestly. Parent restriction and output fan-in masks are optional additional approximations selected on SELECT with their own IDs; their absence must not be described as sparse fan-in. Selected nonlinear-bank size alone is still a valid program complexity axis.

An all-native-bank program with the target encoder's actual weights reproduces `E_h(native_hidden(P_in z + v_in))` up to numerical precision. It equals the original-teacher code only when the input reconstruction is exact. Test both identities in their appropriate controls. Learned output combiners can target the true native codes rather than that reconstruction path.

For differentiable bridge variants, a common loss is feature-code NMSE plus weighted decoded region-output NMSE and explicit complexity penalties/budgets. Report feature and output losses separately: null directions of the decoder can hide feature prediction errors. A generic learned ReLU-hinge bank is a later comparison, not a replacement for the native-guided primary family. Do not use task semantic labels as feature-program targets in the main unsupervised arm.

The exported operation set must distinguish affine maps, ReLU, TopK, GELU, SiLU, multiplication, and output combinations. A ReLU-only approximation to GELU/SwiGLU is labeled approximate. Native smooth/product primitives are retained when the selected program uses them.

Share a unit's execution only when it is literally the same computation. Removing near-duplicate units is an approximation selected on SELECT and tested for fidelity. Charge all remaining reads, gates, products, routing and readout. An attribution graph produced after executing the original teacher is not this replacement program.

### 7.4 Required error diagnostics

Report at least:

- Input SAE reconstruction on natural u.
- Output SAE reconstruction and its induced native output error.
- Teacher-code prediction error `G(E_in(u))` versus `E_h(h)`.
- Final decoded output error and task effect.
- Original teacher on reconstructed inputs as a separate input-information diagnostic.
- Dense-bridge comparison and exact compiler control.

The output error decomposition is:

```text
y_hat - y = C_out * (z_h_hat - z_h) - W_down * r_h
r_h = h - (P_h z_h + v_h)
```

Retain the vector residual and cross term when decomposing squared error. Do not add scalar NMSE components as if orthogonal. Failure of one dense bridge is not proof that the input code has irretrievably lost information.

## 8. Transformer-specific design requirements

The region input is the actual normalized tensor entering the MLP, not a guessed raw residual state. The output is the MLP update before residual addition. Keep layer normalization/RMSNorm, attention, residual addition and the remaining network unchanged unless a separately named experiment replaces them.

The adapter must handle `[batch, sequence, hidden]` shapes, token masks, arbitrary evaluation batches and selected token positions. Flatten/unflatten only inside a documented operation. Restore all hooks after evaluation, including exceptions; the original teacher must still produce its baseline output afterward.

Required obstacles and responses:

| Obstacle | Implementation response |
|---|---|
| Continuous high-dimensional outputs make constant-leaf trees costly | Use multi-output regression and budget curves; retain negative results; optional affine leaves are a later variant. |
| Tall up-projections obstruct exact native zeros | Rank/feasibility diagnostics; separate soft approximate sparsity from exact sparsity; include down-projection pilots. |
| GELU is smooth, SwiGLU includes multiplication | Keep native operations explicit for D2; expose correct primitives/approximation labels in D3. |
| Encoder work can dominate savings | Time the complete replacement and report a component breakdown. |
| Good local error may harm the full transformer | Swap the region into the frozen model; evaluate query NLL/accuracy and output distributions, then rollout for multiple sites. |
| Token caches can leak contexts across splits | Split by original sequence/document before tokenization/capture. |
| Approximation changes later activation distributions | Preserve local native-input results separately from composed rollout; no hidden recalibration on TEST. |
| Tiny synthetic results do not imply pretrained LLM behavior | Use explicit dataset/model IDs; provide a pinned-model adapter extension, not a generalization claim. |

Full-model timing is mandatory for any full-model speedup claim. An isolated MLP result may be reported honestly as local. Prefill and cached decode are separate workloads; the tiny lookup task need not implement KV caching for its pilot, and must not label a one-token isolated MLP timing as cached full-model decode.

## 9. Editability and interpretability evaluation

### 9.1 Distinguish three experiments

1. **Activation intervention:** change z for a particular input. Tests the representation's response to intervention.
2. **Program edit:** change stored tree/C/G parameters and apply the modified surrogate to many inputs. Tests persistent behavioral editing.
3. **Ablation sensitivity:** measure the effect of deleting a coefficient/unit. Does not establish that a desired edit succeeds.

Store these as different `experiment_kind` values. Do not call a causal ablation score an editability metric.

For a representation intervention at a native state u, compare both decoded and residual-preserving execution where meaningful:

```text
u_edited = u + P @ (I(E(u)) - E(u))
```

This preserves the original reconstruction residual. Record whether the baseline is native u or reconstructed u_hat; the two answer different questions. Off-manifold interventions are distinct from natural-input fidelity.

### 9.2 Initial semantic edit benchmark

Use held-out DNF clause-deletion requests. Removing one clause changes inputs where it is the sole satisfied clause and should preserve the others. Define target and preservation sets from the known synthetic rule, with sets fixed before patch search.

Search bounded patches only on FIT/SELECT edit examples, then freeze the patch and evaluate on TEST. Oracle task labels are allowed here as desired edit supervision, not as hidden supervision for the original unsupervised feature learner. Report original surrogate errors, edited task success, and collateral effects; do not count pre-existing errors as editing gains.

Allowed patch families:

- D1: leaf value changes or bounded rule/threshold changes.
- D2: explicit stored-C coefficient/column patches, or decoder edits with C recomputed; distinguish these. A free C patch generally breaks `C=WP` and must be labeled as an edited surrogate, not an unchanged native factorization.
- D3: bounded edge/term/constant changes in the exported program.

Use patch budgets `[0,1,2,4]` with the edit unit declared for each family. Report altered parameters, altered nodes/edges, and encoded patch bytes. Do not equate one tree node with one signed SAE-axis edit or one matrix coefficient.

For v1 use one finite patch family per direction: existing leaf-output scalars for D1, stored C coefficients for D2, and existing output-combiner coefficients for D3. Rank permitted scalar locations once using FIT edit-loss gradients; freeze that ordering, use its top-B locations, and optimize only those B scalars for at most 100 updates per request/budget. Use a fixed recorded optimizer/loss and SELECT checkpoint selection. Every budget starts from the same unedited artifact, not a previously edited program. Budget0 is a no-op. The corresponding random control uses a deterministic size-matched random location set with the same update budget. More expressive branch/threshold/decoder edits are extensions. Evaluate desired class behavior after the unchanged suffix, since the DNF region output is the second preactivation rather than the final class logits. This heuristic is an editability measurement under a declared search procedure, not proof of the best possible edit.

For each request and budget, report target success, collateral prediction-change/error on preservation inputs, patch size, search/training cost, and unsupported/infeasible requests. Show success-versus-collateral and success-versus-budget curves. The no-op and random size-matched patch are controls. Failed requests remain in denominators.

A possible later training objective is the expected minimum edit loss under a patch budget:

```text
L_edit(theta) = E_request [ min_delta_in_budget
    L_target(f_(theta+delta)) + gamma * L_preserve(f_(theta+delta), f_theta) ]
```

This is a proposed bilevel extension, not a mandatory first implementation or a universal proxy. The first framework measures editability directly instead of inventing a sparsity term that supposedly guarantees it.

For digits/transformers without a validated semantic edit protocol, report editability as `not_evaluated` with a reason. Structural sensitivity and input-transformation tests may still be reported under their correct names.

### 9.3 Interpretation

On Boolean tasks, match learned features to known clauses/operators using FIT or a designated development bank; freeze assignment, sign, threshold and explanatory templates before TEST. Report support, activation precision/recall, alignment and context dependence, with random/identity controls. Put oracle-feature baselines in a separate category.

On digits, show selected activation examples and decoder directions with exact selection rules; avoid treating pixels or visual motifs as established causal concepts. On transformers, decoder directions and high-activation token contexts are descriptive evidence. Use `not_evaluated` when semantic ground truth is unavailable.

## 10. Cost, timing, and comparison rules

Store five distinct quantities:

1. Structural complexity: active code count, C nonzeros, tree nodes, program parents/hinges.
2. Storage: complete model bytes, encoder/dictionary/program/readout bytes, and optional serialized packet bits.
3. Executed operation estimates: dense/sparse matmul, activation, TopK, comparisons, routing, products and decoding.
4. Measured local replacement latency and peak memory.
5. Measured full-teacher latency/task fidelity after replacement where available.

Complete replacement cost includes feature extraction, required native prefix work, selection, program, readout and unchanged suffix for the stated boundary. A decoded hidden-state baseline cannot omit the teacher computation needed to obtain that state. Amortizing dictionary storage over many tasks is not amortizing per-input encoder time.

CPU is the primary reference backend for sklearn tree fitting and small exact linear algebra. Torch learned fits use CUDA when requested/available inside an allocation. NumPy legacy code does not become CUDA code because a global DEVICE says CUDA. No silent device fallback.

For latency comparisons: same device, dtype, input shape, batch size, thread settings, inference mode and target boundary; warm up; synchronize CUDA around timed work or use CUDA events; report repetitions and median/p10/p90. Exclude one-time compilation from steady-state timing but report compile cost separately. Never compare a CPU tree time with a GPU teacher time as a speedup ratio.

Benchmark batch sizes `[1,32,256]` for local regions where memory permits; for full transformer sequences use explicit batch/context pairs. Unsupported backends get a capability reason, not zero latency. Avoid hard latency pass/fail thresholds in CI.

Dense tensors containing zeros are a dense backend. Report a reference sparse/indexed backend only if it actually skips the zero operations. It may be slower; retain that result. A custom GPU sparse kernel is not required for v1. Compare ordinary and available optimized native baselines, and name compiler settings for both.

## 11. Candidate selection, statistics, and reproducibility

- Separate `teacher_seed`, `data_seed`, `split_seed`, `feature_seed`, `program_seed` and edit-search seed.
- Pair methods within a teacher/split. Use shared feature artifacts only when their full training identity matches; an output-aware D2 dictionary is not the same artifact as a reconstruction-only SAE.
- Select checkpoints and complexity operating points on SELECT. Save all candidates and a `selection_lock.json` before TEST evaluation.
- Report the complete validation frontier and the locked operating points on TEST. Do not choose a new winner, threshold, fallback, interpretation or seed after seeing TEST.
- Record all planned configurations, including numerical failures and infeasible geometry. A mean over successful runs must give its coverage and not hide failed teachers/requests.
- One-seed pilots are integration/scientific exploration, not uncertainty estimates. Later replication should use at least three independently trained teachers per new benchmark and representation seeds nested within teacher seeds. Show raw points; do not treat many SAE seeds on one teacher as independent teacher replications.
- Keep teacher checkpoint hashes unchanged before/after every arm. Imported artifacts must also carry file and normalized state-tensor fingerprints where appropriate; record both rather than assuming serialization bytes alone define numerical equivalence.

## 12. Bounded implementation stages and run matrix

These limits are proposed defaults for the first implementation, not inferred existing authorization for an unlimited research campaign. The accompanying prompt asks Codex to execute this bounded plan without repeatedly asking about routine reversible steps.

### 12.1 Profiles

| Profile | Purpose | Scope |
|---|---|---|
| `smoke` | Correctness and integration | Tiny synthetic fixtures; no accuracy claims; all three directions and GELU/SwiGLU adapters; seconds/minutes per case. |
| `pilot` | End-to-end measured proof of framework | One teacher seed and one feature/program seed per DNF, digits, GELU transformer, then SwiGLU transformer; sequential gates; budgets below. |
| `replication` | Later research evidence | Explicit frozen config with 3+ teacher seeds, selected variants and larger data; generate plan but do not automatically submit in v1. |

Initial pilot defaults: teacher seed 43, split seed 1043, feature seed 2043, program seed 3043. These are new reproducibility choices, not claims that all historical tasks used these seeds.

Per teacher: at most 125 epochs for DNF, 150 epochs for digits, 1,500 optimizer steps for the tiny transformer; checkpoint selection on the declared teacher development data. Log actual updates and quality. Use explicit optimizer/batch/LR settings frozen in YAML before execution. Suggested new defaults are Adam lr=0.002 for DNF, 0.001 for digits, AdamW lr=0.001 with zero weight decay for tiny transformer, batch sizes 128/128/128; these can be finalized once before the first pilot, never changed using TEST.

Fit one ordinary input SAE and one hidden SAE per region, with width `2 * native_dim`, TopK `max(1,min(16,native_dim//4))`, at most 1,000 updates, batch128, Adam lr0.001. Freeze selected checkpoints. Include identity/signed-identity controls to distinguish a broken program learner from a lossy dictionary. One dense transcoder per region supplies the D1 encoder/baseline. Do not multiply the SAE grid in the first pass.

Per region:

- D1: three feature sources × three depth budgets = nine tree fits; separate full-teacher/class-only modes remain optional.
- D2: ordinary induced C; output-aware dense C; exact-C requested densities `[0.90,0.75]` at the up site with matched dense-refit and frozen-pruning controls. Add one down-site density0.75 pilot after the up-site path passes correctness/algebra/provenance checks, even if up-site sparsity is infeasible or performs poorly. Enumerate the dense warm fit, exact-C, matched-refit and pruned controls for the down site too. Infeasible points terminate normally with diagnostics; no rescue sweep.
- D3: linear bridge, the two native-guided bank budgets defined in §7.3, and one dense-bridge diagnostic on the same fixed dictionaries; native compiler controls are untrained. Deduplicate any coinciding budgets.
- DNF edit evaluation: three clause deletions, budgets `[0,1,2,4]`, on validation-selected representatives only.

Cap each neural candidate at 1,000 total feature/program updates, including any intermediate-mask training/refits. For exact-C, allow at most 300 total constrained updates per requested density, including all interim-mask refits; its paired dense control receives the same realized number. Bound mask proposals by the finite coefficient inventory and save the actual proposal count. Reuse initial states and minibatch ordering for paired refit controls. Track teacher, feature and method fits separately in the resolved plan; do not hide extra refits in a generic run count. All widths, loss coefficients, search caps, solver settings and encoder penalties must be explicit in resolved YAML before the first learned fit.

Default total pilot limits: **7,200 GPU-seconds and 14,400 CPU worker-seconds**, across task-owned jobs; one GPU at a time, no distributed training. GPU-seconds mean allocated GPUs times elapsed allocation seconds, excluding queue waiting. CPU worker-seconds mean concurrent task-owned CPU fitting/testing workers times elapsed worker seconds, including CPU work inside GPU jobs when separately launched. Count failed attempts, restarts, edits and reporting work; persist cumulative usage so a resume cannot reset it. Scheduler allocation/CPU-core accounting may be reported additionally. Each job has an explicit wall-time limit compatible with the account/partition. Reserve the final 5% of each total budget for checkpointing and reports; stop new fits before that reserve. Reaching the limit yields an `incomplete` run with partial artifacts; do not extend it silently. These limits may be changed by the researcher before launch in the frozen config.

### 12.2 Stage gates

**A — foundation:** audit checkout/assets; archive old docs; implement config/artifact/teacher/cache interfaces, CLI plan/doctor, toy fixtures and provenance tests. No learned result is needed to pass.

**B — DNF vertical slice:** implement all three methods, compiler controls, shared evaluation, DNF edit benchmark, figures and report. Run one bounded DNF pilot. Pass when execution/provenance is correct and results are complete; improvement over the teacher is not required.

**C — digits:** add the real data adapter, continuous target losses and common target-region comparison. Run the bounded digits pilot with the same interfaces and plots.

**D — transformer:** test native hook parity, residuals, normalization, causal masks, GELU/SwiGLU and no-teacher execution; run GELU, then SwiGLU within remaining budget. Report both local and full-model effects. A blocked device/asset or exhausted budget is explicit, not a fabricated passing pilot.

**E — handoff:** regenerate reports from saved metrics, inspect figures, verify links/metadata, summarize negative and positive results, run relevant regressions, commit/push according to AGENTS, and publish exact paths. Leave a launchable replication config and estimated plan, not an unbounded submitted sweep.

## 13. Test requirements

Tests must target scientific/integration risks. Do not assert that a new method must achieve a hoped-for accuracy or speedup. Tiny fixtures should be deterministic and fast; learned pilots belong outside ordinary unit tests.

| Test group | Required assertions |
|---|---|
| Packaging/CLI | Wheel/editable install discovers subpackages; CLI works outside checkout; help/plan never train; unknown args fail. |
| Data separation | Deterministic keys; FIT/SELECT/TEST disjoint at input/group level; transformations/tokens retain group split; FIT-only normalization; sample IDs survive caching. |
| Teacher identity | One shared checkpoint per comparison; parameters frozen/eval; gradients absent; hashes unchanged; mismatched cache rejected; optional legacy export parity. |
| Affine/dictionary algebra | Orientations, distinct encoder center/decoder bias, `C=WP`, `beta=b+Wv`, normalization export, residual decomposition, signed-identity round trip. |
| TopK | k=0 if allowed, k=width, dead scores, positive ties, deterministic device/export semantics; zero-readout competitors cannot be dropped unsafely. |
| D1 | Multi-output regression/classification labels distinct; depth/leaf budgets; sklearn/export parity including exact threshold boundaries and serialization. |
| D2 | Feasible nullspace zeros, rank-deficient/full-rank/infeasible cases, nonzero atom normalization, matched refit budget, approximate map labels, stacked SwiGLU constraints. |
| D3 | Paired native targets; frozen dictionaries; feature/output error accounting; identity exact program; decoded parity; actual inference cannot call replaced teacher or target encoder. |
| Transformer | Hook/no-op replacement parity; pre-norm boundary; residual exactly once; causal mask; batch/token shape restore; GELU/SiLU/product paths; hooks restored after exceptions. |
| Editing | Budget0=no-op; immutable original artifact; target/preservation sets; patch serialization; program edit distinct from activation edit; C invariant status updated honestly. |
| Execution | No-overwrite directories; atomic checkpoint; exact resume with RNG/sampler; changed hash/config rejected; preemption/budget status; unrelated run untouched. |
| Reporting | Recompute metrics/frontiers from saved rows; include failures and N/A; constant-target handling; missing optional backends; relative artifact links; no hard-coded result claims. |

Use FP64 toy algebra tolerances and separately justified FP32/CUDA tolerances; record maximum residuals. Tests should not demand bitwise equality across fundamentally different floating-point kernels. Require a specific deterministic reference when asserting exact resume or TopK tie semantics.

Run the existing `tests/` suite and the new suite in a CPU allocation using the current repository command. Preserve optional CUDA markers. Existing experiment-specific tests outside `tests/` are not automatically included by the current pytest config; inspect and run the relevant available synthetic subsets without opening historical datasets. Record known asset-dependent skips instead of weakening old tests.

## 14. Required figures and tables

Every scientific figure is generated from saved metrics with a linked source CSV. Export matching legible PNG at 300 dpi and vector PDF where possible. Use consistent method names and units. Show individual seed points when available. A missing capability should produce a status table or explicit N/A, never a made-up line.

| Figure ID | Plot and scientific purpose |
|---|---|
| `common/fidelity_vs_latency` | Same-target teacher NMSE/agreement versus measured complete replacement latency; separate devices and batch sizes. |
| `common/cost_breakdown` | Encoder, gate/routing, program/readout, retained native work; show estimated work separately from measured timing. |
| `common/local_vs_system_fidelity` | Local region error versus downstream task/NLL change, especially transformer replacements. |
| `d1/fidelity_vs_tree_size` | Error versus nodes/leaves with a curve per feature source and declared depth budgets. |
| `d1/encoder_cost_vs_total_cost` | Whether simpler trees actually compensate for extraction work. |
| `d1/example_tree` | Small validation-selected readable tree/subtree, named features and leaf targets; disclose truncation. |
| `d2/fidelity_vs_c_density` | Native density and fidelity, exact/approximate/pruned controls distinguished; mark infeasible requested densities. |
| `d2/structural_vs_executed_cost` | C nonzeros versus real operations/time, including encoder and dense/sparse backend labels. |
| `d2/c_and_mask_example` | Small selected signed C/mask panel with atom IDs and feasible-zero diagnostics, not an unreadable full atlas. |
| `d3/fidelity_vs_program_size` | Code error and final decoded error in separate panels/files versus parents/hinges/edges. |
| `d3/error_accounting` | Input reconstruction, output-code reconstruction, bridge prediction and final error, with cross-term-aware interpretation. |
| `d3/example_program` | Small exported executable subgraph, real gates and readout weights, declared selection/truncation. |
| `editing/success_vs_collateral` | DNF desired-edit success against collateral change, patch budgets and units explicit. |
| `editing/success_vs_budget` | Success, coverage and failures as the allowed patch budget increases. |

Report no more than a small set of main figures per benchmark summary; link diagnostics below. Generate program diagrams with Graphviz if available or a readable tabular fallback. Do not make figure generation depend on a heavy optional renderer.

Common tables: all-run status/coverage, teacher quality, fidelity, structural complexity, actual timing, semantic support, edit outcomes, and ablations. Do not pool incompatible targets/devices into one Pareto frontier. A tiny dictionary or sparse graph is a hypothesis worth measuring, not automatic evidence of interpretability.

## 15. Artifact and result schema

Use current environment variables from `setup.sh`: `MLP_DATASETS`, `MLP_MODEL_WEIGHTS`, `MLP_CHECKPOINTS`, `MLP_RUNS`, and `MLP_LOGS`. Preserve the repository's `results` symlink convention and avoid placing large tensors in its browsable tree.

Raw run example:

```text
$MLP_RUNS/framework/<run-id>/
  config.yaml, resolved_plan.json, metadata.json
  source_manifest.json, environment.json, commands.jsonl
  data_lock.json, teacher_lock.json, cache_manifest.json
  selection_lock.json
  teachers/       # links/references to immutable registered checkpoints
  features/       # actual feature artifacts and training logs
  methods/        # candidate checkpoints, exported programs, diagnostics
  metrics/        # machine-readable raw and aggregate results
  timing/         # repetitions, settings, compile cost, raw measurements
  edits/          # requests, patches, locks, per-request outcomes
  logs/
```

Published bundle:

```text
results/framework/<experiment>/<UTC-timestamp-UUID>/
  config.yaml, metadata.json, SUMMARY.md
  metrics.csv, run_index.csv
  figures/        # PNG, PDF, plot-source CSVs
  tables/
  logs/           # persistent log links
```

`SUMMARY.md` explains the research question, shared teacher/targets, actual methods, findings and limits; embeds main PNGs and links PDFs. Include paths to large raw artifacts without copying them into Git or the browsable tree. Record the source commit and validation time.

Required metadata fields include schema version, run/comparison/target IDs, dataset/split/checkpoint/feature hashes, all seeds, actual dtype/device/GPU, package versions, Slurm job IDs/partition/states/exit codes, source snapshot, completed/failed candidate counts, budgets used, start/completion UTC timestamps, and summary validation time.

Keep operational status (`planned`, `running`, `failed`, `incomplete`, `completed`) separate from scientific outcome (`valid`, `infeasible_geometry`, `fidelity_constraint_not_met`, `unsupported_backend`, `not_evaluated`). A correctly reported negative result may be operationally completed.

Use tidy metric rows with at least: run_id, comparison_id, target_id, dataset_id, teacher_hash, method_id, variant_id, feature_id, split, teacher_seed, feature_seed, program_seed, budget, metric, value, unit, n, status, reason. Use null plus a reason for undefined values; JSON must not contain NaN/Infinity. Timing rows additionally include batch/context/thread/compiler settings.

Reserve unique directories before execution and stop on collisions. Atomic writes and lock/index serialization prevent concurrent writers. Update `results/INDEX.md` and `results/latest` only through the existing validated-publication convention. Never mark a Slurm job complete merely because submission succeeded.

## 16. Operational workflow on MIT ORCD

Read the current `AGENTS.md` and `setup.sh` before executing. Login nodes are for editing, submitting and monitoring; run CPU tests in a CPU allocation and CUDA training in a GPU allocation. Slurm supersedes historical tmux instructions. Reuse the approved environment; do not run `conda init`, replace shell startup files, or install competing CUDA toolkit modules without a concrete requirement.

Check account/partition access and requested limits, use `sbatch --test-only`, then submit the frozen task-owned config. Prefer the currently authorized regular GPU partition according to AGENTS. Do not move long work to a preemptable partition contrary to its instructions. Reuse a suitable active allocation only when it belongs to this task and is verified.

Commit validated implementation and frozen experiment configs before submitting research jobs; record that commit in metadata. Monitor `squeue`/`sacct` and actual artifacts, retain job IDs and exit codes, and resume task-owned preempted work under the same scientific config within budget. Do not interfere with unrelated jobs.

If compute or a required capability is unavailable, finish all feasible implementation, plans and synthetic validation, preserve the blocked status, and report the concrete obstacle. Do not invent completed training or substitute unapproved historical assets. The optional legacy adapter must not block the new DNF/digits/transformer work.

## 17. Definition of done

The framework is ready for research when:

1. One command plans a matched comparison and one run command executes it with a shared immutable teacher/cache.
2. Each direction has a real fitting path, exported inference path, meaningful tests and generated figures.
3. DNF and digits bounded pilots have actual saved metrics; transformer adapters pass structural tests and their pilot status is supported by real execution records.
4. All intended pilots are completed within budget, or remaining cases are explicitly `incomplete`/blocked with exact reasons and resume commands. An incomplete pilot is not a completed scientific claim.
5. Whole-vector fidelity, task fidelity, structural simplicity, execution cost, semantic interpretation and editability are separately reported.
6. The same exported model is evaluated, serialized, edited and timed; no hidden teacher work occurs inside a claimed replacement.
7. Current reports regenerate from artifacts, all main figures are inspected, and relevant existing tests still pass.
8. Changes are reviewed, validated, committed and pushed to the intended branch under the existing Git policy; no datasets/checkpoints/results are committed.

The implementation summary must state what was reused, what was newly implemented, tests run, pilot outcomes/status, measured speedups or slowdowns, important limits, report paths, commit hash, push status and final Git status.

## 18. Sources and evidence boundaries

Repository source links are pinned to the inspected revision; the implementing agent must compare against its current checkout:

- [Existing root SPEC v0.9](https://github.com/rana-shahout/mlp-feature-circuits/blob/8712fe32331caafb9e139ffc43bb204e85ad7ef5/SPEC.md).
- [Operational and results conventions](https://github.com/rana-shahout/mlp-feature-circuits/blob/8712fe32331caafb9e139ffc43bb204e85ad7ef5/AGENTS.md).
- [Existing model definitions](https://github.com/rana-shahout/mlp-feature-circuits/blob/8712fe32331caafb9e139ffc43bb204e85ad7ef5/src/models.py).
- [V1 configuration/runtime assumptions](https://github.com/rana-shahout/mlp-feature-circuits/blob/8712fe32331caafb9e139ffc43bb204e85ad7ef5/src/runtime.py).
- [V2 approved teacher context](https://github.com/rana-shahout/mlp-feature-circuits/blob/8712fe32331caafb9e139ffc43bb204e85ad7ef5/docs/v2_stage2.md).
- Supplied `references/nir/dnf_fi_astra_colab.py`, checksum and function map in §1.2; it is a research reference, not a verified complete framework.
- [scikit-learn decision trees](https://scikit-learn.org/stable/modules/tree.html) and [digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- [PyTorch semi-structured sparsity tutorial](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html), illustrating that acceleration depends on supported representations/kernels; not evidence that arbitrary C masks accelerate this project.

No experimental improvement is asserted by this specification. Its default architectures, lookup task, candidate budgets and stage order are explicit new design choices to be tested.
