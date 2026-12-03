# Implement the shared-teacher, three-direction framework

**Companion specification:** `SPEC.md`, **framework-v1.0.0**, prepared 2026-12-03.  
**Target repository:** `rana-shahout/mlp-feature-circuits`.

You are working inside my existing repository. Implement the framework described in the accompanying new SPEC, validate it, and run its bounded pilots. Continue through tests, actual execution, figures and reports. Do not stop after a plan, directory scaffold, or a collection of commands for me to run.

The goal is a reusable research framework for three directions sharing exactly the same frozen teacher within each benchmark:

1. Decision trees/programs over alternative feature representations.
2. Dictionaries that simplify induced native computation `C = W @ P`.
3. Executable programs between the activation values of two feature dictionaries.

All three need comparable targets, meaningful tests, graphs, timing, provenance and a path from DNF to digits8x8 to real transformer MLPs. Keep the directions distinct while sharing infrastructure. We are not deciding paper organization in this implementation task.

## 1. Read the correct inputs and inspect the actual checkout

Read this new prompt and its matching `SPEC.md` completely. Verify the header says **framework-v1.0.0**. The repository's old root SPEC is a different v0.9 shared-code experiment; do not accidentally execute that old prompt.

Read current `AGENTS.md`, `README.md`, `pyproject.toml`, `setup.sh`, `src/`, `tests/`, relevant `experiments/v2_pairwise_superposition/` adapters, and `scripts/slurm/`. Inspect Git status, current branch, and running task-owned jobs. Preserve unrelated changes and jobs. The handoff was based on commit `8712fe32331caafb9e139ffc43bb204e85ad7ef5`; compare its assumptions with the actual current checkout instead of resetting to that commit.

Before replacing root documents, archive the actual existing `SPEC.md` and `CODEX_PROMPT.md` byte-for-byte under `docs/archive/<actual-source-commit>/`, together with hashes and provenance. Do not overwrite a conflicting archive. If incoming files were already placed at root, recover the displaced tracked versions from the known pre-install commit and verify the archive without discarding working changes. Install the new root documents only after preservation is verified. Add a concise current-versus-historical section in README.

The handoff bundle includes Nir's source at `references/nir/dnf_fi_astra_colab.py`. If supplied separately, locate that attachment, verify its SHA256, and copy it to this reference path:

```text
a7abaa69109478669258d2f958730959c21a54ec8ba7bacdd18b2846a1070b0c
```

Keep it as reference material. Do not import or run the monolith as an experiment entry point: ordinary unrecognized CLI options can fall through to training, and some output paths are destructively reused. Port small pure functions with attribution and tests.

The companion files `sae_bridge_study`, `sae_jsae_study`, `transformer_sae_study`, `transformer_c1_local_study`, and `cd_cost_study` were absent from the inspected inputs. Check whether they now exist; if not, record them as missing historical dependencies and implement the clearly specified new baselines. Do not invent imports, claim historical reproduction, or block all independent work. If Nir's reference file itself is missing remotely, implement from the mathematical spec and mark attachment-parity validation unavailable until the file is provided.

## 2. Preserve the existing project and add a separate framework namespace

Use `src/framework/`, `configs/framework/`, `tests/framework/`, and appropriate new Slurm wrappers. Keep existing V1/V2 APIs and validators intact. The old `src.runtime` config validator and evaluation modules have hard-coded Boolean rule assumptions; they are not the generic framework API.

Update setuptools discovery so `src.framework` subpackages are actually installed. Declare scikit-learn and any genuinely needed additional dependency. Do not perform an unnecessary environment rebuild or dependency upgrade. Test installation and CLI invocation from outside the checkout, so pytest's local path injection cannot hide packaging errors.

Use a small typed implementation with explicit validated configuration and artifacts. Avoid a large plugin/service abstraction. Favor a working end-to-end DNF slice before implementing every optional extension.

Reuse existing model/training/checkpoint code through narrow adapters where correct. Do not import historical experiment runners with hard-coded paths or import-time execution into the new package. Preserve historical provenance checks even where a new adapter must support a different shape.

## 3. Implement the shared contracts first

Implement the SPEC's contracts for datasets, immutable teachers, region adapters, paired activation caches, feature artifacts, method artifacts, exported inference and run records.

The dependency graph must train/import each teacher once, freeze it, capture paired targets once, and reuse those exact artifacts across methods. Verify weights, buffers, split IDs, normalization, target boundary and cache hashes. Never train a teacher inside D1/D2/D3 fitting code.

Separate FIT, SELECT and TEST access in the API. Fit normalization on FIT only. Lock checkpoint/hyperparameter/candidate selection before TEST. Save all attempted candidates and failures. A test result may not choose a fallback, enlarge a model, change a dictionary, or trigger a scientifically different retry.

Implement these new commands with documented arguments:

```bash
python -m src.framework --help
python -m src.framework doctor --config configs/framework/pilot.yaml
python -m src.framework plan --config configs/framework/pilot.yaml
python -m src.framework run --config configs/framework/pilot.yaml --run-id RUN_ID
python -m src.framework resume --run-dir RAW_RUN_DIR
python -m src.framework evaluate --run-dir RAW_RUN_DIR
python -m src.framework report --run-dir RAW_RUN_DIR
```

Help, doctor and plan must be safe, fast, CPU-capable, and must not train, submit jobs or read protected data. Unknown options must fail. The resolved plan must show every teacher/feature/method/edit fit and shared dependency, not just an inaccurate total number of top-level runs.

## 4. Implement real versions of all three methods

### D1: trees over features

Fit multi-output regression trees to actual teacher region outputs. The initial feature sources are raw input, an input SAE and an input-to-output transcoder encoder. Use the three bounded tree-depth choices in SPEC. Export a standalone tree interpreter and verify it matches the fitted estimator, including thresholds, preprocessing and serialization.

Class-only trees and whole-teacher targets are supported distinct modes, not interchangeable with the common continuous-vector region target. Include encoder and any required native prefix in costs. Do not describe expensive native-hidden features as free input features.

### D2: sparse induced native C

Use unambiguous encoder/decoder conventions. For `u_hat = P E(u)+v`, compute `C_native=W P` and `beta_native=b+Wv`. Keep the real nonlinearity and suffix. Support up and down affine sites through the region adapter.

Deliver ordinary SAE, output-aware dense SAE, frozen-C pruning, exact constrained native-C, and matched dense-refit controls. The projected dictionary method must check actual row-rank/nullspace feasibility, normalize nonzero atoms, and verify structural-zero residuals. Never collapse an atom to make C look sparse.

For SwiGLU, use the same input decoder for both gate and up branches, stack their zero constraints, and retain SiLU/product operations. Requested density applies to the stacked gate/up matrix; report each branch as well. Infeasible exact density is a recorded scientific result, not permission to silently convert the method into approximate sparsity.

Branch each requested density and its matched control from the same warm dense checkpoint. Include every interim refit in the cumulative update cap. Distinguish induced, independently pruned, quantized, and freely fitted readouts in artifact metadata.

### D3: feature programs

Fit input and hidden dictionaries on paired native teacher activations, then freeze them. Train G using actual native target codes `E_h(h)`. For a hidden interface, decode through `C_out=W_down P_h` and the correctly folded bias. The alternate region-output interface uses its output decoder directly, not a second W_down.

Implement linear G, a bounded **native-C-guided shared nonlinear bank**, a dense bridge diagnostic, and the compiler controls. The primary nonlinear bank uses the actual ReLU/GELU or paired SwiGLU product primitives derived from the input decoder/native weights. Select shared units and refit output coefficients within the declared FIT/SELECT budgets; apply the target encoder's actual gate/TopK. Preserve separate pre-gate, code and decoded-output errors. Generic learned ReLU hinges are an optional later comparison.

The all-native bank must match the composed reconstructed-input path, while identity/signed-identity controls can match the true native path. Do not confuse those references.

An exported program may contain serialized native-derived coefficients and primitives. It must not call the teacher region, obtain teacher hidden answers, run the target encoder on true hidden states, or read cached test activations during deployment. Add a test that disables those original paths and still executes the exported surrogate.

For TopK, deterministic ties and unused-score competition are part of the computation. Never prune an output-zero competitor without proof or a separately declared change of architecture.

## 5. Add datasets in a staged order

1. **DNF:** reproduce the attachment's zero-based variables `x0…x7`, input scale1.5, clauses `[[7,2],[5,6],[1,4]]`, and `8→8→8→2` ReLU architecture. The common region is the first two affines plus first ReLU; the remaining ReLU and classifier stay as suffix. Save the 128/64/64 student input-key split. Full-cube teacher training and held-out student fitting must have distinct exposure labels.
2. **Digits8x8:** use sklearn's bundled data, fixed `/16` scaling, grouped/stratified source-image splits and the specified new MLP. Do not call it MNIST or silently claim it is Nir's exact tanh setup.
3. **Transformer:** implement the small causal indexed-value lookup task exactly as specified. Use real attention, pre-norm/residual operations, d_model32, four heads, d_ff128, context12. First GELU, then the separately frozen SwiGLU teacher. Capture the actual normalized MLP input and update before residual addition. Compare both local region fidelity and full-model query outputs. Include teacher-quality/context baselines and label a weak teacher as structural-only evidence.
4. **Optional legacy import:** verify the documented checkpoint, canonical export and protected-bank exclusions if assets exist. Missing old assets block this adapter only.

All methods in a benchmark use one checkpoint and one split/cache identity. New benchmark teachers may be trained within this plan; historical approved teachers must not be retrained or substituted.

## 6. Test the scientific invariants and actual deployment

Implement the SPEC test matrix, emphasizing:

- Teacher immutability, cache compatibility and correct cutpoint targets.
- FIT/SELECT/TEST/group isolation and fit-only normalization.
- Encoder/decoder orientation, centering, bias, `C=WP`, reconstruction residuals and exact-mask feasibility.
- TopK ties, dead units, zero-readout competitors and serialization.
- Tree estimator/export parity and native-bank/compiled-program parity.
- Inference isolation from teacher targets and target encoders.
- Transformer masks, norm/residual placement, shapes, GELU/SwiGLU and hook restoration.
- Persistent program edits versus one-example latent interventions.
- No-overwrite/resume with RNG and sampler state; budget counters survive restart.
- Report regeneration, all-run coverage, constant targets and unsupported backend labels.

Run existing tests and new `tests/framework` tests in an appropriate CPU allocation. Run CUDA tests in a GPU allocation. Do not make tests assert the hoped-for research outcome or a fixed wall-clock speedup. Inspect relevant historical synthetic tests outside the default test directory without accessing protected datasets.

Use tiny positive controls to distinguish a coding error from a poor learned representation. An infeasible geometry, inaccurate approximation, slow backend or weak teacher can be a valid reported result; do not alter scientific settings to rescue it after test evaluation.

## 7. Measure cost, interpretation and editability honestly

Keep structural nonzeros/tree size, stored bytes, executed operation estimates, measured local latency and measured full-model latency separate. Include extraction, TopK, routing, program, readout and retained native operations exactly once. Dense matrices with zeros are still a dense backend.

Use matched device/dtype/batch/target/compiler settings, warmup and correct CUDA synchronization. Keep CPU tree timings separate from GPU timings. Save raw repetitions. A slower sparse/reference implementation is a result worth showing. No custom GPU kernel is required for v1, and no speedup may be inferred from C sparsity alone.

Implement the bounded DNF clause-deletion program-edit benchmark. Use the SPEC's fixed scalar-patch family, FIT ranking, at most100 updates per request/budget, same-origin patches and size-matched random control. Evaluate semantic targets after the unchanged suffix on held-out contexts. Record target success, collateral change, patch size and search cost. Save actual parameter diffs and original/edited hashes.

Latent ablation, semantic program editing and per-input donor interventions are separate experiment kinds. Do not label a sensitivity score as semantic editability. For digits/transformers without a validated counterfactual edit oracle, report semantic editing as not evaluated rather than inventing a score.

## 8. Execute the bounded plan yourself

The new scope authorizes implementation, tests, debugging, bounded pilot training/evaluation, report generation and routine Git completion. It supersedes earlier pilot-only scientific prohibitions for this new framework; it does not authorize unrelated experiments, protected-final access or unlimited sweeps.

Use `AGENTS.md`'s current Engaging environment and Slurm policy. Login nodes are for editing/submission/monitoring. CPU tests require a CPU allocation; learned CUDA work requires a GPU allocation. Slurm supersedes historical tmux. Respect existing account/partition rules and unrelated jobs.

Proceed through SPEC stages A–E: foundation, DNF vertical slice, digits, transformer, verified handoff. Freeze actual YAML settings before each pilot, resolve all unspecified defaults once, validate the plan, and commit validated code/config before submitting research jobs. Do not ask me to run commands for you or ask again about routine steps already covered by this plan.

Use the supplied pilot caps unless I change them before launch: one teacher/feature/program seed, finite candidate budgets, 7,200 allocated GPU-seconds, 14,400 CPU worker-seconds, one GPU job at a time, and a 5% shutdown/report reserve. Count failed/resumed attempts and intermediate refits. Persist usage. Do not automatically submit the replication profile.

Check resource access, run `sbatch --test-only`, submit task-owned jobs, retain IDs and monitor queue, accounting and artifacts to completion. A job ID is not a completed result. Resume valid interrupted work within the same budget/config; preserve failed attempts and logs. If the budget ends, finish reports with explicit incomplete status and a verified resume path. Do not silently expand the budget.

If an independently necessary capability or permission is unavailable, finish all feasible work and report the exact blocker. If automatic approval review rejects an action, identify that action and the stated reason; do not evade it by another route. Do not infer that an old migration-only approval or missing historical asset prohibits all new implementation and synthetic validation.

## 9. Generate and inspect reports, then complete Git workflow

Follow the current pool environment variables and `results/INDEX.md`/unique-bundle/latest conventions in AGENTS. Put raw tensors/checkpoints under persistent run storage; do not commit them. Use new run IDs and collision checks. Keep current and historical reports immutable.

Generate the common and per-direction figures listed in SPEC from saved metrics. Every main plot needs matching PNG/PDF and its source data. Inspect figures at reading size, confirm axes/units/legends, check example trees/programs are readable, and verify relative links in SUMMARY. Do not reuse hard-coded success claims or annotations from Nir's legacy plot functions.

Provide all-run statuses, selection locks, teacher quality, local/system fidelity, costs, failures/infeasible points, edit results and limitations. One-seed pilots must not be presented as statistically established improvements.

Run relevant regression tests, review the diff, commit only validated task changes, and push the intended branch under the existing AGENTS Git policy. Use an isolated task branch/worktree if needed to preserve unrelated user changes. Never force-push, commit credentials/data/results, or overwrite remote changes. Verify remote commit presence and report final Git status.

## 10. Final response required from Codex

Return a self-contained implementation summary with:

1. What was reused, what was newly implemented, and any missing source dependencies.
2. The actual public CLI/config names and a short verified usage example.
3. Tests run, results, skips and remaining concrete risks.
4. Every planned pilot's status, teacher quality, candidate coverage and consumed budget.
5. Main findings for each direction, including negative fidelity/efficiency results and editability limits.
6. Exact paths to SUMMARY, figures, metric tables, configs, checkpoints, logs, exported programs and the results index.
7. Commit hash, branch, push verification and final Git status.
8. A small launchable replication plan for later use, without launching it automatically.

If all pilots ran, say so with evidence. If any are blocked/incomplete, distinguish that from implementation and test completion. Never claim research success simply because the code runs.
