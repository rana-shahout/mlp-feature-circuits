# Direction 2 native C constraints and CART

This protocol pairs continued BatchTopK dictionaries from the corrected Direction 1 cohorts against continuations from the same selected state with hard decoder constraints. CART predicts the complete frozen teacher output from the independently gated code of the original input. Absolute value uses the standard signed 64-coordinate input and places K=8 and K=16 in the primary comparisons. K=32 is supplementary. DNF and full MNIST use K=64.

## Affine interfaces and objectives

SAE, output-aware SAE, and joint constrain the input decoder through C_in = W1 Dx and c_in = b1 + W1 dx. The literal-zero export is evaluated by feeding C_in z + c_in through the frozen ReLU and W2. Joint retains its independent output decoder, and its reconstruction preservation score is a separate diagnostic. The two decoder heads share the original combined column normalization when the source recipe uses unit normalization.

TC — output-C constraints uses C_out = W2 Dtc with c_out = b2 + W2 dtc. SVD supplies an orthonormal basis U for the output image, and the coordinate decoder maps to the hidden space via V S⁻¹. Coordinates have the Euclidean norm of the effective output decoder. A full-row-rank W2 makes the constraint equivalent to sparsifying the effective output decoder. Rank-deficient conversion requires the selected head and offset to lie in the image of W2. A failed conversion rejects that parent. TC retains its final-output loss and never reconstructs the input.

Both arms retain the source alpha and beta. The reconstruction, preactivation, and final-output errors are squared errors averaged over rows and coordinates, scaled by separate FIT population variances. The primary protocol sets the preactivation coefficient to zero. The reference stanza gives weights for Nir's three-loss objective and his historical 4,000-step warm and refit budgets. Its joint encoder/decoder adaptation is distinct from the joint SAE+TC objective.

## Progressive support and optimization

The support search follows Nir's projected edge removal. The exact small-fixture proxy uses squared FIT activations and the Jacobian evaluated at reconstructed inputs. The scalable search balances removals across atoms and uses a diagonal approximation in decoder coordinates. For the preservation term it also drops hidden-unit cross terms. Quotas differ by at most one across columns. The search checks the accumulated rank and keeps a usable direction for each atom. Reaching the end of a greedy path provides evidence for that support path.

The optimizer projects the actual AdamW iterate, then applies column normalization. It retains only the active row-space constraint basis per atom. For MNIST with width 1024 and a 0.76 retained density, the padded float64 bases take about 380 MiB at 62 independent constraints per column. Temporary projection storage and the model, data, and calibration arrays also consume GPU memory. Development records elapsed time and GPU type before evaluation. Recovery projects each residual proposal into its feasible subspace and retains the previous feasible atom when the proposal collapses. Both arms use the same recovery cadence and AuxK. Periodic ridge updates are disabled in both arms. Each stage resets AdamW and resumes the sampler sequence. The stage endpoint, optimizer, sampler, masks, and constraint bases are checkpoints.

## Quality and CART locks

Source inventory loads completed source publications and verifies teacher, data, checkpoint, and encoder identity. Recipe-matched development sources use the canonical direct fit when a pilot has identical settings. Development selects the lowest achieved density meeting absolute fidelity, paired deterioration, activity, stability, and structural requirements. Each evaluation seed either passes at that locked stage or is counted as rejected. The original checkpoint is a supplementary tree representation for accepted pairs.

C is recomputed in float64, and forbidden values must satisfy the configured scaled tolerance before literal zeroing. The export checks the affine identity and forward parity. FIT and validation export fidelity are measured separately from dictionary readiness. Reports count active-column structural density separately for each interface.

CART uses the standard depth and leaf grids, the constant predictor, the regularization checks, and bounded shared validation refinement. Paired complexity deltas use validation-selected targets for each seed, followed by TEST scoring. Aggregation uses common requested points and reports sample SD. Curves keep dominated and tied points. Tree structure alone does not measure end-to-end latency.

## Execution

Use the project environment on an allocation for tests. The launcher registers an isolated, committed source snapshot and a frozen merged protocol in the pool. Run its development command after the CUDA smoke. The evaluation command reads the development lock before submitting the five-seed continuation and CART chain. Slurm arrays cap concurrent GPU continuations at two and concurrent CART jobs at six. See the run's resume instructions for its exact path.

After the report job finishes, review the summary in VS Code and open both image formats. The launcher's finalize command checks the published links and Slurm outcomes, then records the review timestamp and updates the results index and latest link.
