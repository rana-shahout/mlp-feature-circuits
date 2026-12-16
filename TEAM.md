# Research team and recovery

[Dashboard](DASHBOARD.md) · [Operating rules](AGENTS.md) · [Latest figures](figures/README.md)

Use main for all new research, coordination and publication. Keep temporary worktrees internal. Preserve the recorded source and environment of running jobs. Never switch or update their checkout underneath them. The lead session acts as research_manager. Use the project roles in `.codex/agents` where available or delegate these instructions explicitly. Start independent work in parallel and queue overflow.

## Resume on Engaging

1. In the canonical checkout read AGENTS.md, this page and DASHBOARD.md. Open `research-workspace/INDEX.md`, HANDOFF.md and AUDIT/Scientific-Validation/INDEX.md locally. The original handoff describes a fixed snapshot. Do not rerun its builder.
2. Check `git fetch origin main`, `git status -sb`, `git worktree list`, the remote tip, CPU allocation and `squeue -u "$USER"`. Reconcile every dashboard job with `sacct -X -j IDS -o JobID,Partition,State,ExitCode` and the corresponding metadata. A missing queue row proves nothing. Check active owners before recovery. Fast-forward only when safe. Otherwise integrate in a clean detached worktree at origin/main.
3. In a CPU allocation run `source setup.sh` then `python scripts/workspace_views.py`. Resume from the dashboard’s next actions. Await explicit experiment authorization.

## Parallel assignments

| Agent | Independent preparation | Subsequent implementation work |
| --- | --- | --- |
| Implementation | Map each figure back to its generating commit, config, training entry point and targets. Identify missing sweep cells. | Own production code and configs. Document expected shapes, outputs and acceptance criteria before editing. |
| Scientific review | Independently derive expected behavior from the spec. Trace target tensors, data splits, selection, teacher identity and evaluation code. | Read only. Inspect the actual final diff. Report severity, file and line, evidence, consequence and minimal reproducer. |
| Testing | Find and run relevant existing CPU tests inside an allocation. Identify a counterexample that would reveal a swapped target. | Own new test files only. Use independent expected values. Run regression tests and the relevant suite on the frozen candidate. |
| Figures | Read the research figure instructions. Reconcile plotted points with bundle metrics and seed counts. Draft captions and flag unsupported claims. | Own plotting and report code. Build previews using fixtures while training runs. Follow the existing collector and publisher for real figures. |

Each agent returns the revision inspected, evidence, unknowns and one next action. Only the coordinator commits, pushes and submits jobs. Agents never edit each other's files or shared indexes. If delegation is unavailable, disclose it. Do not label self-review independent.

## Coordinator loop

1. Set one primary claim and one independent follow-up. Assign disjoint files before edits. Keep the existing research venv in the canonical checkout. Avoid switching branches under active processes. Verify that queued jobs will execute the recorded revision before editing shared code. If a job reads mutable sources, isolate its source or defer overlapping edits.
2. Start all four roles together. While implementation proceeds, have review derive invariants, testing build fixtures and figures define expected columns. Use the waiting time on the second question. Keep resource usage inside the CPU allocation.
3. Freeze edits. Record the base SHA and a digest of the complete candidate including new files. Run independent review and tests concurrently on that same snapshot. Any change reopens affected checks. Fix blockers, repeat checks, then commit the validated files and verify the pushed tree matches the snapshot. Record the SHA. Never infer a passing review from a passing test.
4. For an authorized campaign, apply AGENTS.md preflight, provenance, run isolation and partition rules. Check a small end-to-end case before a sweep. Use Slurm dependencies for required stages and run independent approved seeds concurrently within limits. Check failure states separately when a dependency cannot start. Reconcile queue, accounting, exit codes and artifacts on resume before resubmitting anything.
5. Verify expected seeds, units, aggregation and a numerical spot check against raw results. Have review check the caption. Use the existing serialized publisher for the gallery. Preserve the last verified figures on failure.
6. Update the GitHub dashboard at handoffs, blockers, submission, completion and session end. Continue independent work if one task blocks. Ask Rana only for decisions affecting scientific scope, interpretation or authorization. Report the most important finding first.

## Checks specific to these experiments

- Use unequal logits with known softmax values. Assert the actual target fed into the loss for JOINT and JOINT_logits against the protocol. Check continuous tasks separately. Verify the frozen teacher and encoders stay fixed.
- Separate task accuracy, teacher agreement and logit RMSE. Compare identical teacher, site, splits and paired seeds. Keep test data out of selection. Verify whether a linear decoder already solves the task.
- Separate program size from encoder plus program cost. Distinguish a linear head from one hidden ReLU unit. Never infer that an untested architecture failed. Report the smallest tested qualifying program under the stated criterion.
- Recompute one point and its uncertainty independently per figure. Check missing replicas, duplicated seeds, realized tree depth, labels and clipping.

## Launch and publication gates

Only the manager integrates, submits and publishes. Before full campaigns record the candidate tree ID, code SHA, spec and config hashes, independent reviewers, commands, outcomes and UTC times in the run record. Use `git write-tree` after staging all intended files. Confirm the committed tree matches, then have independent testing and scientific review confirm the very same SHA before launch. If either is unavailable or fails, stop. Reopen checks after any change.

Use the pinned main revision for each new job. Verify import origins from its own working directory with PYTHONPATH set to that root. Keep the shared venv unchanged. Historical refs remain available for replay. Preserve dnf-local-replacement at 5999e4b (four exclusive commits, local objectives, geometry and tests) and tree-readouts-v1 at e93b133 (five exclusive commits, tree controls, models, replay and tests). Review and port only needed modules with matching protocols and tests to main. Exclude legacy instructions, gallery snapshots and launch defaults. The old coordination tip 65a5991 is superseded.

## Local views and approval

The pool workspace retains the audited studies through December 15. New runs from December 16 UTC appear in the managed sections. Use `python scripts/workspace_views.py --after COMMAND ...` around every future registration, status writer, final publisher and approval writer. It refreshes even on nonzero exit. Test this wiring before launch. Run `python scripts/workspace_views.py --watch` for automatic minute refreshes during a CPU session. Recovery always rescans. No persistent daemon is required.

Keep unapproved or failed runs in Running with their actual state. Require successful accounting including publication, validated bundle and replay, independent sealed-result review and verified remote gallery before approval. Check the managed study marker against run, protocol, SHA and image hashes. Record the independent verdict, input hashes, selection policy, split and seed coverage, achieved activity, targets and claim limits locally. Never infer scientific approval from gallery presence.

The manager writes a positive decision atomically to `research-workspace/approvals/RUN_ID.json` after those checks. Create the approvals directory if absent. Use the following fields.

| Field | Value |
| --- | --- |
| run | Results-relative direction/study/run-id |
| sha, gallery_commit | Full source and verified publication SHAs |
| reviewer | Independent reviewer identity |
| digest | Output of `python scripts/workspace_views.py --digest BUNDLE` on reviewed bytes |
| figures | Array of approved figure stems without extensions, empty for validation only |

Refresh after approval. Changed evidence invalidates the live links. Retain earlier decisions outside the active approvals directory. Never edit bundles through navigation links.

## Dashboard handoff

Update [DASHBOARD.md](DASHBOARD.md) on main at handoffs, blockers, submissions, completion and session end. Record UTC, owners, dependencies, implementation, source, independent verdicts, tests, job IDs and states, next actions, decisions, verified plots and limitations. Separate current from exploratory evidence. Keep paths, logs, results and credentials off GitHub. Inspect staged changes and links. Push only validated changes to main and verify remote SHA and dashboard bytes. Stop on conflict.

## Seven days

| Day | Exit criterion |
| --- | --- |
| 1 | Audit existing evidence and freeze the main claim and fidelity criterion. |
| 2 | Close correctness gaps and validate one small end-to-end case. |
| 3–4 | Run only missing decisive comparisons. Write methods and captions in parallel. |
| 5 | Freeze scope. Resolve anomalies and reproduce the central comparison. |
| 6 | Check every paper claim against a figure, configuration and source commit. |
| 7 | Freeze figures and tables. Check the submission PDF and retain time for failures. |
