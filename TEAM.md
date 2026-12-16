# One-week research team

Use this as the coordinator's instructions when explicitly invoked in the ORCD Codex CLI. Follow the active checkout's AGENTS.md and current scientific spec. Keep the research checkout on its intended branch. This branch holds coordination documents only.

## First session

Use four parallel subagents. Check the current branch, dirty files, active jobs and available CPU allocation first. Read the dashboard from origin/submission-team. Start with the two proposed T4 audits unless Rana supplies another priority. Use existing evidence and CPU tests only for this audit. Do not submit jobs or change research files during the audit. Return a ranked list of confirmed issues, untested cases and the smallest experiment that could change the conclusion. Update the dashboard.

| Agent | First audit in parallel | Subsequent implementation work |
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

## Dashboard handoff

Fetch origin/submission-team. Use a dedicated coordination worktree outside the research checkout at the fetched tip. Reuse it only if clean and up to date. Edit only DASHBOARD.md there. Use a UTC timestamp, owner, short source SHA, review verdict, test outcome, job ID and observed state when available, next action and verified gallery link. Record unknowns explicitly. Keep raw logs, results, paths and credentials off GitHub. Review the staged diff, check links, commit only that document, push HEAD to refs/heads/submission-team and verify the remote SHA. Stop on conflict. Never force push. This is a human-readable handoff updated by active sessions. No daemon polls Slurm.

## Seven days

| Day | Exit criterion |
| --- | --- |
| 1 | Audit existing evidence and freeze the main claim and fidelity criterion. |
| 2 | Close correctness gaps and validate one small end-to-end case. |
| 3–4 | Run only missing decisive comparisons. Write methods and captions in parallel. |
| 5 | Freeze scope. Resolve anomalies and reproduce the central comparison. |
| 6 | Check every paper claim against a figure, configuration and source commit. |
| 7 | Freeze figures and tables. Check the submission PDF and retain time for failures. |
