# Working on MIT ORCD Engaging

- Keep the checkout in `~/mlp-feature-circuits`. Consult [ORCD resource requests](https://orcd-docs.mit.edu/running-jobs/requesting-resources/) and [filesystem guidance](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/).
- Start Codex in its existing `codex-env`. Use `source setup.sh` in Bash to activate the separate Python 3.12 research venv. Batch scripts activate it themselves. Avoid shell startup changes and `conda init`.
- Use login nodes for editing, submission, and monitoring. Run CPU tests in a CPU allocation. Use Slurm for long jobs and CUDA workloads. On Engaging, Slurm supersedes historical tmux instructions. Respect the user's current authorization before submitting research jobs. This migration authorized environment checks and a GPU smoke test only.
- The venv uses ORCD `miniforge/25.11.0-0`'s Python 3.12 and PyTorch `2.9.1+cu128`. The wheel ships CUDA userspace libraries. Use the GPU node's NVIDIA driver and leave CUDA/cuDNN toolkit modules unloaded for standard PyTorch runs. Verify GPU compatibility again after changing the environment or GPU type.
- Pool holds persistent new datasets, weights, checkpoints, and runs. `setup.sh` exports `MLP_DATASETS`, `MLP_MODEL_WEIGHTS`, `MLP_CHECKPOINTS`, `MLP_RUNS`, and `MLP_LOGS` under `~/orcd/pool/mlp-feature-circuits`. Existing CLIs expect checkpoints and dataset files beside their run metadata. Keep each run together under `MLP_RUNS`. Use scratch only for temporary copies and intermediates. Pool has no ORCD backups.
- Preserve historical paths, code, specifications, checkpoints, and results. Verify required inputs against their recorded hashes and provenance before an authorized experiment. Some historical paths point to the old host. Verify the assets exist and use a new versioned configuration when a path needs updating.
- Submit from the repo root or use `sbatch --chdir="$HOME/mlp-feature-circuits"`. Create the ignored `logs/` directory before submission. Batch logs default to `logs/%x-%j.log`; pass `--output="$MLP_LOGS/%x-%j.log"` for pool logs. Retain job IDs, commands, logs, and `sacct` state and exit codes. Sandbox network restrictions may require scoped approval for Slurm commands.
- Review the current spec for scientific rules. The provided training, evaluation, and sweep wrappers call the existing Stage 1 entry points. The sweep runs one existing tuning plan in one job, preserving its validation and selection sequence. Its plan must reference the verified baseline run. Avoid concurrent writers to one run.

## Research management

Use [TEAM.md](TEAM.md) and [DASHBOARD.md](DASHBOARD.md) on main. For research management delegate implementation, independent scientific review, independent testing and reporting in parallel as capacity allows. The manager alone coordinates integration, submissions and publication. Block full campaigns until independent review and tests pass on the identical frozen revision. Record both verdicts before submission.

Open `research-workspace/INDEX.md` first on ORCD. Wrap new registration, status, publication and approval commands with `python scripts/workspace_views.py --after COMMAND ...` as described in TEAM.md. Keep the workspace and approvals out of Git.

### One research phase at a time

Use the [Direction 1 manager prompt](docs/CODEX_PROMPT_DIRECTION1.md) for the decision tree and MLP distillation roadmap. The root `CODEX_PROMPT.md` describes the historical three-direction framework. Reading either document grants no execution authority.

- Identify the one phase Rana authorized, its scope, stopping point and existing run ID if applicable. Use the study name to resolve different task and roadmap numbers. Reconcile the latest explicit instructions with the dashboard and live records. If the scope is unclear, continue read-only reconciliation and resolve the ambiguity before new work. Preserve existing work and avoid duplicate submissions.
- Give every delegate the same phase boundary. Keep parallel assignments, follow-up questions and recovery work within that boundary. Complete authorized engineering, validation, execution and reporting autonomously under the existing review, resource and publication rules. Do not implement, register, queue or schedule a later phase, even as a dependent job.
- At the authorized endpoint, record the evidence, limitations, remaining decisions and one recommended next step in the dashboard handoff. Mark the phase as awaiting Rana's scientific review. Stop there. A passing review, a published gallery, a local approval or a proposed next action cannot authorize another phase.
- Start the next phase only when Rana explicitly authorizes it. Resume an interrupted authorized phase from verified state without requesting the same permission again. On restart, a completed phase stays closed.

## Git workflow

At the end of every completed implementation task:

1. Review all code, configuration, and documentation changes. Run the relevant tests and validate the implementation.
2. Commit only validated changes related to the current task with a descriptive commit message.
3. Automatically push the commit to the main branch using the existing SSH remote, without waiting for additional confirmation.
4. Verify that GitHub has the commit on the intended branch. Report the commit hash, push status, and final Git status in the final summary.

- Never commit credentials, datasets, checkpoints, weights, arrays, serialized models, logs, caches, virtual environments or full results. The sole generated-output exception is the managed GitHub gallery described below.
- Never force-push, overwrite remote changes, or discard existing user changes.
- If validation fails or a merge conflict occurs, report the issue and stop before pushing.
- For research experiments, commit the experiment code and frozen configuration before submitting Slurm jobs, and record the commit hash in the experiment metadata.
- Do not create commits for discussion-only or analysis-only tasks.

## GPU scheduling and experiment records

- Prefer `mit_normal_gpu` for long-running research experiments when the account has access and the requested resources are available. Use `mit_preemptable` for short tests or experiments with reliable checkpointing and resumption. If a long-running experiment needs to move to `mit_preemptable`, explain the reason and confirm the change with the user before submitting.
- Before submission, check account access, partition and QoS limits, GPU availability, and the queue. Use `sacctmgr show assoc user="$USER"`, `scontrol show partition PARTITION`, `sinfo`, and `squeue`. Validate the exact resource request with `sbatch --test-only`.
- Keep an experiment record with the actual partition, GPU type, Slurm job ID, frozen configuration path, seed, and checkpoint path. For sweeps, record the configuration, seed, and checkpoint path for each run. Record the new job ID and the checkpoint used when resuming. Update the record from Slurm and the run artifacts after execution.

## Browsable experiment results

- Run `bash scripts/init-results.sh` once per checkout to expose `~/orcd/pool/mlp-feature-circuits/results` as the ignored repository-root `results` symlink. Open `results/INDEX.md` in VS Code Markdown Preview on Engaging.
- For every future research experiment, reserve `results/<research-direction>/<experiment>/<run-id>/` before execution. Use lowercase hyphenated directory names and a UTC timestamp plus UUID for the run ID. Create the run directory with `mkdir` and stop on a collision. Use a fresh ID for a rerun and record the original run and checkpoint when resuming. Preserve published bundles. Publish corrections under a fresh ID and link the earlier bundle.
- Use `MLP_RUNS` for raw CLI outputs and keep large datasets, checkpoints, weights, and intermediate tensors outside the browsable results tree. Historical commands in README and docs may use `results/` as a raw output path. For future runs, use `MLP_RUNS` for those arguments. Preserve historical artifacts in place and backfill only from verifiable source artifacts.
- Freeze the actual configuration as `config.yaml` before execution. Start `metadata.json` and an index row at registration. Update both with the execution status (`planned`, `running`, `failed`, `incomplete`, or `completed`). Record `git_commit`, `seeds`, `slurm_job_ids`, `gpu_type`, `checkpoint_paths`, and `status`. Include actual partition, commands, Slurm states and exit codes, and the completion time in UTC when applicable. For sweeps, map each trial to its configuration, seed, job and checkpoint paths. Use empty arrays or null where applicable and explain missing historical provenance.
- For each completed experiment, include all of the artifacts below alongside `config.yaml` and `metadata.json`. Treat publication as part of completing the experiment.

  | Artifact | Contents |
  | --- | --- |
  | `SUMMARY.md` | Research question, experimental setup, main findings, interpretation, limitations, and recommended next steps. Embed the main plots with relative Markdown image links such as `![Caption](figures/main.png)` and link the PDF versions. |
  | `figures/` | Matching PNG and PDF exports for each publication-quality figure, with legible text, labeled axes and units, and uncertainty where applicable. Use vector PDF for plots where possible and export PNG at 300 dpi at the intended publication size. |
  | `metrics.csv` | Numerical results with column headers and enough identifiers to distinguish conditions, splits, trials, and seeds where applicable. |
  | `logs/` | Execution logs or symlinks to persistent logs. |

- Before publishing, verify completion against Slurm and the run artifacts, check the recorded provenance, reconcile the summary and figures with the metrics, and confirm that each required artifact exists and each relative link resolves. Preview the summary in VS Code and check both figure formats for legibility. Record the review time in UTC as `summary_validated_at_utc` in metadata.
- Keep one row per run in `results/INDEX.md`, with status, key findings, and relative links to the summary and figures. Use pending entries for unavailable artifacts. Keep links to published runs pointed at their unique directories. Serialize index and latest-link updates if multiple runs finish concurrently.
- Set `results/latest` to a relative symlink to the validated completed run with the newest recorded completion time. Use the run ID to break an exact timestamp tie. Leave the link absent until a run qualifies. To switch it, create a temporary symlink in `results/` with the new relative target, then use `mv -Tf` to replace the previous symlink atomically. Check that the destination is a symlink or absent before replacement and verify that `results/latest/SUMMARY.md` and its embedded figures resolve.
- Keep generated bundles, the ORCD index and storage links out of Git. The ignored `results` symlink stays in place.

### Automatic GitHub figure publication

- Completion includes automatic verification and publication to [Latest figures](https://github.com/rana-shahout/mlp-feature-circuits/tree/main/figures). Commit only managed regular PNG files and their README pages under `figures/` as generated output. Keep all PDFs, metrics and historical runs on ORCD.
- Use the shared publisher in `~/mlp-feature-circuits/scripts/publish_figures.py` from the final collector, on main. Register each new protocol with an explicit study key, expected scope, filenames and locked replay checks. Wire the collector before launching. Run in a CPU allocation with `source setup.sh`. On recovery run `python ~/mlp-feature-circuits/scripts/publish_figures.py STUDY_KEY BUNDLE --finalize` after successful upstream accounting. Omit `--finalize` for a verified completed bundle.
- Keep the actual code commit and branch in registration. The shared publisher serializes writers and uses an isolated index based on remote main. New work uses main. Preserve old branch identities for historical replay. Verify the remote SHA and gallery link. Report any failure and retry safely. Never hand-stage result directories or publish intermediate checkpoints.
- Keep one current set per study by registration time. Optimize PNGs, reuse identical blobs and publish once per verified report. Normal Git history retains prior revisions. Stable filenames limit directory clutter but do not cap Git storage. Never rewrite history to reclaim space.

## Environment and validation

From the checkout on a CPU allocation, recreate the venv when needed.

```bash
/orcd/software/core/001/pkg/miniforge/25.11.0-0/bin/python3.12 -m venv .venv
UV_NO_CACHE=1 uv pip install --python .venv/bin/python --torch-backend cu128 'torch==2.9.1' -e '.[test]'
source setup.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q -m 'not cuda'
mkdir -p logs
sbatch --test-only scripts/slurm/gpu-smoke.sbatch
sbatch --parsable scripts/slurm/gpu-smoke.sbatch
```

Check a submitted job with `squeue -j JOBID` and `sacct -j JOBID -o JobID,Partition,State,ExitCode,Elapsed`. An `sbatch --test-only` estimate does not submit a job.

When authorized, the Stage 1 wrappers accept the following commands. For new runs, use a fresh run name. For evaluation, use the matching completed training directory.

```bash
sbatch scripts/slurm/train.sbatch --run-dir "$MLP_RUNS/NEW_RUN"
sbatch scripts/slurm/train.sbatch --resume "$MLP_RUNS/PREPARED_RUN"
sbatch scripts/slurm/evaluate.sbatch --run-dir "$MLP_RUNS/COMPLETED_RUN"
sbatch scripts/slurm/sweep.sbatch path/to/verified-plan.yaml NEW_SWEEP
```

## Research figure skill

- When creating, revising, reviewing, or publishing experiment figures, read and use `.agents/skills/research-figures/SKILL.md` (`$research-figures`). Follow its shared plotting style, scientific reporting checks, and project-specific reference. Explicit user requests take precedence over defaults.
- Use the skill for future experiments as well as report-only updates. Keep numerical results, validation choices, and source provenance intact when changing presentation. The skill complements the managed figure-publication workflow above.
