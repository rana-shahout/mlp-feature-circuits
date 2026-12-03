# Working on MIT ORCD Engaging

- Keep the checkout in `~/mlp-feature-circuits`. Consult [ORCD resource requests](https://orcd-docs.mit.edu/running-jobs/requesting-resources/) and [filesystem guidance](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/).
- Start Codex in its existing `codex-env`. Use `source setup.sh` in Bash to activate the separate Python 3.12 research venv. Batch scripts activate it themselves. Avoid shell startup changes and `conda init`.
- Use login nodes for editing, submission, and monitoring. Run CPU tests in a CPU allocation. Use Slurm for long jobs and CUDA workloads. On Engaging, Slurm supersedes historical tmux instructions. Respect the user's current authorization before submitting research jobs. This migration authorized environment checks and a GPU smoke test only.
- The venv uses ORCD `miniforge/25.11.0-0`'s Python 3.12 and PyTorch `2.9.1+cu128`. The wheel ships CUDA userspace libraries. Use the GPU node's NVIDIA driver and leave CUDA/cuDNN toolkit modules unloaded for standard PyTorch runs. Verify GPU compatibility again after changing the environment or GPU type.
- Pool holds persistent new datasets, weights, checkpoints, and runs. `setup.sh` exports `MLP_DATASETS`, `MLP_MODEL_WEIGHTS`, `MLP_CHECKPOINTS`, `MLP_RUNS`, and `MLP_LOGS` under `~/orcd/pool/mlp-feature-circuits`. Existing CLIs expect checkpoints and dataset files beside their run metadata. Keep each run together under `MLP_RUNS`. Use scratch only for temporary copies and intermediates. Pool has no ORCD backups.
- Preserve historical paths, code, specifications, checkpoints, and results. Verify required inputs against their recorded hashes and provenance before an authorized experiment. Some historical paths point to the old host. Verify the assets exist and use a new versioned configuration when a path needs updating.
- Submit from the repo root or use `sbatch --chdir="$HOME/mlp-feature-circuits"`. Create the ignored `logs/` directory before submission. Batch logs default to `logs/%x-%j.log`; pass `--output="$MLP_LOGS/%x-%j.log"` for pool logs. Retain job IDs, commands, logs, and `sacct` state and exit codes. Sandbox network restrictions may require scoped approval for Slurm commands.
- Review the current spec for scientific rules. The provided training, evaluation, and sweep wrappers call the existing Stage 1 entry points. The sweep runs one existing tuning plan in one job, preserving its validation and selection sequence. Its plan must reference the verified baseline run. Avoid concurrent writers to one run.

## Git workflow

- Use the existing SSH remote for GitHub.
- Review changes before committing.
- Never commit checkpoints, datasets, virtual environments, credentials, or generated experiment outputs.
- When the user requests a commit and push, perform both operations and verify that the local and remote commit hashes match.
- Report the commit hash and final Git status.

## GPU scheduling and experiment records

- Prefer `mit_normal_gpu` for long-running research experiments when the account has access and the requested resources are available. Use `mit_preemptable` for short tests or experiments with reliable checkpointing and resumption. If a long-running experiment needs to move to `mit_preemptable`, explain the reason and confirm the change with the user before submitting.
- Before submission, check account access, partition and QoS limits, GPU availability, and the queue. Use `sacctmgr show assoc user="$USER"`, `scontrol show partition PARTITION`, `sinfo`, and `squeue`. Validate the exact resource request with `sbatch --test-only`.
- Keep an experiment record with the actual partition, GPU type, Slurm job ID, frozen configuration path, seed, and checkpoint path. For sweeps, record the configuration, seed, and checkpoint path for each run. Record the new job ID and the checkpoint used when resuming. Update the record from Slurm and the run artifacts after execution.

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
