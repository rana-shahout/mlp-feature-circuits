#!/usr/bin/env bash
#SBATCH --job-name=mlp-sweep
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

source ./scripts/slurm/common.sh
if [[ $# != 2 ]]; then
    echo "Usage: sbatch scripts/slurm/sweep.sbatch PLAN.yaml NEW_RUN_NAME" >&2
    exit 2
fi
if [[ ! $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
    echo "Use a single run directory name." >&2
    exit 2
fi
exec python scripts/tune_stage1.py --plan "$1" --run-dir "$MLP_RUNS/$2"
