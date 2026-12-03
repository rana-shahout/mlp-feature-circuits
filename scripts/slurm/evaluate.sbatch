#!/usr/bin/env bash
#SBATCH --job-name=mlp-evaluate
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

source ./scripts/slurm/common.sh
: "${1:?Pass --run-dir with the existing Stage 1 run path}"
exec python scripts/run_sparse_superposition.py evaluate --device cuda "$@"
