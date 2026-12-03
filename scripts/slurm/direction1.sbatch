#!/usr/bin/env bash
#SBATCH --job-name=mlp-direction1
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.log
source ./scripts/slurm/common.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version --format=csv
exec python -m src.framework.direction1 "$@"
