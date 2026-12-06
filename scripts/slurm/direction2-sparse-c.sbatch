#!/usr/bin/env bash
#SBATCH --job-name=direction2-sparse-c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
source ./scripts/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$2/code"
export PYTHONPATH="$PWD"
exec python -m src.framework.direction2.campaign "$@"
