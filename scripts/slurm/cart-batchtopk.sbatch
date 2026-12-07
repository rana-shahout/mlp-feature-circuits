#!/usr/bin/env bash
#SBATCH --job-name=cart-batchtopk
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.log

source ./scripts/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$2/matplotlib"
exec python -m src.framework.direction1.cart.batchtopk_study "$@"
