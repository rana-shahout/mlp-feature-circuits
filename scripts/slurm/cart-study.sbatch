#!/usr/bin/env bash
#SBATCH --job-name=cart-study
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=04:00:00
source ./scripts/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$2/code"
export PYTHONPATH="$PWD"
exec python -m src.framework.direction1.cart.campaign "$@"
