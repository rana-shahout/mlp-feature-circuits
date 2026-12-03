#!/usr/bin/env bash
#SBATCH --job-name=mlp-framework
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.log

source ./scripts/slurm/common.sh

if [[ $# -ne 2 ]]; then
    echo "Usage: sbatch scripts/slurm/framework.sbatch CONFIG RUN_ID" >&2
    exit 2
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -m src.framework run --config "$1" --run-id "$2"
