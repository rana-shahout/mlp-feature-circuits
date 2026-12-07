#!/usr/bin/env bash
#SBATCH --job-name=jump-smooth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
source ./scripts/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
cd "$2/code"
export PYTHONPATH="$PWD"
if [[ "$1" == smoke ]]; then
    python -m pytest -q -m cuda tests/framework/test_jump_smooth.py
fi
exec python -m src.framework.direction1.dictionary.jump_campaign "$@"
