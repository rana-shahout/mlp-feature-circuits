#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
source ./scripts/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
raw="$(realpath "$2")"
cd "$raw/code"
export PYTHONPATH="$PWD"
if [[ "$1" == smoke ]]; then
    exec python -m pytest -q -m cuda tests/framework/test_direction2_layerwise.py
fi
exec python scripts/slurm/submit-direction2-layerwise.py "$@"
