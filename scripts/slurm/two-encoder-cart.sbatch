#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=02:00:00
source ./scripts/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
raw="$1"
module="$2"
shift 2
cd "${TWO_ENCODER_CODE:-$raw/code}"
export PYTHONPATH="$PWD"
export MPLCONFIGDIR="$raw/matplotlib"
if [[ "$module" == launch ]]; then
    exec python scripts/slurm/submit-two-encoder-cart.py launch "$raw"
fi
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    set -- "$@" "$SLURM_ARRAY_TASK_ID"
fi
exec python -m "src.framework.direction1.cart.two_encoder_${module}" "$raw" "$@"
