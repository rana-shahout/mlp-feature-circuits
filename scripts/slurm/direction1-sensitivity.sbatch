#!/usr/bin/env bash
#SBATCH --job-name=d1-sensitivity
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
source ./scripts/slurm/common.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test "$2" = --run-dir
cd "${SENSITIVITY_SOURCE:-$3/source}"
if [[ "$1" == fit ]]; then
    set -- "$@" --index "${SLURM_ARRAY_TASK_ID:?}" --shards 24
fi
exec python -m src.framework.direction1.sensitivity "$@"
