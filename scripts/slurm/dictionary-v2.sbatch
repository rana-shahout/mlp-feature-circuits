#!/usr/bin/env bash
#SBATCH --job-name=dictionary-v2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
source ./scripts/slurm/common.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test "$2" = --run-dir
cd "$3/source"
exec python -m src.framework.direction1.dictionary_v2.campaign "$@"
