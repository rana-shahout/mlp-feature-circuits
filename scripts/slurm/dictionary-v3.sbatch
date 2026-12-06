#!/usr/bin/env bash
#SBATCH --job-name=dictionary-v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
source ./scripts/slurm/common.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test "$2" = --run-dir
cd "$3/source"
if [[ -f src/framework/direction1/dictionary/campaign.py ]]; then
    exec python -m src.framework.direction1.dictionary.campaign "$@"
fi
exec python -m src.framework.direction1.dictionary_v3.campaign "$@"
