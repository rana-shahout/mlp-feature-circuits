#!/usr/bin/env bash
#SBATCH --job-name=general-crosscoder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
source ./scripts/slurm/common.sh
cd "$1/code"
export PYTHONPATH="$PWD"
exec python -m src.framework.direction1.dictionary.general_campaign "$@"
