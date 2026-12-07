#!/usr/bin/env bash
#SBATCH --job-name=native-c-cart
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%A_%a.log

source ./scripts/slurm/common.sh
export MPLCONFIGDIR="$2/matplotlib"
if [[ "$1" == "development" || "$1" == "evaluation" ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
python -m src.framework.direction2.native_campaign "$@"
