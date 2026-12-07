#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
source ./scripts/slurm/common.sh
export MPLCONFIGDIR="$2/matplotlib"
if [[ "$1" == dictionary ]]; then
    nvidia-smi --query-gpu=name,driver_version --format=csv
fi
python -m src.framework.direction2.native_depth "$@"
