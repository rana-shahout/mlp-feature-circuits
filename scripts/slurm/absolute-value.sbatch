#!/usr/bin/env bash
#SBATCH --job-name=absolute-value
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.log

source ./scripts/slurm/common.sh
if [[ "${1:-}" == smoke ]]; then
    python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
    python -m pytest -q -m cuda tests/framework/test_absolute_value.py
else
    python -m src.framework.absolute_value.run "$@"
fi
