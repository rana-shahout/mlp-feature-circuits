#!/usr/bin/env bash
#SBATCH --job-name=mlp-train
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

source ./scripts/slurm/common.sh
case "${1:-}" in
    --resume)
        exec python scripts/run_sparse_superposition.py train --device cuda "$@"
        ;;
    --config|--run-dir|--model-seed)
        exec python scripts/run_sparse_superposition.py train --device cuda --results-dir "$MLP_RUNS" "$@"
        ;;
    *)
        echo "Pass --config, --run-dir, --model-seed, or --resume as the first argument." >&2
        exit 2
        ;;
esac
