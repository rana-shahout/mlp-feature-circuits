#!/bin/bash
# One GPU allocation runs up to four frozen confirmation workers sequentially.
set -euo pipefail
cd "$HOME/mlp-feature-circuits"
raw=$1
[[ $2 == confirm && $SLURM_ARRAY_TASK_ID =~ ^[0-7]$ ]]
printf '%s  %s\n' "$3" "$raw/code.tar" | sha256sum --check -
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
tar xf "$raw/code.tar" -C "$dir" scripts/slurm/exit6.sbatch
for ((i=SLURM_ARRAY_TASK_ID; i<30; i+=8)); do
    echo "Slurm task $SLURM_ARRAY_TASK_ID executing frozen layer $i"
    SLURM_ARRAY_TASK_ID=$i bash "$dir/scripts/slurm/exit6.sbatch" "$raw" "$2" "$3"
done
