#!/bin/bash
set -euo pipefail
cd "$HOME/mlp-feature-circuits"
source setup.sh
raw=$1
stage=$2
snapshot=$3
index=${SLURM_ARRAY_TASK_ID:-0}
export SD1_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_CBWR=AVX2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s  %s\n' "$snapshot" "$raw/code.tar" | sha256sum --check -
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
tar xf "$raw/code.tar" -C "$dir"
cd "$dir"
export TRITON_CACHE_DIR="$dir/triton" PYTHONPATH="$dir:$MLP_POOL_ROOT/tools/exit6-deps" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 MPLCONFIGDIR="$dir/.mpl"
python -c 'import src, pathlib; assert pathlib.Path.cwd() in pathlib.Path(src.__file__).resolve().parents'
flock -n "$raw/$stage-$index.lock" /usr/bin/time -v python -m src.framework.direction1.sd14.campaign "$raw" "$stage" "$index"
