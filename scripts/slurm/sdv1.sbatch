#!/bin/bash
set -euo pipefail
cd "$HOME/mlp-feature-circuits"
source setup.sh
raw=$1
stage=$2
snapshot=$3
archive=${6:-code.tar}
index=${SLURM_ARRAY_TASK_ID:-${4:-0}}
if [[ -n ${5:-} ]]; then
    echo "$SLURM_JOB_ID.$SLURM_STEP_ID" > "$5.tmp"
    mv "$5.tmp" "$5"
fi
export SDV1_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_CBWR=AVX2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s  %s\n' "$snapshot" "$raw/$archive" | sha256sum --check -
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
tar xf "$raw/$archive" -C "$dir"
cd "$dir"
export TRITON_CACHE_DIR="$dir/triton" PYTHONPATH="$dir:$dir/src:$MLP_POOL_ROOT/tools/exit6-deps" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 MPLCONFIGDIR="$dir/.mpl"
python -c 'import src, pathlib; assert pathlib.Path.cwd() in pathlib.Path(src.__file__).resolve().parents'
if [[ "$stage" == smoke || "$stage" == development || "$stage" == held ]]; then
    dest=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["bundle"])' "$raw/manifest.json")
    nvidia-smi --query-gpu=name,timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 15 >"$dest/logs/$SLURM_JOB_ID.gpu" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; rm -rf "$dir"' EXIT
fi
flock -n "$raw/$stage.lock" /usr/bin/time -v python -m src.framework.direction1.sdv1.campaign "$raw" "$stage"
