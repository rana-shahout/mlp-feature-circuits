#!/bin/bash
set -euo pipefail
cd "$HOME/mlp-feature-circuits"
source setup.sh
raw=$1
stage=$2
snapshot=$3
index=${SLURM_ARRAY_TASK_ID:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf '%s  %s\n' "$snapshot" "$raw/code.tar" | sha256sum --check -
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
tar xf "$raw/code.tar" -C "$dir"
cd "$dir"
export PYTHONPATH="$dir" MPLCONFIGDIR="$dir/.mpl"
python -c 'import src, pathlib; assert pathlib.Path.cwd() in pathlib.Path(src.__file__).resolve().parents'
if [[ $stage == train ]]; then
    nvidia-smi --query-gpu=name,driver_version --format=csv
    python -c 'import torch; print(torch.__version__,torch.cuda.get_device_capability()); assert torch.ones(1,device="cuda").item()==1'
fi
if [[ $stage == report ]]; then
    python -m src.framework.direction1.minimal_cart "$raw" collect 0
    python -c 'from src.framework.direction1.minimal_cart.report import report
from pathlib import Path
import sys,json
raw=Path(sys.argv[1])
report(raw,Path(json.loads((raw/"manifest.json").read_text())["bundle"]))' "$raw"
else
    flock -n "$raw/writer-$index.lock" /usr/bin/time -v python -m src.framework.direction1.minimal_cart "$raw" "$stage" "$index"
fi
