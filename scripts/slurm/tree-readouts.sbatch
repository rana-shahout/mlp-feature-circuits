#!/bin/bash
set -euo pipefail
source scripts/slurm/common.sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$2/mpl/$SLURM_JOB_ID"
if [[ "$1" == collect || "$1" == advance ]]; then
    python scripts/slurm/submit-tree-readouts.py "$@"
else
    python -m src.framework.direction1.tree_readouts.run "$@"
fi
