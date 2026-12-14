#!/bin/bash
set -euo pipefail
source scripts/slurm/common.sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$2/mpl" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m src.framework.direction1.feature_distillation.run "$@"
