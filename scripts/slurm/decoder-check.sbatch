#!/bin/bash
set -euo pipefail
source scripts/slurm/common.sh
export PYTHONPATH="$PWD" MPLCONFIGDIR="$2/mpl" OPENBLAS_NUM_THREADS=1
if [[ "$1" == collect ]]; then
    python scripts/slurm/submit-decoder.py "$2"
else
    python -m src.framework.direction1.cart.decoder_check "$1" "$2"
fi
