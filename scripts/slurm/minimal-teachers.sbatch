#!/bin/bash
set -eo pipefail
source ./setup.sh
raw="$1"
cd "$raw/code"
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID XDG_CACHE_HOME=/tmp/min-$SLURM_JOB_ID
stage=$2
index=${SLURM_ARRAY_TASK_ID:-0}
if [[ $stage == report || $stage == publish ]]; then
 python scripts/slurm/submit-minimal-teachers.py "$stage" "$raw"
else
 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
 for attempt in 1 2; do
   if python -m src.framework.direction1.minimal_teachers.worker "$raw" "$stage" "$index"; then
     if [[ $stage == pilot ]]; then
        python scripts/slurm/submit-minimal-teachers.py expand "$raw"
     fi
     exit 0
   fi
   echo "Failed attempt $attempt"
   sleep 5
 done
 exit 1
fi
