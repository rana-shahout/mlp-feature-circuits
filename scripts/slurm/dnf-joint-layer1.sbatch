#!/usr/bin/env bash
#SBATCH --job-name=dnf-joint-l1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
source setup.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
raw="$2"
if [[ -d "$raw/code" ]]; then
    cd "$raw/code"
fi
export PYTHONPATH="$PWD"
case "$1" in
    fit) exec python -m src.framework.direction2.dnf_joint.run fit "$raw" --index "$SLURM_ARRAY_TASK_ID" ;;
    evaluate) exec python -m src.framework.direction2.dnf_joint.run evaluate "$raw" ;;
    report) exec python -m src.framework.direction2.dnf_joint.report "$raw" ;;
    reconcile) exec python -m src.framework.direction2.dnf_joint.publish reconcile "$raw" ;;
    *) exit 2 ;;
esac
