# Sourced by Slurm batch scripts. Runtime path is relative to --chdir.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script through Slurm}"
unset PYTHONHOME PYTHONPATH
source ./setup.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
cd "$MLP_REPO_ROOT"
printf 'job=%s host=%s python=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(command -v python)"
