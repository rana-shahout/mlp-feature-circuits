#!/usr/bin/env bash
# Source from Bash to activate the research environment.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo "Use: source setup.sh" >&2
    exit 2
fi

export MLP_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ ! -x "$MLP_REPO_ROOT/.venv/bin/python" ]]; then
    echo "Research environment missing. See AGENTS.md." >&2
    return 1
fi
source "$MLP_REPO_ROOT/.venv/bin/activate" || return
export MLP_POOL_ROOT="${MLP_POOL_ROOT:-$HOME/orcd/pool/mlp-feature-circuits}"
export MLP_DATASETS="$MLP_POOL_ROOT/datasets"
export MLP_MODEL_WEIGHTS="$MLP_POOL_ROOT/model-weights"
export MLP_CHECKPOINTS="$MLP_POOL_ROOT/checkpoints"
export MLP_RUNS="$MLP_POOL_ROOT/runs"
export MLP_LOGS="$MLP_POOL_ROOT/logs"
export MLP_SCRATCH_ROOT="$HOME/orcd/scratch"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
