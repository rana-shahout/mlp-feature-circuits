#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

source scripts/slurm/common.sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$2/matplotlib"
if [[ $1 == collect ]]; then
    exec python scripts/slurm/submit-cart-sites.py status "$2"
fi
exec python -m src.framework.direction1.cart.site_study "$@"
