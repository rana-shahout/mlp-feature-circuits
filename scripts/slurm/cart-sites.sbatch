#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

source scripts/slurm/common.sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$2/matplotlib"
if [[ $1 == collect ]]; then
    exec python scripts/slurm/submit-cart-sites.py collect "$2"
fi
if [[ ${3:-} == vector ]]; then
    exec python -m src.framework.direction1.cart.vector_run "$1" "$2"
fi
if [[ ${3:-} == joint ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec python -m src.framework.direction1.cart.joint_study "$1" "$2"
fi
exec python -m src.framework.direction1.cart.site_study "$@"
