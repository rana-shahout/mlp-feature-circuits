#!/usr/bin/env bash
#SBATCH --job-name=general-followup
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
source ./scripts/slurm/common.sh
raw="$1"
phase="$2"
cd "$raw/publication-code"
export PYTHONPATH="$PWD"
if [[ "$phase" == "report" ]]; then
    exec python -m src.framework.direction1.dictionary.general_report "$raw"
fi
python scripts/slurm/submit-general-crosscoder.py campaign "$raw" || {
    python -m src.framework.direction1.dictionary.general_report "$raw"
    exit 1
}
exec python scripts/slurm/submit-general-crosscoder.py report "$raw"
