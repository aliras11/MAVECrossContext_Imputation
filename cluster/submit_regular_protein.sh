#!/bin/bash
#SBATCH --job-name=regular_protein
#SBATCH --partition=dept_cpu
#SBATCH --exclude=n041
# n041 uses system R 4.6; this Pitt run uses the shared R 4.4 package library.
#SBATCH --array=1-50%8
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: sbatch [--array=2,17] submit_regular_protein.sh PROTEIN METHOD TARGET [--rate 20 40 ...]" >&2
    exit 2
fi
protein=$1
shift
case "$protein" in agxt|cbs|aire|mthfr) ;; *) echo "Unknown protein: $protein" >&2; exit 2 ;; esac
for arg in "$@"; do
    if [[ "$arg" == --split || "$arg" == --split=* ]]; then
        echo "Select split IDs with sbatch --array." >&2
        exit 2
    fi
done
source /net/dali/home/roth/ser219/miniconda3/etc/profile.d/conda.sh
conda activate struct
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
default_scripts=/net/dali/home/roth/ser219/multiprotein_map_imputation_runs/scripts/imputation
python -u "${PROTEIN_RUNNER_DIR:-$default_scripts}/run_${protein}.py" "$@" --split "$SLURM_ARRAY_TASK_ID"
