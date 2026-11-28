#!/bin/bash
#SBATCH --job-name=pair_pipeline_test
#SBATCH --partition=dept_cpu
#SBATCH --array=0-5%3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Requires Slurm}"
run_root=/net/dali/home/roth/ser219/multiprotein_map_imputation_runs
source /net/dali/home/roth/ser219/miniconda3/etc/profile.d/conda.sh
conda activate struct
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
case "$SLURM_ARRAY_TASK_ID" in
  0) protein=agxt; source_context=reference_low_b6; target_context=minor_low_b6 ;;
  1) protein=agxt; source_context=minor_low_b6; target_context=reference_low_b6 ;;
  2) protein=mthfr; source_context=av200; target_context=wt200 ;;
  3) protein=mthfr; source_context=wt200; target_context=av200 ;;
  4) protein=cbs; source_context=low_b6; target_context=high_b6 ;;
  5) protein=aire; source_context=reporter; target_context=reporter ;;
esac
out="$run_root/validation/${protein}_${source_context}_to_${target_context}"
cd "$run_root/scripts"
sha256sum -c release.sha256 > /dev/null
python -u "imputation/run_${protein}.py" all "$target_context" --source "$source_context" --rate 40 --split 1 --out-dir "$out"
python -u "imputation/run_${protein}.py" all "$target_context" --source "$source_context" --rate 40 --split 1 --out-dir "$out" --score-only
echo "PASS $protein $source_context -> $target_context"
