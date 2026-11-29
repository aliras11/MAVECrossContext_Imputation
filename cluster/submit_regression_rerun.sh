#!/bin/bash
# Rerun regressions into a fresh directory, then assemble method tables using existing other fits.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: bash submit_regression_rerun.sh PROTEIN NEW_RUN_DIRECTORY" >&2
    exit 2
fi
protein=$1
case "$protein" in mthfr|agxt|cbs) ;; *) echo "Expected mthfr, agxt, or cbs." >&2; exit 2 ;; esac
scripts=$(cd "$(dirname "$0")/.." && pwd -P)
export PROTEIN_RUNNER_DIR="$scripts/imputation"
mkdir "$2"
run=$(cd "$2" && pwd -P)
mkdir "$run/logs"
cd "$run/logs"
jobs=()
for rate in 10 20 40 60 80 90; do
    job=$(sbatch --parsable --job-name="reg_${protein}_${rate}" --output="$run/logs/fit_%A_%a.log" \
        "$scripts/cluster/submit_regular_protein.sh" "$protein" regression all --source all \
        --rate "$rate" --out-dir "$run/predictions")
    jobs+=("${job%%;*}")
    echo "Submitted $protein rate $rate as $job" | tee -a "$run/submission.log"
done
dependency=$(IFS=:; echo "${jobs[*]}")
printf -v collect '%q ' /net/dali/home/roth/ser219/miniconda3/envs/struct/bin/python \
    "$scripts/postprocessing/collect_regular_losses.py" "$protein" \
    --regression-predictions "$run/predictions" --output-dir "$run/splits_results_0506"
sbatch --parsable --dependency="afterok:$dependency" --kill-on-invalid-dep=yes \
    --partition=dept_cpu --cpus-per-task=1 --mem=4G --time=04:00:00 --job-name="reg_summary_$protein" \
    --output="$run/logs/summary_%j.log" --wrap="$collect" | tee -a "$run/submission.log"
