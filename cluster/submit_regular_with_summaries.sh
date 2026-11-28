#!/bin/bash
# Submit six rate-specific split arrays for one protein and collect their losses after success.
set -euo pipefail
if (( $# != 1 )); then
    echo "Usage: bash cluster/submit_regular_with_summaries.sh PROTEIN" >&2
    exit 2
fi
protein=$1
case "$protein" in mthfr|agxt|cbs|aire) ;; *) echo "Unknown protein: $protein" >&2; exit 2 ;; esac
scripts=/net/dali/home/roth/ser219/multiprotein_map_imputation_runs/scripts
jobs=()
for rate in 10 20 40 60 80 90; do
    job=$(sbatch --parsable "$scripts/cluster/submit_regular_protein.sh" "$protein" all all --source all --rate "$rate")
    jobs+=("${job%%;*}")
    echo "Submitted $protein rate $rate as $job"
done
dependency=$(IFS=:; echo "${jobs[*]}")
sbatch --parsable --dependency="afterok:$dependency" --kill-on-invalid-dep=yes \
    --job-name="losses_$protein" --partition=dept_cpu --cpus-per-task=1 --mem=4G --time=04:00:00 \
    --wrap="/net/dali/home/roth/ser219/miniconda3/envs/struct/bin/python '$scripts/postprocessing/collect_regular_losses.py' '$protein'"
