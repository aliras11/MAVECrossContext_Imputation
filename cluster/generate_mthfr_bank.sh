#!/bin/bash
#SBATCH --job-name=mthfr_split_bank
#SBATCH --partition=dept_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Requires Slurm}"
run_root=/net/dali/home/roth/ser219/multiprotein_map_imputation_runs
historical=/net/dali/home/roth/ser219/imputation_mthfr_run_mar6
generator=/net/dali/home/roth/ser219/expanded_protein_runs/random_50split_2026-11-28/scripts/split_generator.py
source /net/dali/home/roth/ser219/miniconda3/etc/profile.d/conda.sh
conda activate struct
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
test ! -e "$run_root/mthfr/data_splits"
mkdir -p "$run_root/mthfr/full_data"
cp -p "$historical/full_data/mthfr_crossAllcontext_domainannotation.csv" "$run_root/mthfr/full_data/"
stage="$run_root/mthfr/data_splits.building_$SLURM_JOB_ID"
mkdir "$stage"
sha256sum "$generator" "$run_root/mthfr/full_data/mthfr_crossAllcontext_domainannotation.csv"
python "$generator" --full-data "$run_root/mthfr/full_data/mthfr_crossAllcontext_domainannotation.csv" \
  --n-splits 50 --rate 10 --rate 20 --rate 40 --rate 60 --rate 80 --rate 90 --output-dir "$stage"
python - "$stage" "$historical/data_splits" <<'PY'
import csv, hashlib, sys
from pathlib import Path
import pandas as pd
new, old = map(Path, sys.argv[1:])
rows=[]
for rate in (10,20,40,60,80,90):
    for split in range(1,51):
        hashes={}
        byte_same={}
        for stem, tag in (("train_split", "train"), ("mask", "mask")):
            rel=Path(f"test_frac_{rate}")/f"{stem}_r{rate}_s{split}.csv"
            a,b=new/rel,old/rel
            hashes[tag+"_sha256"]=hashlib.sha256(a.read_bytes()).hexdigest()
            previous=hashlib.sha256(b.read_bytes()).hexdigest()
            byte_same[tag+"_bytes_equal"]=hashes[tag+"_sha256"]==previous
            # All cells are checked. Mask values and annotations must match exactly.
            pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),check_dtype=False,
                                          check_exact=(tag=="mask"),rtol=1e-13,atol=1e-14)
        rows.append(dict(missing_pct=rate,split=split,**hashes,**byte_same))
with (new/"split_checksums.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["missing_pct","split","train_sha256","mask_sha256"])
    w.writeheader()
    w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
with (new/"historical_comparison.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("All 300 training tables agree numerically with historical bank.")
print("All 300 masks match historical bank exactly.")
print("Byte-identical train files",sum(r["train_bytes_equal"] for r in rows))
print("Byte-identical mask files",sum(r["mask_bytes_equal"] for r in rows))
PY
mv -T "$stage" "$run_root/mthfr/data_splits"
