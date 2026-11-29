# MAVE Imputation Pipeline

This runtime-only repository reproduces the MTHFR missing-data workflow: split and mask generation, imputation, loss measurement, variance decomposition, manuscript statistics, the focused Trp165 analysis, figure generation, and Pitt Slurm submission. It contains the executable Python, R, and shell code; one authoritative full-data CSV; archival source-score CSVs; required runtime metadata and resources; packaging metadata for the statistics commands; the license; and this guide.


## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | The authoritative MTHFR full-data CSV and archival source-score exports. |
| `imputation/` | Split generators, model runners, loss scripts, shared model/preprocessing code, `runtime_paths.py`, and the bundled BLOSUM100 matrix. |
| `imputation/decomposition/` | Prediction-layout metadata, event definitions, sufficient-statistics builder, summaries, validation, and local/Slurm orchestration. |
| `statistics/` | Installable statistics, Trp165, and figure commands plus their Python implementation. |
| `cluster/` | Pitt Slurm wrappers for the regular and no-double-missing pipelines. |

The checkout must be an immediate child of the run root. The imputation loss scripts derive this layout from their own location:

```text
RUN_ROOT/
├── MAVE-Imputation-Pipeline/       # this checkout
├── data_splits/                    # regular splits and predictions
├── data_splits_no_double_missing/  # no-double splits and predictions
├── splits_results_0506/            # all 14 statistics input CSVs
└── full_data/                       # staged copy for decomposition/Trp165
```

The established Pitt values are:

```bash
export RUN_ROOT=/net/dali/home/roth/ser219/imputation_mthfr_run_mar6
export REPO="$RUN_ROOT/MAVE-Imputation-Pipeline"
```

On another system, set `RUN_ROOT` and `REPO` to the analogous absolute paths for direct commands. The bundled `cluster/*.sh` wrappers retain the Pitt path above, the `dept_cpu` partition, and the `struct` environment; adapt those wrapper constants and Slurm resources before using them elsewhere.

## Software setup

Use Python 3.10 or newer. The imputation and statistics code uses PyTorch, NumPy, pandas, SciPy, scikit-learn, Biopython, matplotlib, and seaborn. Install versions suitable for the target CPU/GPU environment. From the repository root, install the packaged statistics commands with:

```bash
cd "$REPO"
python -m pip install -e ./statistics
```

This installs only `mave-stats`, `mave-trp165`, and `mave-figures` and their declared statistics dependencies. The flat scripts under `imputation/` are not a Python package and still require their scientific and machine-learning dependencies, including PyTorch, scikit-learn, and Biopython, in the active environment.

The R runners require R plus `optparse`, `data.table`, `mice`, `lme4`, `miceRanger`, `ranger`, `R6`, and `class`. Some runners attempt to install missing packages at run time; that requires network and library write access. Preinstalling all packages in the cluster environment is more reliable.

`old_base` (historical local work) and `struct` (Pitt wrappers) record the environments originally used; this repository does not create either environment. A complete 50-split run is computationally intensive and was run through Pitt Slurm.

## Authoritative input and terminology

`data/mthfr_crossAllcontext_domainannotation.csv` is the sole authoritative runtime full-data CSV. It is 4,069,375 bytes, with 13,192 data rows and 24 columns. Its SHA-256 is:

```text
ed503e4cba97c46cfa5c1be7f2084d9f6ab535bbfe7db101faff146b75a81e4a
```

`data/source_scores/` contains 51 archival CSVs supplied with the MTHFR score
processing workspace: 24 wild-type-background exports, 24 A222V-background
exports, and three combined or intermediate tables. These files are retained
for data provenance and are not read by the split, imputation, decomposition,
or statistics commands. In particular,
`data/source_scores/mthfr_crossAllcontext_domainannotation_new.csv` is a
byte-for-byte copy of the authoritative CSV above. The runtime pipeline
continues to use only `data/mthfr_crossAllcontext_domainannotation.csv`.

The source-data copy deliberately excludes duplicate ZIP archives, notebooks,
helper scripts, and operating-system metadata. See `data/source_scores/README.md`
for the inventory and provenance boundary.

The exact header order is:

```text
hgvs_pro,
wt12_score,wt12_se,wt25_score,wt25_se,wt100_score,wt100_se,wt200_score,wt200_se,
av25_score,av25_se,av100_score,av100_se,av200_score,av200_se,av12_score,av12_se,
aa_pos,alt_aminoacid,wt_aminoacid,pos_aminoacid,str_aa_wt,str_aa_mut,domain
```

The eight assay contexts are `av12`, `av25`, `av100`, `av200`, `wt12`, `wt25`, `wt100`, and `wt200`; each has a score and reported standard error (SE). The eight identity/annotation columns are exactly `hgvs_pro`, `aa_pos`, `alt_aminoacid`, `wt_aminoacid`, `pos_aminoacid`, `str_aa_wt`, `str_aa_mut`, and `domain`.

Terms used by the pipeline:

- **Natural missingness** is an absent value in the authoritative CSV. A **deliberately held-out value** was observed in that CSV and was replaced with missing data by a split generator for evaluation.
- A **mask file** is the source of truth for deliberate holdout: `1` in a score or paired SE field means that field was deliberately held out. Naturally missing entries remain `0` and are not evaluation points. Identity/annotation fields are carried through the mask.
- **Missingness rate** is the fraction of originally observed values deliberately hidden; **saturation** is `100% - missingness rate`.
- A **split** is one seeded realization of deliberate missingness. The established design uses 50 splits per rate; split `S` uses NumPy seed `42 + (S - 1)`.
- **W** (within-map) predicts a held-out target from the same assay map.
- **B1** (source-observed between-map) predicts a held-out target where the source score is available in that split.
- **B0** (source-missing between-map) predicts a held-out target where the source score is unavailable. Decomposition further distinguishes deliberately injected from naturally missing source values.

The regular generator injects the requested fraction independently into every score column and its paired SE, while preserving natural missingness. It writes labels such as `10` for a rate supplied as `10`, `10%`, or `0.1`. The established regular wrappers use `10,20,40,60,80,90`.

The no-double generator injects missingness into one target context at a time; other potential source maps are unchanged but may still contain natural missingness. Its established wrapper supplies raw rates `10,40,80,99,99.9`, producing labels `10,40,80,99,999`. Label `999` therefore means 99.9% missingness and 0.1% saturation; model and loss runners consume the label `999`, while split generation must receive raw `99.9`.

## Run the pipeline

The stages below are ordered. All commands assume the `RUN_ROOT`/`REPO` layout defined above.

### 1. Stage the external full-data copy

Imputation and loss code reads the tracked CSV directly from `data/`. Decomposition and Trp165 preserve their historical `$RUN_ROOT/full_data/...` input contract, so stage an identical external copy before those stages:

```bash
mkdir -p "$RUN_ROOT/full_data"
cp -p "$REPO/data/mthfr_crossAllcontext_domainannotation.csv" \
  "$RUN_ROOT/full_data/mthfr_crossAllcontext_domainannotation.csv"
sha256sum "$RUN_ROOT/full_data/mthfr_crossAllcontext_domainannotation.csv"
```

The digest must be `ed503e4cba97c46cfa5c1be7f2084d9f6ab535bbfe7db101faff146b75a81e4a`. This is a runtime copy, not a second tracked source.

### 2. Generate regular splits and masks

Run from the repository root:

```bash
cd "$REPO"
python imputation/split_generator.py \
  --full-data data/mthfr_crossAllcontext_domainannotation.csv \
  --n-splits 50 \
  --rate 10 --rate 20 --rate 40 --rate 60 --rate 80 --rate 90 \
  --output-dir "$RUN_ROOT/data_splits" \
  --seed 42
```

### 3. Generate no-double-missing splits and masks

Run from the repository root. The raw `99.9` argument is intentionally converted to the `999` path label.

```bash
cd "$REPO"
python imputation/split_generator_nodouble_missing.py \
  --full-data data/mthfr_crossAllcontext_domainannotation.csv \
  --n-splits 50 \
  --rate 10 --rate 40 --rate 80 --rate 99 --rate 99.9 \
  --output-dir "$RUN_ROOT/data_splits_no_double_missing" \
  --seed 42
```

Use repeated `--target CONTEXT` options to generate only selected targets; the default is all eight.

### 4. Submit the Pitt dependency graphs

Both master scripts change into their own directory, but invoking them from the repository root is clearest:

```bash
cd "$REPO"
bash cluster/submit_all.sh
bash cluster/submit_nodouble_all.sh
```

`submit_all.sh` generates regular splits, runs eight model jobs, and then runs regular loss measurement. It evaluates both KNN similarity modes and the required loss stage explicitly measures direct KNN and task-matched Column Mean. `submit_nodouble_all.sh` generates all five no-double labels (`10,40,80,99,999`), runs five between-map model families plus target-only Column Mean as six 40-task arrays (five rates × eight targets), and measures all six families after every model array succeeds.

Individual wrapper mapping:

| Wrapper | Stage |
| --- | --- |
| `cluster/submit_split_generator.sh` | Regular split/mask generation. |
| `cluster/submit_single_ae.sh`, `submit_dual_ae.sh` | Regular SingleAE and DualAE. |
| `cluster/submit_colmean.sh`, `submit_knn.sh`, `submit_pca.sh` | Regular Column Mean, KNN (`diff` and `direct`), and PCA. |
| `cluster/submit_mice.sh`, `submit_mice_rf.sh`, `submit_lmm.sh` | Regular MICE-PMM, MICE-RF, and the R linear/mixed models. |
| `cluster/submit_measure_losses.sh` | Eight required regular loss CSVs, including direct KNN. |
| `cluster/submit_measure_knn_losses.sh` | Optional standalone loss measurement for both KNN modes. |
| `cluster/submit_nodouble_split_generator.sh` | Five-rate no-double split/mask generation. |
| `cluster/submit_nodouble_single_ae.sh`, `submit_nodouble_dual_ae.sh` | No-double SingleAE and DualAE. |
| `cluster/submit_nodouble_mice.sh`, `submit_nodouble_mice_rf.sh`, `submit_nodouble_lmm.sh` | No-double MICE-PMM, MICE-RF, and R linear/mixed models. |
| `cluster/submit_nodouble_colmean.sh` | No-double target-only Column Mean for every target/rate combination. |
| `cluster/submit_nodouble_measure_losses.sh` | Six required no-double loss CSVs, including task-matched Column Mean B1. |

### 5. Run individual models directly

The regular-mask runners for MTHFR, AGXT, CBS and AIRE use the same method, target, rate and split arguments. Examples from the repository root:

```bash
# Preview the full AGXT benchmark (four maps, both directions, all six rates).
python imputation/run_agxt.py all all --rate 10 20 40 60 80 90 --plan

# Fit and score two specific splits at two rates.
python imputation/run_agxt.py single reference_supplemented_b6 --rate 20 40 --split 2 17
python imputation/run_cbs.py rf low_b6 --source all --rate 20 40 --split 2 17
python imputation/run_aire.py all reporter --rate 20 40 --split 2 17
python imputation/run_mthfr.py regression wt12 --source av12 --rate 40 --split 1

# On Pitt, each array task handles one split at the requested rates.
sbatch --array=2,17 cluster/submit_regular_protein.sh agxt all all --rate 20 40
```

- Methods are `mean`, `knn_direct`, `knn_diff`, `pca` (six ranks), `single`, `dual`, `rf`, `pmm`, `regression` (five specifications) and `all`. AIRE offers only mean, kNN, PCA, SingleAE and RF.
- The target `all` selects every context and every applicable ordered map pair. A named AGXT reference-supplemented or CBS high-B6 target keeps the original pilot default of the corresponding low-B6 source plus the within-map self-fit where applicable. Other named targets default to all allowed sources. `--source` overrides pair selection. Within-map methods fit once per target.
- An explicit `--rate` selects all 50 splits unless `--split` is given. Omitting both selects split 1 at 40%. The existing Pitt training/mask banks are read directly. Use `--splits-dir`, `--truth` and `--out-dir` to select other inputs or a separate output root. By default, predictions for each protein go in the `predictions/` directory beside its `data_splits/` directory. On Pitt, the full path is `/net/dali/home/roth/ser219/multiprotein_map_imputation_runs/<protein>/predictions/` for `mthfr`, `agxt`, `cbs`, and `aire`.
- Between backgrounds, the runner pairs a missense or termination variant by residue position and destination (including `Ter`). For each held-out target, B1 requires a retained experimental score for its matched source variant. Paired prediction tables include both HGVS identifiers and context names.
- Each fit is validated and scored before publication. R and autoencoder predictions retain the method-specific historical filenames. Within-map mean, kNN and PCA files are partitioned by method, rate, split and target. The HGVS-aligned RMSE and coverage tables live under `regular_scores/rate_<r>/split_<n>/<method>/<source>_to_<target>.csv`. Each within-map fit is also scored on the same B1 and B0 sets as the corresponding between-map fits. AIRE has W only. `--score-only` rescores the selected saved predictions without a fit.
- The five source-score regressions use the historical R formulas and batch `predict()` calls (`allow.new.levels=TRUE` for mixed models). The split assigns every held-out target to B1 when its paired experimental source was retained and to B0 otherwise. Scores use the finite predictions R actually returned. A genuine R model or prediction error in a selected pair is logged, copied to `regression_error` in the affected model’s CSV, and reported as `r_error` in the metrics. The output retains the observed data, the eligible counts, and the original error message.

#### Collect regular method-level loss tables

For a full Pitt benchmark, submit one protein with the following command. It schedules the six rate arrays and runs the collector once all six succeed.

```bash
bash cluster/submit_regular_with_summaries.sh mthfr
```

Use `agxt`, `cbs`, or `aire` to select another protein. Prediction files and per-fit scores stay in `<protein>/predictions/`. Combined loss tables are published under `<protein>/splits_results_0506/`. The full run root on Pitt is `/net/dali/home/roth/ser219/multiprotein_map_imputation_runs`.

The collector can also run independently on completed scores. Run it on a compute node. By default it checks all 50 splits at all six rates, including every applicable method and direction. A failed or incomplete collection leaves the previous summary snapshot available.

```bash
python postprocessing/collect_regular_losses.py mthfr
```

On Pitt, `bash cluster/submit_regression_rerun.sh PROTEIN NEW_RUN_DIRECTORY` schedules only the five regressions over all 50 splits, six rates, and directed pairs. The final job collects the replacement regression metrics with the existing non-regression results. The destination directory must be new.

For a regression-only rerun, use a separate prediction root to preserve the previous fits. For example, on a compute node the following commands fit one selected split, then collect the full benchmark **after all regression splits and rates have been rerun**.

```bash
python imputation/run_mthfr.py regression all --source all --rate 90 --split 50 --out-dir "$rerun/predictions"
python postprocessing/collect_regular_losses.py mthfr --regression-predictions "$rerun/predictions" --output-dir "$rerun/splits_results_0506"
```

The collector reads all five regressions exclusively from the replacement root and all other methods from the original prediction root(s). It checks consistent truth, masks and pairing across both inputs, and the code fingerprint within each release. When native R errors occur, `regression_errors.csv` identifies affected model/pair/split combinations and their unscored targets. Zero coverage gives undefined RMSE. When plotting methods with failed batches, check their scored coverage before comparing them.

The tables use the historical filenames, task columns, source–target delimiters and scored-point counts. A between-map fit contributes a B1 and a B0 loss. A within-map fit contributes its W loss; Column Mean also exports its task-matched B1/B0 losses. All other matched within-map subsets remain available in the per-fit scores. Regression B0 has zero scored predictions and undefined RMSE. The tables cover held-out **score** loss. Historical training diagnostics and counts that the new scorer does not measure have empty fields. The historical kNN/mean SE-loss rows would require separate SE scoring.

For a pilot, pass `--available --predictions <prediction-root> [<second-root> ...] --output-dir <pilot-summary-dir>`. Each logical input file must come from one root. Partial summaries belong in a separate directory. Column Mean's provenance paths are relative to the common parent of the predictions and split bank (the protein directory for the default production layout). Its `n_points` is the number of targets with a scored prediction.

The Python statistics reader `load_main_results` retains its MTHFR defaults. For a complete regular run of another protein, pass its ordered context names via `contexts=`. Legacy analyses that require MTHFR-specific contexts or no-double-missing results still require their original inputs.

The Python runners accept the options shown below. Run them from the repository root so local imports and output paths are unambiguous:

```bash
cd "$REPO"

# One regular rate; each runner processes splits 1..50.
python imputation/single_ae_runon_splits.py \
  --base-dir "$RUN_ROOT/data_splits" --num-splits 50 --missing-rate 10
python imputation/dual_ae_runon_splits.py \
  --base-dir "$RUN_ROOT/data_splits" --num-splits 50 --missing-rate 10
python imputation/colmean_imputer_runonsplits.py \
  --base-dir "$RUN_ROOT/data_splits" --num-splits 50 --missing-rate 10
python imputation/knn_runon_splits.py \
  --base-dir "$RUN_ROOT/data_splits" --num-splits 50 --missing-rate 10 \
  --matrix BLOSUM100 --k 5 --pos-window 0 --sim_mode direct
python imputation/pca_runon_splits.py \
  --base-dir "$RUN_ROOT/data_splits" --num-splits 50 --missing-rate 10 \
  --n-components 1 2 4 10 20 22

# One no-double target/rate label.
python imputation/single_ae_runon_nodouble_splits.py \
  --base-dir "$RUN_ROOT/data_splits_no_double_missing" \
  --num-splits 50 --missing-rate 999 --target av12
python imputation/dual_ae_runon_nodouble_splits.py \
  --base-dir "$RUN_ROOT/data_splits_no_double_missing" \
  --num-splits 50 --missing-rate 999 --target av12
python imputation/colmean_imputer_runonsplits.py \
  --base-dir "$RUN_ROOT/data_splits_no_double_missing/tgt_av12" \
  --num-splits 50 --missing-rate 999
```

`knn_runon_splits.py` automatically uses `imputation/blosum100.iij` when `--matrix BLOSUM100` is selected and `--matrix-file` is omitted. `--sim_mode diff` ranks by the difference from the wild-type→mutant substitution score; `direct` ranks candidate amino acids directly against the mutant. The statistics pipeline requires the direct-mode loss file.

The R interfaces are positional for MICE and option-based for the linear/mixed runner:

```bash
cd "$REPO"

Rscript imputation/mice_runon_splits.R "$RUN_ROOT/data_splits" 10
Rscript imputation/mice_rf_run_onsplits.R "$RUN_ROOT/data_splits" 10
Rscript imputation/lmm_runon_splits.R \
  --splits_dir "$RUN_ROOT/data_splits" --rate 10 \
  --out_dir "$RUN_ROOT/data_splits"

Rscript imputation/mice_runon_nodouble_splits.R \
  "$RUN_ROOT/data_splits_no_double_missing" 999 av12
Rscript imputation/mice_rf_runon_nodouble_splits.R \
  "$RUN_ROOT/data_splits_no_double_missing" 999 av12
Rscript imputation/lmm_runon_nodouble_splits.R \
  --splits_dir "$RUN_ROOT/data_splits_no_double_missing" \
  --rate 999 --target av12
```

### 6. Measure and collate losses

The regular loss scripts have fixed six-rate scans; the no-double scripts default to all five no-double labels. They read the tracked full-data CSV and the sibling split directories through `imputation/runtime_paths.py`, then publish fixed filenames together in `$RUN_ROOT/splits_results_0506`. Run from the repository root:

```bash
cd "$REPO"

python imputation/singleae_loss_measure.py
python imputation/doubleae_loss_measure.py
python imputation/measure_loss_on_splits_mice.py
python imputation/measure_loss_on_splits_RFmice2.py
python imputation/measure_loss_on_splits_linearmodels.py
python imputation/measure_loss_on_knn_imputer.py --sim_mode direct
python imputation/measure_loss_on_splits_colmean.py \
  --expected-splits 50
python imputation/pca_loss_measure.py

python imputation/loss_measure_singleae_no_double_missing.py
python imputation/loss_measure_dualae_no_double_missing.py
python imputation/loss_measure_mice_no_double_missing.py
python imputation/loss_measure_micerf_no_double_missing.py
python imputation/loss_measure_linearmodels_no_double_missing.py
python imputation/loss_measure_colmean_no_double_missing.py \
  --expected-splits 50
```

The task-matched regular scorer accepts `--full-data`, `--base-dir`, `--run-root`, `--output`, `--rates`, and `--expected-splits`. Its no-double counterpart accepts the same options plus one or more `--target` values. With no overrides they scan all established rates, targets, and split IDs `1..50` and write their fixed filenames under `$RUN_ROOT/splits_results_0506`. The other no-double loss scripts also support `--base-dir`, `--target`, and `--rates`. There is no separate collator: successful execution creates the 14 files expected by statistics in the common directory.

Column Mean is a target-only estimator: it does not use a source map. For each missing target score, `colmean_imputer_runonsplits.py` first uses the mean among training rows in the same amino-acid position (`pos_aminoacid`) group, then falls back to the global training mean for that target score column if the position mean is unavailable. The same target prediction is evaluated for W and reused across every ordered source-to-target B1 or B0 comparison. The target mask identifies deliberate target holdout; the finite or missing source value in the training split, not the mask, classifies that held-out target as B1 or B0. Rows with naturally missing target truth or non-finite predictions are excluded.

### 7. Run variance decomposition

Decomposition reads `$RUN_ROOT/full_data`, regular masks/splits, and the regular prediction layouts. The consolidated wrapper must be invoked through `imputation/decomposition/submit_decomposition.sh`; it internally runs the Python files as `decomposition` modules from `imputation/`.

The following selects the eight primary layouts: SingleAE, DualAE, MICE-PMM, MICE-RF, basic linear, Column Mean, PCA k=1, and direct KNN. `GENERATION_COMMIT` must be the exact commit whose code generated the SingleAE, DualAE, and PCA predictions. The current consolidated history accepts corrected root `09bf3c9fc7e150947015c8ed1c428483936d97e3` or a descendant (and recognizes the legacy corrected roots recorded under Provenance).

```bash
cd "$REPO"
export GENERATION_COMMIT="$(git rev-parse HEAD)"
export DECOMP_OUT="$RUN_ROOT/decomposition_outputs/mar6_primary"
export SPLITS_1_50="$(seq -s, 1 50)"

bash imputation/decomposition/submit_decomposition.sh \
  --run-root "$RUN_ROOT" \
  --output-root "$DECOMP_OUT" \
  --run-id mar6_primary \
  --models single_ae:default,dual_ae:default,mice_pmm:default,mice_rf:default,lmm:basic_linear,column_mean:default,pca:k1,knn:direct \
  --rates 10,20,40,60,80,90 \
  --splits "$SPLITS_1_50" \
  --generation-commit "$GENERATION_COMMIT" \
  --max-concurrent 64
```

Without `--local`, the wrapper submits a shard array, finalizer, and summary job with dependencies. Add `--local` to execute them synchronously. The default output root is `$RUN_ROOT/decomposition_outputs/RUN_ID`; `--output-root` makes the destination explicit. `--development-only` permits unapproved pre-fix output provenance but marks the artifacts non-scientific and is not appropriate for the primary run.

The wrapper automatically executes both summaries. To rerun them manually, work from `imputation/` and invoke modules, not direct file paths:

```bash
cd "$REPO/imputation"
python -m decomposition.summarize_decomposition \
  --stats "$DECOMP_OUT/decomposition_sufficient_stats.csv" \
  --validation "$DECOMP_OUT/decomposition_file_validation.csv" \
  --output-root "$DECOMP_OUT"
python -m decomposition.summarize_split_variability \
  --stats "$DECOMP_OUT/decomposition_sufficient_stats.csv" \
  --output-root "$DECOMP_OUT" --expected-splits 50
```

### 8. Generate manuscript statistics

Both input options point to the same co-located directory because it contains all eight regular and six no-double files. Use a dedicated output directory, not the raw-results directory or its parent:

```bash
cd "$REPO"
mave-stats \
  --results-dir "$RUN_ROOT/splits_results_0506" \
  --nodouble-results-dir "$RUN_ROOT/splits_results_0506" \
  --output-dir "$RUN_ROOT/statistics_outputs" \
  --expected-splits 50 \
  --minimum-completeness 0.95
```

`--results-dir`, `--nodouble-results-dir`, and `--output-dir` are required. `--expected-splits` and `--minimum-completeness` default to `50` and `0.95`.

Without an editable install, the equivalent is:

```bash
PYTHONPATH=statistics/code python -m cli.generate_statistics \
  --results-dir "$RUN_ROOT/splits_results_0506" \
  --nodouble-results-dir "$RUN_ROOT/splits_results_0506" \
  --output-dir "$RUN_ROOT/statistics_outputs" \
  --expected-splits 50 --minimum-completeness 0.95
```

For model `m`, rate `r`, and split `s`, headline RMSE pools eligible held-out cells across context rows before comparing models:

```text
RMSE(m,r,s) = sqrt(sum_i[n_i * RMSE_i^2] / sum_i[n_i])
```

Here `i` indexes pair-level rows, `n_i` is `n_points`, and `n_i * RMSE_i^2` is that row's SSE. Thus a context pair with more eligible cells receives more weight; context pairs are not equally weighted. The runtime performs unpaired, two-sided Mann–Whitney U tests on split-level pooled RMSE arrays, even when split identifiers overlap.

Column Mean is a full competitor in every task where it is scored. Bonferroni correction covers every choose-two comparison in one dataset × task × rate headline family. Context outputs additionally correct every choose-two comparison within each map or ordered source-to-target pair and every valid comparison across all contexts at that rate. The `vs_colmean_*.csv` files are projections of the corresponding unified headline families: they retain the same raw p-value, Bonferroni p-value, and original family size and do not run a second baseline-only test.

| Dataset/task | Methods | Headline comparisons per rate | Context comparisons per rate | Total headline | Total context | Column Mean projection rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular W, six rates | 5 | 10 | 80 (10 × 8 maps) | 60 | 480 | 24 |
| Regular B1, six rates | 10 | 45 | 2,520 (45 × 56 ordered pairs) | 270 | 15,120 | 54 |
| Regular B0, six rates | 5 | 10 | 560 (10 × 56 ordered pairs) | 60 | 3,360 | 24 |
| No-double B1, rates 10, 40, 80, and 99 | 10 | 45 | 2,520 (45 × 56 ordered pairs) | 180 | 10,080 | Not published |
| No-double B1, rate 999 | 7 | 21 | 1,176 (21 × 56 ordered pairs) | 21 | 1,176 | Not published |

The complete no-double headline and context totals are therefore 201 and 11,256 rows. At rate `999`, the seven required methods are SingleAE, DualAE, MICE-PMM, MICE-RF, Basic Linear, 1-Param Nonlinear, and Column Mean.

### 9. Run the focused Trp165 analysis

Trp165 reads the staged `$RUN_ROOT/full_data` copy plus regular masks and predictions. The output directory must not already exist.

```bash
cd "$REPO"
mave-trp165 \
  --run-root "$RUN_ROOT" \
  --output-dir "$RUN_ROOT/trp165_wt_extreme" \
  --rates 10 20 40 60 80 90 \
  --splits 1-50 \
  --repo-commit "$(git rev-parse HEAD)" \
  --source-checksum \
    "data/mthfr_crossAllcontext_domainannotation.csv=ed503e4cba97c46cfa5c1be7f2084d9f6ab535bbfe7db101faff146b75a81e4a"
```

Only `--run-root` and `--output-dir` are required. Rates default to the six regular labels, splits default to `1-50`, and the commit/checksum metadata is optional but recommended for an audited run.

Each `--source-checksum` is `SAFE_RELATIVE_PATH=64_HEX_SHA256` metadata; repeat it to record additional staged source files. Without installation:

```bash
PYTHONPATH=statistics/code python -m cli.analyze_trp165_wt_extremes \
  --run-root "$RUN_ROOT" --output-dir "$RUN_ROOT/trp165_wt_extreme" \
  --rates 10 20 40 60 80 90 --splits 1-50 \
  --repo-commit "$(git rev-parse HEAD)"
```

The Pitt wrapper `statistics/cluster/submit_trp165_wt_extreme_analysis.sh` instead accepts positional `STAGE_ROOT RUN_ROOT OUTPUT_DIR REPO_COMMIT [RATES_CSV] [SPLITS]`, computes checksums for its staged statistics source, and submits the same analysis.

### 10. Generate figures

Figures consume the raw loss directory, no-double loss directory, and the 16 statistics CSVs:

```bash
cd "$REPO"
mave-figures \
  --results-dir "$RUN_ROOT/splits_results_0506" \
  --nodouble-results-dir "$RUN_ROOT/splits_results_0506" \
  --statistics-dir "$RUN_ROOT/statistics_outputs" \
  --output-dir "$RUN_ROOT/figures"
```

All four directory options are required.

Without installation:

```bash
PYTHONPATH=statistics/code python -m cli.generate_figures \
  --results-dir "$RUN_ROOT/splits_results_0506" \
  --nodouble-results-dir "$RUN_ROOT/splits_results_0506" \
  --statistics-dir "$RUN_ROOT/statistics_outputs" \
  --output-dir "$RUN_ROOT/figures"
```

## Generated file contracts

`R` below is a rate label, `S` is a 1-based split, `SRC`/`TGT` are context names, and `K` is a PCA component count.

### Splits and masks

| Producer | Filename/pattern | Granularity | Key contents |
| --- | --- | --- | --- |
| `split_generator.py` | `$RUN_ROOT/data_splits/test_frac_R/train_split_rR_sS.csv` | Rate × split | Same 24-column schema as full data; deliberate score/SE holdouts are missing. |
| `split_generator.py` | `$RUN_ROOT/data_splits/test_frac_R/mask_rR_sS.csv` | Rate × split | `hgvs_pro` and annotations plus 0/1 score/SE fields; `1` identifies deliberate holdout. |
| `split_generator_nodouble_missing.py` | `$RUN_ROOT/data_splits_no_double_missing/tgt_TGT/test_frac_R/train_split_rR_sS.csv` | Target × rate × split | Same 24 columns; deliberate missingness only in `TGT_score` and `TGT_se`. |
| `split_generator_nodouble_missing.py` | `$RUN_ROOT/data_splits_no_double_missing/tgt_TGT/test_frac_R/mask_rR_sS.csv` | Target × rate × split | Only the selected target score/SE can contain holdout markers; natural missingness is not marked. |

### Model predictions

Regular outputs are under `$RUN_ROOT/data_splits`; no-double outputs for the five between-map families plus target-only Column Mean are under `$RUN_ROOT/data_splits_no_double_missing/tgt_TGT` with the same model directory patterns.

| Producer | Directory and filename | Granularity | Key contents |
| --- | --- | --- | --- |
| `colmean_imputer_runonsplits.py` | `mean_imputed_R/split_S/mean_imputed_splitS.csv` | Rate × split, wide | Original columns with missing numeric score/SE fields filled by `pos_aminoacid` group mean, then global column mean. |
| `knn_runon_splits.py` | `blosum_knn_R_BLOSUM100_k5_w0[_direct]/split_S/blosum_knn_imputed_splitS_rR.csv` | Rate × mode × split, wide | Original data plus `CONTEXT_score_imputed`, `CONTEXT_se_imputed`, and corresponding `_method` columns. |
| `pca_runon_splits.py` | `pca_kK_testfracR/split_S/pca_kK_splitS.csv` | Components × rate × split, wide | Original columns with eight score columns reconstructed; SE columns are not PCA targets. |
| `single_ae_runon*_splits.py` | `single_AE3_testfracR/split_S/SRC_to_TGT_singleAE.csv` | Rate × split × ordered pair | `hgvs_pro`, source score, `TGT_imputed`, source/target training flags, relation, and model. Regular includes self-pairs; no-double uses seven sources per target. |
| `dual_ae_runon*_splits.py` | `Dual_AE3_testfracR/split_S/SRC_to_TGT_DualAE.csv` | Rate × split × between-map pair | `hgvs_pro`, source/target train-set scores, source and target imputations, training flags, relation, and model. |
| `mice_runon*_splits.R` | `mice_test_frac_R/split_S/mice_imputed_SRC_to_TGT_splitS_rateR.csv` | Rate × split × between-map pair | `hgvs_pro`, covariates, completed pair score/SE fields, and `map_pair`. |
| `mice_rf_run*split*.R` | `mice_test_rf2_frac_R/split_S/miceRF_imputed_SRC_to_TGT_splitS_rateR.csv` | Rate × split × ordered pair | `hgvs` identifier, covariates, completed pair score/SE fields, and `map_pair`; regular output includes self-pairs and no-double uses seven sources per target. |
| `lmm_runon*_splits.R` | `linear_model_output_R/split_S/{basic_linear,oneparam_linear,full_interaction_linear,full_interaction_mixed,mixed_random}_SRC_score_to_TGT_score_sS_rR.csv` | Model variant × rate × split × between-map pair | `hgvs_pro`, retained covariates, source/target score and available SE fields, filled target predictions, and `map_pair`. |

### Loss inputs required by statistics

All 14 required files are written to `$RUN_ROOT/splits_results_0506`. Rows are generally context/pair × rate × split summaries and include the eligible point counts used for pooled RMSE.

| Producer | Fixed filename | Granularity | Key contents/columns |
| --- | --- | --- | --- |
| `singleae_loss_measure.py` | `single_AE3_rmse_results.csv` | Pair × regular rate × split | `test`, `regression_test_loss`, `double_missing` where applicable; `n_*`, `rate`, `split`, `src-tgt`. |
| `doubleae_loss_measure.py` | `dual_AE3_rmse_results.csv` | Pair × regular rate × split | Regression/double-missing RMSE and counts, `rate`, `split`, `src-tgt`. |
| `measure_loss_on_splits_mice.py` | `mice_loss_measurements_all_splits_rates2.csv` | Pair × regular rate × split | `rmse_regression`, `rmse_double_missing`, counts, `rate`, `split`, `src-tgt`, `model`. |
| `measure_loss_on_splits_RFmice2.py` | `mice_loss_measurements_all_splits_ratesrf2.csv` | Pair × regular rate × split | Adds within-map target RMSE for self-pairs plus regression/double-missing RMSE and counts. |
| `measure_loss_on_splits_linearmodels.py` | `linear_model_loss_measurements_all_splits_rates2.csv` | Linear variant × pair × rate × split | `rmse_test`, `rmse_double_missing`, counts, model, rate, split, and `src-tgt`. |
| `measure_loss_on_knn_imputer.py --sim_mode direct` | `blosum_knn_direct_rmse_all_splits.csv` | Column × regular rate × split | `test_fraction`, `split`, `model_file`, `column`, `loss`, `n_test`, `n_training`. |
| `measure_loss_on_splits_colmean.py` | `column_mean_task_losses_regular.csv` | W map or ordered B1/B0 pair × regular rate × split | Exact ordered columns `dataset,model,rate,split,src,tgt,shift_type,loss_type,rmse,n_points,sse,prediction_file,train_file,mask_file`; 36,000 rows for six rates × 50 splits. |
| `pca_loss_measure.py` | `pca_rmse_results_all.csv` | Context × components × regular rate × split | `test`, `training`, counts, `rate`, `split`, `src-tgt`, `n_components`. |
| `loss_measure_singleae_no_double_missing.py` | `single_AE3_rmse_no_double_missing.csv` | Pair × no-double target/rate/split | Regression RMSE/count plus identifiers and diagnostic buckets. |
| `loss_measure_dualae_no_double_missing.py` | `dual_AE3_rmse_no_double_missing.csv` | Pair × no-double target/rate/split | Regression RMSE/count plus identifiers and diagnostic buckets. |
| `loss_measure_mice_no_double_missing.py` | `mice_loss_no_double_missing.csv` | Pair × no-double target/rate/split | `rmse_regression`, counts, `model`, `target_context`, `rate`, `split`, `src-tgt`. |
| `loss_measure_micerf_no_double_missing.py` | `mice_rf_loss_no_double_missing.csv` | Pair × no-double target/rate/split | Same MICE-style RMSE/count fields for RF. |
| `loss_measure_linearmodels_no_double_missing.py` | `linear_model_loss_no_double_missing.csv` | Linear variant × pair × no-double target/rate/split | `rmse_test`, counts, model, target, rate, split, and `src-tgt`. |
| `loss_measure_colmean_no_double_missing.py` | `column_mean_task_losses_no_double.csv` | Ordered B1 pair × no-double target/rate/split | The same exact ordered 14-column task-loss schema; 14,000 rows for five rates × 50 splits × eight targets × seven sources. |

For both task-loss files, `dataset` is `regular` or `no_double`, `model` is `col_mean`, `shift_type` is `self` or the assay-family transition, and `loss_type` is `within_map`, `regression_test`, or `double_missing` as applicable. `n_points` counts finite eligible held-out targets, `sse` is additive across rows, and the three provenance paths are nonblank run-root-relative paths. The statistics loader requires this exact column order and complete rate/split/context grids.

`pca_loss_measure.py` also writes per-component `pca_kK_rmse_results.csv` files, and standalone difference-mode KNN loss writes `blosum_knn_rmse_all_splits.csv`; neither is among the 14 required statistics inputs.

### Variance decomposition

| Producer | Filename | Granularity | Key contents |
| --- | --- | --- | --- |
| decomposition finalizer | `decomposition_sufficient_stats.csv` | Model variant × rate × split × task/subtype × pair × variant class | Additive `N`, error sums, `SSE`, sum of squared reported target SEs (`Q`), and truth/prediction cross-moments. |
| decomposition finalizer | `decomposition_file_validation.csv` | Logical prediction input | Source path/size/header signature, eligible counts, and `validation_status`. |
| decomposition finalizer | `decomposition_method_counts.csv` | Sufficient-statistic group × KNN method | `prediction_method` and `N`; empty for layouts without method labels. |
| decomposition finalizer/completer | `decomposition_run_manifest.json` | Run | Run root, commits, layout checksum, requested coordinates, shard counts, development flag, timestamps, and status. |
| `summarize_decomposition` | `decomposition_primary_pooled.csv` | Primary model × rate × task/subtype | Cell-pooled additive moments; MSE/RMSE; the combined `tau2_plus_b2_raw` term; its `VR` and `rho` error-component ratios; empirical mean and squared mean error; and calibration metrics. The output does not identify prediction variance and squared bias separately. |
| `summarize_decomposition` | `decomposition_pair_map_pooled.csv` | Model × rate × task/subtype × pair/map | Pair/map-level pooled moments and derived metrics. |
| `summarize_decomposition` | `decomposition_reconciliation.csv` | Requested model/rate/task grouping | Expected versus observed counts and `validation_status`. |
| `summarize_split_variability` | `decomposition_pair_map_by_split.csv` | Model × rate × split × task/subtype × pair/map | Pair/map metrics derived separately per split. |
| `summarize_split_variability` | `decomposition_pair_map_split_summary.csv` | Pair/map stratum across splits | Split count and mean, SD, variance, MCSE, quantiles, and extrema for each metric. |
| `summarize_split_variability` | `decomposition_pooled_by_split.csv` | Model × rate × split × task/subtype | Cell-pooled metrics derived separately per split. |
| `summarize_split_variability` | `decomposition_pooled_split_summary.csv` | Pooled stratum across splits | Across-split mean, SD, variance, MCSE, quantiles, and extrema. |

The decomposition output root also contains an internal task manifest, shard CSVs, and logs; the 11 files above are the final scientific bundle.

### Statistics CSVs

| Producer | Filename | Granularity | Key contents |
| --- | --- | --- | --- |
| `mave-stats` | `nodouble_model_rate_completeness.csv` | Dataset/loss/model/rate | Observed/expected rows and completeness fraction. |
| `mave-stats` | `pairwise_mwu_regression_test.csv` | Rate × model pair | Split counts, RMSE means/medians/differences, U, raw/Bonferroni p, family metadata. |
| `mave-stats` | `pairwise_mwu_double_missing.csv` | Rate × model pair | Same headline schema for regular B0 loss. |
| `mave-stats` | `pairwise_mwu_within_map.csv` | Rate × model pair | Same headline schema for W loss. |
| `mave-stats` | `pairwise_mwu_nodouble_regression_test.csv` | No-double rate × model pair | Same headline schema after completeness filtering. |
| `mave-stats` | `pairwise_mwu_by_context_regression_test.csv` | Rate × context/pair × model pair | Context completeness, U/raw p, within-context and rate-wide Bonferroni p, test status. |
| `mave-stats` | `pairwise_mwu_by_context_double_missing.csv` | Rate × context/pair × model pair | Same context schema for regular B0 loss. |
| `mave-stats` | `pairwise_mwu_by_context_within_map.csv` | Rate × map × model pair | Same context schema for W loss. |
| `mave-stats` | `pairwise_mwu_by_context_nodouble_regression_test.csv` | No-double rate × context/pair × model pair | Same context schema after completeness filtering. |
| `mave-stats` | `rmse_summary_regression_test.csv` | Model × regular rate | Split count, mean/SE RMSE, 95% normal interval, and formatted mean ± SE. |
| `mave-stats` | `rmse_summary_double_missing.csv` | Model × regular rate | Same summary schema for B0 loss. |
| `mave-stats` | `rmse_summary_within_map.csv` | Model × regular rate | Same summary schema for W loss. |
| `mave-stats` | `rmse_summary_nodouble_regression_test.csv` | Model × no-double rate | Same summary schema after completeness filtering. |
| `mave-stats` | `vs_colmean_regression_test.csv` | Rate × model versus Column Mean | Model/baseline split counts, mean/median differences, percent improvement, U and Bonferroni inference. |
| `mave-stats` | `vs_colmean_double_missing.csv` | Rate × model versus Column Mean | Same baseline-comparison schema for B0 loss. |
| `mave-stats` | `vs_colmean_within_map.csv` | Rate × model versus Column Mean | Same baseline-comparison schema for W loss. |

### Trp165 products

| Producer | Filename | Granularity | Key contents |
| --- | --- | --- | --- |
| `mave-trp165` | `trp165_wt_extreme_events.csv` | Method × rate × direction × split × Trp165 variant | Prediction, truth, residual, squared error, saturation, and source file. |
| `mave-trp165` | `trp165_wt_extreme_by_split.csv` | Method × rate × direction × split | `N`, `SSE`, `MSE`, `RMSE`, and status. |
| `mave-trp165` | `trp165_wt_extreme_primary.csv` | Method × rate × direction | Pooled `N`, `SSE`, `MSE`, `RMSE`, rank, and status. |
| `mave-trp165` | `trp165_wt_extreme_column_mean_diagnostics.csv` | Rate × split × target | Observed target count, position/whole-map means, fallback flag, and reference value. |
| `mave-trp165` | `trp165_wt_extreme_manifest.json` | Run | Arguments, commits/checksums, input inventory and coverage, reconciliation, artifact hashes, and timestamps. |

### Figures

`mave-figures` writes every stem as both PNG and SVG and writes `figure_manifest.json` with input/output inventories, hashes, raw-to-published names, and timestamps.

| Producer | Filename pattern | Granularity | Key contents |
| --- | --- | --- | --- |
| `mave-figures` | `fig2_within_map_barchart.{png,svg}` | One figure, two formats | Within-map RMSE bars. |
| `mave-figures` | `fig3_regression_test_barchart.{png,svg}` | One figure, two formats | Source-observed between-map RMSE bars. |
| `mave-figures` | `fig4_double_missing_barchart.{png,svg}` | One figure, two formats | Source-missing between-map RMSE bars. |
| `mave-figures` | `nodouble_regression_test_barchart.{png,svg}` | One figure, two formats | No-double between-map RMSE bars. |
| `mave-figures` | `fig5_coverage_vs_accuracy.{png,svg}` | One figure, two formats | Between-map coverage/accuracy trajectory. |
| `mave-figures` | `fig5b_coverage_vs_accuracy_panels.{png,svg}` | One figure, two formats | Coverage/accuracy panels. |
| `mave-figures` | `fig5c_risk_coverage_curves.{png,svg}` | One figure, two formats | Risk-coverage curves. |
| `mave-figures` | `fig5d_accuracy_composition_panels.{png,svg}` | One figure, two formats | Accuracy-composition panels. |
| `mave-figures` | `fig5e_regime_dominance_heatmap.{png,svg}` | One figure, two formats | Regime-dominance heatmap. |
| `mave-figures` | `fig6_point_composition.{png,svg}` | One figure, two formats | Between-map point composition. |
| `mave-figures` | `fig7_degradation_by_rate.{png,svg}` | One figure, two formats | Performance degradation by rate. |
| `mave-figures` | `fig8_best_rmse_per_saturation.{png,svg}` | One figure, two formats | Best RMSE at each saturation. |
| `mave-figures` | `figS1_pca_k_sensitivity.{png,svg}` | One figure, two formats | PCA component sensitivity. |
| `mave-figures` | `figS2a_pct_improvement_regression_test.{png,svg}` | One figure, two formats | Percent improvement for B1 loss. |
| `mave-figures` | `figS2b_pct_improvement_double_missing.{png,svg}` | One figure, two formats | Percent improvement for B0 loss. |
| `mave-figures` | `figS2c_pct_improvement_within_map.{png,svg}` | One figure, two formats | Percent improvement for W loss. |
| `mave-figures` | `figS3a_regression_test_scatter.{png,svg}` | One figure, two formats | B1 comparison scatter. |
| `mave-figures` | `figS3b_double_missing_scatter.{png,svg}` | One figure, two formats | B0 comparison scatter. |
| `mave-figures` | `figS3c_within_map_scatter.{png,svg}` | One figure, two formats | W comparison scatter. |
| `mave-figures` | `figure_manifest.json` | One run | Figure inventory and provenance record. |
