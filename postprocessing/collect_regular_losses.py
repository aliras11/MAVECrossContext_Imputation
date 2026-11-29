"""Rebuild legacy method-level held-out score tables from regular_scores CSVs."""
import argparse
import csv
import math
import os
import shutil
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "imputation"))
sys.path.insert(0, str(ROOT / "statistics/code"))
from protein_profiles import CONTEXTS, PCA_RANKS, RATES, REGRESSIONS
from protein_runner import BANK, metric_path, outputs, tasks
from mave_statistics.loaders import _shift_type

SINGLE = "single_AE3_rmse_results.csv"
DUAL = "dual_AE3_rmse_results.csv"
PMM = "mice_loss_measurements_all_splits_rates2.csv"
RF = "mice_loss_measurements_all_splits_ratesrf2.csv"
LINEAR = "linear_model_loss_measurements_all_splits_rates2.csv"
PCA = "pca_rmse_results_all.csv"
MEAN = "column_mean_task_losses_regular.csv"
COLUMN = {"mean": "col_mean_imputed_results.csv", "knn_direct": "blosum_knn_direct_rmse_all_splits.csv",
          "knn_diff": "blosum_knn_rmse_all_splits.csv"}
AE_COUNTS = "n_double_missing n_no_src_prediction n_regression_test_loss"
R_COUNTS = "n_training n_regression_test_loss n_double_missing n_no_src_prediction"
SCHEMAS = {
    SINGLE: "test training rmse_non_training n_test n_training rate split src-tgt num_test_points_for_tgt double_missing no_src_prediction regression_test_loss " + AE_COUNTS,
    DUAL: "double_missing no_src_prediction regression_test_loss training rmse_non_training " + AE_COUNTS + " n_training rate split src-tgt num_test_points_for_tgt",
    PMM: "rmse_regression rmse_train rmse_double_missing rmse_src_missing_only rate split src-tgt model num_test_points_for_tgt " + R_COUNTS,
    RF: "rmse_regression rmse_train rmse_double_missing rmse_src_missing_only rmse_within_map_tgt rate split src-tgt model num_test_points_for_tgt n_test " + R_COUNTS,
    LINEAR: "rmse_test rmse_train rmse_double_missing rmse_src_missing_only rate split src-tgt model num_test_points_for_tgt " + R_COUNTS,
    MEAN: "dataset model rate split src tgt shift_type loss_type rmse n_points sse prediction_file train_file mask_file",
}
for name in [PCA, *(f"pca_k{k}_rmse_results.csv" for k in PCA_RANKS)]:
    SCHEMAS[name] = "test training n_test n_training rate split src-tgt n_components"
for name in COLUMN.values():
    SCHEMAS[name] = "test_fraction split model_file metric column loss n_test n_training"


def export_fit(writers, model, source, target, rows, prediction, train, mask):
    """One legacy wide row per fit. Matched within-fit subsets have their own Column Mean schema."""
    base = {"rate": rows[0]["rate"], "split": rows[0]["split"]}
    if model == "mean":
        for r in rows:
            other, task = r["evaluation_source"], r["task"]
            writers[MEAN].writerow(dict(base, dataset="regular", model="col_mean", src=other, tgt=target,
                shift_type=_shift_type(other, target), loss_type={"W":"within_map", "B1":"regression_test", "B0":"double_missing"}[task],
                rmse=r["rmse"], n_points=r["n"], sse=r["sse"], prediction_file=prediction, train_file=train, mask_file=mask))
    scores = {r["task"]:r for r in rows if r["evaluation_source"] == source}
    within = source == target
    if model in COLUMN:
        w = scores["W"]
        column = target + ("_score" if model == "mean" else "_score_imputed")
        writers[COLUMN[model]].writerow(dict(test_fraction=base["rate"], split=base["split"],
            model_file=prediction.name, metric="rmse", column=column, loss=w["rmse"], n_test=w["n"]))
        return
    ae = model in ("single", "dual")
    pca = model.startswith("pca_k")
    base["src-tgt"] = source + ("-to-" if ae or pca else "->") + target
    if pca:
        k = int(model.removeprefix("pca_k"))
        base.update(test=scores["W"]["rmse"], n_test=scores["W"]["n"], n_components=k)
        for name in (PCA, f"pca_k{k}_rmse_results.csv"):
            writers[name].writerow(base)
        return
    if ae:
        name = SINGLE if model == "single" else DUAL
    elif model in REGRESSIONS:
        name = LINEAR
        base["model"] = model
    else:
        name, base["model"] = (PMM, "mice") if model == "pmm" else (RF, "mice_rf")
    if within:
        w = scores["W"]
        base.update(n_test=w["n"])
        base["test" if ae else "rmse_within_map_tgt"] = w["rmse"]
        if ae:
            base["rmse_non_training"] = w["rmse"]
        else:
            base["num_test_points_for_tgt"] = w["n"]
    else:
        b1, b0 = scores["B1"], scores["B0"]
        b1_column = "regression_test_loss" if ae else ("rmse_test" if name == LINEAR else "rmse_regression")
        base[b1_column] = b1["rmse"]
        base["double_missing" if ae else "rmse_double_missing"] = b0["rmse"]
        base.update(n_regression_test_loss=b1["n"], n_double_missing=b0["n"])
        if ae:
            n = int(b1["n"]) + int(b0["n"])
            if n:
                base["rmse_non_training"] = math.sqrt((float(b1["sse"])+float(b0["sse"]))/n)
    writers[name].writerow(base)


def expected_files(protein, rate, split):
    result = defaultdict(dict)
    for method, target, sources in tasks(protein, "all", "all", ["all"]):
        for model, source, pred in outputs(method, target, sources, rate, split):
            path = metric_path(method, source, target, rate, split)
            result[path][model] = (source, target, pred)
    return result


def read_fit_file(path, specs, contexts, protein, rate, split, fingerprints, release):
    grouped = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            if model not in specs:
                raise ValueError(f"{path}: unexpected model {model!r}")
            src, tgt, _ = specs[model]
            identity = (protein, str(rate), str(split), src, tgt, "W" if src == tgt else "B")
            if tuple(row[key] for key in ("protein", "rate", "split", "source", "target", "fit")) != identity:
                raise ValueError(f"{path}: inconsistent fit identity")
            for scope, keys in ((release, ("code_sha256",)),
                                ("paired truth", ("pairing_schema","truth_sha256")),
                                ((rate,split), ("train_sha256","mask_sha256"))):
                values = tuple(row[k] for k in keys)
                if not all(values) or fingerprints.setdefault(scope, values) != values:
                    raise ValueError(f"{path}: inconsistent {scope} provenance")
            n, eligible = int(row["n"]), int(row["eligible"])
            rmse, sse = float(row["rmse"]), float(row["sse"])
            if not 0 <= n <= eligible or not math.isfinite(sse) or sse < 0:
                raise ValueError(f"{path}: invalid coverage or SSE")
            if n:
                if rmse < 0 or not math.isclose(rmse, math.sqrt(sse/n), rel_tol=1e-10, abs_tol=1e-14):
                    raise ValueError(f"{path}: RMSE differs from SSE and scored count")
            elif not math.isnan(rmse) or sse != 0:
                raise ValueError(f"{path}: invalid empty loss")
            grouped[model].append(row)
    for model,(src,tgt,_) in specs.items():
        expected = {(src,"B1"),(src,"B0")} if src != tgt else (
            {(tgt,"W")} | {(c,t) for c in contexts if c != tgt for t in ("B1","B0")})
        group = grouped[model]
        if {(r["evaluation_source"],r["task"]) for r in group} != expected or len(group) != len(expected):
            raise ValueError(f"{path}: incomplete or duplicate task rows for {model}")
        if len({r["prediction_sha256"] for r in group}) != 1 or not group[0]["prediction_sha256"]:
            raise ValueError(f"{path}: inconsistent prediction fingerprint for {model}")
    return grouped


def regression_error(path, rows, *, rerun):
    """Check native fit outcomes and return one record per failed model and pair."""
    by_task = {row["task"]: row for row in rows}
    b1, b0 = by_task["B1"], by_task["B0"]
    if rerun:
        for row in rows:
            if row.get("fit_provenance") != "new_fit":
                raise ValueError(f"{path}: missing new_fit provenance for {row['model']}")
            if not row.get("status") or row.get("r_error") is None:
                raise ValueError(f"{path}: replacement regression requires status and r_error")
            if row.get("unsupported") != str(int(row["eligible"]) - int(row["n"])):
                raise ValueError(f"{path}: inconsistent unsupported coverage for {row['model']}")
        if int(b0["n"]):
            raise ValueError(f"{path}: regression predicted source-missing B0 targets")

    if not any(row.get("status") == "r_error" or row.get("r_error") for row in rows):
        return None
    message = b1.get("r_error") or ""
    if not message.strip() or any(row.get("status") != "r_error" or row.get("r_error") != message
                                  or int(row["n"]) != 0 for row in rows):
        raise ValueError(f"{path}: inconsistent native R error for {b1['model']}")
    return dict(method=b1["model"], rate=b1["rate"], split=b1["split"], source=b1["source"],
                target=b1["target"], b1_eligible=b1["eligible"], b1_predicted=b1["n"],
                b0_eligible=b0["eligible"], b0_predicted=b0["n"], r_error=message)


def collect(protein, prediction_roots, split_dir, output_dir, rates=RATES, splits=range(1,51),
            available=False, regression_predictions=None):
    roots = [Path(root).resolve() for root in prediction_roots]
    replacement = Path(regression_predictions).resolve() if regression_predictions is not None else None
    if replacement is not None and available:
        raise ValueError("Regression replacement requires the complete grid")
    bank = Path(split_dir).resolve()
    run_root = Path(os.path.commonpath([bank, *roots]))
    dest = Path(output_dir).absolute()
    if dest.exists() and not dest.is_symlink():
        raise ValueError(f"Choose a new summary directory; {dest} already contains other files")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    fit_count = 0
    fingerprints = {}
    try:
        with ExitStack() as stack:
            writers = {}
            error_writer = None
            for name, columns in SCHEMAS.items():
                out = stack.enter_context((stage/name).open("w", newline=""))
                writers[name] = csv.DictWriter(out, fieldnames=columns.split())
                writers[name].writeheader()
            for rate in rates:
                for split in splits:
                    folder = Path("regular_scores",f"rate_{rate}", f"split_{split}")
                    files = {}
                    for root in roots:
                        for f in (root/folder).glob("*/*.csv"):
                            if replacement is not None and f.parent.name == "regression":
                                continue
                            rel = f.relative_to(root)
                            if rel in files:
                                raise ValueError(f"Duplicate metric file across inputs: {rel}")
                            files[rel] = root
                    if replacement is not None:
                        for f in (replacement/folder/"regression").glob("*.csv"):
                            files[f.relative_to(replacement)] = replacement
                    specs = expected_files(protein, rate, split)
                    missing, extra = specs.keys()-files.keys(), files.keys()-specs.keys()
                    if extra or (missing and not available):
                        raise ValueError(f"{protein} rate {rate} split {split}: {len(missing)} missing and {len(extra)} unexpected metric files")
                    name = f"r{rate}_s{split}.csv"
                    train = (bank/f"test_frac_{rate}"/("train_split_"+name)).relative_to(run_root)
                    mask = train.with_name("mask_"+name)
                    eligible_by_pair = {}
                    for rel, root in sorted(files.items()):
                        models = specs[rel]
                        rerun = replacement is not None and rel.parent.name == "regression"
                        release = "regression release" if rerun else "release"
                        grouped = read_fit_file(root/rel, models, CONTEXTS[protein], protein, rate, split,
                                                fingerprints, release)
                        for model, (src,tgt,pred) in models.items():
                            if replacement is not None and (model == "dual" or rerun):
                                # DualAE scored the same B1/B0 masks in the original run.
                                eligible = {r["task"]: int(r["eligible"]) for r in grouped[model]}
                                if eligible_by_pair.setdefault((src, tgt), eligible) != eligible:
                                    raise ValueError(f"{root/rel}: B1/B0 eligible counts differ for {model}")
                            if model in REGRESSIONS:
                                error = regression_error(root/rel, grouped[model], rerun=rerun)
                                if error:
                                    if error_writer is None:
                                        stream = stack.enter_context((stage/"regression_errors.csv").open("w", newline=""))
                                        error_writer = csv.DictWriter(stream, fieldnames=error.keys())
                                        error_writer.writeheader()
                                    error_writer.writerow(error)
                            prediction = Path(os.path.relpath(root/pred, run_root))
                            export_fit(writers, model, src, tgt, grouped[model], prediction, train, mask)
                            fit_count += 1
        if not fit_count:
            raise ValueError("No scored fits found")
        # A reader sees a complete snapshot, even on a retry. Old snapshots remain readable.
        with TemporaryDirectory(dir=dest.parent) as temp:
            link = Path(temp)/"current"
            link.symlink_to(stage.name)
            link.replace(dest)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return fit_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protein", choices=CONTEXTS)
    parser.add_argument("--predictions", type=Path, nargs="+", help="Existing prediction root(s) containing regular_scores.")
    parser.add_argument("--regression-predictions", type=Path,
                        help="Use every regression score from this rerun. Other methods use --predictions.")
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--available", action="store_true", help="Collect a partial validation grid into a separate explicit directory.")
    args = parser.parse_args()
    root = BANK / args.protein
    out = args.output_dir or root/"splits_results_0506"
    if args.available and (not args.output_dir or out.absolute() == (root/"splits_results_0506").absolute()):
        parser.error("--available requires a separate --output-dir")
    count = collect(args.protein, args.predictions or [root/"predictions"], args.splits_dir or root/"data_splits",
                    out, available=args.available, regression_predictions=args.regression_predictions)
    print(f"{args.protein}: collected {count} scored fits into {out}")


if __name__ == "__main__":
    main()
