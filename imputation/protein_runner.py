"""Fit and score the regular random-mask benchmark using a protein's assay maps."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from protein_profiles import BETWEEN, CONTEXTS, PCA_RANKS, PILOT_SOURCE, RATES, REGRESSIONS, SELF_OR_BETWEEN, WITHIN

HERE = Path(__file__).resolve().parent
BANK = Path("/net/dali/home/roth/ser219/multiprotein_map_imputation_runs")
HIST = Path("/net/dali/home/roth/ser219/imputation_mthfr_run_mar6")


def outputs(method, target, sources, rate, split):
    """Yield model, source, and relative prediction path with the original R/AE filenames."""
    part = f"split_{split}"
    if method in WITHIN:
        names = [f"pca_k{k}" for k in PCA_RANKS] if method == "pca" else [method]
        for name in names:
            yield name, target, Path("within", name, f"test_frac_{rate}", part, target + ".csv")
        return
    for source in sources:
        pair = f"{source}_to_{target}"
        if method in ("single", "dual"):
            prefix, name = ("single_AE3", "singleAE") if method == "single" else ("Dual_AE3", "DualAE")
            yield method, source, Path(f"{prefix}_testfrac{rate}", part, f"{pair}_{name}.csv")
        elif method in ("rf", "pmm"):
            folder, name = ("mice_test_rf2", "miceRF") if method == "rf" else ("mice_test", "mice")
            yield method, source, Path(f"{folder}_frac_{rate}", part,
                                       f"{name}_imputed_{pair}_split{split}_rate{rate}.csv")
        else:
            for model in REGRESSIONS:
                yield model, source, Path(f"linear_model_output_{rate}", part,
                        f"{model}_{source}_score_to_{target}_score_s{split}_r{rate}.csv")


def tasks(protein, method_selection, target_selection, source_selection):
    contexts = list(CONTEXTS[protein])
    allowed = WITHIN + SELF_OR_BETWEEN + (BETWEEN if len(contexts) > 1 else ())
    methods = allowed if method_selection == "all" else [method_selection]
    targets = contexts if target_selection == "all" else [target_selection]
    for target in targets:
        default = PILOT_SOURCE.get((protein, target))
        if source_selection:
            sources = contexts if source_selection == ["all"] else list(dict.fromkeys(source_selection))
        elif target_selection != "all" and default:
            sources = [default, target]
        else:
            sources = contexts
        for method in methods:
            if method in WITHIN:
                selected = [target]
            elif method in BETWEEN:
                selected = [s for s in sources if s != target]
            else:
                selected = sources
            if selected:
                yield method, target, selected


def fit(method, data, bank, target, sources, sequences, stage, rate, split):
    if method in ("regression", "rf", "pmm"):
        from r_pair_runner import fit_r
        fit_r(method, data, bank, target, sources, stage, rate, split)
    else:
        from protein_models import fit_python
        fit_python(data.train, method, target, sources, sequences, stage, rate, split,
                   layouts=data.layouts)


def process_task(method, target, sources, protein, sequences, bank, out, rate, split, data, hashes, score_only):
    from regular_scoring import score_output

    with TemporaryDirectory(dir=out, prefix=f".{method}_r{rate}_s{split}_") as tmp:
        stage = Path(tmp)
        if not score_only:
            fit(method, data, bank, target, sources, sequences, stage, rate, split)
        publish = []
        rows_by_source = {}
        for model, source, relative in outputs(method, target, sources, rate, split):
            prediction = (out if score_only else stage) / relative
            if not prediction.is_file():
                raise RuntimeError(f"Missing {protein} prediction: {prediction}")
            fingerprint = dict(**hashes, prediction_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest())
            provenance = "new_fit"
            if score_only:
                previous = out / metric_path(method, source, target, rate, split)
                if not previous.is_file():
                    raise ValueError(f"Missing pairing-aware fit provenance: {previous}")
                with previous.open(newline="") as stream:
                    saved = next((row for row in csv.DictReader(stream) if row.get("model") == model), None)
                if saved is None or any(saved.get(k) != v for k, v in hashes.items()):
                    raise ValueError(f"Score record or input/prediction checksum differs: {previous}")
                if saved.get("prediction_sha256") != fingerprint["prediction_sha256"]:
                    raise ValueError(f"Prediction checksum differs: {prediction}")
                if saved.get("fit_provenance") != "new_fit":
                    raise ValueError(f"Missing or invalid pairing-aware fit provenance: {previous}")
                provenance = saved["fit_provenance"]
            metrics = score_output(data, prediction, model, source, target, CONTEXTS[protein],
                                   estimable_only=True)
            for row in metrics:
                row.update(protein=protein, rate=rate, split=split, fit_provenance=provenance, **fingerprint)
            rows_by_source.setdefault(source, []).extend(metrics)
            if not score_only:
                publish.append(relative)
        for source, rows in rows_by_source.items():
            relative = metric_path(method, source, target, rate, split)
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            publish.append(relative)
        for relative in publish:
            final = out / relative
            final.parent.mkdir(parents=True, exist_ok=True)
            (stage / relative).replace(final)


def metric_path(method, source, target, rate, split):
    return Path("regular_scores", f"rate_{rate}", f"split_{split}", method, f"{source}_to_{target}.csv")


def run(protein):
    contexts = CONTEXTS[protein]
    methods = WITHIN + SELF_OR_BETWEEN + (BETWEEN if len(contexts) > 1 else ())
    parser = argparse.ArgumentParser(description=f"Regular-mask imputation and scoring for {protein.upper()}.")
    parser.add_argument("method", choices=(*methods, "all"))
    parser.add_argument("target", choices=(*contexts, "all"))
    parser.add_argument("--source", nargs="+", choices=(*contexts, "all"),
                        help="Specific source maps for pair methods, or all sources.")
    parser.add_argument("--rate", type=int, choices=RATES, nargs="+",
                        help="One or more missingness percentages; an explicit rate defaults to all 50 splits.")
    parser.add_argument("--split", type=int, nargs="+", metavar="N", help="Split IDs 1–50.")
    default_bank = BANK / protein / "data_splits"
    parser.add_argument("--splits-dir", type=Path, default=default_bank)
    parser.add_argument("--out-dir", type=Path, help="Prediction and metric root.")
    parser.add_argument("--truth", type=Path, help="Full annotated assay CSV used for scoring.")
    parser.add_argument("--score-only", action="store_true", help="Score existing selected prediction files.")
    parser.add_argument("--plan", action="store_true", help="Print the selected work without fitting or scoring.")
    args = parser.parse_args()
    rates = list(dict.fromkeys(args.rate or [40]))
    splits = list(dict.fromkeys(args.split or (range(1, 51) if args.rate else [1])))
    if any(n < 1 or n > 50 for n in splits):
        parser.error("--split must contain IDs between 1 and 50")
    if args.source and "all" in args.source and args.source != ["all"]:
        parser.error("--source all must be used on its own")
    jobs = list(tasks(protein, args.method, args.target, args.source))
    if not jobs:
        parser.error("This method requires distinct source and target contexts")
    count = sum(1 for m, t, src in jobs for _ in outputs(m, t, src, rates[0], splits[0]))
    print(f"{protein.upper()}: {count} outputs per split × {len(rates)} rates × {len(splits)} splits"
          f" = {count * len(rates) * len(splits)} total", flush=True)
    if args.plan:
        for method, target, sources in jobs:
            print(f"  {method}: {','.join(sources)} -> {target}")
        return

    bank = args.splits_dir.resolve()
    out = (args.out_dir or bank.parent / "predictions").resolve()
    if out == (HIST / "data_splits").resolve():
        parser.error("Choose an output directory separate from the historical MTHFR predictions.")
    inputs = [(rate, n, bank / f"test_frac_{rate}" / f"train_split_r{rate}_s{n}.csv",
               bank / f"test_frac_{rate}" / f"mask_r{rate}_s{n}.csv") for rate in rates for n in splits]
    for column, label in [(2, "training split"), (3, "holdout mask")]:
        for item in inputs:
            if not item[column].is_file():
                parser.error(f"Missing requested {label}: {item[column]}")
    name = ("mthfr_crossAllcontext_domainannotation.csv" if protein == "mthfr"
            else f"{protein}_crossAllcontext_domainannotation_new.csv")
    truth = args.truth or bank.parent / "full_data" / name
    if not truth.is_file():
        parser.error(f"Missing full assay table: {truth}. Set --truth to its path.")
    from regular_scoring import load_split
    sequences = {}
    for context, fasta in contexts.items():
        lines = (HERE / "sequences" / f"{fasta}.fasta").read_text().splitlines()
        sequences[context] = "".join(lines[1:])
    truth_sha = hashlib.sha256(truth.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    code_sha = hashlib.sha256()
    code_files = sorted([*HERE.glob("*.py"), *HERE.glob("*.R"), *HERE.glob("*.iij"),
                         *HERE.glob("sequences/*.fasta")])
    for path in code_files:
        code_sha.update(str(path.relative_to(HERE)).encode() + b"\0")
        code_sha.update(path.read_bytes())
    layouts = None
    for rate, n, train, mask in inputs:
        data = load_split(truth, train, mask, contexts)
        layouts = data.set_pairing(sequences, layouts)
        hashes = dict(pairing_schema="position_destination_missense_stop_v1", code_sha256=code_sha.hexdigest(),
                      truth_sha256=truth_sha, train_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
                      mask_sha256=hashlib.sha256(mask.read_bytes()).hexdigest())
        for method, target, sources in jobs:
            process_task(method, target, sources, protein, sequences, bank, out, rate, n, data,
                         hashes, args.score_only)
        print(f"{protein.upper()} rate {rate} split {n}: scored {count} outputs under {out}", flush=True)
