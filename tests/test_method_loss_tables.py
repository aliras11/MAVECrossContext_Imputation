"""Round-trip legacy regular-loss tables using the production statistics reader."""
import csv
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"postprocessing"))
from collect_regular_losses import collect, expected_files, COLUMN, SINGLE, MEAN, LINEAR
from protein_profiles import CONTEXTS, REGRESSIONS
from mave_statistics.loaders import load_main_results


def write_score_grid(protein, root, *, regressions_only=False, release="release", regression_b1=1):
    contexts = CONTEXTS[protein]
    values = {"W": (2, 3), "B1": (1, 4), "B0": (3, 2)}
    for rel, models in expected_files(protein, 40, 1).items():
        if regressions_only and rel.parent.name != "regression":
            continue
        path = root / rel
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",newline="") as out:
            writer = None
            for model,(src,tgt,_) in models.items():
                groups = [(src,"B1"),(src,"B0")] if src!=tgt else (
                    [(tgt,"W")] + [(c,t) for c in contexts if c!=tgt for t in ("B1","B0")])
                for other,task in groups:
                    loss,n = values[task]
                    eligible = 11 if task == "B0" else 7
                    if model in REGRESSIONS and task == "B0":
                        n,loss=0,float("nan")
                    elif model in REGRESSIONS and task == "B1":
                        loss = regression_b1
                    row=dict(protein=protein, rate=40, split=1, source=src, target=tgt,
                             evaluation_source=other, task=task, fit="W" if src==tgt else "B",
                             model=model,rmse=loss,n=n,eligible=eligible,sse=loss*loss*n if n else 0,
                             status="partial_fit_support" if n else "source_required",
                             unsupported=eligible-n, r_error="", fit_provenance="new_fit",
                             code_sha256=release,pairing_schema="paired",truth_sha256="truth",
                             train_sha256="masked",mask_sha256="mask",prediction_sha256=model)
                    if not regressions_only:
                        del row["r_error"]  # Historical score files predate native condition reporting.
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


def update_score_file(path, change):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        change(row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def regression_overlay(tmp_path):
    original = tmp_path / "published" / "predictions"
    rerun = tmp_path / "rerun"
    write_score_grid("cbs", original)
    write_score_grid("cbs", rerun, regressions_only=True, release="fresh-code", regression_b1=5)
    return original, rerun


def collect_cbs(tmp_path, original, **options):
    dest = tmp_path / "summaries"
    count = collect("cbs", [original], original.parent / "data_splits", dest,
                    rates=[40], splits=[1], **options)
    assert count == 40
    return dest


def test_explicit_overlay_exports_only_fresh_regressions_and_preserves_other_tables(tmp_path, regression_overlay):
    original, rerun = regression_overlay
    baseline = collect_cbs(tmp_path, original).resolve()
    dest = collect_cbs(tmp_path, original, regression_predictions=rerun)
    regression = pd.read_csv(dest / LINEAR)
    assert len(regression) == 10
    assert set(regression.model) == set(REGRESSIONS)
    assert regression.rmse_test.eq(5).all()
    assert regression.n_regression_test_loss.eq(4).all()
    assert regression.rmse_double_missing.isna().all()
    for published in baseline.glob("*.csv"):
        if published.name != LINEAR:
            assert published.read_bytes() == (dest / published.name).read_bytes()
    assert not (dest / "regression_errors.csv").exists()


def test_missing_replacement_never_falls_back_to_old_regression(tmp_path, regression_overlay):
    original, rerun = regression_overlay
    next(rerun.rglob("regression/*.csv")).unlink()
    with pytest.raises(ValueError, match="missing"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


@pytest.mark.parametrize("column", ["mask_sha256", "train_sha256", "truth_sha256", "pairing_schema"])
def test_overlay_rejects_disagreement_between_original_and_replacement(tmp_path, regression_overlay, column):
    original, rerun = regression_overlay
    for path in rerun.rglob("regression/*.csv"):
        update_score_file(path, lambda row: row.update({column: "mismatch"}))
    with pytest.raises(ValueError, match="provenance"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


@pytest.mark.parametrize("family", ["regression", "mean"])
def test_overlay_requires_one_code_release_per_source(tmp_path, regression_overlay, family):
    original, rerun = regression_overlay
    root = rerun if family == "regression" else original
    update_score_file(next(root.rglob(f"{family}/*.csv")), lambda row: row.update(code_sha256="third-code"))
    with pytest.raises(ValueError, match="provenance"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


def test_single_release_default_rejects_mixed_regression_code(tmp_path, regression_overlay):
    original, _ = regression_overlay
    for path in original.rglob("regression/*.csv"):
        update_score_file(path, lambda row: row.update(code_sha256="other-code"))
    with pytest.raises(ValueError, match="provenance"):
        collect_cbs(tmp_path, original)


def test_native_error_is_exported_once_and_other_fits_keep_their_measured_loss(tmp_path, regression_overlay):
    original, rerun = regression_overlay
    path = next(rerun.rglob("regression/low_b6_to_high_b6.csv"))
    condition = "contrasts can be applied only to factors with 2 or more levels"

    def fail_interaction(row):
        if row["model"] == "full_interaction_mixed":
            row.update(status="r_error", r_error=condition, n=0, unsupported=row["eligible"],
                       sse=0, rmse="nan")

    update_score_file(path, fail_interaction)
    dest = collect_cbs(tmp_path, original, regression_predictions=rerun)
    errors = pd.read_csv(dest / "regression_errors.csv")
    assert errors.to_dict("records") == [dict(method="full_interaction_mixed", rate=40, split=1,
        source="low_b6", target="high_b6", b1_eligible=7, b1_predicted=0,
        b0_eligible=11, b0_predicted=0, r_error=condition)]
    regression = pd.read_csv(dest / LINEAR)
    failed = regression.model.eq("full_interaction_mixed") & regression["src-tgt"].eq("low_b6->high_b6")
    assert failed.sum() == 1
    assert regression.loc[failed, ["rmse_test", "rmse_double_missing"]].isna().all().all()
    assert regression.loc[failed, ["n_regression_test_loss", "n_double_missing"]].eq(0).all().all()
    assert regression.loc[~failed, "rmse_test"].eq(5).all()


@pytest.mark.parametrize(("changes", "error"), [
    ({"fit_provenance": "rescored"}, "provenance"),
    ({"unsupported": "4"}, "coverage"),
    ({"status": "r_error", "r_error": "singular"}, "error"),
    ({"r_error": "unreported condition"}, "error"),
    ({"status": "r_error", "r_error": ""}, "error"),
    ({"n": "0", "rmse": "5", "sse": "0"}, "empty loss"),
])
def test_overlay_rejects_invalid_regression_scores(tmp_path, regression_overlay, changes, error):
    original, rerun = regression_overlay
    def change_basic_b1(row):
        if row["model"] == "basic_linear" and row["task"] == "B1":
            row.update(changes)
    update_score_file(next(rerun.rglob("regression/*.csv")), change_basic_b1)
    with pytest.raises(ValueError, match=error):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


def test_overlay_rejects_finite_source_missing_regression_predictions(tmp_path, regression_overlay):
    original, rerun = regression_overlay
    def impute_b0(row):
        if row["model"] == "oneparam_linear" and row["task"] == "B0":
            row.update(n=1, rmse=2, sse=4, unsupported=10, status="partial_fit_support")
    update_score_file(next(rerun.rglob("regression/*.csv")), impute_b0)
    with pytest.raises(ValueError, match="B0"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


@pytest.mark.parametrize("b0_error", ["", "different error"])
def test_error_must_describe_same_failed_fit_for_both_tasks(tmp_path, regression_overlay, b0_error):
    original, rerun = regression_overlay
    def inconsistent_error(row):
        if row["model"] == "mixed_random":
            message = "native condition" if row["task"] == "B1" else b0_error
            row.update(status="r_error" if message else "source_required", r_error=message,
                       n=0, unsupported=row["eligible"], rmse="nan", sse=0)
    update_score_file(next(rerun.rglob("regression/*.csv")), inconsistent_error)
    with pytest.raises(ValueError, match="error"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


def test_overlay_requires_new_scorer_condition_field(tmp_path, regression_overlay):
    original, rerun = regression_overlay
    file = next(rerun.rglob("regression/*.csv"))
    update_score_file(file, lambda row: row.pop("r_error"))
    with pytest.raises(ValueError, match="r_error"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


@pytest.mark.parametrize(("models", "task"), [(REGRESSIONS, "B1"), (["mixed_random"], "B0")])
def test_overlay_requires_original_task_denominators_for_each_model(tmp_path, regression_overlay, models, task):
    original, rerun = regression_overlay
    def change_eligible(row):
        if row["model"] in models and row["task"] == task:
            row.update(eligible=int(row["eligible"]) + 1, unsupported=int(row["unsupported"]) + 1)
    update_score_file(next(rerun.rglob("regression/*.csv")), change_eligible)
    with pytest.raises(ValueError, match="eligible"):
        collect_cbs(tmp_path, original, regression_predictions=rerun)


@pytest.mark.parametrize("protein",["mthfr","agxt","cbs","aire"])
def test_reader_round_trip(protein,tmp_path):
    pred=tmp_path/"predictions"
    dest=tmp_path/"splits_results_0506"
    write_score_grid(protein,pred)
    count=collect(protein,[pred],tmp_path/"data_splits",dest,rates=[40],splits=[1])
    assert count == {"mthfr":592,"agxt":152,"cbs":40,"aire":11}[protein]
    contexts=tuple(CONTEXTS[protein])
    rows=load_main_results(dest,expected_splits=1,contexts=contexts,rates=(40,))
    w=rows[rows.loss_type.eq("within_map")]
    assert set(w.rmse)=={2} and set(w.n_points)=={3}
    assert len(w)==len(contexts)*10  # mean, kNN-direct, six PCA ranks, singleAE and RF
    if len(contexts)>1:
        b1=rows[rows.loss_type.eq("regression_test")]
        b0=rows[rows.loss_type.eq("double_missing")]
        assert len(b1)==len(contexts)*(len(contexts)-1)*10
        assert set(b1.rmse)=={1} and set(b1.n_points)=={4}
        assert set(b0.rmse)=={3} and set(b0.n_points)=={2} and "basic_linear" not in set(b0.model)
        if protein!="mthfr":
            assert "av→av" not in set(rows.shift_type)
        single=pd.read_csv(dest/SINGLE)
        pair=single[single["src-tgt"]==(contexts[0]+"-to-"+contexts[1])].iloc[0]
        assert pair.rmse_non_training == pytest.approx(((4+18)/6)**0.5)
    for method in ["mean","knn_direct","knn_diff"]:
        assert len(pd.read_csv(dest/COLUMN[method]))==len(contexts)
    mean=pd.read_csv(dest/MEAN)
    assert mean.train_file.str.startswith("data_splits/").all()
    assert mean.prediction_file.str.startswith("predictions/within/mean/").all()


def test_retry_and_incomplete_group_protect_published_summaries(tmp_path):
    pred=tmp_path/"predictions"
    dest=tmp_path/"summaries"
    write_score_grid("cbs",pred)
    def run():
        collect("cbs",[pred],tmp_path/"data_splits",dest,rates=[40],splits=[1])
    run()
    run()
    before=dest.resolve()
    file=next((pred/"regular_scores").rglob("mean/*.csv"))
    original=file.read_text()
    file.write_text("\n".join(original.splitlines()[:-1])+"\n")
    with pytest.raises(ValueError,match="incomplete"):
        run()
    file.unlink()
    with pytest.raises(ValueError,match="missing"):
        run()
    assert dest.resolve()==before and (dest/SINGLE).exists()


def test_slurm_full_grid_collects_after_all_six_arrays(tmp_path):
    import os, subprocess
    stub=tmp_path/"sbatch"
    log=tmp_path/"log"
    stub.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\nwc -l < "{log}" | tr -d " "\n')
    stub.chmod(0o755)
    subprocess.run(["bash",str(ROOT/"cluster/submit_regular_with_summaries.sh"),"agxt"],
                   env=dict(os.environ,PATH=str(tmp_path)+":"+os.environ["PATH"]),check=True)
    calls=log.read_text().splitlines()
    assert [c.split()[-1] for c in calls[:-1]]==['10','20','40','60','80','90']
    assert "--dependency=afterok:1:2:3:4:5:6" in calls[-1] and "collect_regular_losses.py" in calls[-1]
