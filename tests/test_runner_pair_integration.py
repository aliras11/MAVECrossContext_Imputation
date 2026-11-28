"""The ordinary CLI must use the same cross-background source availability for W scoring."""
import sys
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_cli_within_control_uses_matched_source_in_split(tmp_path):
    original = pd.read_csv(ROOT / "data/agxt_crossAllcontext_domainannotation_new.csv").set_index("hgvs_pro")
    keys = ["p.Pro11Ala", "p.Leu11Ala", "p.Leu11Gly"]
    truth = original.loc[keys].reset_index()
    train, mask = truth.copy(), truth.copy()
    for column in mask:
        if column.endswith(("_score", "_se")):
            mask[column] = 0
    for suffix in ("_score", "_se"):
        train.loc[1, "minor_low_b6" + suffix] = float("nan")
        mask.loc[1, "minor_low_b6" + suffix] = 1
    bank = tmp_path / "data_splits"
    rate = bank / "test_frac_40"
    rate.mkdir(parents=True)
    truth.to_csv(tmp_path / "truth.csv", index=False)
    train.to_csv(rate / "train_split_r40_s1.csv", index=False)
    mask.to_csv(rate / "mask_r40_s1.csv", index=False)
    out = tmp_path / "predictions"
    command = [sys.executable, str(ROOT / "imputation/run_agxt.py"), "mean", "minor_low_b6",
               "--split", "1", "--rate", "40", "--splits-dir", str(bank),
               "--truth", str(tmp_path/"truth.csv"), "--out-dir", str(out)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    scores = pd.read_csv(out/"regular_scores/rate_40/split_1/mean/minor_low_b6_to_minor_low_b6.csv")
    pair = scores[scores.evaluation_source.eq("reference_low_b6")]
    assert dict(zip(pair.task, pair.eligible)) == {"B1":1, "B0":0}
    rescore = subprocess.run(command + ["--score-only"], capture_output=True, text=True)
    assert rescore.returncode == 0, rescore.stderr


# Exercise provenance with the real scorer, without importing the model fitter.
import hashlib
import os
import pytest

sys.path.insert(0, str(ROOT / "imputation"))
from protein_runner import metric_path, process_task
from regular_scoring import RegularSplit


@pytest.fixture
def saved_mean_fit(tmp_path):
    train = pd.DataFrame({"hgvs_pro": ["p.Ala1Gly", "p.Ala1Val"],
                          "pos_aminoacid": [1, 1], "reporter_score": [0.4, float("nan")]})
    truth, mask = train.copy(), train.copy()
    truth["reporter_score"], mask["reporter_score"] = [0.4, 0.7], [0, 1]
    data = RegularSplit(train, truth, mask, ("reporter",))
    prediction = tmp_path / "within/mean/test_frac_40/split_1/reporter.csv"
    prediction.parent.mkdir(parents=True)
    train.assign(reporter_score=[0.4, 0.4]).to_csv(prediction, index=False)
    record = tmp_path / metric_path("mean", "reporter", "reporter", 40, 1)
    record.parent.mkdir(parents=True)
    hashes = {"pairing_schema": "position_destination_missense_v1",
              "code_sha256": "a" * 64, "truth_sha256": "b" * 64,
              "train_sha256": "c" * 64, "mask_sha256": "d" * 64}
    pd.DataFrame([dict(model="mean", fit_provenance="new_fit", **hashes,
                       prediction_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest())]).to_csv(record, index=False)
    return tmp_path, data, hashes, record, prediction


def rescore_saved_mean(saved):
    out, data, hashes, _, _ = saved
    process_task("mean", "reporter", ["reporter"], "aire", {}, out, out,
                 40, 1, data, hashes, score_only=True)


def test_score_only_preserves_valid_recorded_fit_provenance(saved_mean_fit):
    rescore_saved_mean(saved_mean_fit)
    scores = pd.read_csv(saved_mean_fit[3])
    assert scores.fit_provenance.tolist() == ["new_fit"]
    assert scores.task.tolist() == ["W"]
    assert scores.eligible.tolist() == [1]
    assert scores.prediction_sha256.tolist() == [hashlib.sha256(saved_mean_fit[4].read_bytes()).hexdigest()]


@pytest.mark.parametrize("field,value", [
    ("prediction_sha256", None), ("prediction_sha256", ""),
    ("prediction_sha256", "0" * 64),
    ("fit_provenance", None), ("fit_provenance", ""),
    ("fit_provenance", "historical_output"),
], ids=["missing-hash", "blank-hash", "wrong-hash", "missing-provenance",
        "blank-provenance", "invalid-provenance"])
def test_score_only_rejects_incomplete_or_invalid_fit_record(saved_mean_fit, field, value):
    record = saved_mean_fit[3]
    saved = pd.read_csv(record)
    if value is None:
        saved = saved.drop(columns=field)
    else:
        saved[field] = value
    saved.to_csv(record, index=False)
    before = record.read_bytes()
    with pytest.raises(ValueError, match="checksum|provenance"):
        rescore_saved_mean(saved_mean_fit)
    assert record.read_bytes() == before


@pytest.mark.parametrize("override", [None, "/explicit/runner"])
def test_slurm_runner_uses_pinned_default_or_explicit_override(tmp_path, override):
    old = tmp_path / "old_checkout/imputation"
    old.mkdir(parents=True)
    (old / "run_aire.py").write_text("# older checkout\n")
    environment = os.environ.copy()
    environment.update(SLURM_SUBMIT_DIR=str(old.parent), SLURM_CPUS_PER_TASK="4", SLURM_ARRAY_TASK_ID="7")
    environment.pop("PROTEIN_RUNNER_DIR", None)
    if override is not None:
        environment["PROTEIN_RUNNER_DIR"] = override
    # Replace only cluster setup and external Python execution. The real shell
    # script chooses the runner path and constructs the command arguments.
    harness = '''
source() { :; }
conda() { :; }
python() { printf '%s\\n' "$@"; }
export -f source conda python
bash "$1" aire mean reporter
'''
    result = subprocess.run(["bash", "-c", harness, "launcher-test",
                             str(ROOT / "cluster/submit_regular_protein.sh")],
                            env=environment, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    expected = override or "/net/dali/home/roth/ser219/multiprotein_map_imputation_runs/scripts/imputation"
    assert result.stdout.splitlines() == ["-u", expected + "/run_aire.py", "mean", "reporter", "--split", "7"]
