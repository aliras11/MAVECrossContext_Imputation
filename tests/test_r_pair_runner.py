"""The deployed R fits consume masked, aligned source scores and SE values."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "imputation"))

from pair_alignment import PairLayouts
from regular_scoring import RegularSplit
from test_regular_r_runners import require_r_packages


@pytest.fixture
def pair_data(tmp_path):
    rng = np.random.default_rng(274)
    rows = []
    alternatives = [("Gly", 18), ("Leu", 3), ("Lys", 11), ("Phe", 6)]
    for i in range(80):
        mutant, channel = alternatives[i % 4]
        source = rng.uniform(-1, 1)
        rows.append([f"p.Ala{i + 1}{mutant}", i + 1, "Ala", mutant, channel,
                     ("left", "right")[i % 2], source, rng.uniform(.01, .1),
                     .4 + .2 * source + rng.normal(0, .05), rng.uniform(.01, .1)])
    rows.extend([
        ["p.Ala81Gly", 81, "Ala", "Gly", 18, "left", .85, .012, np.nan, np.nan],
        ["p.Val81Gly", 81, "Val", "Gly", 18, "left", np.nan, np.nan, .63, .04],
        ["p.Ala81Leu", 81, "Ala", "Leu", 3, "left", np.nan, np.nan, np.nan, np.nan],
        ["p.Val81Leu", 81, "Val", "Leu", 3, "left", np.nan, np.nan, .72, .05],
        ["p.Ala81Lys", 81, "Ala", "Lys", 11, "left", .45, .06, np.nan, np.nan],
        ["p.Val81Phe", 81, "Val", "Phe", 6, "left", np.nan, np.nan, np.nan, np.nan],
    ])
    truth = pd.DataFrame(rows, columns=["hgvs_pro", "aa_pos", "str_aa_wt", "str_aa_mut",
                                       "alt_aminoacid", "domain", "src_score", "src_se",
                                       "tgt_score", "tgt_se"])
    train = truth.copy()
    mask = truth.copy()
    mask[["src_score", "src_se", "tgt_score", "tgt_se"]] = 0
    held = train.hgvs_pro.isin(["p.Val81Gly", "p.Val81Leu"])
    train.loc[held, ["tgt_score", "tgt_se"]] = np.nan
    mask.loc[held, ["tgt_score", "tgt_se"]] = 1
    data = RegularSplit(train, truth, mask, ("src", "tgt"))
    data.layouts = PairLayouts(train, {"src": "A" * 81, "tgt": "A" * 80 + "V"})
    bank = tmp_path / "bank"
    folder = bank / "test_frac_40"
    folder.mkdir(parents=True)
    train.to_csv(folder / "train_split_r40_s2.csv", index=False)
    return data, bank


def bridge():
    assert importlib.util.find_spec("r_pair_runner") is not None, "The pair-aware R bridge is missing"
    from r_pair_runner import fit_r
    return fit_r


@pytest.mark.parametrize("retained", [True, False], ids=["source-retained", "source-masked"])
def test_regression_uses_retained_pair_and_preserves_score_se_masks(pair_data, tmp_path, retained):
    fit_r = bridge()
    require_r_packages("data.table", "optparse", "lme4")
    data, bank = pair_data
    if not retained:
        source = data.train.hgvs_pro.eq("p.Ala81Gly")
        data.train.loc[source, ["src_score", "src_se"]] = np.nan
        data.mask.loc[source, ["src_score", "src_se"]] = 1
    before = data.train.copy(deep=True)
    original = (bank / "test_frac_40/train_split_r40_s2.csv").read_bytes()
    stage = tmp_path / "out"
    fit_r("regression", data, bank, "tgt", ["src"], stage, 40, 2)

    files = list(stage.rglob("*.csv"))
    assert len(files) == 5
    for path in files:
        result = pd.read_csv(path).set_index("hgvs_pro")
        assert len(result) == 84  # Two source-only rows are absorbed by target rows.
        assert "p.Ala81Gly" not in result.index
        paired = result.loc["p.Val81Gly"]
        assert np.isfinite(paired.tgt_score) == retained
        assert paired.source_hgvs == "p.Ala81Gly"
        assert paired.target_hgvs == "p.Val81Gly"
        assert paired.source_context == "src" and paired.target_context == "tgt"
        assert np.isnan(paired.tgt_se)
        if retained:
            assert paired.src_score == pytest.approx(.85)
            assert paired.src_se == pytest.approx(.012)
        else:
            assert np.isnan(paired.src_score) and np.isnan(paired.src_se)
        natural = result.loc["p.Val81Leu"]
        assert natural[["src_score", "src_se", "tgt_score", "tgt_se"]].isna().all()
        assert natural.source_hgvs == "p.Ala81Leu"
        unmatched = result.loc["p.Ala81Lys"]
        assert unmatched.src_score == pytest.approx(.45)
        assert unmatched.src_se == pytest.approx(.06)
        assert unmatched.source_hgvs == "p.Ala81Lys" and pd.isna(unmatched.target_hgvs)
    pd.testing.assert_frame_equal(data.train, before)
    assert (bank / "test_frac_40/train_split_r40_s2.csv").read_bytes() == original
    assert not list(stage.glob(".r_pair_*"))


def test_native_batch_error_survives_pair_labelling(pair_data, tmp_path, capfd):
    require_r_packages("data.table", "optparse", "lme4")
    data, bank = pair_data
    data.train.loc[data.train.hgvs_pro == "p.Val81Gly", "domain"] = "never_trained"
    stage = tmp_path / "out"
    bridge()("regression", data, bank, "tgt", ["src"], stage, 40, 2)
    path, = stage.rglob("full_interaction_linear_*.csv")
    result = pd.read_csv(path).set_index("hgvs_pro")
    errors = result["regression_error"].unique()
    assert len(errors) == 1 and "never_trained" in errors[0]
    assert errors[0] in capfd.readouterr().err
    assert result.loc["p.Val81Gly", "source_hgvs"] == "p.Ala81Gly"
    assert result.loc["p.Val81Gly", "src_score"] == pytest.approx(.85)
    assert result.loc[["p.Val81Gly", "p.Ala81Lys", "p.Val81Leu"], "tgt_score"].isna().all()


@pytest.mark.parametrize("method,packages", [
    ("pmm", ("data.table", "mice")),
    ("rf", ("data.table", "miceRanger", "ranger")),
])
def test_mice_fits_each_aligned_pair_with_postfit_labels(pair_data, tmp_path, method, packages):
    fit_r = bridge()
    require_r_packages(*packages)
    data, bank = pair_data
    stage = tmp_path / "out"
    fit_r(method, data, bank, "tgt", ["src"], stage, 40, 2)
    files = list(stage.rglob("*.csv"))
    assert len(files) == 1
    result = pd.read_csv(files[0]).set_index("hgvs_pro")
    assert len(result) == 84
    paired = result.loc["p.Val81Gly"]
    assert np.isfinite(paired.tgt_score)
    assert paired.src_score == pytest.approx(.85)
    assert paired.src_se == pytest.approx(.012)
    assert paired.source_hgvs == "p.Ala81Gly" and paired.target_hgvs == "p.Val81Gly"
    assert result.loc["p.Ala81Lys", "src_score"] == pytest.approx(.45)
    assert pd.isna(result.loc["p.Ala81Lys", "target_hgvs"])
    # Completing a missing source during MICE must not promote that target to B1.
    assert np.isfinite(result.loc["p.Val81Leu", "src_score"])
    from regular_scoring import score_output
    metrics = score_output(data, files[0], method, "src", "tgt", ["src"])
    assert {row["task"]: row["n"] for row in metrics} == {"B1": 1, "B0": 1}
    assert not list(stage.glob(".r_pair_*"))


def test_rf_self_and_between_keep_their_own_row_layouts(pair_data, tmp_path):
    fit_r = bridge()
    require_r_packages("data.table", "miceRanger", "ranger")
    data, bank = pair_data
    stage = tmp_path / "out"
    fit_r("rf", data, bank, "tgt", ["src", "tgt"], stage, 40, 2)
    folder = stage / "mice_test_rf2_frac_40/split_2"
    paired = pd.read_csv(folder / "miceRF_imputed_src_to_tgt_split2_rate40.csv")
    within = pd.read_csv(folder / "miceRF_imputed_tgt_to_tgt_split2_rate40.csv")
    assert len(paired) == 84
    assert within.hgvs_pro.tolist() == data.train.hgvs_pro.tolist()
    assert len(list(stage.rglob("*.csv"))) == 2
    held = within.hgvs_pro.eq("p.Val81Gly")
    assert np.isfinite(within.loc[held, "tgt_score"]).all()
    observed = data.train.tgt_score.notna()
    np.testing.assert_allclose(within.loc[observed, "tgt_score"], data.train.loc[observed, "tgt_score"])


def test_output_labels_follow_hgvs_keys_after_r_reorders_rows(pair_data, tmp_path):
    bridge()
    from r_pair_runner import _label_output
    data, _ = pair_data
    layout = data.layouts.get("src", "tgt")
    expected_keys = data.train.iloc[layout.rows].hgvs_pro.tolist()
    output = pd.DataFrame({"hgvs": expected_keys[::-1], "tgt_score": np.arange(84)})
    path = tmp_path / "r_output.csv"
    output.to_csv(path, index=False)
    _label_output(path, data.train.iloc[layout.rows], layout, "src", "tgt")
    labelled = pd.read_csv(path)
    assert labelled.hgvs_pro.tolist() == expected_keys
    pair = labelled.set_index("hgvs_pro").loc["p.Val81Gly"]
    assert pair.tgt_score == 3
    assert pair.source_hgvs == "p.Ala81Gly" and pair.target_hgvs == "p.Val81Gly"


def test_pair_inputs_are_removed_if_r_fails(pair_data, tmp_path, monkeypatch):
    fit_r = bridge()
    data, bank = pair_data
    stage = tmp_path / "out"
    paths = []

    def fail(command, *, check):
        temporary_bank = Path(command[command.index("--splits_dir") + 1])
        paths.append(temporary_bank)
        inputs = pd.read_csv(temporary_bank / "test_frac_40/train_split_r40_s2.csv")
        assert not {"source_hgvs", "target_hgvs", "source_context", "target_context"} & set(inputs)
        assert inputs.set_index("hgvs_pro").loc["p.Val81Gly", "src_se"] == pytest.approx(.012)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("r_pair_runner.subprocess.run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        fit_r("regression", data, bank, "tgt", ["src"], stage, 40, 2)
    assert len(paths) == 1 and not paths[0].exists()


def test_bridge_requires_pairing_before_launching_r(pair_data, tmp_path, monkeypatch):
    fit_r = bridge()
    data, bank = pair_data
    data.layouts = None
    def unexpected_fit(*args, **kwargs):
        raise AssertionError("R started before pair validation")
    monkeypatch.setattr("r_pair_runner.subprocess.run", unexpected_fit)
    with pytest.raises(ValueError, match="pair"):
        fit_r("regression", data, bank, "tgt", ["src"], tmp_path/"out", 40, 2)


def test_label_output_preserves_literal_na_error_message(pair_data, tmp_path):
    from r_pair_runner import _label_output
    data, _ = pair_data
    train = data.train[["hgvs_pro"]]
    path = tmp_path / "native_error.csv"
    train.assign(regression_error="NA").to_csv(path,index=False)
    _label_output(path, train, None, "src", "tgt")
    assert pd.read_csv(path, keep_default_na=False).regression_error.eq("NA").all()
