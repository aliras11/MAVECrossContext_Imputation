"""Regression checks for fitting ordinary split-bank tables from multiple backgrounds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "imputation"))


@pytest.fixture
def train():
    # The two backgrounds use different references at residue 2. Residue 3 has
    # no assay rows, so the training tensor must still include its WT anchor.
    return pd.DataFrame({
        "hgvs_pro": ["p.Ala1=", "p.Ala1Val", "p.Cys2Ala", "p.Cys2Ter", "p.Val2Ala"],
        "aa_pos": [1, 1, 2, 2, 2],
        "pos_aminoacid": [1, 1, 2, 2, 2],
        "str_aa_wt": ["Ala", "Ala", "Cys", "Cys", "Val"],
        "str_aa_mut": ["Ala", "Val", "Ala", "Ter", "Ala"],
        "alt_aminoacid": [1, 2, 1, 22, 1],
        "src_score": [0.5, 0.0, 0.9, np.nan, np.nan],
        "tgt_score": [0.75, np.nan, np.nan, np.nan, 0.3],
        "tgt_se": [0.1, np.nan, np.nan, np.nan, 0.2],
        "SNVaccessible": ["yes", "no", "yes", "no", "yes"],
    }, index=[10, 20, 30, 40, 50])


SEQUENCES = {"src": "ACG", "tgt": "AVG"}


def fit(frame, method, root):
    from protein_models import fit_python
    fit_python(frame, method, "tgt", ["src", "tgt"], SEQUENCES, root, 60, 17)


@pytest.mark.parametrize("method", ["mean", "knn_diff", "knn_direct", "pca"])
def test_within_models_fit_the_masked_target_and_address_requested_split(train, method, tmp_path):
    fit(train, method, tmp_path)
    models = [f"pca_k{k}" for k in (1, 2, 4, 10, 20, 22)] if method == "pca" else [method]
    for model in models:
        result = pd.read_csv(tmp_path / "within" / model / "test_frac_60/split_17/tgt.csv")
        score = "tgt_score_imputed" if method.startswith("knn") else "tgt_score"
        assert list(result.hgvs_pro) == list(train.hgvs_pro)
        assert result.loc[[0, 4], score].tolist() == [0.75, 0.3]
        assert np.isfinite(result.loc[1, score])
        assert "SNVaccessible" not in result
        if method in ("knn_direct", "knn_diff", "mean"):
            assert result.loc[1, score] == 0.75
        if method == "pca":
            assert result.loc[[2, 3], score].isna().all()


@pytest.mark.parametrize("method,folder,suffix", [
    ("single", "single_AE3", "singleAE"), ("dual", "Dual_AE3", "DualAE"),
])
def test_ae_training_masks_follow_each_hgvs_background(train, tmp_path, method, folder, suffix):
    fit(train, method, tmp_path)
    base = tmp_path / f"{folder}_testfrac60/split_17"
    result = pd.read_csv(base / f"src_to_tgt_{suffix}.csv")
    assert list(result.hgvs_pro) == train.iloc[[0, 1, 3, 4]].hgvs_pro.tolist()
    assert result.source_hgvs.tolist() == ["p.Ala1=", "p.Ala1Val", "p.Cys2Ter", "p.Cys2Ala"]
    assert result.source_context.eq("src").all() and result.target_context.eq("tgt").all()
    assert result.seen_in_training_src.tolist() == [True, True, False, True]
    assert result.seen_in_training_tgt.tolist() == [True, False, False, True]
    assert np.isfinite(result.loc[1, "tgt_imputed"])
    assert np.isnan(result.loc[2, "tgt_imputed"])
    np.testing.assert_allclose(result.loc[[0, 3], "tgt_imputed"], [0.75, 0.3], atol=1e-6)
    assert (base / f"tgt_to_tgt_{suffix}.csv").exists() == (method == "single")
    if method == "single":
        self_result = pd.read_csv(base / f"tgt_to_tgt_{suffix}.csv")
        assert self_result.hgvs_pro.tolist() == train.hgvs_pro.tolist()
        assert "source_hgvs" not in self_result


@pytest.mark.parametrize("column,bad_value", [
    ("hgvs_pro", "p.Ala1Gly"), ("hgvs_pro", "p.Ala1Val_extra"),
    ("aa_pos", 0), ("aa_pos", 1.5), ("aa_pos", 4),
    ("alt_aminoacid", 0), ("alt_aminoacid", 23), ("alt_aminoacid", 1.5),
])
def test_invalid_hidden_variant_fails_before_writing(train, tmp_path, column, bad_value):
    if isinstance(bad_value, float):
        train[column] = train[column].astype(float)
    train.loc[20, column] = bad_value
    with pytest.raises(ValueError):
        fit(train, "pca", tmp_path)
    assert not list(tmp_path.rglob("*.csv"))


def test_rejects_hidden_reference_absent_from_all_assay_sequences(train, tmp_path):
    train.loc[40, ["hgvs_pro", "str_aa_wt"]] = ["p.Gly2Ter", "Gly"]
    with pytest.raises(ValueError, match="reference"):
        fit(train, "pca", tmp_path)


def test_rejects_observed_score_on_other_background(train, tmp_path):
    train.loc[30, "tgt_score"] = 0.6
    with pytest.raises(ValueError, match="reference"):
        fit(train, "pca", tmp_path)


def test_tensor_keeps_wt_anchors_separate_from_synonymous_measurements(train):
    from tensor_maps import coordinates_by_context

    source_map = coordinates_by_context(train, SEQUENCES)["src"]
    tensor, mask = source_map.prepare(train.src_score)
    assert tuple(tensor.shape) == (22, 3)
    assert tensor[0, 0] == 1 and mask[0, 0]           # WT Ala at position 1
    assert tensor[20, 0] == 0.5 and mask[20, 0]      # measured p.Ala1=
    assert tensor[1, 0] == 0 and mask[1, 0]           # zero is an observed score
    assert tensor[17, 2] == 1 and mask[17, 2]         # WT Gly in unassayed tail
    assert not mask[21, 1]                            # unmeasured p.Cys2Ter



@pytest.mark.parametrize("context", ["src", "tgt"])
def test_explicit_layouts_reject_changed_unassayed_sequence(train, tmp_path, context):
    from pair_alignment import PairLayouts
    from protein_models import fit_python
    layouts = PairLayouts(train, SEQUENCES)
    requested = dict(SEQUENCES)
    # No HGVS row reaches residue 3, but its WT anchor must follow the requested
    # sequence; unchanged row keys alone cannot validate a reusable layout.
    requested[context] = requested[context][:-1] + "F"
    with pytest.raises(ValueError, match="sequence"):
        fit_python(train, "single", "tgt", ["src"], requested, tmp_path, 60, 17, layouts=layouts)
    assert not list(tmp_path.rglob("*.csv"))
