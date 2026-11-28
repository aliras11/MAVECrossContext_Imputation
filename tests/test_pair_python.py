"""Paired exports use original masked tensors and retain target-coordinate scoring."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "imputation"
sys.path.insert(0, str(SCRIPTS))
from pair_alignment import PairLayouts
from protein_models import fit_python
from protein_profiles import CONTEXTS
from regular_scoring import RegularSplit, score_output


CASES = [
    ("mthfr", "av200", "wt200", "p.Val222Gly", "p.Ala222Gly", 0.844278625498085),
    ("agxt", "reference_low_b6", "minor_low_b6", "p.Pro11Ala", "p.Leu11Ala", 0.965759867),
    ("agxt", "reference_low_b6", "minor_low_b6", "p.Ile340Phe", "p.Met340Phe", 0.493078892),
]


def profile(protein):
    name = protein + "_crossAllcontext_domainannotation" + ("" if protein == "mthfr" else "_new")
    frame = pd.read_csv(SCRIPTS.parent / "data" / (name + ".csv"))
    sequences = {context: "".join((SCRIPTS / "sequences" / (fasta + ".fasta")).read_text().splitlines()[1:])
                 for context, fasta in CONTEXTS[protein].items()}
    return frame, sequences


@pytest.fixture
def fake_training(monkeypatch):
    import training_regimes
    calls = []

    def single(src, tgt, src_mask, tgt_mask, **kwargs):
        calls.append((src.clone(), tgt.clone(), src_mask.clone(), tgt_mask.clone()))
        return None, None, None, torch.where(tgt_mask, tgt, 0.4)

    def dual(src, src_mask, tgt, tgt_mask, **kwargs):
        calls.append((src.clone(), tgt.clone(), src_mask.clone(), tgt_mask.clone()))
        return None, None, torch.where(src_mask, src, 0.25), torch.where(tgt_mask, tgt, 0.4)

    monkeypatch.setattr(training_regimes, "train_cross_map_with_simpleae", single)
    monkeypatch.setattr(training_regimes, "train_dual_column_imputer", dual)
    return calls


def output_path(root, source, target, method):
    folder, suffix = ("single_AE3", "singleAE") if method == "single" else ("Dual_AE3", "DualAE")
    return root / f"{folder}_testfrac40/split_1/{source}_to_{target}_{suffix}.csv"


@pytest.mark.parametrize("case", CASES, ids=["MTHFR-222", "AGXT-11", "AGXT-340"])
@pytest.mark.parametrize("method", ["single", "dual"])
@pytest.mark.parametrize("availability", ["retained", "masked", "natural"])
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_full_background_export_and_scoring(case, method, availability, reverse, fake_training, tmp_path):
    protein, source, target, source_key, target_key, known_source = case
    truth, sequences = profile(protein)
    if reverse:
        source, target, source_key, target_key = target, source, target_key, source_key
    sc, tc = source + "_score", target + "_score"
    si, ti = [truth.index[truth.hgvs_pro.eq(key)][0] for key in (source_key, target_key)]
    if not reverse:
        assert truth.loc[si, sc] == pytest.approx(known_source)
    assert np.isfinite(truth.loc[ti, tc])
    if availability == "natural":
        truth.loc[si, [sc, source + "_se"]] = np.nan
    train, mask = truth.copy(), truth.copy()
    score_columns = [c for c in train if c.endswith(("_score", "_se"))]
    mask[score_columns] = 0
    train.loc[ti, [tc, target + "_se"]] = np.nan
    mask.loc[ti, [tc, target + "_se"]] = 1
    if availability == "masked":
        train.loc[si, [sc, source + "_se"]] = np.nan
        mask.loc[si, [sc, source + "_se"]] = 1
    # Non-positional labels ensure all pair mapping uses original row positions.
    train.index = np.arange(len(train)) * 3 + 9
    layouts = PairLayouts(train, sequences)
    expected_src, expected_src_mask = layouts.maps[source].prepare(train[sc])
    expected_tgt, expected_tgt_mask = layouts.maps[target].prepare(train[tc])
    fit_python(train, method, target, [source], sequences, tmp_path, 40, 1, layouts=layouts)
    actual = fake_training[0]
    for seen, expected in zip(actual, (expected_src, expected_tgt, expected_src_mask, expected_tgt_mask)):
        torch.testing.assert_close(seen, expected, rtol=0, atol=0)
    path = output_path(tmp_path, source, target, method)
    output = pd.read_csv(path)
    layout = layouts.get(source, target)
    assert output.hgvs_pro.tolist() == train.iloc[layout.rows].hgvs_pro.tolist()
    row = output.set_index("hgvs_pro").loc[target_key]
    assert row.source_hgvs == source_key and row.target_hgvs == target_key
    assert row.source_context == source and row.target_context == target
    assert source_key not in output.hgvs_pro.to_list()
    exported_source = source + ("_score" if method == "single" else "_score_trainset")
    if availability == "retained":
        assert row[exported_source] == pytest.approx(truth.loc[si, sc])
    else:
        assert np.isnan(row[exported_source])
    assert bool(row.seen_in_training_src) == (availability == "retained")
    assert not row.seen_in_training_tgt
    assert row[target + "_imputed"] == pytest.approx(0.4)
    if method == "dual":
        assert row[source + "_imputed"] == pytest.approx(truth.loc[si, sc] if availability == "retained" else 0.25)
        assert np.isnan(row[target + "_score_trainset"])
    data = RegularSplit(train.reset_index(drop=True), truth, mask, tuple(sequences))
    data.set_pairing(sequences, layouts)
    # Readback order must not become an implicit variant join.
    output.iloc[::-1].to_csv(path, index=False)
    metrics = score_output(data, path, method, source, target, [source, target])
    by_task = {r["task"]: r for r in metrics}
    expected_task = "B1" if availability == "retained" else "B0"
    assert by_task[expected_task]["eligible"] == by_task[expected_task]["n"] == 1
    assert by_task[expected_task]["sse"] == pytest.approx((0.4 - truth.loc[ti, tc]) ** 2, abs=1e-7)
    assert by_task["B0" if expected_task == "B1" else "B1"]["eligible"] == 0
    # A within fit must evaluate the identical B subset using target holdout rows.
    within = pd.DataFrame({"hgvs_pro": train.hgvs_pro.to_numpy(), target + "_imputed": 0.4})
    within_path = tmp_path / "within.csv"
    within.to_csv(within_path, index=False)
    controls = score_output(data, within_path, "single", target, target, [source, target])
    for control in controls:
        if control["task"] != "W":
            pair = by_task[control["task"]]
            assert (control["eligible"], control["n"]) == (pair["eligible"], pair["n"])
            assert control["sse"] == pytest.approx(pair["sse"], abs=1e-7)


@pytest.mark.parametrize("protein,source,target", [
    ("mthfr", "av200", "av100"), ("agxt", "reference_low_b6", "reference_supplemented_b6"),
    ("aire", "reporter", "reporter"),
])
def test_same_background_and_aire_self_preserve_original_keys(protein, source, target, fake_training, tmp_path):
    frame, sequences = profile(protein)
    layouts = PairLayouts(frame, sequences)
    fit_python(frame, "single", target, [source], sequences, tmp_path, 40, 1, layouts=layouts)
    output = pd.read_csv(output_path(tmp_path, source, target, "single"))
    assert output.hgvs_pro.tolist() == frame.hgvs_pro.tolist()
    if source == target:
        assert "source_hgvs" not in output and "target_hgvs" not in output
    else:
        assert output.source_hgvs.fillna("").equals(output.target_hgvs.fillna(""))
    np.testing.assert_allclose(output[source + "_score"], frame[source + "_score"], equal_nan=True)
