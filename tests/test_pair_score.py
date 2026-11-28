from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "imputation"
sys.path.insert(0, str(SCRIPTS))
from regular_scoring import RegularSplit, load_split, score_output


def test_within_score_groups_use_retained_alternate_hgvs(tmp_path):
    keys = ["p.Cys1Gly", "p.Val1Gly"]
    frame = pd.DataFrame(dict(hgvs_pro=keys, aa_pos=[1,1], str_aa_wt=["Cys","Val"],
                              str_aa_mut=["Gly","Gly"], pos_aminoacid=[1,1],
                              src_score=[0.7,np.nan], tgt_score=[np.nan,np.nan]))
    from preprocess import amino_acid_dict_3_to_num
    frame["alt_aminoacid"] = amino_acid_dict_3_to_num["Gly"]
    truth = frame.copy()
    truth.loc[1, "tgt_score"] = 0.4
    mask = frame.copy()
    mask["tgt_score"] = [0,1]
    data = RegularSplit(frame, truth, mask, ("src","tgt"))
    if hasattr(data, "set_pairing"):
        data.set_pairing({"src":"C", "tgt":"V"})
    path = tmp_path / "within.csv"
    pd.DataFrame({"hgvs_pro":keys, "tgt_score_imputed":[np.nan,0.5]}).to_csv(path,index=False)
    metrics = score_output(data, path, "knn_direct", "tgt", "tgt", ["src","tgt"])
    assert {r["task"]:r["eligible"] for r in metrics} == {"W":1, "B1":1, "B0":0}


def _annotated(keys, source_scores, target_scores):
    import re
    from preprocess import amino_acid_dict_3_to_num
    rows = []
    for key, source_score, target_score in zip(keys, source_scores, target_scores):
        ref, position, alternate = re.fullmatch(r"p\.([A-Z][a-z]{2})([0-9]+)([A-Z][a-z]{2}|=)(?:_wt)?", key).groups()
        alternate = ref if alternate == "=" else alternate
        rows.append(dict(hgvs_pro=key, aa_pos=int(position), pos_aminoacid=int(position),
                         str_aa_wt=ref, str_aa_mut=alternate, alt_aminoacid=amino_acid_dict_3_to_num[alternate],
                         src_score=source_score, tgt_score=target_score, domain="test"))
    return pd.DataFrame(rows)


def _data(frame, held, sequences):
    train, truth, mask = frame.copy(), frame.copy(), frame.copy()
    mask[["src_score", "tgt_score"]] = 0
    for context, indices in held.items():
        train.loc[indices, context + "_score"] = np.nan
        mask.loc[indices, context + "_score"] = 1
    data = RegularSplit(train, truth, mask, ("src", "tgt"))
    data.set_pairing(sequences)
    return data


def _pair_output(data, predictions):
    layout = data.layouts.get("src", "tgt")
    result = layout.project(data.train[["hgvs_pro", "src_score", "tgt_score"]], ["src_score"])
    result["tgt_score"] = predictions
    return layout.label(result, "src", "tgt")


def test_tensor_wt_anchor_is_seen_but_never_defines_measured_b1(tmp_path):
    frame = _annotated(["p.Cys1Cys_wt", "p.Cys1Gly"], [np.nan, 0.7], [0.8, 0.4])
    data = _data(frame, {"tgt": [0, 1]}, {"src": "C", "tgt": "C"})
    output = _pair_output(data, [1.0, 0.5]).rename(columns={"tgt_score": "tgt_imputed"})
    output["seen_in_training_src"] = [True, True]
    output["seen_in_training_tgt"] = [True, False]
    path = tmp_path / "anchors.csv"
    output.to_csv(path, index=False)
    b1, b0 = score_output(data, path, "single", "src", "tgt", ["src", "tgt"])
    assert (b1["eligible"], b0["eligible"]) == (1, 1)
    assert b1["sse"] == pytest.approx(0.01)
    assert b0["sse"] == pytest.approx(0.04)
    # Changing full truth cannot promote a missing masked-train source.
    data.truth["src_score"] = [50, 60]
    again = score_output(data, path, "single", "src", "tgt", ["src", "tgt"])
    assert [(r["task"], r["eligible"]) for r in again] == [("B1", 1), ("B0", 1)]
    # Preserve the normal self output while validating its tensor anchor flag.
    self_output = output[["hgvs_pro", "tgt_imputed", "seen_in_training_tgt"]].copy()
    self_output["seen_in_training_src"] = self_output.seen_in_training_tgt
    self_output.to_csv(path, index=False)
    controls = score_output(data, path, "single", "tgt", "tgt", ["src", "tgt"])
    assert [r["eligible"] for r in controls] == [2, 1, 1]


@pytest.mark.parametrize("column", ["source_hgvs", "target_hgvs", "source_context", "target_context"])
@pytest.mark.parametrize("corruption", ["missing", "wrong"])
def test_pair_identity_requires_both_contexts_and_hgvs(tmp_path, column, corruption):
    frame = _annotated(["p.Cys1Gly", "p.Val1Gly"], [0.7, np.nan], [np.nan, 0.4])
    data = _data(frame, {"tgt": [1]}, {"src": "C", "tgt": "V"})
    output = _pair_output(data, [0.5]).rename(columns={"tgt_score": "tgt_imputed"})
    if corruption == "missing":
        output = output.drop(columns=column)
    else:
        output[column] = "wrong"
    path = tmp_path / "bad.csv"
    output.to_csv(path, index=False)
    with pytest.raises(ValueError, match="paired|context"):
        score_output(data, path, "single", "src", "tgt", ["src", "tgt"])


def test_aligned_linear_pairs_use_training_source_and_original_target_truth(tmp_path):
    keys = ["p.Cys1Ala", "p.Val1Ala", "p.Ala2Gly", "p.Ala3Gly", "p.Cys1Gly", "p.Val1Gly",
            "p.Cys1Phe", "p.Val1Phe", "p.Cys1Ile", "p.Val1Ile"]
    frame = _annotated(keys, [1, np.nan, 2, 3, 4, np.nan, 8, np.nan, np.nan, np.nan],
                       [np.nan, 11, 12, 13, np.nan, 40, np.nan, 50, np.nan, 60])
    data = _data(frame, {"src": [6], "tgt": [5, 7, 9]}, {"src": "CAA", "tgt": "VAA"})
    output = _pair_output(data, [11, 12, 13, 14, np.nan, np.nan])
    path = tmp_path / "linear.csv"
    output.iloc[::-1].to_csv(path, index=False)
    b1, b0 = score_output(data, path, "basic_linear", "src", "tgt", ["src", "tgt"], estimable_only=True)
    assert (b1["eligible"], b1["n"], b1["sse"]) == (1, 1, (14 - 40) ** 2)
    assert (b0["eligible"], b0["n"], b0["status"]) == (2, 0, "source_required")
    # An imputed source or target prediction cannot manufacture B1 support.
    output.loc[output.hgvs_pro.eq("p.Val1Phe"), "src_score"] = 8
    output.to_csv(path, index=False)
    with pytest.raises(ValueError, match="src_score"):
        score_output(data, path, "basic_linear", "src", "tgt", ["src", "tgt"], estimable_only=True)


def test_synonymous_wt_and_unmatched_rows_keep_exact_hgvs(tmp_path):
    keys = ["p.Cys1Gly", "p.Val1Gly", "p.Cys1=", "p.Val1=", "p.Cys1Ter", "p.Val1Ter",
            "p.Cys1Cys_wt", "p.Val1Val_wt", "p.Cys1Ala", "p.Val1Phe", "p.Val1Cys"]
    frame = _annotated(keys, [0.7, np.nan, 0.8, np.nan, 0.2, np.nan, 1, np.nan, 0.9, np.nan, np.nan],
                       [np.nan, 0.4, np.nan, 0.5, np.nan, 0.6, np.nan, 0.7, np.nan, 0.8, 0.9])
    data = _data(frame, {"tgt": [1, 3, 5, 7, 9, 10]}, {"src": "C", "tgt": "V"})
    output = _pair_output(data, [0.5] * 9).rename(columns={"tgt_score": "tgt_imputed"})
    assert output.hgvs_pro.tolist() == [key for i, key in enumerate(keys) if i not in (0, 4)]
    paired = output.set_index("hgvs_pro")
    assert paired.loc["p.Val1Gly", "source_hgvs"] == "p.Cys1Gly"
    assert paired.loc["p.Val1Ter", "source_hgvs"] == "p.Cys1Ter"
    for key in ("p.Val1=", "p.Val1Val_wt", "p.Val1Phe", "p.Val1Cys"):
        assert pd.isna(paired.loc[key, "source_hgvs"])
    path = tmp_path / "paired.csv"
    output.to_csv(path, index=False)
    b1, b0 = score_output(data, path, "single", "src", "tgt", ["src", "tgt"])
    assert (b1["eligible"], b0["eligible"]) == (2, 4)
    assert not data.observed("src", "tgt")[10]  # source WT Cys is not a measured p.Val1Cys partner


@pytest.mark.parametrize("retained", [True, False], ids=["source-retained", "source-masked"])
def test_same_position_stop_pair_uses_retained_source_for_b_group(tmp_path, retained):
    frame = _annotated(["p.Cys1Ter", "p.Val1Ter"], [0.2, np.nan], [np.nan, 0.6])
    data = _data(frame, {"src": [] if retained else [0], "tgt": [1]}, {"src": "C", "tgt": "V"})
    output = _pair_output(data, [0.5]).rename(columns={"tgt_score": "tgt_imputed"})
    assert output.source_hgvs.tolist() == ["p.Cys1Ter"]
    assert output.target_hgvs.tolist() == ["p.Val1Ter"]
    assert output.src_score.notna().tolist() == [retained]
    path = tmp_path / "stop.csv"
    output.to_csv(path, index=False)
    metrics = {r["task"]: r for r in score_output(data, path, "single", "src", "tgt", ["src", "tgt"])}
    expected = metrics["B1" if retained else "B0"]
    assert expected["eligible"] == expected["n"] == 1
    assert expected["sse"] == pytest.approx(0.01)
    assert metrics["B0" if retained else "B1"]["eligible"] == 0


def test_cached_layouts_rebuild_when_context_sequences_change():
    frame = _annotated(["p.Cys1Gly", "p.Val1Gly"], [np.nan, np.nan], [np.nan, np.nan])
    data = _data(frame, {}, {"src": "C", "tgt": "V"})
    original = data.layouts
    data.observed("src", "tgt")
    assert data._availability
    replacement = data.set_pairing({"src": "V", "tgt": "C"}, original)
    assert replacement is not original
    assert replacement.maps["src"].sequence == "V"
    assert replacement.maps["tgt"].sequence == "C"
    assert replacement.get("src", "tgt").source_ids.tolist() == ["p.Val1Gly"]
    assert replacement.get("src", "tgt").target_ids.tolist() == ["p.Cys1Gly"]
    assert not data._availability


@pytest.mark.parametrize("between_fit", [False, True], ids=["within-control", "between-fit"])
def test_full_agxt_load_requires_pairing_for_cross_context_scores(tmp_path, between_fit):
    from protein_profiles import CONTEXTS
    source, target = "reference_low_b6", "minor_low_b6"
    truth = pd.read_csv(SCRIPTS.parent / "data/agxt_crossAllcontext_domainannotation_new.csv")
    target_row = truth.index[truth.hgvs_pro.eq("p.Leu11Ala")][0]
    source_row = truth.index[truth.hgvs_pro.eq("p.Pro11Ala")][0]
    assert truth.loc[source_row, source + "_score"] == pytest.approx(0.965759867)
    train, mask = truth.copy(), truth.copy()
    mask[[c for c in mask if c.endswith(("_score", "_se"))]] = 0
    for column in (target + "_score", target + "_se"):
        train.loc[target_row, column] = np.nan
        mask.loc[target_row, column] = 1
    paths = []
    for name, frame in (("truth", truth), ("train", train), ("mask", mask)):
        path = tmp_path / (name + ".csv")
        frame.to_csv(path, index=False)
        paths.append(path)
    data = load_split(*paths, tuple(CONTEXTS["agxt"]))
    output = truth[["hgvs_pro"]].assign(**{target + "_imputed": 0.5})
    path = tmp_path / "within.csv"
    output.to_csv(path, index=False)
    with pytest.raises(ValueError, match="set_pairing"):
        score_output(data, path, "single", source if between_fit else target, target, [source, target])
    # A W-only score needs no cross-context mapping.
    within = score_output(data, path, "single", target, target, [target])
    assert [(r["task"], r["eligible"]) for r in within] == [("W", 1)]
    sequences = {context: "".join((SCRIPTS / "sequences" / (fasta + ".fasta")).read_text().splitlines()[1:])
                 for context, fasta in CONTEXTS["agxt"].items()}
    data.set_pairing(sequences)
    paired = score_output(data, path, "single", target, target, [source, target])
    assert [(r["task"], r["eligible"]) for r in paired] == [("W", 1), ("B1", 1), ("B0", 0)]


def test_cross_context_observed_requires_initialized_pairing():
    frame = _annotated(["p.Cys1Gly", "p.Val1Gly"], [0.7, np.nan], [np.nan, np.nan])
    data = RegularSplit(frame, frame.copy(), frame.copy(), ("src", "tgt"))
    with pytest.raises(ValueError, match="set_pairing"):
        data.observed("src", "tgt")
    assert data.observed("src", "src").tolist() == [True, False]
