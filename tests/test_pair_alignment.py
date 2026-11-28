"""Pair identity is positional/destination-based; values stay split-local."""
import numpy as np
import pandas as pd
import pytest

from test_cross_background_missense import annotated_frame, real_pair_builder, sequences_for
from pair_alignment import PairLayouts
from regular_scoring import RegularSplit


SOURCE, TARGET = "av200", "wt200"
SC, TC = SOURCE + "_score", TARGET + "_score"


def fixture_frame():
    return annotated_frame({
        "p.Val222Gly": {SC: 0.84, TC: np.nan, SOURCE + "_se": 0.12},
        "p.Ala222Gly": {SC: np.nan, TC: np.nan, SOURCE + "_se": np.nan},
        "p.Ala222Ile": {SC: np.nan, TC: np.nan, SOURCE + "_se": np.nan},
        "p.Val222Phe": {SC: 0.67, TC: np.nan, SOURCE + "_se": 0.23},
        "p.Met1Gly": {SC: 0.51, TC: 0.62, SOURCE + "_se": 0.15},
    })


def test_union_keeps_naturally_missing_target_and_unmatched_source_rows():
    frame = fixture_frame()
    layout = PairLayouts(frame, sequences_for(SOURCE, TARGET)).get(SOURCE, TARGET)
    result = layout.label(layout.project(frame, [SC, SOURCE + "_se"]), SOURCE, TARGET)
    assert result.hgvs_pro.tolist() == ["p.Ala222Gly", "p.Ala222Ile", "p.Val222Phe", "p.Met1Gly"]
    assert result.source_hgvs.tolist() == ["p.Val222Gly", None, "p.Val222Phe", "p.Met1Gly"]
    assert result.target_hgvs.tolist() == ["p.Ala222Gly", "p.Ala222Ile", None, "p.Met1Gly"]
    assert result[SC].tolist()[::2] == [0.84, 0.67]
    assert result[SOURCE + "_se"].tolist()[::2] == [0.12, 0.23]
    assert result[TC].isna().tolist() == [True, True, True, False]
    assert result.aa_pos.tolist() == [222, 222, 222, 1]
    assert result.str_aa_wt.tolist() == ["Ala", "Ala", "Val", "Met"]
    assert result.hgvs_pro.is_unique
    assert result.source_context.eq(SOURCE).all()
    assert result.target_context.eq(TARGET).all()


def test_cached_mapping_projects_current_split_values_and_masks_without_leakage():
    retained = fixture_frame()
    sequences = sequences_for(SOURCE, TARGET, "av25", "wt25")
    layouts = PairLayouts(retained, sequences)
    layout = layouts.get(SOURCE, TARGET)
    assert layout is layouts.get("av25", "wt25")
    hidden = retained.copy()
    hidden.loc[0, [SC, SOURCE + "_se"]] = np.nan
    masks = retained.copy()
    masks[SC], masks[TC] = [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]
    before = retained.copy(deep=True)

    assert layout.project(retained, [SC]).loc[0, SC] == 0.84
    assert np.isnan(layout.project(hidden, [SC]).loc[0, SC])
    moved = layout.project(masks, [SC])
    assert moved.loc[0, [SC, TC]].tolist() == [1, 1]
    for split, expected in [(retained, True), (hidden, False)]:
        data = RegularSplit(split, None, masks, (SOURCE, TARGET), layouts=layouts)
        assert data.observed(SOURCE, TARGET)[1] == expected
    pd.testing.assert_frame_equal(retained, before)
    assert layouts.get(SOURCE, TARGET) is layout


def test_stops_pair_while_synonymous_and_synthetic_wt_keep_exact_hgvs_semantics():
    keys = ["p.Val222Ter", "p.Ala222Ter", "p.Val222=", "p.Ala222=",
            "p.Val222Val_wt", "p.Ala222Val", "p.Ala222Ala_wt", "p.Val222Ala"]
    frame = annotated_frame({k: {SC: np.nan, TC: np.nan} for k in keys})
    frame.loc[frame.hgvs_pro.eq("p.Val222Val_wt"), SC] = 1.0
    frame.loc[frame.hgvs_pro.eq("p.Ala222Ala_wt"), TC] = 1.0
    frame.loc[frame.hgvs_pro.eq("p.Val222="), SC] = 0.8
    frame.loc[frame.hgvs_pro.eq("p.Ala222="), TC] = 0.9
    layouts = PairLayouts(frame, sequences_for(SOURCE, TARGET, "av25"))
    # Stop channel 21 pairs; synonymous channel 20 remains background-specific.
    assert layouts.maps[SOURCE].channels[:4].tolist() == [21, 21, 20, 20]
    for source, target in [(SOURCE, TARGET), (TARGET, SOURCE)]:
        layout = layouts.get(source, target)
        result = layout.label(layout.project(frame, [source + "_score"]), source, target)
        source_stop, target_stop = (("p.Val222Ter", "p.Ala222Ter") if source == SOURCE
                                    else ("p.Ala222Ter", "p.Val222Ter"))
        assert result.hgvs_pro.tolist() == [target_stop, *keys[2:]]
        assert result.loc[0, ["source_hgvs", "target_hgvs"]].tolist() == [source_stop, target_stop]
        available = RegularSplit(frame, None, None, (source, target), layouts=layouts).observed(source, target)
        target_mutant = "p.Ala222Val" if source == SOURCE else "p.Val222Ala"
        assert not available[frame.index[frame.hgvs_pro.eq(target_mutant)][0]]
        target_synonymous = "p.Ala222=" if source == SOURCE else "p.Val222="
        assert not available[frame.index[frame.hgvs_pro.eq(target_synonymous)][0]]
    same = layouts.get(SOURCE, "av25")
    assert not same.cross_background
    assert same.source_for_target.tolist() == list(range(len(keys)))
    assert same.source_ids.tolist() == same.target_ids.tolist()


@pytest.mark.parametrize("source,target,source_key,target_key,value,se", [
    ("reference_low_b6", "minor_low_b6", "p.Pro11Ter", "p.Leu11Ter", -0.159034416, 0.210380155),
    ("minor_low_b6", "reference_low_b6", "p.Leu11Ter", "p.Pro11Ter", 0.026222178, 0.133863826),
], ids=["AGXT-stop-forward", "AGXT-stop-reverse"])
@pytest.mark.parametrize("availability", ["retained", "masked", "natural"])
def test_real_agxt_stop_pair_preserves_source_score_se_and_identity(source, target, source_key,
                                                                 target_key, value, se, availability):
    # Literal measurements from the AGXT wide table; the target is held out.
    sc, tc, sse, tse = source + "_score", target + "_score", source + "_se", target + "_se"
    observed = availability == "retained"
    source_missense = "p.Pro11Ala" if source == "reference_low_b6" else "p.Leu11Ala"
    train = {
        source_key: {sc: value if observed else np.nan, sse: se if observed else np.nan,
                     tc: np.nan, tse: np.nan},
        target_key: {sc: np.nan, sse: np.nan, tc: np.nan, tse: np.nan},
        source_missense: {sc: 0.96, sse: 0.24, tc: np.nan, tse: np.nan},
        "p.Pro10Ter": {sc: -0.1, sse: 0.2, tc: np.nan, tse: np.nan},
    }
    mask = {k: {sc: 0, sse: 0, tc: int(k == target_key), tse: int(k == target_key)} for k in train}
    mask[source_key][sc] = mask[source_key][sse] = int(availability == "masked")
    event = real_pair_builder(train, mask, source, target, target_key)
    assert event["task"] == ("B1" if observed else "B0")
    assert event["source_hgvs"] == source_key
    assert event["target_hgvs"] == target_key
    if observed:
        assert event["source_score"] == value
    else:
        assert np.isnan(event["source_score"])

    frame = annotated_frame(train)
    layout = PairLayouts(frame, sequences_for(source, target)).get(source, target)
    result = layout.label(layout.project(frame, [sc, sse]), source, target)
    assert result.hgvs_pro.tolist() == [target_key, source_missense, "p.Pro10Ter"]
    assert result.loc[0, ["source_hgvs", "target_hgvs"]].tolist() == [source_key, target_key]
    if observed:
        assert result.loc[0, [sc, sse]].tolist() == [value, se]
    else:
        assert result.loc[0, [sc, sse]].isna().all()
    assert result.loc[0, [tc, tse]].isna().all()
    projected_mask = layout.project(annotated_frame(mask), [sc, sse])
    assert projected_mask.loc[0, [sc, sse, tc, tse]].tolist() == [int(availability == "masked")] * 2 + [1, 1]


def test_last_missense_channels_pair_and_destinations_remain_distinct():
    frame = annotated_frame({
        "p.Val222Pro": {SC: 0.7, TC: np.nan},
        "p.Ala222Pro": {SC: np.nan, TC: np.nan},
        "p.Val222Cys": {SC: 0.3, TC: np.nan},
        "p.Ala222Cys": {SC: np.nan, TC: np.nan},
    })
    layouts = PairLayouts(frame, sequences_for(SOURCE, TARGET))
    assert layouts.maps[SOURCE].channels.tolist() == [19, 19, 18, 18]
    layout = layouts.get(SOURCE, TARGET)
    result = layout.project(frame, [SC])
    assert result.hgvs_pro.tolist() == ["p.Ala222Pro", "p.Ala222Cys"]
    assert result[SC].tolist() == [0.7, 0.3]
    assert len(set(layout.source_for_target[layout.rows])) == len(layout.rows)


def test_duplicate_hgvs_is_rejected_before_joining():
    frame = fixture_frame()
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        PairLayouts(duplicate, sequences_for(SOURCE, TARGET))


def test_cached_projection_rejects_different_key_order():
    frame = fixture_frame()
    layout = PairLayouts(frame, sequences_for(SOURCE, TARGET)).get(SOURCE, TARGET)
    with pytest.raises(ValueError, match="HGVS.*order"):
        layout.project(frame.iloc[::-1].reset_index(drop=True), [SC])


def test_cached_keys_are_not_mutated_with_input_frame():
    frame = fixture_frame()
    layout = PairLayouts(frame, sequences_for(SOURCE, TARGET)).get(SOURCE, TARGET)
    frame.loc[0, "hgvs_pro"] = "p.Val222Trp"
    with pytest.raises(ValueError, match="HGVS.*order"):
        layout.project(frame, [SC])


def test_labels_reject_different_projected_key_order():
    frame = fixture_frame()
    layout = PairLayouts(frame, sequences_for(SOURCE, TARGET)).get(SOURCE, TARGET)
    projected = layout.project(frame, [SC])
    with pytest.raises(ValueError, match="HGVS.*order"):
        layout.label(projected.iloc[::-1].reset_index(drop=True), SOURCE, TARGET)
