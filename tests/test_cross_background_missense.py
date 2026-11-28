"""Acceptance checks use real pair mapping, real backgrounds, and masked input only.

PAIR_BUILDER=module:function remains available for an alternate implementation.
The default adapter calls the production PairLayouts and RegularSplit paths;
there is no full-data truth from which to recover a hidden source score.
"""
import importlib
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "imputation"
sys.path.insert(0, str(SCRIPTS))
from pair_alignment import PairLayouts
from preprocess import amino_acid_dict_3_to_num
from protein_profiles import CONTEXTS
from regular_scoring import RegularSplit


# Literal scores from the local pre-split wide tables. Distractors have a
# different destination at the same position, or the same destination nearby.
CASES = [
    ("av200", "wt200", "p.Val222Gly", "p.Ala222Gly", 0.844278625498085,
     {"p.Val222Ile": 0.406261239753153}),
    ("wt200", "av200", "p.Ala222Gly", "p.Val222Gly", 0.835648399934182,
     {"p.Ala222Ile": 0.37864177540301}),
    ("reference_low_b6", "minor_low_b6", "p.Pro11Ala", "p.Leu11Ala", 0.965759867,
     {"p.Pro11Phe": 0.571622324, "p.Pro10Ala": 1.119728971}),
    ("minor_low_b6", "reference_low_b6", "p.Leu11Ala", "p.Pro11Ala", 1.096562952,
     {"p.Leu11Phe": 0.963840189}),
    ("reference_low_b6", "minor_low_b6", "p.Ile340Phe", "p.Met340Phe", 0.493078892,
     {"p.Ile340Gly": 0.896311377, "p.Pro10Phe": 0.943489148}),
    ("minor_low_b6", "reference_low_b6", "p.Met340Phe", "p.Ile340Phe", 1.055527901,
     {"p.Met340Gly": 0.466625952}),
]
CASE_IDS = ["MTHFR-222-forward", "MTHFR-222-reverse", "AGXT-11-forward",
            "AGXT-11-reverse", "AGXT-340-forward", "AGXT-340-reverse"]


def sequences_for(*contexts):
    backgrounds = {c: bg for profiles in CONTEXTS.values() for c, bg in profiles.items()}
    return {c: "".join(line.strip() for line in
                     (SCRIPTS / "sequences" / (backgrounds[c] + ".fasta")).read_text().splitlines()
                     if not line.startswith(">")) for c in contexts}


def annotated_frame(rows):
    """Only fixture construction: miniature real-shaped annotations for HGVS keys."""
    frame = pd.DataFrame.from_dict(rows, orient="index").rename_axis("hgvs_pro").reset_index()
    annotations = []
    for key in frame.hgvs_pro:
        ref, position, alt = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|=)(?:_wt)?", key).groups()
        annotations.append(dict(aa_pos=int(position), pos_aminoacid=int(position), str_aa_wt=ref,
                                str_aa_mut=ref if alt == "=" else alt,
                                wt_aminoacid=amino_acid_dict_3_to_num[ref],
                                alt_aminoacid=amino_acid_dict_3_to_num[ref if alt == "=" else alt],
                                domain="fixture_domain"))
    return pd.concat([frame, pd.DataFrame(annotations)], axis=1)


def real_pair_builder(train, mask, source, target, target_hgvs):
    """Test adapter that exercises production projection, labeling and B grouping."""
    assert mask[target_hgvs][target + "_score"] == 1
    frame = annotated_frame(train)
    masks = annotated_frame(mask)
    layouts = PairLayouts(frame, sequences_for(source, target))
    layout = layouts.get(source, target)
    projected = layout.label(layout.project(frame, [source + "_score"]), source, target)
    row = projected.loc[projected.hgvs_pro.eq(target_hgvs)].iloc[0]
    # The scorer's availability path sees no truth; deliberately use no truth frame.
    split = RegularSplit(frame, None, masks, (source, target), layouts=layouts)
    target_index = frame.index[frame.hgvs_pro.eq(target_hgvs)][0]
    return dict(task="B1" if split.observed(source, target)[target_index] else "B0",
                target_hgvs=row.target_hgvs, source_hgvs=row.source_hgvs,
                source_score=row[source + "_score"])


@pytest.fixture(scope="module")
def pair_builder():
    spec = os.environ.get("PAIR_BUILDER")
    if spec:
        module, function = spec.split(":")
        return getattr(importlib.import_module(module), function)
    return real_pair_builder


@pytest.mark.parametrize("source,target,source_key,target_key,value,other", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("availability", ["retained", "masked", "natural"])
def test_heldout_target(pair_builder, source, target, source_key, target_key, value, other, availability):
    sc, tc = source + "_score", target + "_score"
    train = {k: {sc: v, tc: None} for k, v in other.items()}
    train[target_key] = {sc: None, tc: None}
    train[source_key] = {sc: value if availability == "retained" else None, tc: None}
    mask = {k: {sc: 0, tc: 0} for k in train}
    mask[target_key][tc] = 1
    mask[source_key][sc] = int(availability == "masked")

    event = pair_builder(train, mask, source, target, target_key)
    assert event["target_hgvs"] == target_key
    assert event["source_hgvs"] == source_key  # Identity survives missing measurements.
    assert event["task"] == ("B1" if availability == "retained" else "B0")
    if availability == "retained":
        assert event["source_score"] == value
    else:
        assert event["source_score"] is None or math.isnan(event["source_score"])


@pytest.mark.parametrize("source,target,source_key,target_key,value,other", CASES, ids=CASE_IDS)
def test_distinct_destination_does_not_supply_source(pair_builder, source, target, source_key, target_key, value, other):
    sc, tc = source + "_score", target + "_score"
    train = {k: {sc: v, tc: None} for k, v in other.items()}
    train[target_key] = {sc: None, tc: None}
    mask = {k: {sc: 0, tc: int(k == target_key)} for k in train}
    event = pair_builder(train, mask, source, target, target_key)
    assert event["task"] == "B0"
    assert event["source_hgvs"] is None
    assert event["source_score"] is None or np.isnan(event["source_score"])
