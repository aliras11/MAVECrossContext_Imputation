"""Independently check validation metrics using explicit background residues."""
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path("/net/dali/home/roth/ser219/multiprotein_map_imputation_runs")
CASES = [
    ("agxt", "reference_low_b6", "minor_low_b6"),
    ("agxt", "minor_low_b6", "reference_low_b6"),
    ("mthfr", "av200", "wt200"),
    ("mthfr", "wt200", "av200"),
    ("cbs", "low_b6", "high_b6"),
    ("aire", "reporter", "reporter"),
]


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def observed(value):
    return value != "" and math.isfinite(float(value))


def source_key(protein, source, target_key):
    match = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", target_key)
    if not match:
        return target_key
    reference, position, destination = match.groups()
    position = int(position)
    if protein == "mthfr" and position == 222:
        reference = "Val" if source.startswith("av") else "Ala"
    if protein == "agxt" and position in (11, 340):
        references = {"reference": {11: "Pro", 340: "Ile"}, "minor": {11: "Leu", 340: "Met"}}
        reference = references[source.split("_")[0]][position]
    return f"p.{reference}{position}{destination}"


summary = []
for protein, source, target in CASES:
    bank = ROOT / protein / "data_splits/test_frac_40"
    train = {r["hgvs_pro"]: r for r in rows(bank / "train_split_r40_s1.csv")}
    masks = rows(bank / "mask_r40_s1.csv")
    held = [r["hgvs_pro"] for r in masks if r[target + "_score"] == "1"]
    folder = ROOT / "validation" / f"{protein}_{source}_to_{target}"
    metrics = [r for path in folder.glob("regular_scores/rate_40/split_1/*/*.csv") for r in rows(path)]
    if source == target:
        selected = [r for r in metrics if r["task"] == "W"]
        assert len(selected) == 11
        assert all(int(r["eligible"]) == len(held) and int(r["n"]) == len(held) for r in selected)
        summary.append(dict(protein=protein, source=source, target=target, held=len(held),
                            models=len(selected), W=len(held)))
        continue
    expected = {}
    for key in held:
        cell = train.get(source_key(protein, source, key), {}).get(source + "_score", "")
        expected[key] = "B1" if observed(cell) else "B0"
    b1 = sum(value == "B1" for value in expected.values())
    b0 = len(held) - b1
    old_b1 = sum(observed(train[key][source + "_score"]) for key in held)
    selected = [r for r in metrics if r["evaluation_source"] == source]
    assert len(selected) == 36, (protein, len(selected))
    for row in selected:
        wanted = b1 if row["task"] == "B1" else b0
        assert int(row["eligible"]) == wanted, row
        assert row["pairing_schema"] == "position_destination_missense_stop_v1"
    summary.append(dict(protein=protein, source=source, target=target, held=len(held),
                        models=18, B1=b1, B0=b0, newly_B1=b1-old_b1))
destination = ROOT / "validation/independent_group_audit.json"
destination.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
