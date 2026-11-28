"""Audit regular-mask B1/B0 membership on Pitt's archived and deployed split banks."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path.home() / "multiprotein_map_imputation_runs"
OLD = Path.home() / "imputation_mthfr_run_mar6"
sys.path.insert(0, str(ROOT / "scripts/imputation"))
from regular_scoring import load_split
from protein_profiles import CONTEXTS, RATES

PROTEIN = sys.argv[1]
DEST = Path(sys.argv[2])
names = CONTEXTS[PROTEIN]
directions = list(itertools.permutations(names, 2))
seqs = {c: "".join((ROOT/"scripts/imputation/sequences"/(f+".fasta")).read_text().splitlines()[1:])
        for c, f in names.items()}
bank = ROOT / PROTEIN / "data_splits"
full = next((ROOT/PROTEIN/"full_data").glob("*domainannotation*.csv"))
records = pd.read_csv(bank/"split_checksums.csv").set_index(["missing_pct", "split"])
rates = tuple(RATES)
assert len(records) == len(rates)*50 and records.index.is_unique
summary = Counter()
by_position = Counter()
discrepancies = []
pair_counts = []
historical = {}
historical_issues = []
historical_extra = {}
historical_match = Counter()
historical_seen = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if PROTEIN == "mthfr":
    archives = {"single_AE":"single_AE3_rmse_results.csv", "dual_AE":"dual_AE3_rmse_results.csv",
                "MICE_PMM":"mice_loss_measurements_all_splits_rates2.csv",
                "MICE_RF":"mice_loss_measurements_all_splits_ratesrf2.csv"}
    for model, filename in archives.items():
        path = OLD/"splits_results_0506"/filename
        book = {}
        for row in csv.DictReader(path.open()):
            a,b = re.split(r"-to-|->", row["src-tgt"])
            if a == b:
                continue
            key = (int(row["rate"]),int(row["split"]),a,b)
            assert key not in book
            book[key] = tuple(int(float(row[c] or 0)) for c in ("n_regression_test_loss","n_double_missing"))
        historical[model] = book
        historical_seen[model] = set()


def independent_matches(keys, source, target):
    # The assay designs specify these reference changes, independent of production tensor coordinates.
    source_refs = {}
    target_refs = {}
    if PROTEIN == "mthfr":
        source_refs = {222: "Val" if source.startswith("av") else "Ala"}
        target_refs = {222: "Val" if target.startswith("av") else "Ala"}
    if PROTEIN == "agxt":
        refs = {"reference":{11:"Pro",340:"Ile"}, "minor":{11:"Leu",340:"Met"}}
        source_refs, target_refs = refs[source.split("_")[0]], refs[target.split("_")[0]]
    take = np.arange(len(keys))
    for pos, ref in source_refs.items():
        other = target_refs[pos]
        if ref == other:
            continue
        for j in np.flatnonzero(keys.str.match(rf"^p\.{other}{pos}([A-Z][a-z]{{2}})$")):
            destination = keys[j][len(f"p.{other}{pos}"):]
            wanted = f"p.{ref}{pos}{destination}"
            if wanted in keys:
                take[j] = keys.get_loc(wanted)
    return take


layouts = None
coords = None
for rate, split in itertools.product(rates, range(1,51)):
    label = f"r{rate}_s{split}.csv"
    folder = bank/f"test_frac_{rate}"
    train = folder/("train_split_"+label)
    mask = folder/("mask_"+label)
    info = records.loc[(rate,split)]
    for path, field in ((train,"train_sha256"),(mask,"mask_sha256")):
        assert sha(path) == info[field], path
        if PROTEIN == "mthfr":
            old_path = OLD/"data_splits"/folder.name/path.name
            assert sha(old_path) == info[field], old_path
    data = load_split(full, train, mask, names)
    layouts = data.set_pairing(seqs, layouts)
    ids = pd.Index(data.train.hgvs_pro)
    if coords is None or not coords.equals(ids):
        coords = ids.copy()
        expected = {(s,t):independent_matches(coords,s,t) for s,t in directions}

    summary["splits"] += 1
    for tgt in names:
        tc = tgt+"_score"
        old_held = data.train[tc].isna().to_numpy() & data.truth[tc].notna().to_numpy()
        new_held = data.mask[tc].eq(1).to_numpy()
        if not np.array_equal(old_held, new_held):
            raise ValueError(f"Held targets differ: {PROTEIN} {tgt} {rate}/{split}")
        summary["held_W"] += int(new_held.sum())
        j = np.flatnonzero(old_held)
        for src in names:
            if src == tgt:
                continue
            # Preserve membership and uniqueness under production between-map projection.
            keep = layouts.get(src,tgt).rows
            if not np.array_equal(j, keep[new_held[keep]]):
                raise ValueError(f"Lost/duplicate held targets: {src} -> {tgt} {rate}/{split}")
            summary["directed_pair_splits"] += 1
            old_col = data.train[src+"_score"].notna().to_numpy()
            old_b1 = old_col[j]                         # historic same-HGVS rule
            new_b1 = data.observed(src,tgt)[j]          # deployed scorer's actual method
            exp_index = expected[src,tgt][j]
            remap = exp_index != j
            predicted = old_col[exp_index]             # independent identity-based oracle
            bad = new_b1 != predicted
            summary["unexpected"] += int(bad.sum())
            if bad.any() and len(discrepancies)<20:
                for i in np.flatnonzero(bad)[:4]:
                    discrepancies.append([rate,split,src,tgt,ids[j[i]],ids[exp_index[i]],bool(old_b1[i]),bool(new_b1[i])])
            summary["held_pair_events"] += len(j)
            for affected, band in [(False,"unaffected"),(True,"remapped")]:
                subset = remap if affected else ~remap
                for a,b,name in [(True,True,"B1_B1"),(False,False,"B0_B0"),(True,False,"B1_B0"),(False,True,"B0_B1")]:
                    summary[band+"_"+name] += int(np.sum(subset & (old_b1==a) & (new_b1==b)))
            for i in np.flatnonzero(old_b1 != new_b1):
                v = ids[j[i]]
                pos = re.search(r"\d+",v).group()
                by_position[(pos,"Ter" if v.endswith("Ter") else "other")] += 1
            counts = (int(old_b1.sum()), int((~old_b1).sum()))
            pair_counts.append([rate,split,src,tgt,*counts,int(new_b1.sum()),int((~new_b1).sum())])
            key=(rate,split,src,tgt)
            for model, book in historical.items():
                saved=book.get(key)
                if saved is not None:
                    historical_seen[model].add(key)
                if saved==counts:
                    historical_match[model]+=1
                else:
                    historical_issues.append({"model":model, "key":key, "historical_scored":saved,"same_row_eligible":counts})
    if split == 50:
        print(PROTEIN,rate,"complete",flush=True)

for model, book in historical.items():
    historical_extra[model]=len(set(book)-historical_seen[model])
DEST.mkdir(exist_ok=True,parents=True)
with (DEST/(PROTEIN+"_pair_counts.csv")).open("w",newline="") as handle:
    writer=csv.writer(handle)
    writer.writerow(["rate","split","source","target","old_B1","old_B0","new_B1","new_B0"])
    writer.writerows(pair_counts)
report=dict(protein=PROTEIN,counts=dict(summary),changes_by_position={"_".join(k):v for k,v in by_position.items()},
            unexpected_examples=discrepancies,archived_count_matches=dict(historical_match),
            archived_rows_without_a_split=historical_extra,archived_discrepancies=len(historical_issues),
            archived_discrepancy_examples=historical_issues[:12])
(DEST/(PROTEIN+".json")).write_text(json.dumps(report,indent=2)+"\n")
if historical_issues:
    (DEST/(PROTEIN+"_archived_count_differences.json")).write_text(json.dumps(historical_issues)+"\n")
print(json.dumps(report), flush=True)
assert summary["unexpected"] == 0
