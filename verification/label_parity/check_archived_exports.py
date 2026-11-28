"""Verify how the original positional AE scoring mask landed on archived output rows."""
import itertools
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np

root = Path.home()/"multiprotein_map_imputation_runs"
bank = Path.home()/"imputation_mthfr_run_mar6/data_splits"
sys.path.insert(0,str(root/"scripts/imputation"))
from regular_scoring import load_split
from protein_profiles import CONTEXTS

names = CONTEXTS["mthfr"]
rate, split = 40, 1
train = bank/"test_frac_40/train_split_r40_s1.csv"
mask = bank/"test_frac_40/mask_r40_s1.csv"
truth = root/"mthfr/full_data/mthfr_crossAllcontext_domainannotation.csv"
data = load_split(truth,train,mask,names)
seqs = {c:"".join((root/"scripts/imputation/sequences"/(v+".fasta")).read_text().splitlines()[1:]) for c,v in names.items()}
layouts = data.set_pairing(seqs)
keys = pd.Index(data.train.hgvs_pro)
total_files = 0
compared = 0
old_scored = 0
overlap_files = 0
unaffected_numeric = 0
for src,tgt in itertools.permutations(names,2):
    held = data.mask[tgt+"_score"].eq(1).to_numpy()
    source = data.train[src+"_score"].notna().to_numpy()
    actual_new = data.observed(src,tgt)
    # Source and target runs on the same genetic background share all HGVS ids.
    # For the cross-background check below, explicitly exclude residue 222.
    unaffected = np.ones(len(keys), dtype=bool) if src[:2]==tgt[:2] else ~keys.str.match(r"^p\.[A-Z][a-z]{2}222[^0-9]")
    for folder,ending in (("single_AE3_testfrac40","singleAE"),("Dual_AE3_testfrac40","DualAE")):
        rel = Path(folder)/"split_1"/f"{src}_to_{tgt}_{ending}.csv"
        old = pd.read_csv(bank/rel,usecols=["hgvs_pro",tgt+"_imputed"])
        assert pd.Index(old.hgvs_pro).equals(keys), rel
        scored = held & old[tgt+"_imputed"].notna().to_numpy()
        assert np.array_equal(actual_new[scored & unaffected], source[scored & unaffected]), rel
        compared+=int((scored & unaffected).sum())
        old_scored+=int(scored.sum())
        total_files+=1
        new_path=root/"validation"/f"mthfr_{src}_to_{tgt}"/rel
        if new_path.exists():
            new=pd.read_csv(new_path).set_index("hgvs_pro")
            target_keys=keys[scored & unaffected]
            aligned=new.loc[target_keys]
            assert aligned.target_hgvs.eq(aligned.index).all()
            assert np.array_equal(aligned.seen_in_training_src.to_numpy(), source[scored & unaffected])
            assert aligned[tgt+"_imputed"].notna().all()
            overlap_files+=1
            unaffected_numeric+=len(target_keys)
result=dict(rate=rate,split=split,historical_AE_files=total_files,
            historical_scored_targets_including_model_repetitions=old_scored,
            historical_unaffected_comparisons_including_model_repetitions=compared,
            saved_new_AE_files_compared=overlap_files,
            unchanged_labels_compared_in_saved_new_files=unaffected_numeric)
assert total_files==112 and overlap_files==4
Path("historical_export_check.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
