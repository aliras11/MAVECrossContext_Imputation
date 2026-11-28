"""Round-trip legacy regular-loss tables using the production statistics reader."""
import csv
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"postprocessing"))
from collect_regular_losses import collect, expected_files, COLUMN, SINGLE, MEAN
from protein_profiles import CONTEXTS
from mave_statistics.loaders import load_main_results


def write_score_grid(protein, root):
    contexts = CONTEXTS[protein]
    values = {"W": (2, 3), "B1": (1, 4), "B0": (3, 2)}
    for rel, models in expected_files(protein, 40, 1).items():
        path = root / rel
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",newline="") as out:
            writer = None
            for model,(src,tgt,_) in models.items():
                groups = [(src,"B1"),(src,"B0")] if src!=tgt else (
                    [(tgt,"W")] + [(c,t) for c in contexts if c!=tgt for t in ("B1","B0")])
                for other,task in groups:
                    loss,n = values[task]
                    if model == "basic_linear" and task == "B0":
                        n,loss=0,float("nan")
                    row=dict(protein=protein, rate=40, split=1, source=src, target=tgt,
                             evaluation_source=other, task=task, fit="W" if src==tgt else "B",
                             model=model,rmse=loss,n=n,eligible=7,sse=loss*loss*n if n else 0,
                             code_sha256="release",pairing_schema="paired",truth_sha256="truth",
                             train_sha256="masked",mask_sha256="mask",prediction_sha256=model)
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


@pytest.mark.parametrize("protein",["mthfr","agxt","cbs","aire"])
def test_reader_round_trip(protein,tmp_path):
    pred=tmp_path/"predictions"
    dest=tmp_path/"splits_results_0506"
    write_score_grid(protein,pred)
    count=collect(protein,[pred],tmp_path/"data_splits",dest,rates=[40],splits=[1])
    assert count == {"mthfr":592,"agxt":152,"cbs":40,"aire":11}[protein]
    contexts=tuple(CONTEXTS[protein])
    rows=load_main_results(dest,expected_splits=1,contexts=contexts,rates=(40,))
    w=rows[rows.loss_type.eq("within_map")]
    assert set(w.rmse)=={2} and set(w.n_points)=={3}
    assert len(w)==len(contexts)*10  # mean, kNN-direct, six PCA ranks, singleAE and RF
    if len(contexts)>1:
        b1=rows[rows.loss_type.eq("regression_test")]
        b0=rows[rows.loss_type.eq("double_missing")]
        assert len(b1)==len(contexts)*(len(contexts)-1)*10
        assert set(b1.rmse)=={1} and set(b1.n_points)=={4}
        assert set(b0.rmse)=={3} and set(b0.n_points)=={2} and "basic_linear" not in set(b0.model)
        if protein!="mthfr":
            assert "av→av" not in set(rows.shift_type)
        single=pd.read_csv(dest/SINGLE)
        pair=single[single["src-tgt"]==(contexts[0]+"-to-"+contexts[1])].iloc[0]
        assert pair.rmse_non_training == pytest.approx(((4+18)/6)**0.5)
    for method in ["mean","knn_direct","knn_diff"]:
        assert len(pd.read_csv(dest/COLUMN[method]))==len(contexts)
    mean=pd.read_csv(dest/MEAN)
    assert mean.train_file.str.startswith("data_splits/").all()
    assert mean.prediction_file.str.startswith("predictions/within/mean/").all()


def test_retry_and_incomplete_group_protect_published_summaries(tmp_path):
    pred=tmp_path/"predictions"
    dest=tmp_path/"summaries"
    write_score_grid("cbs",pred)
    def run():
        collect("cbs",[pred],tmp_path/"data_splits",dest,rates=[40],splits=[1])
    run()
    run()
    before=dest.resolve()
    file=next((pred/"regular_scores").rglob("mean/*.csv"))
    original=file.read_text()
    file.write_text("\n".join(original.splitlines()[:-1])+"\n")
    with pytest.raises(ValueError,match="incomplete"):
        run()
    file.unlink()
    with pytest.raises(ValueError,match="missing"):
        run()
    assert dest.resolve()==before and (dest/SINGLE).exists()


def test_slurm_full_grid_collects_after_all_six_arrays(tmp_path):
    import os, subprocess
    stub=tmp_path/"sbatch"
    log=tmp_path/"log"
    stub.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\nwc -l < "{log}" | tr -d " "\n')
    stub.chmod(0o755)
    subprocess.run(["bash",str(ROOT/"cluster/submit_regular_with_summaries.sh"),"agxt"],
                   env=dict(os.environ,PATH=str(tmp_path)+":"+os.environ["PATH"]),check=True)
    calls=log.read_text().splitlines()
    assert [c.split()[-1] for c in calls[:-1]]==['10','20','40','60','80','90']
    assert "--dependency=afterok:1:2:3:4:5:6" in calls[-1] and "collect_regular_losses.py" in calls[-1]
