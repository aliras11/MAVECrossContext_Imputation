"""Fit the existing R models on temporary, masked pair-aligned split tables."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


HERE = Path(__file__).resolve().parent


def _label_output(path, train, layout, source, target):
    """Restore input HGVS order before attaching the corresponding pair labels."""
    result = pd.read_csv(path)
    if "hgvs" in result:
        if "hgvs_pro" in result:
            raise ValueError(f"{path}: ambiguous HGVS columns")
        result = result.rename(columns={"hgvs": "hgvs_pro"})
    if "hgvs_pro" not in result:
        raise ValueError(f"{path}: missing hgvs_pro identifier")
    keys = result["hgvs_pro"]
    expected = pd.Index(train["hgvs_pro"])
    if keys.isna().any() or not keys.is_unique or len(keys) != len(expected) or not expected.isin(keys).all():
        raise ValueError(f"{path}: HGVS identifiers differ from the pair training input")
    result = result.set_index("hgvs_pro").loc[expected].reset_index()
    if layout is not None:
        result = layout.label(result, source, target)
    result.to_csv(path, index=False)


def fit_r(method, data, bank, target, sources, stage, rate, split):
    """Run a selected R fit using only the masked scores in ``data.train``.

    ``bank`` identifies the original split bank for the runner API; it is never
    modified or reread. Each pair gets its own temporary bank because different
    source backgrounds can require different row projections.
    """
    from protein_runner import outputs

    if method not in ("regression", "rf", "pmm"):
        raise ValueError(f"Unknown R method: {method}")
    if data.layouts is None:
        raise ValueError("Initialize pair layouts before fitting R models")
    stage = Path(stage)
    stage.mkdir(parents=True, exist_ok=True)
    for source in sources:
        layout = data.layouts.get(source, target) if source != target else None
        train = (layout.project(data.train, [source + "_score", source + "_se"])
                 if layout is not None else data.train)
        with TemporaryDirectory(dir=stage, prefix=".r_pair_") as temporary:
            pair_bank = Path(temporary)
            folder = pair_bank / f"test_frac_{rate}"
            folder.mkdir()
            train.to_csv(folder / f"train_split_r{rate}_s{split}.csv", index=False)
            if method == "regression":
                command = ["Rscript", str(HERE / "lmm_runon_splits.R"),
                           "--splits_dir", str(pair_bank), "--rate", str(rate), "--splits", str(split),
                           "--source", source, "--target", target, "--out_dir", str(stage),
                           "--estimable-only"]
            else:
                script = "mice_rf_run_onsplits.R" if method == "rf" else "mice_runon_splits.R"
                command = ["Rscript", str(HERE / script), str(pair_bank), str(rate), str(split),
                           target, source, str(stage)]
            subprocess.run(command, check=True)
        for _, _, relative in outputs(method, target, [source], rate, split):
            _label_output(stage / relative, train, layout, source, target)
