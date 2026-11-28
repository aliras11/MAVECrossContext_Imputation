"""Fit the established Python imputation methods to a selected regular training split."""
from pathlib import Path
from tempfile import TemporaryDirectory

from protein_profiles import PCA_RANKS
from pair_alignment import PairLayouts


def _save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        frame.to_csv(temporary, index=False)
        temporary.replace(path)


def _within(frame, method, target, coordinates):
    score, se = f"{target}_score", f"{target}_se"
    result = frame[["hgvs_pro"]].copy()
    if method == "mean":
        for col in (score, se):
            by_position = frame.groupby("pos_aminoacid")[col].transform("mean")
            result[col] = frame[col].fillna(by_position).fillna(frame[col].mean())
        yield method, result
    elif method in ("knn_direct", "knn_diff"):
        from knn_runon_splits import impute_all_columns_knn_blosum, load_blosum_matrix

        matrix = load_blosum_matrix("BLOSUM100", Path(__file__).with_name("blosum100.iij"))
        columns = ["hgvs_pro", "aa_pos", "str_aa_wt", "str_aa_mut", score, se]
        predictions = impute_all_columns_knn_blosum(
            frame[columns], matrix, k=5, pos_window=0, sim_mode=method.removeprefix("knn_")
        )
        yield method, predictions[["hgvs_pro", score+"_imputed", se+"_imputed", score+"_method", se+"_method"]]
    elif method == "pca":
        import torch
        from pca_runon_splits import pca_impute_within_map

        tensor, mask = coordinates.prepare(frame[score])
        for k in PCA_RANKS:
            reconstructed, _ = pca_impute_within_map(tensor.numpy(), mask.numpy(), k)
            values = coordinates.unpack(torch.tensor(reconstructed, dtype=torch.float32), frame.index)
            yield f"pca_k{k}", result.assign(**{score: frame[score].fillna(values)})
    else:
        raise ValueError(f"Unknown Python imputation method: {method}")


def _autoencoders(frame, method, target, sources, maps, out, rate, split, layouts=None):
    from training_regimes import train_cross_map_with_simpleae, train_dual_column_imputer

    target_map = maps[target]
    tgt, tgt_mask = target_map.prepare(frame[f"{target}_score"])
    for source in sources:
        if method == "dual" and source == target:
            continue
        source_map = maps[source]
        src, src_mask = ((tgt, tgt_mask) if source == target
                         else source_map.prepare(frame[f"{source}_score"]))
        # Columns align by absolute protein position and alternate-AA channel,
        # including at background substitutions. Each output and training mask
        # maps back through its own reference sequence to recover the HGVS key.
        result = frame[["hgvs_pro"]].copy()
        if method == "single":
            _, _, _, pred = train_cross_map_with_simpleae(
                src, tgt, src_mask, tgt_mask, latent_dim=12, epochs=1000, batch_size=128,
                lr=1e-4, weight_decay=0.0, seed=42, verbose=False, impute_mask=tgt_mask,
            )
            result[f"{source}_score"] = frame[f"{source}_score"]
            folder, suffix, model = "single_AE3", "singleAE", "SimpleAE"
        else:
            _, _, recon, pred = train_dual_column_imputer(
                src, src_mask, tgt, tgt_mask, encoder_dim=12, epochs=1000, batch_size=128,
                lr=1e-4, seed=42, recon_weight=0.7,
            )
            result[f"{source}_imputed"] = source_map.unpack(recon, frame.index)
            result[f"{source}_score_trainset"] = frame[f"{source}_score"]
            result[f"{target}_score_trainset"] = frame[f"{target}_score"]
            folder, suffix, model = "Dual_AE3", "DualAE", "DualAE"
        result[f"{target}_imputed"] = target_map.unpack(pred, frame.index)
        result["seen_in_training_src"] = source_map.unpack(src_mask, frame.index)
        result["seen_in_training_tgt"] = target_map.unpack(tgt_mask, frame.index)
        result["tgt_src_relation"] = f"{source}->{target}"
        result["model"] = model
        if layouts is not None and source != target:
            # Fit the original tensors, then put source measurements,
            # reconstructions and tensor-mask flags on the paired target rows.
            # The target values always retain their own original row indices.
            source_columns = [f"{source}_score"] if method == "single" else [
                f"{source}_imputed", f"{source}_score_trainset"]
            layout = layouts.get(source, target)
            result = layout.project(result, [*source_columns, "seen_in_training_src"])
            result = layout.label(result, source, target)
        path = out / f"{folder}_testfrac{rate}" / f"split_{split}" / f"{source}_to_{target}_{suffix}.csv"
        _save(result, path)


def fit_python(frame, method, target, sources, sequences, out, rate, split, *, layouts=None):
    """Fit one target, using only training scores and its declared protein backgrounds."""
    if layouts is None:
        layouts = PairLayouts(frame, sequences)
    if layouts.keys.tolist() != frame["hgvs_pro"].tolist():
        raise ValueError("Pair layouts do not match training HGVS order")
    if {context: coords.sequence for context, coords in layouts.maps.items()} != sequences:
        raise ValueError("Pair layout context sequences do not match requested sequences")
    maps = layouts.maps
    out = Path(out)
    if method in ("single", "dual"):
        for context in dict.fromkeys([target, *sources]):
            maps[context].check_values(frame[f"{context}_score"])
        _autoencoders(frame, method, target, sources, maps, out, rate, split, layouts)
        return
    coordinates = maps[target]
    coordinates.check_values(frame[f"{target}_score"])
    if method in ("mean", "knn_direct", "knn_diff"):
        coordinates.check_values(frame[f"{target}_se"])
    for name, result in _within(frame, method, target, coordinates):
        path = out / "within" / name / f"test_frac_{rate}" / f"split_{split}" / f"{target}.csv"
        _save(result, path)
