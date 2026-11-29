"""Validate regular-mask splits and score a single fit on HGVS-matched variants."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


from protein_profiles import PCA_RANKS, REGRESSIONS
WITHIN_ONLY = ("mean", "knn_direct", "knn_diff", *(f"pca_k{k}" for k in PCA_RANKS))
BETWEEN_ONLY = ("dual", "pmm", *REGRESSIONS)
KEY = "hgvs_pro"


@dataclass
class RegularSplit:
    # All three frames use the training CSV's row order and a positional index.
    train: pd.DataFrame
    truth: pd.DataFrame
    mask: pd.DataFrame
    contexts: tuple
    layouts: object = None
    _availability: dict = field(default_factory=dict)

    def set_pairing(self, sequences, layouts=None):
        from pair_alignment import PairLayouts
        if (layouts is None or not layouts.keys.equals(pd.Index(self.train[KEY]))
                or {context: coords.sequence for context, coords in layouts.maps.items()} != sequences):
            layouts = PairLayouts(self.train, sequences)
        for context, coordinates in layouts.maps.items():
            for suffix in ("_score", "_se"):
                if context + suffix in self.truth:
                    coordinates.check_values(self.truth[context + suffix])
        self.layouts = layouts
        self._availability.clear()
        return layouts

    def observed(self, source, target):
        if source != target and self.layouts is None:
            raise ValueError("Call set_pairing(sequences) before cross-context source availability")
        pair = (source, target)
        if pair not in self._availability:
            present = self.train[source + "_score"].notna().to_numpy()
            if self.layouts is not None:
                present = present[self.layouts.get(source, target).source_for_target]
            self._availability[pair] = present
        return self._availability[pair]


def _read_keyed(path):
    frame = pd.read_csv(path, converters={"regression_error": str})
    if "hgvs" in frame:
        if KEY in frame:
            raise ValueError(f"{path}: ambiguous HGVS columns")
        frame = frame.rename(columns={"hgvs": KEY})
    if KEY not in frame or frame.empty:
        raise ValueError(f"{path}: missing variants or {KEY} column")
    keys = frame[KEY]
    if keys.isna().any() or not keys.map(lambda key: isinstance(key, str) and bool(key.strip())).all():
        raise ValueError(f"{path}: missing or invalid {KEY} identifier")
    if not keys.is_unique:
        raise ValueError(f"{path}: duplicate {KEY} {keys[keys.duplicated()].iloc[0]!r}")
    if np.isinf(frame.select_dtypes(include=np.number).to_numpy()).any():
        raise ValueError(f"{path}: infinite numeric value")
    return frame.set_index(KEY)


def _align(frame, index, path):
    if not frame.index.equals(index):
        if len(frame.index) != len(index) or not index.isin(frame.index).all():
            raise ValueError(f"{path}: {KEY} identifier set differs from training data")
        frame = frame.loc[index]
    return frame.reset_index()


def _numeric(frame, column):
    if column not in frame:
        raise ValueError(f"Missing column {column}")
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(f"Infinite value in {column}")
    return values


def load_split(truth_path, train_path, mask_path, contexts):
    """Read and validate the complete input before giving the original train order to a fit."""
    train = _read_keyed(train_path)
    index = train.index
    train = train.reset_index()
    truth = _align(_read_keyed(truth_path), index, truth_path)
    mask = _align(_read_keyed(mask_path), index, mask_path)
    if set(truth.columns) != set(train.columns) or set(mask.columns) != set(train.columns):
        raise ValueError("Column sets differ across truth, training data, and mask")
    contexts = tuple(contexts)
    scores = [c for c in truth if c.endswith("_score")]
    ses = [c[:-6] + "_se" for c in scores]
    if not contexts or any(c + "_score" not in scores for c in contexts):
        raise ValueError("Requested contexts must appear in the input score columns")
    if set(ses) != {c for c in truth if c.endswith("_se")}:
        raise ValueError("Each input context requires paired score and SE columns")

    for score, se in zip(scores, ses):
        marks = _numeric(mask, score)
        if not np.isin(marks, [0, 1]).all() or not np.array_equal(marks, _numeric(mask, se)):
            raise ValueError(f"Invalid or unpaired score/SE mask for {score}")
        held = marks.astype(bool)
        for col in (score, se):
            full, retained = _numeric(truth, col), _numeric(train, col)
            if not np.isfinite(full[held]).all() or not np.isnan(retained[held]).all():
                raise ValueError(f"Held-out {col} requires observed truth and missing training values")
            # Use the same serialization tolerance as the original split-bank audit.
            if not np.allclose(full[~held], retained[~held], rtol=1e-13, atol=1e-14, equal_nan=True):
                raise ValueError(f"Unmasked training {col} differs from truth")
    for col in truth.columns.difference(scores + ses + [KEY]):
        for frame in (train, mask):
            same = frame[col].eq(truth[col]) | (frame[col].isna() & truth[col].isna())
            if not same.all():
                raise ValueError(f"Annotation {col} differs from truth")
    return RegularSplit(train, truth, mask, contexts)


def _prediction_column(model, target):
    if model in ("single", "dual"):
        return target + "_imputed"
    if model in ("knn_diff", "knn_direct"):
        return target + "_score_imputed"
    return target + "_score"


def _check_close(actual, expected, label):
    # R fwrite and pandas round numeric values differently on CSV export.
    if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError(f"{label} disagrees with the training data")


def _training_seen(data, context):
    """AE tensor masks also include synthetic WT anchors, unlike B1 availability."""
    seen = data.train[context + "_score"].notna().to_numpy()
    if data.layouts is not None:
        coordinates = data.layouts.maps[context]
        seen |= coordinates.compatible & data.train[KEY].str.endswith("_wt").to_numpy()
    return seen


def _check_fit(output, train, model, source, target, prediction, held, training_seen):
    sc, tc = source + "_score", target + "_score"
    if model in ("single", "dual"):
        for role, col in (("src", sc), ("tgt", tc)):
            flag = f"seen_in_training_{role}"
            if flag in output:
                seen = output[flag]
                if not seen.isin([True, False]).all() or not np.array_equal(seen, training_seen[role]):
                    raise ValueError(f"Incorrect {flag} for {col}")
            exported = col if model == "single" and role == "src" else col + "_trainset"
            if exported in output:
                _check_close(_numeric(output, exported), train[col], exported)
        if "tgt_src_relation" in output and not output.tgt_src_relation.eq(source + "->" + target).all():
            raise ValueError("Autoencoder source/target relation differs from requested fit")
        expected_model = "SimpleAE" if model == "single" else "DualAE"
        if "model" in output and not output["model"].eq(expected_model).all():
            raise ValueError("Autoencoder model label differs from requested fit")
    if model in REGRESSIONS:
        expected_pair = sc + "_to_" + tc
        # These CSVs retain observed targets and copy the masked source column.
        _check_close(_numeric(output, sc), train[sc], sc)
        retained = train[tc].notna()
        _check_close(prediction[retained], train.loc[retained, tc], tc)
    else:
        expected_pair = source + "_to_" + target
    if "map_pair" in output and not output["map_pair"].eq(expected_pair).all():
        raise ValueError("Output map_pair differs from requested fit")
    if model == "mean":
        means = train.groupby("pos_aminoacid")[tc].mean()
        expected = train[tc].fillna(train["pos_aminoacid"].map(means)).fillna(train[tc].mean())
        checked = held | train[tc].notna()
        _check_close(prediction[checked], expected[checked], "Column mean prediction")


def score_output(data, path, model, source, target, evaluation_sources):
    """Score a fit; cross-context evaluation requires data.set_pairing(sequences)."""
    within = source == target
    allowed = ("single", "rf", *(WITHIN_ONLY if within else BETWEEN_ONLY))
    if model not in allowed:
        raise ValueError(f"Invalid model {model!r} for {source} to {target}")
    evaluation_sources = tuple(dict.fromkeys(evaluation_sources))
    if any(c not in data.contexts for c in (source, target, *evaluation_sources)):
        raise ValueError("Fit or evaluation context is absent from the split profile")
    if data.layouts is None and (not within or any(c != target for c in evaluation_sources)):
        raise ValueError("Call set_pairing(sequences) before scoring cross-context comparisons")
    train = data.train
    positions = np.arange(len(train))
    layout = None
    if not within and data.layouts is not None:
        layout = data.layouts.get(source, target)
        positions = layout.rows
        train = layout.project(train, [source + "_score"])
    output = _align(_read_keyed(path), pd.Index(train[KEY]), path)
    if layout is not None:
        for col, expected in (("source_hgvs", layout.source_ids), ("target_hgvs", layout.target_ids)):
            if col not in output or not output[col].fillna("").eq(pd.Series(expected).fillna("")).all():
                raise ValueError(f"Incorrect paired {col}: {path}")
        for col, expected in (("source_context", source), ("target_context", target)):
            if col not in output or not output[col].eq(expected).all():
                raise ValueError(f"Incorrect paired context {col}: {path}")
    prediction = _numeric(output, _prediction_column(model, target))
    tc = target + "_score"
    held = data.mask[tc].iloc[positions].reset_index(drop=True).eq(1)
    returned = np.isfinite(prediction)
    r_error = ""
    if model in REGRESSIONS:
        imputed = train[tc].isna() & returned
        if "regression_error" in output:
            messages = output["regression_error"].unique()
            if len(messages) != 1:
                raise ValueError(f"{path}: inconsistent regression_error across variants")
            r_error = messages[0]
            if r_error and imputed.any():
                raise ValueError(f"{path}: regression_error with finite imputed values")
        mismatch = imputed & train[source + "_score"].isna()
    else:
        # Alternate-background HGVS rows can be absent from the target sequence
        # tensor. Those structural gaps have no target truth or holdout flag.
        mismatch = held & ~returned
    if mismatch.any():
        key = train.loc[mismatch, KEY].iloc[0]
        raise ValueError(f"{path}: unexpected prediction coverage for {mismatch.sum()} variants, including {key}")
    training_seen = {}
    if model in ("single", "dual"):
        source_positions = positions if layout is None else layout.source_for_target[positions]
        training_seen = {"src": _training_seen(data, source)[source_positions],
                         "tgt": _training_seen(data, target)[positions]}
    _check_fit(output, train, model, source, target, prediction, held, training_seen)

    groups = [(target, "W", held)] if within else []
    for other in evaluation_sources if within else [source]:
        if other != target:
            observed = data.observed(other, target)[positions]
            groups.extend([(other, "B1", held & observed), (other, "B0", held & ~observed)])

    truth = data.truth[tc].to_numpy(dtype=float)[positions]
    rows = []
    for other, task, group in groups:
        chosen = group & returned
        eligible, n = int(group.sum()), int(chosen.sum())
        errors = prediction[chosen] - truth[chosen]
        sse = float(errors @ errors)
        if not np.isfinite(sse):
            raise ValueError(f"{path}: nonfinite squared error for {task}")
        if r_error:
            status = "r_error"
        elif not eligible:
            status = "no_eligible"
        elif n == eligible:
            status = "complete"
        elif task == "B0" and model in REGRESSIONS:
            status = "source_required"
        else:
            status = "partial_fit_support" if n else "unsupported_fit"
        rows.append(dict(model=model, source=source, target=target, fit="W" if within else "B",
                         evaluation_source=other, task=task, eligible=eligible, n=n,
                         unsupported=eligible - n, status=status, r_error=r_error, sse=sse,
                         rmse=float(np.sqrt(sse / n)) if n else np.nan))
    return rows
