"""Map annotated HGVS rows onto the shared 22-channel protein representation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from preprocess import (
    amino_acid_dict_3_to_1,
    amino_acid_dict_3_to_num,
    amino_acid_dict_num_to_3,
    maskedarray_to_torch_tensor,
    place_ones_wt_aa_pos,
    place_trues_wt_aa_pos,
)


@dataclass
class AssayCoordinates:
    sequence: str
    positions: np.ndarray
    channels: np.ndarray
    compatible: np.ndarray

    def check_values(self, values):
        scores = values.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(scores).any():
            raise ValueError(f"{values.name}: infinite measurement")
        if np.isfinite(scores[~self.compatible]).any():
            raise ValueError(f"{values.name}: observed value with incompatible reference residue")

    def prepare(self, values):
        # Preserve the original float64 masked-array mean fill before conversion
        # to float32. The measured synonymous channel stays separate from WT=1.
        raw = np.full((22, len(self.sequence)), 99999., dtype=float)
        known = self.compatible & values.notna().to_numpy()
        raw[self.channels[known], self.positions[known]] = values[known]
        tensor, mask = maskedarray_to_torch_tensor(np.ma.masked_values(raw, 99999))
        return place_ones_wt_aa_pos(tensor, self.sequence), place_trues_wt_aa_pos(mask, self.sequence)

    def unpack(self, tensor, index):
        if tuple(tensor.shape) != (22, len(self.sequence)):
            raise ValueError("Tensor shape does not match the assay sequence")
        values = tensor.numpy()[self.channels, self.positions]
        if values.dtype == bool:
            return pd.Series(values & self.compatible, index=index)
        # Export the full float32 value as a Python-precision float, as in
        # tensor_to_hgvs_dataframe. A key from the other background has no value.
        return pd.Series(np.where(self.compatible, values.astype(float), np.nan), index=index)


def _bounded_integers(column, maximum):
    numeric = pd.to_numeric(column, errors="coerce")
    valid = numeric.between(1, maximum) & numeric.eq(numeric.round())
    if not valid.fillna(False).all():
        raise ValueError(f"{column.name} must contain integers between 1 and {maximum}")
    return numeric.astype(int)


def coordinates_by_context(frame, sequences):
    """Check annotations, including masked rows, against every declared background."""
    unique_sequences = set(sequences.values())
    if not unique_sequences or len({len(seq) for seq in unique_sequences}) != 1:
        raise ValueError("Assay sequences must share one protein coordinate system")
    canonical = set(amino_acid_dict_3_to_1.values())
    if any(not seq or not set(seq) <= canonical for seq in unique_sequences):
        raise ValueError("Assay sequences must contain canonical one-letter amino acids")

    length = len(next(iter(unique_sequences)))
    position = _bounded_integers(frame["aa_pos"], length)
    alternate = _bounded_integers(frame["alt_aminoacid"], 22)
    keys = frame["hgvs_pro"]
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError("HGVS keys must be present and unique")

    wt = frame["str_aa_wt"]
    ref = wt.map(amino_acid_dict_3_to_1)
    if ref.isna().any():
        raise ValueError("Unknown reference residue")
    synonymous = keys.str.endswith("=")
    alt_name = alternate.map(amino_acid_dict_num_to_3)
    if (synonymous & alt_name.ne(wt) & alt_name.ne("=")).any():
        raise ValueError("Synonymous HGVS and alternate residue disagree")
    # Synthetic WT anchors are labelled p.RefNRef_wt in upstream exports.
    mut = alt_name.mask(synonymous, "=")
    expected = "p." + wt + position.astype(str) + mut + np.where(mut.eq(wt), "_wt", "")
    if not expected.eq(keys).all():
        raise ValueError(f"HGVS key disagrees with tensor coordinates: {keys[expected.ne(keys)].iloc[0]}")
    if "str_aa_mut" in frame and not frame["str_aa_mut"].eq(mut.where(~synonymous, wt)).all():
        raise ValueError("HGVS key disagrees with str_aa_mut")
    if "wt_aminoacid" in frame and not frame["wt_aminoacid"].eq(wt.map(amino_acid_dict_3_to_num)).all():
        raise ValueError("Reference residue disagrees with wt_aminoacid")
    if "pos_aminoacid" in frame and not frame["pos_aminoacid"].eq(position).all():
        raise ValueError("HGVS position disagrees with pos_aminoacid")

    positions = position.to_numpy() - 1
    channels = alternate.mask(synonymous, 21).to_numpy() - 1
    by_sequence = {}
    for seq in unique_sequences:
        compatible = ref.to_numpy() == np.asarray(list(seq))[positions]
        by_sequence[seq] = AssayCoordinates(seq, positions, channels, compatible)
    if not np.logical_or.reduce([c.compatible for c in by_sequence.values()]).all():
        raise ValueError("HGVS reference residue is absent from every assay sequence at its position")
    return {context: by_sequence[seq] for context, seq in sequences.items()}
