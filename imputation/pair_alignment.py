"""Pair missense and stop variants across backgrounds without changing the split bank."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tensor_maps import coordinates_by_context


@dataclass
class PairLayout:
    # Indices in the original wide table. A matched source-only row is absorbed
    # into the target row. Unmatched source-only and target-only rows stay.
    rows: np.ndarray
    source_for_target: np.ndarray
    source_ids: np.ndarray
    target_ids: np.ndarray
    cross_background: bool
    _keys: pd.Index = field(default=None, repr=False)

    def project(self, frame, source_columns):
        if self._keys is not None and not self._keys.equals(pd.Index(frame["hgvs_pro"])):
            raise ValueError("Pair projection requires the original HGVS row order")
        result = frame.iloc[self.rows].reset_index(drop=True).copy()
        take = self.source_for_target[self.rows]
        for col in source_columns:
            result[col] = frame[col].to_numpy()[take]
        return result

    def label(self, frame, source, target):
        if self._keys is not None and not self._keys[self.rows].equals(pd.Index(frame["hgvs_pro"])):
            raise ValueError("Pair labels require the projected HGVS row order")
        result = frame.copy()
        result["source_context"] = source
        result["target_context"] = target
        result["source_hgvs"] = self.source_ids
        result["target_hgvs"] = self.target_ids
        return result


class PairLayouts:
    """Cache row mappings by sequence pair; no scores or masks are stored here."""
    def __init__(self, frame, sequences):
        self.keys = pd.Index(frame["hgvs_pro"], copy=True)
        self.maps = coordinates_by_context(frame, sequences)
        self.cache = {}

    def get(self, source, target):
        src, tgt = self.maps[source], self.maps[target]
        pair = (src.sequence, tgt.sequence)
        if pair not in self.cache:
            # Match ordinary destinations and Ter at the same position.
            # Synonymous and synthetic WT rows keep exact-HGVS semantics.
            keys = self.keys.to_numpy()
            pairable = ((src.channels < 20) | (src.channels == 21)) & ~self.keys.str.endswith("_wt")
            source_only = np.flatnonzero(pairable & src.compatible & ~tgt.compatible)
            target_only = np.flatnonzero(pairable & tgt.compatible & ~src.compatible)
            lookup = {(src.positions[i], src.channels[i]): i for i in source_only}
            take = np.arange(len(keys))
            keep = np.ones(len(keys), dtype=bool)
            for j in target_only:
                i = lookup.get((tgt.positions[j], tgt.channels[j]))
                if i is not None:
                    take[j] = i
                    keep[i] = False
            rows = np.flatnonzero(keep)
            source_ids = np.where(src.compatible[take[rows]], keys[take[rows]], None)
            target_ids = np.where(tgt.compatible[rows], keys[rows], None)
            self.cache[pair] = PairLayout(rows, take, source_ids, target_ids,
                                          src.sequence != tgt.sequence, self.keys)
        return self.cache[pair]
