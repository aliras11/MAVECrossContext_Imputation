"""Regular masks and sparse regression coverage are keyed by variant."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "imputation"))
from regular_scoring import load_split, score_output


SOURCE, TARGET = "reference_low_b6", "reference_supplemented_b6"
SC, TC = SOURCE + "_score", TARGET + "_score"


class RegularScoringTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.contexts = (SOURCE, TARGET)
        src = [1, 2, 3, 4, 3, 9, 8, 7, np.nan]
        self.truth = pd.DataFrame({
            "hgvs_pro": [f"p.Ala{i}Gly" for i in range(1, 10)],
            SC: src, SOURCE + "_se": np.where(np.isfinite(src), 0.1, np.nan),
            TC: np.arange(10., 19.), TARGET + "_se": np.full(9, 0.1),
            "domain": ["common", "common", "singleton", "common", "singleton",
                       "singleton", "unseen", "common", "common"],
            "pos_aminoacid": [1, 1, 2, 1, 2, 2, 3, 1, 1],
            "str_aa_mut": list("ABABABABA"),
        })
        self.mask = self.truth.copy()
        self.train = self.truth.copy()
        for c, held in [(SOURCE, [7]), (TARGET, list(range(3, 9)))]:
            columns = [c + "_score", c + "_se"]
            self.mask[columns] = 0
            self.mask.loc[held, columns] = 1
            self.train.loc[held, columns] = np.nan
        self.train = self.train.iloc[::-1]

    def split(self):
        paths = []
        for name, frame in (("truth", self.truth), ("train", self.train), ("mask", self.mask)):
            path = self.root / f"{name}.csv"
            frame.to_csv(path, index=False)
            paths.append(path)
        data = load_split(*paths, self.contexts)
        # These tests deliberately use grouped positions and synthetic mutation
        # covariates to exercise sparse regression designs. Build the identity
        # pairing from separately valid coordinates without changing that design.
        from pair_alignment import PairLayouts
        from preprocess import amino_acid_dict_3_to_num
        coordinates = data.train[["hgvs_pro"]].copy()
        coordinates["aa_pos"] = coordinates.hgvs_pro.str.extract(r"Ala(\d+)Gly")[0].astype(int)
        coordinates["str_aa_wt"] = "Ala"
        coordinates["alt_aminoacid"] = amino_acid_dict_3_to_num["Gly"]
        data.layouts = PairLayouts(coordinates, {context: "A" * 9 for context in self.contexts})
        return data

    def scores(self, output, model, source=SOURCE, *, estimable_only=False, evaluation_sources=None):
        data = self.split()
        path = self.root / "output.csv"
        if source != TARGET:
            output = output.assign(source_context=source, target_context=TARGET,
                                   source_hgvs=output["hgvs_pro"], target_hgvs=output["hgvs_pro"])
        output.to_csv(path, index=False)
        return score_output(data, path, model, source, TARGET,
                            self.contexts if evaluation_sources is None else evaluation_sources,
                            estimable_only=estimable_only)

    def completed(self, prediction):
        output = self.train[["hgvs_pro", SC, TC]].sort_index().copy()
        output[TC] = prediction
        return output

    def test_file_order_and_matched_self_fit(self):
        self.assertEqual(self.split().train.hgvs_pro.tolist(), self.train.hgvs_pro.tolist())
        output = self.completed(self.truth[TC] + [0, 0, 0, 1, 2, 3, 4, 5, 6])
        rows = self.scores(output.rename(columns={"hgvs_pro": "hgvs"}), "rf", TARGET)
        by_task = {r["task"]: r for r in rows}
        self.assertEqual(len(by_task), 3)
        self.assertEqual([(r["evaluation_source"], r["eligible"], r["n"], r["sse"])
                          for r in (by_task["W"], by_task["B1"], by_task["B0"])],
                         [(TARGET, 6, 6, 91), (SOURCE, 4, 4, 30), (SOURCE, 2, 2, 61)])
        self.assertAlmostEqual(by_task["W"]["rmse"], np.sqrt(91/6))

    def test_single_context_has_only_w(self):
        for name in ("truth", "mask", "train"):
            setattr(self, name, getattr(self, name).drop(columns=[SC, SOURCE + "_se"]))
        self.contexts = (TARGET,)
        rows = self.scores(self.truth[["hgvs_pro", TC]], "pca_k1", TARGET)
        self.assertEqual([r["task"] for r in rows], ["W"])

    def test_structurally_missing_target_can_be_absent_from_tensor_output(self):
        for col in [TC, TARGET + "_se"]:
            self.truth.loc[8, col] = np.nan
            self.mask.loc[8, col] = 0
        output = self.truth[["hgvs_pro", TC]].rename(columns={TC: TARGET + "_imputed"})
        self.assertEqual(self.scores(output, "single", TARGET)[0]["n"], 5)

    def test_corrupt_split_and_key_sets_are_rejected(self):
        for table, column, index, value in [
                ("mask", TC, 3, 2), ("mask", TARGET + "_se", 3, 0),
                ("truth", TARGET + "_se", 4, np.nan), ("train", TC, 5, 15.),
                ("train", TC, 0, 3.), ("train", SOURCE + "_se", 3, np.inf),
                ("train", "domain", 8, "corrupt"), ("mask", "hgvs_pro", 2, "extra"),
                ("truth", "hgvs_pro", 1, "p.Ala1Gly"), ("train", "hgvs_pro", 3, " ")]:
            with self.subTest(table=table, column=column, value=value):
                frame = getattr(self, table)
                saved = frame.loc[index, column]
                frame.loc[index, column] = value
                with self.assertRaises(ValueError):
                    self.split()
                frame.loc[index, column] = saved

    def test_unsupported_domain_rows_counted_and_matched_by_identifier(self):
        pred = [10, 11, 12, 13, 14, np.nan, np.nan, np.nan, np.nan]
        for model in ("full_interaction_linear", "full_interaction_mixed"):
            with self.subTest(model=model):
                output = self.completed(pred)
                b1, b0 = self.scores(output, model, estimable_only=True)
                self.assertEqual((b1["eligible"], b1["n"], b1["unsupported"], b1["status"]),
                                 (4, 2, 2, "partial_fit_support"))
                self.assertEqual((b0["eligible"], b0["n"], b0["status"]), (2, 0, "source_required"))
                self.assertTrue(np.isnan(b0["rmse"]))
                with self.assertRaises(ValueError):
                    self.scores(output, model)
                output.loc[[4, 5], TC] = [np.nan, 15]
                with self.assertRaises(ValueError):
                    self.scores(output, model, estimable_only=True)

    def test_additive_domain_borrows_common_slope(self):
        output = self.completed([10, 11, 12, 13, 14, 15, np.nan, np.nan, np.nan])
        b1, _ = self.scores(output, "mixed_random", estimable_only=True)
        self.assertEqual((b1["eligible"], b1["n"]), (4, 3))

    def test_no_complete_training_domain_contrast(self):
        for table in [self.truth, self.mask, self.train]:
            table.loc[2, "str_aa_mut"] = np.nan
        output = self.completed([10, 11, 12, *[np.nan]*6])
        b1, _ = self.scores(output, "full_interaction_mixed", estimable_only=True)
        self.assertEqual((b1["n"], b1["status"]), (0, "unsupported_fit"))

    def test_no_paired_training_rows_withholds_all_five_regressions(self):
        for col in [SC, SOURCE + "_se"]:
            self.train.loc[[0, 1, 2], col] = np.nan
            self.mask.loc[[0, 1, 2], col] = 1
        output = self.completed(self.train[TC].sort_index())
        for model in ("basic_linear", "oneparam_linear", "full_interaction_linear",
                      "full_interaction_mixed", "mixed_random"):
            with self.subTest(model=model):
                b1, b0 = self.scores(output, model, estimable_only=True)
                self.assertEqual((b1["eligible"], b1["n"], b1["status"]), (4, 0, "unsupported_fit"))
                self.assertEqual((b0["eligible"], b0["n"], b0["status"]), (2, 0, "source_required"))

    def test_additive_without_within_domain_variation(self):
        for frame in (self.truth, self.train):
            frame.loc[1, SC] = 1
        output = self.completed([10, 11, 12, np.nan, 12, np.nan, np.nan, np.nan, np.nan])
        b1, _ = self.scores(output, "mixed_random", estimable_only=True)
        self.assertEqual((b1["eligible"], b1["n"]), (4, 1))

    def test_sparse_rules_do_not_permit_nonfinite_supported_or_finite_b0(self):
        for index, value in [(3, np.nan), (3, np.inf), (7, 50)]:
            with self.subTest(index=index, value=value):
                output = self.completed([10, 11, 12, 13, 14, 15, 16, np.nan, np.nan])
                output.loc[index, TC] = value
                with self.assertRaises(ValueError):
                    self.scores(output, "oneparam_linear", estimable_only=True)

    def test_corrupt_named_output_and_ae_seen_flag(self):
        out = self.truth[["hgvs_pro"]].assign(**{TARGET + "_imputed": self.truth[TC]})
        out["seen_in_training_src"] = self.train[SC].notna()
        out["seen_in_training_tgt"] = self.train[TC].notna()
        self.assertEqual(self.scores(out, "single")[0]["n"], 4)
        for col, val in [("seen_in_training_src", False), ("seen_in_training_tgt", "maybe"),
                         ("hgvs_pro", "p.Ala5Gly"), ("hgvs_pro", "new"),
                         (TARGET + "_imputed", np.nan)]:
            with self.subTest(col=col, val=val):
                bad = out.copy()
                bad[col] = bad[col].astype(object)
                bad.loc[3, col] = val
                with self.assertRaises(ValueError):
                    self.scores(bad, "single")

    def test_basic_linear_uses_only_observed_pairs(self):
        # Training pairs y = x + 9. The final rows have no observed source.
        output = self.completed([10, 11, 12, 13, 12, 18, 17, np.nan, np.nan])
        self.assertEqual(self.scores(output, "basic_linear")[0]["n"], 4)
        for c, i in [(TC, 0), (SC, 4), (TC, 5)]:
            with self.subTest(column=c, index=i):
                bad = output.copy()
                bad.loc[i, c] += 1.
                with self.assertRaises(ValueError):
                    self.scores(bad, "basic_linear")

    def test_mean_fallback_uses_target_training_values(self):
        output = self.completed([10, 11, 12, 10.5, 12, 12, 11, 10.5, 10.5])
        self.assertEqual(self.scores(output, "mean", TARGET)[0]["n"], 6)
        output.loc[6, TC] = 16.
        with self.assertRaises(ValueError):
            self.scores(output, "mean", TARGET)
