"""Regular masks and native R prediction coverage are keyed by variant."""
import shutil
import subprocess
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

    def scores(self, output, model, source=SOURCE, *, evaluation_sources=None):
        data = self.split()
        path = self.root / "output.csv"
        if source != TARGET:
            output = output.assign(source_context=source, target_context=TARGET,
                                   source_hgvs=output["hgvs_pro"], target_hgvs=output["hgvs_pro"])
        output.to_csv(path, index=False)
        return score_output(data, path, model, source, TARGET,
                            self.contexts if evaluation_sources is None else evaluation_sources)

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
        self.assertTrue(all(row["r_error"] == "" for row in rows))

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

    def native_lm(self, formula):
        input_path = self.root / "r_train.csv"
        output_path = self.root / "r_output.csv"
        self.train.rename(columns={SC: "x", TC: "y"}).to_csv(input_path, index=False)
        native = subprocess.run(["Rscript", "--vanilla", "-e", """
            args <- commandArgs(trailingOnly = TRUE)
            d <- read.csv(args[1], na.strings = c("NA", ""))
            fit <- lm(as.formula(args[3]), data = d)
            rows <- is.na(d$y) & !is.na(d$x)
            d$y[rows] <- predict(fit, newdata = d[rows, ])
            write.csv(d, args[2], row.names = FALSE)
        """, str(input_path), str(output_path), formula], capture_output=True, text=True, check=True)
        return pd.read_csv(output_path).rename(columns={"x": SC, "y": TC}), native.stderr

    @unittest.skipUnless(shutil.which("Rscript"), "base R required for native prediction fixture")
    def test_scores_finite_native_prediction_on_singleton_slope_and_counts_native_na(self):
        # R can return a finite value outside this domain's lone training x.
        # A missing domain in another held row yields NA in the same predict call.
        for frame in (self.train, self.truth, self.mask):
            frame.loc[6, "domain"] = np.nan
        output, warnings = self.native_lm("y ~ x * domain")
        self.assertIn("rank-deficient", warnings)
        prediction = output.set_index("hgvs_pro")[TC]
        self.assertAlmostEqual(prediction["p.Ala6Gly"], 18)
        self.assertTrue(np.isnan(prediction["p.Ala7Gly"]))
        b1, b0 = self.scores(output, "full_interaction_linear")
        self.assertEqual((b1["eligible"], b1["n"], b1["unsupported"], b1["status"]),
                         (4, 3, 1, "partial_fit_support"))
        self.assertAlmostEqual(b1["sse"], 13)
        self.assertEqual((b0["eligible"], b0["n"], b0["status"]), (2, 0, "source_required"))
        self.assertEqual(b1["r_error"], "")

    @unittest.skipUnless(shutil.which("Rscript"), "base R required for native prediction fixture")
    def test_scores_basic_linear_predictions_returned_for_near_constant_source(self):
        for frame in (self.train, self.truth):
            frame.loc[[0, 1, 2], SC] = [1., 1.00000001, 1.00000002]
        output, warnings = self.native_lm("y ~ x")
        self.assertIn("rank-deficient", warnings)
        b1, _ = self.scores(output, "basic_linear")
        self.assertEqual((b1["eligible"], b1["n"]), (4, 4))
        self.assertAlmostEqual(b1["sse"], 54)

    def test_blank_regression_output_preserves_all_eligible_rows(self):
        output = self.completed(self.train[TC].sort_index()).assign(regression_error="")
        for model in ("basic_linear", "oneparam_linear", "full_interaction_linear",
                      "full_interaction_mixed", "mixed_random"):
            with self.subTest(model=model):
                b1, b0 = self.scores(output, model)
                self.assertEqual((b1["eligible"], b1["n"], b1["status"]), (4, 0, "unsupported_fit"))
                self.assertTrue(np.isnan(b1["rmse"]))
                self.assertEqual((b0["eligible"], b0["n"], b0["status"]), (2, 0, "source_required"))

    def test_native_error_carries_condition_and_preserves_b1_and_b0_denominators(self):
        for condition in ("factor domain has new level unseen", "NA"):
            with self.subTest(condition=condition):
                output = self.completed(self.train[TC].sort_index()).assign(regression_error=condition)
                b1, b0 = self.scores(output, "full_interaction_linear")
                self.assertEqual((b1["eligible"], b0["eligible"]), (4, 2))
                for row in (b1, b0):
                    self.assertEqual((row["n"], row["unsupported"]), (0, row["eligible"]))
                    self.assertEqual((row["status"], row["r_error"], row["sse"]), ("r_error", condition, 0))
                    self.assertTrue(np.isnan(row["rmse"]))

    def test_inconsistent_native_errors_and_imputations_on_failed_fit_rejected(self):
        # Include a target missing before masking to check the whole newdata batch.
        for col in (TC, TARGET + "_se"):
            self.truth.loc[3, col] = np.nan
            self.mask.loc[3, col] = 0
        output = self.completed(self.train[TC].sort_index()).assign(regression_error="R fit failed")
        for col, index, value in [("regression_error", 1, ""), ("regression_error", 2, "different"),
                                  (TC, 3, 2), (TC, 4, 2)]:
            with self.subTest(col=col, index=index, value=value):
                bad = output.copy()
                bad.loc[index, col] = value
                with self.assertRaisesRegex(ValueError, "regression_error"):
                    self.scores(bad, "full_interaction_mixed")

    def test_regressions_reject_infinite_prediction_and_predictions_without_source(self):
        for index, value in [(3, np.inf), (7, 50), (8, 50)]:
            with self.subTest(index=index, value=value):
                output = self.completed([10, 11, 12, 13, 14, 15, 16, np.nan, np.nan])
                output.loc[index, TC] = value
                with self.assertRaises(ValueError):
                    self.scores(output, "oneparam_linear")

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

    def test_regression_preserves_source_and_observed_targets(self):
        # Training pairs y = x + 9. The final rows have no observed source.
        output = self.completed([10, 11, 12, 13, 12, 18, 17, np.nan, np.nan])
        self.assertEqual(self.scores(output, "basic_linear")[0]["n"], 4)
        output.loc[3, TC] = np.nan
        partial = self.scores(output, "basic_linear")[0]
        self.assertEqual((partial["eligible"], partial["n"]), (4, 3))
        for c, i in [(TC, 0), (SC, 4)]:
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
