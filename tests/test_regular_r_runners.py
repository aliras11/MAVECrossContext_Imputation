"""Local R integration checks for selected regular-mask fits."""
import csv
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "imputation"
R = shutil.which("Rscript")


def require_r_packages(*names):
    if R is None:
        raise unittest.SkipTest("Rscript is unavailable")
    result = subprocess.run([R, "--vanilla", "-e", "quit(status=!all(vapply(commandArgs(TRUE), "
                             "requireNamespace, logical(1), quietly=TRUE)))", *names],
                            capture_output=True, text=True)
    if result.returncode:
        raise unittest.SkipTest(f"R requires {', '.join(names)}")


class RegularRTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bank = Path(tmp.name)
        self.root = self.bank / "out"
        folder = self.bank / "test_frac_40"
        folder.mkdir()
        self.training = folder / "train_split_r40_s2.csv"
        (folder / "train_split_r40_s1.csv").write_text("unselected\n")
        rng = random.Random(274)
        self.rows = []
        for i in range(96):
            domain = "single" if i >= 80 else ("left", "right")[i % 2]
            source = 0.25 if domain == "single" else rng.uniform(-1, 1)
            self.rows.append([f"train{i}", i + 1, ("A", "K")[i % 2], "ALTV"[i % 4], domain,
                              source, 0.4 + 0.2 * source + rng.gauss(0, 0.1)])
        for i, (name, source, domain) in enumerate([
            ("new", 1.1, "new"), ("supported", 0.25, "single"), ("unsupported", 0.5, "single"),
            ("regular", 2.4, "left"), ("double", "", "right"),
        ]):
            self.rows.append([name, 97 + i, "K", "ALTV"[i % 4], domain, source, ""])
        self.cols = ["hgvs_pro", "aa_pos", "str_aa_wt", "str_aa_mut", "domain", "src_score", "tgt_score"]

    def write_training(self, only_target=False):
        keep = [i for i, col in enumerate(self.cols) if not (only_target and col == "src_score")]
        with self.training.open("w", newline="") as f:
            writer = csv.writer(f)
            for row in [self.cols, *self.rows]:
                writer.writerow([row[i] for i in keep])

    def run_r(self, script, *args):
        return subprocess.run([R, "--vanilla", str(SCRIPTS / script), *map(str, args)],
                              capture_output=True, text=True)

    def run_regression(self, selected=True):
        self.write_training()
        selection = ["--source", "src", "--target", "tgt"] if selected else []
        return self.run_r("lmm_runon_splits.R", "--splits_dir", self.bank, "--rate", 40,
                          "--splits", 2, "--out_dir", self.root, *selection)

    def read_predictions(self):
        outputs = {}
        for path in self.root.rglob("*_src_score_to_tgt_score_s2_r40.csv"):
            model = path.name.split("_src_score_to_")[0]
            with path.open() as f:
                outputs[model] = list(csv.DictReader(f))
        return outputs

    def test_rank_deficient_singleton_matches_native_r_for_all_five_models(self):
        require_r_packages("data.table", "optparse", "lme4")
        # All fixed-effect levels in newdata occur in training. The singleton
        # domain has only one source value, while one request extrapolates.
        self.rows[-5][4] = "right"
        self.rows[-4][3] = "novel random group"
        # fread treats a blank character field as a level. Keep the historical
        # as.factor() conversion for both a training and a candidate domain.
        for row in self.rows:
            if row[4] == "left":
                row[4] = ""
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

        # Run the five original fit/predict calls directly as an independent
        # numerical reference using the installed R and lme4 versions.
        reference = self.bank / "reference.csv"
        oracle = subprocess.run([R, "--vanilla", "-e", """
            library(lme4)
            args <- commandArgs(TRUE)
            d <- data.table::fread(args[1], data.table=FALSE)
            d$str_aa_mut <- as.factor(d$str_aa_mut)
            d$domain <- as.factor(d$domain)
            train <- subset(d, !is.na(src_score) & !is.na(tgt_score))
            test <- subset(d, !is.na(src_score) & is.na(tgt_score))
            estimates <- data.frame(hgvs_pro=test$hgvs_pro)
            estimates$basic_linear <- predict(lm(tgt_score ~ src_score, train), test)
            estimates$oneparam_linear <- predict(nls(tgt_score ~ 1 - B*(1 - src_score),
                                                     train, start=list(B=1)), test)
            estimates$full_interaction_linear <- predict(lm(tgt_score ~ src_score*domain, train), test)
            estimates$full_interaction_mixed <- predict(lmer(tgt_score ~ src_score*domain +
                (1 | str_aa_mut), train, REML=TRUE), test, allow.new.levels=TRUE)
            estimates$mixed_random <- predict(lmer(tgt_score ~ src_score + domain +
                (1 + src_score | str_aa_mut), train, REML=TRUE), test, allow.new.levels=TRUE)
            data.table::fwrite(estimates, args[2])
            """, str(self.training), str(reference)], capture_output=True, text=True)
        self.assertEqual(oracle.returncode, 0, oracle.stderr)
        if "rank-deficient fit" in oracle.stderr:
            self.assertIn("rank-deficient fit", result.stderr)
        with reference.open() as f:
            expected = list(csv.DictReader(f))
        outputs = self.read_predictions()
        self.assertEqual(set(outputs), set(expected[0]) - {"hgvs_pro"})
        for model, rows in outputs.items():
            with self.subTest(model=model):
                self.assertEqual([r["hgvs_pro"] for r in rows], [r[0] for r in self.rows])
                self.assertTrue(all(not r.get("regression_error") for r in rows))
                scores = {r["hgvs_pro"]: r["tgt_score"] for r in rows}
                self.assertEqual(scores["double"], "")
                for row in expected:
                    if row[model] == "":  # Respect the installed R's NA policy.
                        self.assertEqual(scores[row["hgvs_pro"]], "")
                    else:
                        self.assertAlmostEqual(float(scores[row["hgvs_pro"]]), float(row[model]))

    def test_unseen_fixed_effect_level_records_native_batch_prediction_error(self):
        require_r_packages("data.table", "optparse", "lme4")
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        oracle = subprocess.run([R, "--vanilla", "-e", """
            d <- data.table::fread(commandArgs(TRUE)[1])
            d$domain <- as.factor(d$domain)
            fit <- lm(tgt_score ~ src_score*domain, subset(d, !is.na(tgt_score) & !is.na(src_score)))
            tryCatch(predict(fit, subset(d, is.na(tgt_score) & !is.na(src_score))),
                     error=function(e) cat(conditionMessage(e)))
            """, str(self.training)], check=True, capture_output=True, text=True)
        self.assertIn("new level", oracle.stdout)
        outputs = self.read_predictions()
        self.assertEqual(len(outputs), 5)
        rows = outputs["full_interaction_linear"]
        self.assertEqual({r.get("regression_error") for r in rows}, {oracle.stdout})
        self.assertIn(oracle.stdout, result.stderr)
        for row, original in zip(rows, self.rows, strict=True):
            self.assertEqual(row["hgvs_pro"], original[0])
            if original[-1] == "":
                self.assertEqual(row["tgt_score"], "")
            else:
                self.assertAlmostEqual(float(row["tgt_score"]), original[-1])
        self.assertTrue(outputs["basic_linear"][-5]["tgt_score"])

    def test_legacy_all_pairs_logs_and_skips_failed_model(self):
        require_r_packages("data.table", "optparse", "lme4")
        result = self.run_regression(selected=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Error in full_interaction_linear src_score->tgt_score", result.stdout + result.stderr)
        outputs = self.read_predictions()
        self.assertNotIn("full_interaction_linear", outputs)
        self.assertTrue(outputs["basic_linear"][-5]["tgt_score"])

    def test_zero_paired_observations_records_native_fit_errors(self):
        require_r_packages("data.table", "optparse", "lme4")
        for row in self.rows[:96]:
            row[5] = ""
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        outputs = self.read_predictions()
        self.assertEqual(len(outputs), 5)
        for model, rows in outputs.items():
            with self.subTest(model=model):
                error = rows[0].get("regression_error")
                self.assertTrue(error)
                self.assertIn(error, result.stderr)
                self.assertTrue(all(r["regression_error"] == error for r in rows))
                self.assertEqual([r["tgt_score"] for r in rows[-5:]], [""] * 5)
                self.assertAlmostEqual(float(rows[2]["tgt_score"]), self.rows[2][-1])

    def test_empty_candidate_set_preserves_masked_rows(self):
        require_r_packages("data.table", "optparse", "lme4")
        for row in self.rows[-5:]:
            row[5] = ""
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        outputs = self.read_predictions()
        self.assertEqual(len(outputs), 5)
        for rows in outputs.values():
            self.assertEqual([r["tgt_score"] for r in rows[-5:]], [""] * 5)
            self.assertTrue(all(not r.get("regression_error") for r in rows))

    def test_pmm_selects_split_target_sources_and_skips_self(self):
        require_r_packages("data.table", "mice")
        self.write_training()
        result = self.run_r("mice_runon_splits.R", self.bank, 40, 2, 'tgt', 'tgt,src', self.root)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        files = list(self.root.rglob('*.csv'))
        self.assertEqual([p.name for p in files], ['mice_imputed_src_to_tgt_split2_rate40.csv'])
        with files[0].open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['hgvs_pro'] for r in rows], [r[0] for r in self.rows])
        self.assertTrue(all(r['tgt_score'] and r['map_pair'] == 'src_to_tgt' for r in rows))
        self.assertFalse((self.bank / 'mice_test_frac_40').exists())
        missing = self.run_r("mice_runon_splits.R", self.bank, 40, 2, 'tgt', 'invalid', self.root)
        self.assertNotEqual(missing.returncode, 0)

    def test_rf_fits_self_on_single_map(self):
        require_r_packages("data.table", "miceRanger", "ranger")
        self.write_training(only_target=True)
        result = self.run_r("mice_rf_run_onsplits.R", self.bank, 40, 2, 'tgt', 'tgt', self.root)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        files = list(self.root.rglob('*.csv'))
        self.assertEqual([p.name for p in files], ['miceRF_imputed_tgt_to_tgt_split2_rate40.csv'])
        with files[0].open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['hgvs'] for r in rows], [r[0] for r in self.rows])
        self.assertTrue(all(r['tgt_score'] and r['map_pair'] == 'tgt_to_tgt' for r in rows))
        self.assertFalse((self.bank / 'mice_test_rf2_frac_40').exists())


if __name__ == '__main__':
    unittest.main()
