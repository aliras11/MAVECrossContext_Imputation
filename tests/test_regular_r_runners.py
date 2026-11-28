"""Local R integration checks for selected regular-mask fits."""
import csv
import math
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

    def run_regression(self):
        self.write_training()
        return self.run_r("lmm_runon_splits.R", "--splits_dir", self.bank, "--rate", 40,
                          "--splits", 2, "--source", "src", "--target", "tgt",
                          "--out_dir", self.root, "--estimable-only")

    def test_regression_masks_only_unsupported_rows(self):
        require_r_packages("data.table", "optparse", "lme4")
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        files = sorted(self.root.rglob("*.csv"))
        self.assertEqual(len(files), 5)
        for path in files:
            with self.subTest(model=path.name), path.open() as f:
                scores = {r['hgvs_pro']: r['tgt_score'] for r in csv.DictReader(f)}
                missing = {key for key, value in scores.items() if value == ''}
                expected = {"double"}
                if path.name.startswith(('full_interaction', 'mixed_random')):
                    expected.add('new')
                if path.name.startswith('full_interaction'):
                    expected.add('unsupported')
                self.assertEqual(missing, expected)
                self.assertTrue(all(math.isfinite(float(v)) for k, v in scores.items() if k not in missing))
                self.assertAlmostEqual(float(scores['train0']), self.rows[0][-1])
        self.assertIn('unseen_domain=1', result.stderr)
        self.assertIn('unsupported_source=1', result.stderr)

    def test_one_training_domain_reports_failed_domain_models(self):
        require_r_packages("data.table", "optparse", "lme4")
        for row in self.rows[:96]:
            row[4] = 'left'
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn('two training domains', result.stderr)
        files = list(self.root.rglob('*.csv'))
        self.assertEqual(len(files), 5)
        for path in files:
            if path.name.startswith(('full_interaction', 'mixed_random')):
                with path.open() as f:
                    scores = [r['tgt_score'] for r in csv.DictReader(f)]
                self.assertEqual(scores[-5:], [''] * 5)
                self.assertAlmostEqual(float(scores[0]), self.rows[0][-1])

    def test_shared_slope_needs_within_domain_variation(self):
        require_r_packages("data.table", "optparse", "lme4")
        for row in self.rows[:96]:
            row[5] = {"left": 0.1, "right": -0.4, "single": 0.25}[row[4]]
        self.rows[-4][3] = ""  # new random-effect group uses the population mean
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        for path in self.root.rglob("*.csv"):
            if path.name.startswith(("full_interaction", "mixed_random")):
                with path.open() as f:
                    scores = {r["hgvs_pro"]: r["tgt_score"] for r in csv.DictReader(f)}
                self.assertTrue(scores["supported"])
                self.assertFalse(scores["unsupported"])
                self.assertFalse(scores["regular"])

    def test_zero_paired_observations_preserves_targets(self):
        require_r_packages("data.table", "optparse", "lme4")
        for row in self.rows[:96]:
            row[5] = ""
        result = self.run_regression()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(result.stderr.count("no paired training scores"), 5)
        files = list(self.root.rglob("*.csv"))
        self.assertEqual(len(files), 5)
        for path in files:
            with path.open() as f:
                scores = [r["tgt_score"] for r in csv.DictReader(f)]
            self.assertEqual(scores[-5:], [""] * 5)
            self.assertAlmostEqual(float(scores[2]), self.rows[2][-1])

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
