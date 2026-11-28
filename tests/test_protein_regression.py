"""Selection errors must be detected before any requested fits are published."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "imputation"


class RegressionSelectionTests(unittest.TestCase):
    def test_all_rates_are_checked_before_first_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)
            for rate in (20, 80):
                folder = bank / f"test_frac_{rate}"
                folder.mkdir()
                for split in ([2, 17] if rate == 20 else [2]):
                    (folder / f"train_split_r{rate}_s{split}.csv").touch()
            for protein, target in (("agxt", "reference_supplemented_b6"), ("cbs", "high_b6")):
                with self.subTest(protein=protein):
                    result = subprocess.run(
                        [sys.executable, str(SCRIPTS / f"run_{protein}.py"), "regression", target,
                         "--rate", "20", "80", "--split", "2", "17", "--splits-dir", tmp,
                         "--out-dir", str(bank / "results")], capture_output=True, text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("train_split_r80_s17.csv", result.stderr)
                    self.assertFalse((bank / "results").exists())

    def test_rate_without_split_requires_all_fifty(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "test_frac_40"
            folder.mkdir()
            for split in range(1, 50):
                (folder / f"train_split_r40_s{split}.csv").touch()
            result = subprocess.run(
                [sys.executable, str(SCRIPTS / "run_cbs.py"), "regression", "high_b6",
                 "--rate", "40", "--splits-dir", tmp], capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("train_split_r40_s50.csv", result.stderr)
