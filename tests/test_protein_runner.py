"""Full-grid and pilot selectors count independently scheduled prediction tables."""
import subprocess
import sys
import csv
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "imputation"


def call(protein, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / f"run_{protein}.py"), *args],
                          text=True, capture_output=True)


class RunnerTests(unittest.TestCase):
    def test_complete_grids_for_two_rates_and_two_splits(self):
        for protein, count in [('agxt', 152), ('cbs', 40), ('mthfr', 592), ('aire', 11)]:
            with self.subTest(protein=protein):
                p = call(protein, 'all', 'all', '--rate', '10', '80', '--split', '2', '17', '--plan')
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn(f'{count} outputs per split', p.stdout)
                self.assertIn(f'{count * 4} total', p.stdout)

    def test_named_pilot_target_still_uses_pilot_source(self):
        p = call('agxt', 'regression', 'reference_supplemented_b6', '--rate', '20', '--plan')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('5 outputs per split', p.stdout)
        self.assertIn('250 total', p.stdout)

    def test_explicit_reverse_direction_and_single_map_guard(self):
        p = call('cbs', 'dual', 'low_b6', '--source', 'high_b6', '--split', '17', '--plan')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('1 outputs per split', p.stdout)
        self.assertNotEqual(call('aire', 'dual', 'reporter', '--plan').returncode, 0)
        self.assertNotEqual(call('cbs', 'pmm', 'low_b6', '--source', 'low_b6', '--plan').returncode, 0)

    def test_rescoring_checks_prediction_and_input_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            bank = Path(temp)
            folder = bank / 'test_frac_20'
            folder.mkdir()
            source = SCRIPTS.parent / 'data/aire_crossAllcontext_domainannotation_new.csv'
            with source.open() as f:
                rows = list(csv.DictReader(f))[:60]
            paths = (bank/'truth.csv', folder/'train_split_r20_s2.csv', folder/'mask_r20_s2.csv')
            for kind, path in enumerate(paths):
                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    for i, original in enumerate(rows):
                        row = dict(original)
                        for key in ('reporter_score', 'reporter_se'):
                            if kind == 1 and i % 5 == 0:
                                row[key] = ''
                            elif kind == 2:
                                row[key] = int(i % 5 == 0)
                        writer.writerow(row)
            args = ['mean', 'reporter', '--rate', '20', '--split', '2', '--splits-dir', temp,
                    '--truth', str(paths[0]), '--out-dir', str(bank)]
            for extra in ([], ['--score-only']):
                result = call('aire', *args, *extra)
                self.assertEqual(result.returncode, 0, result.stderr)
            with (bank/'within/mean/test_frac_20/split_2/reporter.csv').open('a') as f:
                f.write('\n')
            result = call('aire', *args, '--score-only')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('checksum differs', result.stderr)
