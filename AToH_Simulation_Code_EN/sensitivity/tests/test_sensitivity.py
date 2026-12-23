"""Meaningful regression cases for scoring, censoring, floors, and inference.

Run from this package root: python -m unittest discover -s tests -v
Only the author's analysis module is imported; infection simulations never run.
"""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np


MODULE = Path(__file__).resolve().parents[1] / 'code' / 'run_sensitivity.py'
SPEC = importlib.util.spec_from_file_location('sensitivity_under_test', MODULE)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def outcome(**updates):
    row = {
        'outcome_survived': 'True', 'outcome_cleared': 'True',
        'outcome_clearance_time': '12', 'outcome_atp_consumed': '100',
        'outcome_immunopathology': '40', 'outcome_tissue_integrity': '0.8',
        'n_layers': '3',
    }
    row.update(updates)
    return row


class ScoreTests(unittest.TestCase):
    def test_equation_known_host(self):
        # F = 1 - .175 - .30 - .04 - .09 - .06 = .335.
        self.assertAlmostEqual(analysis.score_outcome(outcome()), 0.335, places=14)

    def test_clearance_censoring_and_failure_are_distinct(self):
        base = outcome(outcome_atp_consumed='0', outcome_immunopathology='0',
                       outcome_tissue_integrity='1', n_layers='1')
        never = dict(base, outcome_cleared='False', outcome_clearance_time='')
        finite_but_not_cleared = dict(never, outcome_clearance_time='1')
        late = dict(base, outcome_clearance_time='30')
        self.assertAlmostEqual(analysis.score_outcome(never), 0.48)
        self.assertAlmostEqual(analysis.score_outcome(finite_but_not_cleared), 0.48)
        self.assertAlmostEqual(analysis.score_outcome(late), 0.73)
        self.assertAlmostEqual(analysis.score_outcome(late) - analysis.score_outcome(never), 0.25)

    def test_invalid_clearance_time_is_censored_even_if_flag_true(self):
        row = outcome(outcome_atp_consumed='0', outcome_immunopathology='0',
                      outcome_tissue_integrity='1', n_layers='1',
                      outcome_clearance_time='nan')
        self.assertAlmostEqual(analysis.score_outcome(row), 0.48)

    def test_clearance_transform_must_precede_averaging(self):
        rows = [outcome(outcome_clearance_time='4'), outcome(outcome_clearance_time='28')]
        individual_mean = sum(analysis.score_outcome(row) for row in rows) / 2
        scored_mean_time = analysis.score_outcome(outcome(outcome_clearance_time='16'))
        self.assertGreater(abs(individual_mean - scored_mean_time), 0.02)

    def test_remove_old_floor_and_reapply_after_reweighting(self):
        # Old raw=-6, floored F=-5, old adjustment=+1. Removing half of
        # the ATP cost yields -3, not -2 (which would retain old adjustment).
        row = {'component_' + name: '0' for name in analysis.WEIGHT_NAMES}
        row.update(component_survival='0', component_atp='-6',
                   component_floor_adjustment='1', fitness='-5')
        configs = analysis.configurations()
        score, raw = analysis.reweight_rows([row], configs)
        columns = {c['setting']: i for i, c in enumerate(configs)}
        self.assertEqual(score[0, columns['baseline']], -5)
        self.assertEqual(raw[0, columns['baseline']], -6)
        self.assertEqual(score[0, columns['atp_minus50']], -3)
        self.assertEqual(raw[0, columns['atp_plus50']], -9)
        self.assertEqual(score[0, columns['atp_plus50']], -5)


class ContinuumTests(unittest.TestCase):
    def test_endpoint_only_trap_detects_deeper_interior_winner(self):
        # Both endpoints favor a shallow layer by .25, but at multiplier1
        # their crossing produces a deeper winner by .25.
        result, locations = analysis.affine_oat_certificate(
            np.array([1.5, -0.5]), np.array([-1.0, 1.0]),
            np.array([0.75, 0.4]), np.array([0.0, 0.0]))
        margin, multiplier, deeper_index = result
        self.assertEqual(locations, [0.5, 1.5, 1.0])
        self.assertAlmostEqual(margin, -0.25)
        self.assertAlmostEqual(multiplier, 1.0)
        self.assertEqual(deeper_index, 0)

    def test_parallel_shallow_lines_need_no_crossing(self):
        result, locations = analysis.affine_oat_certificate(
            np.array([1.0, 0.8]), np.array([-0.2, -0.2]),
            np.array([0.5]), np.array([0.0]))
        self.assertEqual(locations, [0.5, 1.5])
        self.assertAlmostEqual(result[0], 0.2)
        self.assertAlmostEqual(result[1], 1.5)


class BootstrapTests(unittest.TestCase):
    def test_constant_columns_have_point_intervals(self):
        # Covers exact constants and differences with only subtraction ulps.
        d = np.column_stack([np.full(8, 0.2),
                             np.array([0.3 + i * 1e-16 for i in range(8)])])
        means, sem, constant, maxima = analysis.paired_bootstrap_maxima(
            d, 128, np.random.default_rng(82), chunk_size=16)
        np.testing.assert_array_equal(constant, [True, True])
        np.testing.assert_array_equal(sem, [0, 0])
        np.testing.assert_array_equal(maxima, np.zeros(128))
        self.assertAlmostEqual(means[0], 0.2)

    def test_joint_resampling_preserves_perfect_column_dependence(self):
        # A second column that is exactly twice the first must not inflate
        # the family maximum relative to a one-column calculation.
        x = np.array([-0.3, 0.1, 0.8, -0.1, 0.5, 0.4, -0.2, 0.0])
        one = analysis.paired_bootstrap_maxima(x[:, None], 256,
                                              np.random.default_rng(246), 32)
        two = analysis.paired_bootstrap_maxima(np.column_stack([x, 2 * x]), 256,
                                              np.random.default_rng(246), 32)
        np.testing.assert_allclose(one[3], two[3], rtol=1e-13, atol=1e-13)
        self.assertAlmostEqual(two[1][1], 2 * two[1][0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
