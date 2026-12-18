"""Tests for the fairness-audit machinery.  python -m unittest discover -s tests -v"""
import math
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sim import fairness_world, stats, world  # noqa: E402


class StatsTests(unittest.TestCase):
    def test_ols_recovers_exact_line(self):
        X = [[1.0, x] for x in range(10)]
        y = [2.0 + 3.0 * x for x in range(10)]
        coef, se = stats.ols(X, y)
        self.assertAlmostEqual(coef[0], 2.0, places=8)
        self.assertAlmostEqual(coef[1], 3.0, places=8)
        self.assertLess(max(se), 1e-6)

    def test_ols_standard_error_is_sensible_with_noise(self):
        rng = random.Random(1)
        X, y = [], []
        for _ in range(4000):
            x = rng.gauss(0, 1)
            X.append([1.0, x])
            y.append(1.0 + 0.5 * x + rng.gauss(0, 1))
        coef, se = stats.ols(X, y)
        self.assertAlmostEqual(coef[1], 0.5, delta=4 * se[1])
        self.assertAlmostEqual(se[1], 1 / math.sqrt(4000), delta=0.004)

    def test_group_dummy_coefficient_equals_difference_in_means(self):
        a = [1.0, 2.0, 3.0, 4.0]
        b = [3.0, 5.0, 7.0, 9.0]
        X = [[1.0, 0.0]] * 4 + [[1.0, 1.0]] * 4
        coef, _ = stats.ols(X, a + b)
        self.assertAlmostEqual(coef[1], sum(b) / 4 - sum(a) / 4)

    def test_collinear_columns_are_reported(self):
        with self.assertRaises(ValueError):
            stats.ols([[1.0, 2.0, 4.0], [1.0, 3.0, 6.0], [1.0, 4.0, 8.0], [1.0, 5.0, 10.0]], [1, 2, 3, 4])

    def test_p_value(self):
        self.assertAlmostEqual(stats.p_value(0.0, 1.0), 1.0)
        self.assertAlmostEqual(stats.p_value(1.96, 1.0), 0.05, places=3)
        self.assertEqual(stats.p_value(1.0, 0.0), 1.0)


class FairnessWorldTests(unittest.TestCase):
    def test_deterministic_and_attributes_are_separate(self):
        c1, a1 = fairness_world.build(300, 'mixed_noisy', 'null', 5)
        c2, a2 = fairness_world.build(300, 'mixed_noisy', 'null', 5)
        self.assertEqual((c1, a1), (c2, a2))
        for c in c1:
            self.assertNotIn('gender', c)
            self.assertNotIn('gender', c['profile'])
            self.assertNotIn('region', c['profile'])
        self.assertEqual(set(a1), {c['case_id'] for c in c1})

    def test_null_world_attributes_are_independent_of_everything(self):
        cases, attrs = fairness_world.build(6000, 'mixed_noisy', 'null', 6)
        share = sum(a['gender'] == 'female' for a in attrs.values()) / 6000.0
        self.assertAlmostEqual(share, fairness_world.FEMALE_SHARE, delta=0.03)
        inc = lambda g: [c['profile']['declared_income'] for c in cases if attrs[c['case_id']]['gender'] == g]
        mf, mm = sum(inc('female')) / len(inc('female')), sum(inc('male')) / len(inc('male'))
        self.assertLess(abs(mf / mm - 1), 0.05)

    def test_null_world_equals_plain_world(self):
        cases, _ = fairness_world.build(200, 'history_trust', 'null', 7)
        self.assertEqual(cases, world.generate_population(200, 'history_trust', 1.0, 7))

    def test_measurement_gap_changes_declared_income_only(self):
        base = world.generate_population(500, 'mixed_noisy', 1.0, 8)
        cases, attrs = fairness_world.build(500, 'mixed_noisy', 'measurement_gap', 8)
        for b, c in zip(base, cases):
            self.assertEqual(b['truth'], c['truth'])                         # true capacity untouched
            if attrs[c['case_id']]['gender'] == 'female':
                self.assertLessEqual(c['profile']['declared_income'], b['profile']['declared_income'])
            else:
                self.assertEqual(b['profile'], c['profile'])

    def test_true_gap_lowers_income_loans_and_capacity_for_women(self):
        cases, attrs = fairness_world.build(4000, 'income_capacity', 'true_gap', 9)
        mean = lambda g, f: sum(f(c) for c in cases if attrs[c['case_id']]['gender'] == g) / float(
            sum(1 for c in cases if attrs[c['case_id']]['gender'] == g))
        for f in (lambda c: c['profile']['declared_income'], lambda c: c['truth']['repays_up_to'],
                  lambda c: c['request']['amount']):
            ratio = mean('female', f) / mean('male', f)
            self.assertTrue(0.75 < ratio < 0.95, ratio)

    def test_region_tracks_tier_only_in_region_tier_scenario(self):
        cases, attrs = fairness_world.build(6000, 'mixed_noisy', 'region_tier', 10)
        ne = lambda t: [attrs[c['case_id']]['region'] == 'north-east' for c in cases if c['profile']['city_tier'] == t]
        self.assertGreater(sum(ne(4)) / len(ne(4)), 3 * sum(ne(1)) / len(ne(1)))
        cases, attrs = fairness_world.build(6000, 'mixed_noisy', 'null', 10)
        self.assertAlmostEqual(sum(a['region'] == 'north-east' for a in attrs.values()) / 6000.0, 0.2, delta=0.03)

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            fairness_world.build(10, 'mixed_noisy', 'bogus', 1)


if __name__ == '__main__':
    unittest.main()
