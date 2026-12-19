"""Tests for the helpers in scripts/stress_robustness.py (stdlib only; the numpy-based part is not exercised here)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import stress_robustness as sr  # noqa: E402
from engine import policies  # noqa: E402
from sim import world  # noqa: E402


class PerturbTests(unittest.TestCase):
    def setUp(self):
        self.cases = world.generate_population(60, 'mixed_noisy', 1.0, 5)

    def test_sigma_zero_changes_nothing_and_originals_are_untouched(self):
        before = [(c['truth']['repays_up_to'], c['truth']['accepts_from']) for c in self.cases]
        same = sr.perturb(self.cases, 0.0, 1)
        self.assertEqual(before, [(c['truth']['repays_up_to'], c['truth']['accepts_from']) for c in same])
        sr.perturb(self.cases, 0.4, 1)
        self.assertEqual(before, [(c['truth']['repays_up_to'], c['truth']['accepts_from']) for c in self.cases])

    def test_noise_is_seeded_positive_and_centred(self):
        a = sr.perturb(self.cases, 0.4, 9)
        b = sr.perturb(self.cases, 0.4, 9)
        self.assertEqual([c['truth'] for c in a], [c['truth'] for c in b])
        self.assertNotEqual([c['truth'] for c in a], [c['truth'] for c in sr.perturb(self.cases, 0.4, 10)])
        for x, y in zip(a, self.cases):
            if y['truth']['repays_up_to'] == 0:
                self.assertEqual(x['truth']['repays_up_to'], 0)          # a zero limit stays zero
        ratios = [x['truth']['repays_up_to'] / y['truth']['repays_up_to'] for x, y in zip(a, self.cases)
                  if y['truth']['repays_up_to'] > 0]
        self.assertTrue(all(r > 0 for r in ratios))
        self.assertTrue(any(r > 1 for r in ratios) and any(r < 1 for r in ratios))

    def test_only_truth_is_changed(self):
        a = sr.perturb(self.cases, 0.4, 3)
        for x, y in zip(a, self.cases):
            self.assertEqual({k: v for k, v in x.items() if k != 'truth'}, {k: v for k, v in y.items() if k != 'truth'})


class LadderCapTests(unittest.TestCase):
    def test_never_exceeds_ladder_and_respects_minimum(self):
        cases = [{k: v for k, v in c.items() if k != 'truth'} for c in world.generate_population(80, 'income_capacity', 1.0, 2)]
        greedy = sr.ladder_capped(lambda c: (c['request']['amount'], 6))
        for c in cases:
            offer, ten = greedy(c)
            self.assertLessEqual(offer, policies.ladder(c).offer)
            self.assertTrue(offer == 0 or offer >= 1000)
            self.assertEqual(ten, 6)

    def test_lower_offers_pass_through_and_declines_stay_declines(self):
        c = {k: v for k, v in world.generate_population(5, 'mixed_noisy', 1.0, 1)[0].items() if k != 'truth'}
        cap = policies.ladder(c).offer
        if cap >= 2000:
            self.assertEqual(sr.ladder_capped(lambda x: (1500, 4))(c), (1500, 4))
        self.assertEqual(sr.ladder_capped(lambda x: (0, 4))(c), (0, 4))


class SummariseTests(unittest.TestCase):
    def test_summary_numbers(self):
        s = sr.summarise([(1.0, 0.02, 0.1), (-2.0, 0.06, 0.3)])
        self.assertAlmostEqual(s['mean_gain'], -0.5)
        self.assertEqual(s['worst_gain'], -2.0)
        self.assertEqual(s['over_4pct'], 1)
        self.assertAlmostEqual(s['loss_max'], 0.06)
        self.assertEqual(s['worlds'], 2)


if __name__ == '__main__':
    unittest.main()
