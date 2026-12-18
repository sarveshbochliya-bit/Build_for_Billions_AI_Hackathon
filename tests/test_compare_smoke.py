"""Smoke tests for the offline model-comparison script. Skipped automatically where the dev libraries are missing
(the evaluation machine and plain 3.11 venv need none of them)."""
import importlib.util
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEV_LIBS = all(importlib.util.find_spec(m) for m in ('numpy', 'sklearn', 'lightgbm', 'matplotlib'))


@unittest.skipUnless(DEV_LIBS, 'dev libraries (numpy, scikit-learn, lightgbm, matplotlib) not installed')
class CompareScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('cmp_models', os.path.join(ROOT, 'scripts', 'compare_risk_models.py'))
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_feature_vector_matches_names_and_target_is_binary(self):
        from sim import world
        cases = world.generate_population(50, 'mixed_noisy', 1.0, 3)
        X, y = self.m.xy(cases)
        self.assertEqual(X.shape, (50, len(self.m.FEATURE_NAMES)))
        self.assertTrue(set(y.tolist()) <= {0, 1})
        for c, yi in zip(cases, y):
            self.assertEqual(yi, int(c['truth']['repays_up_to'] < c['request']['amount']))

    def test_metrics_on_toy_data(self):
        import numpy as np
        y = np.array([0, 0, 0, 1, 1, 1] * 20)
        perfect = np.where(y == 1, 0.95, 0.02)
        m = self.m.metrics(y, perfect)
        self.assertAlmostEqual(m['auc'], 1.0)
        self.assertEqual(m['default_rate_if_approved'], 0.0)
        self.assertAlmostEqual(m['safe_recall'], 1.0)
        self.assertLess(m['ece'], 0.05)
        c = m['confusion_at_0.5']
        self.assertEqual((c['fp'], c['fn']), (0, 0))
        bad = self.m.metrics(y, np.full(len(y), 0.5))
        self.assertAlmostEqual(bad['auc'], 0.5)

    def test_break_even_default_chance(self):
        self.assertAlmostEqual(self.m.BREAK_EVEN_PD, 1 / 11.0)


if __name__ == '__main__':
    unittest.main()
