"""Tests for the runtime engine (features, capacity model, policies).  python -m unittest discover -s tests -v"""
import copy
import json
import math
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import features, policies  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import harness, scoring, world  # noqa: E402

MODEL_PATH = os.path.join(ROOT, 'models', 'capacity.json')


def make_case(**over):
    c = {'case_id': 'T', 'profile': {'age_band': '25-34', 'city_tier': 3, 'months_on_app': 9, 'declared_income': 20000},
         'history': [{'amount': 5000, 'tenure_months': 3, 'disbursed_on': '2026-01-01', 'closed_on': '2026-04-01',
                      'max_days_late': 0, 'status': 'closed'}],
         'request': {'amount': 10000, 'tenure_months': 3}}
    c.update(over)
    return c


def const_model(capacity):
    """A model whose every quantile is `capacity` rupees, whatever the borrower looks like."""
    n = len(features.FEATURE_NAMES)
    coef = [math.log1p(capacity)] + [0.0] * (n - 1)
    return CapacityModel([0.05, 0.5, 0.9], [coef, coef, coef], features.FEATURE_NAMES)


class FeatureTests(unittest.TestCase):
    def test_vector_matches_names(self):
        self.assertEqual(len(features.case_vector(make_case())), len(features.FEATURE_NAMES))

    def test_last_closed_is_by_disbursed_date(self):
        h = [{'amount': 9000, 'tenure_months': 3, 'disbursed_on': '2026-05-01', 'closed_on': '2026-08-01',
              'max_days_late': 3, 'status': 'closed'},
             {'amount': 4000, 'tenure_months': 3, 'disbursed_on': '2026-01-01', 'closed_on': '2026-04-01',
              'max_days_late': 0, 'status': 'closed'},
             {'amount': 99999, 'tenure_months': 3, 'disbursed_on': '2026-09-01', 'closed_on': None,
              'max_days_late': 0, 'status': 'active'}]
        f = features.summarize(make_case(history=h))
        self.assertEqual(f['last_amount'], 9000)
        self.assertEqual(f['last_late'], 3)
        self.assertTrue(f['has_active'])
        self.assertEqual(f['n_closed'], 2)

    def test_defensive_edge_cases_do_not_crash(self):
        zero_income = make_case(profile={'age_band': '55+', 'city_tier': 4, 'months_on_app': 0, 'declared_income': 0})
        self.assertEqual(len(features.case_vector(zero_income)), len(features.FEATURE_NAMES))
        no_closed = make_case(history=[{'amount': 3000, 'tenure_months': 2, 'disbursed_on': '2026-01-01',
                                        'closed_on': None, 'max_days_late': 0, 'status': 'active'}])
        self.assertEqual(len(features.case_vector(no_closed)), len(features.FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(v) for v in features.case_vector(no_closed)))

    def test_age_band_is_not_a_feature(self):
        a, b = make_case(), make_case()
        b['profile']['age_band'] = '55+'
        self.assertEqual(features.case_vector(a), features.case_vector(b))


class CapacityModelTests(unittest.TestCase):
    def test_quantiles_sorted_and_clamped(self):
        n = len(features.FEATURE_NAMES)
        wild = [[50.0] + [0.0] * (n - 1), [-50.0] + [0.0] * (n - 1), [5.0] + [0.0] * (n - 1)]
        m = CapacityModel([0.1, 0.5, 0.9], wild, features.FEATURE_NAMES)
        q = m.quantiles([1.0] + [0.0] * (n - 1))
        self.assertEqual(q, sorted(q))
        self.assertGreaterEqual(q[0], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in q))

    def test_save_load_roundtrip_and_interpolation(self):
        m = const_model(8000)
        x = features.case_vector(make_case())
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'm.json')
            m.save(p)
            m2 = CapacityModel.load(p)
        for a, b in zip(m.quantiles(x), m2.quantiles(x)):      # saving rounds coefficients to 10 decimals
            self.assertAlmostEqual(a, b, places=3)
        self.assertAlmostEqual(m2.at(x, 0.2), 8000, places=3)
        self.assertAlmostEqual(m2.at(x, 0.0), 8000, places=3)
        self.assertAlmostEqual(m2.at(x, 1.0), 8000, places=3)

    def test_bad_construction_rejected(self):
        with self.assertRaises(ValueError):
            CapacityModel([0.5, 0.1], [[0.0], [0.0]], ['a'])


class PolicyTests(unittest.TestCase):
    def test_ladder_matches_official_rule(self):
        for c in world.generate_population(200, 'mixed_noisy', 1.0, seed=41):
            d = policies.ladder(harness.strip_truth(c))
            self.assertEqual(d.offer, scoring.ladder_offer(c))
            self.assertEqual(d.tenure, c['request']['tenure_months'])

    def test_risk_based_caps_at_request_and_keeps_odd_request_exact(self):
        c = make_case(request={'amount': 12345, 'tenure_months': 6})
        d = policies.make_risk_based(const_model(50000), tau=0.05)(c)
        self.assertEqual(d.offer, 12345)
        self.assertEqual(d.code, 'FULL')

    def test_risk_based_reduces_and_rounds_down_to_500(self):
        d = policies.make_risk_based(const_model(7777), tau=0.05)(make_case())
        self.assertEqual(d.offer, 7500)
        self.assertEqual(d.code, 'REDUCED')

    def test_decline_codes(self):
        pol = policies.make_risk_based(const_model(600), tau=0.05)          # capacity below the Rs 1000 minimum
        self.assertEqual(pol(make_case()).code, 'DECLINE_LOW_CAPACITY')
        self.assertEqual(pol(make_case()).offer, 0)
        active = make_case(history=make_case()['history'] + [
            {'amount': 4000, 'tenure_months': 3, 'disbursed_on': '2026-09-01', 'closed_on': None,
             'max_days_late': 0, 'status': 'active'}])
        self.assertEqual(pol(active).code, 'DECLINE_ACTIVE')
        wo = make_case(history=make_case()['history'] + [
            {'amount': 4000, 'tenure_months': 3, 'disbursed_on': '2025-09-01', 'closed_on': None,
             'max_days_late': 90, 'status': 'written_off'}])
        self.assertEqual(pol(wo).code, 'DECLINE_WRITTEN_OFF')

    def test_tenure_lengthens_only_when_instalment_is_heavy(self):
        pol = policies.make_risk_based(const_model(50000), tau=0.05)
        light = pol(make_case(request={'amount': 6000, 'tenure_months': 3}))        # 2000/month vs 8000 allowed
        self.assertEqual(light.tenure, 3)
        heavy = pol(make_case(request={'amount': 30000, 'tenure_months': 3}))       # 10000/month vs 8000 allowed
        self.assertEqual(heavy.tenure, 4)
        capped = pol(make_case(profile={'age_band': '25-34', 'city_tier': 3, 'months_on_app': 9,
                                        'declared_income': 1000}, request={'amount': 30000, 'tenure_months': 3}))
        self.assertEqual(capped.tenure, 12)
        zero = pol(make_case(profile={'age_band': '25-34', 'city_tier': 3, 'months_on_app': 9,
                                      'declared_income': 0}, request={'amount': 30000, 'tenure_months': 3}))
        self.assertEqual(zero.tenure, 3)

    def test_decisions_ignore_truth_completely(self):
        pol = policies.make_risk_based(const_model(9000), tau=0.07)
        for c in world.generate_population(100, 'history_trust', 1.0, seed=51):
            with_truth = copy.deepcopy(c)
            other = copy.deepcopy(c)
            other['truth'] = {'repays_up_to': 10 ** 7, 'accepts_from': 1}
            self.assertEqual(pol(with_truth), pol(other))
            self.assertEqual(pol(with_truth), pol(harness.strip_truth(c)))

    def test_deterministic(self):
        pol = policies.make_risk_based(const_model(9000), tau=0.07)
        cs = [harness.strip_truth(c) for c in world.generate_population(50, 'mixed_noisy', 1.0, seed=52)]
        self.assertEqual([pol(c) for c in cs], [pol(c) for c in cs])


@unittest.skipUnless(os.path.isfile(MODEL_PATH), 'models/capacity.json not trained yet')
class ShippedModelTests(unittest.TestCase):
    def setUp(self):
        self.model = CapacityModel.load(MODEL_PATH)

    def test_model_matches_current_feature_list(self):
        self.assertEqual(self.model.feature_names, features.FEATURE_NAMES)
        self.assertIn('selected_tau', self.model.meta)

    def test_model_file_is_small(self):
        self.assertLess(os.path.getsize(MODEL_PATH), 100 * 1024)

    def test_policy_output_is_sane_on_submitted_cases_and_random_worlds(self):
        pol = policies.make_risk_based(self.model, tau=self.model.meta['selected_tau'])
        with open(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'), encoding='utf-8') as f:
            cases = [json.loads(l) for l in f if l.strip()]
        cases += world.generate_population(500, 'mixed_noisy', 1.0, seed=61)
        for c in cases:
            d = pol(harness.strip_truth(c))
            req = c['request']['amount']
            self.assertTrue(0 <= d.offer <= req, c['case_id'])
            self.assertTrue(d.offer == 0 or d.offer == req or d.offer % 500 == 0, c['case_id'])
            self.assertTrue(d.offer == 0 or d.offer >= 1000 or d.offer == req)
            self.assertGreaterEqual(d.tenure, 1)
            self.assertLessEqual(d.tenure, max(12, c['request']['tenure_months']))

    def test_active_and_written_off_borrowers_are_mostly_declined(self):
        pol = policies.make_risk_based(self.model, tau=self.model.meta['selected_tau'])
        cases = [c for c in world.generate_population(1500, 'mixed_noisy', 1.0, seed=62)
                 if any(l['status'] in ('active', 'written_off') for l in c['history'])]
        declined = sum(pol(harness.strip_truth(c)).offer == 0 for c in cases)
        self.assertGreater(declined / float(len(cases)), 0.6)


if __name__ == '__main__':
    unittest.main()
