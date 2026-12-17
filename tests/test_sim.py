"""Unit tests for the simulation layer.  Run from the repo root:  python -m unittest discover -s tests -v

Set BFB_CHECKER to the path of bfb_checker.py to also test parity with the official checker's functions.
"""
import importlib.util
import json
import os
import random
import sys
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sim import baseline_policies as bp  # noqa: E402
from sim import harness, scoring, world  # noqa: E402
from sim.validate import body_key, case_errors  # noqa: E402


def _load_checker():
    cand = [os.environ.get('BFB_CHECKER'), os.path.join(ROOT, '..', 'starter-kit', 'bfb_checker.py')]
    for p in cand:
        if p and os.path.isfile(p):
            spec = importlib.util.spec_from_file_location('bfb_checker', p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


class WorldTests(unittest.TestCase):
    def test_deterministic(self):
        a = world.generate_population(50, 'mixed_noisy', 1.0, seed=7)
        b = world.generate_population(50, 'mixed_noisy', 1.0, seed=7)
        self.assertEqual(a, b)
        self.assertNotEqual(a, world.generate_population(50, 'mixed_noisy', 1.0, seed=8))

    def test_every_generated_case_is_valid(self):
        for fam in world.FAMILIES:
            for arch in world.ARCHETYPES:
                rng = random.Random(zlib.crc32((fam + arch).encode()))
                for _ in range(150):
                    case, _meta = world.generate_case(rng, arch, fam)
                    self.assertEqual(case_errors(case), [], (fam, arch, case))

    def test_archetype_properties(self):
        rng = random.Random(3)
        for _ in range(100):
            c, _ = world.generate_case(rng, 'active_loan', 'history_trust')
            self.assertTrue(any(l['status'] == 'active' for l in c['history']))
            c, _ = world.generate_case(rng, 'written_off', 'history_trust')
            self.assertTrue(any(l['status'] == 'written_off' for l in c['history']))
            c, _ = world.generate_case(rng, 'small_increase', 'history_trust')
            self.assertLessEqual(c['request']['amount'], 1.5 * scoring.last_closed_amount(c) + 1)
            c, _ = world.generate_case(rng, 'high_request', 'history_trust')
            self.assertGreaterEqual(c['request']['amount'], 2.0 * scoring.last_closed_amount(c))
            c, _ = world.generate_case(rng, 'excellent', 'history_trust')
            self.assertTrue(all(l['max_days_late'] == 0 for l in c['history']))

    def test_no_loan_closes_in_future_or_overlaps(self):
        for c in world.generate_population(500, 'mixed_noisy', 1.0, seed=2):
            closed = world.closed_loans(c['history'])
            for l in closed:
                self.assertLessEqual(l['closed_on'], world.AS_OF.isoformat())
            for prev, nxt in zip(closed, closed[1:]):
                self.assertLess(prev['closed_on'], nxt['disbursed_on'])

    def test_active_and_written_off_have_null_closed_on(self):
        for c in world.generate_population(500, 'mixed_noisy', 1.0, seed=4):
            for l in c['history']:
                if l['status'] != 'closed':
                    self.assertIsNone(l['closed_on'])

    def test_scale_moves_truth_the_right_way(self):
        lo = world.generate_population(400, 'history_trust', 0.7, seed=5)
        hi = world.generate_population(400, 'history_trust', 1.3, seed=5)
        self.assertLess(sum(c['truth']['repays_up_to'] for c in lo), sum(c['truth']['repays_up_to'] for c in hi))


class ScoringTests(unittest.TestCase):
    def test_outcome_rule(self):
        tr = {'repays_up_to': 12000, 'accepts_from': 8000}
        self.assertEqual(scoring.outcome(0, tr), 0)
        self.assertEqual(scoring.outcome(7999, tr), 0)
        self.assertAlmostEqual(scoring.outcome(8000, tr), 400)
        self.assertAlmostEqual(scoring.outcome(12000, tr), 600)
        self.assertAlmostEqual(scoring.outcome(12001, tr), -6000.5)

    def test_parity_with_official_checker(self):
        chk = _load_checker()
        if chk is None:
            self.skipTest('bfb_checker.py not found (set BFB_CHECKER)')
        rng = random.Random(11)
        for c in world.generate_population(300, 'mixed_noisy', 1.0, seed=9):
            tr = c['truth']
            for offer in (0, 500, tr['accepts_from'], tr['accepts_from'] - 500, tr['repays_up_to'],
                          tr['repays_up_to'] + 500, rng.randint(0, 90000)):
                self.assertAlmostEqual(scoring.outcome(offer, tr), chk.outcome_ps03(offer, tr))
            self.assertEqual(scoring.ladder_offer(c), chk.ladder_ps03(c))
            self.assertEqual(case_errors(c), [])
        # and the checker's own validator agrees that generated cases are valid
        rep = chk.Report()
        chk.validate_ps03(world.generate_population(100, 'mixed_noisy', 1.0, seed=13), rep, sample=True)
        self.assertEqual(rep.errors, [])

    def test_harness_score_matches_checker_score(self):
        chk = _load_checker()
        if chk is None:
            self.skipTest('bfb_checker.py not found')
        cases = world.generate_population(100, 'income_capacity', 1.0, seed=21)
        for pol in (bp.ladder, bp.toy_guard, bp.full_request, bp.decline_all):
            out = [{'case_id': c['case_id'], 'offer_amount': pol(harness.strip_truth(c))[0],
                    'offer_tenure_months': 3, 'reason_en': 'x', 'reason_hi': 'x'} for c in cases]
            s_chk, _ = chk.score_ps03(cases, out)
            self.assertAlmostEqual(harness.evaluate(pol, cases, n_boot=0)['score'], s_chk)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.cases = world.generate_population(400, 'mixed_noisy', 1.0, seed=31)

    def test_ladder_scores_zero(self):
        m = harness.evaluate(bp.ladder, self.cases, n_boot=0)
        self.assertEqual(m['score'], 0.0)
        self.assertAlmostEqual(m['profit'], m['profit_ladder'])

    def test_decline_all_makes_no_money_and_no_loss(self):
        m = harness.evaluate(bp.decline_all, self.cases, n_boot=0)
        self.assertEqual(m['profit'], 0)
        self.assertEqual(m['decline_rate'], 1.0)
        self.assertEqual(m['loss_rate'], 0.0)

    def test_perfect_knowledge_policy_scores_100(self):
        by_id = {c['case_id']: c for c in self.cases}
        peek = lambda c: (scoring.oracle_offer(by_id[c['case_id']]), 3)  # uses truth: ONLY to test the harness
        m = harness.evaluate(peek, self.cases, n_boot=0)
        self.assertAlmostEqual(m['score'], 100.0)
        self.assertEqual(m['default_rate'], 0.0)
        capped = lambda c: (scoring.oracle_offer_capped(by_id[c['case_id']]), 3)
        self.assertAlmostEqual(harness.evaluate(capped, self.cases, n_boot=0)['score_capped'], 100.0)

    def test_policy_never_sees_truth(self):
        def spy(c):
            self.assertNotIn('truth', c)
            self.assertEqual(set(c), {'case_id', 'profile', 'history', 'request'})
            return 0, 3
        harness.evaluate(spy, self.cases, n_boot=0)

    def test_policy_cannot_mutate_the_evaluator_cases(self):
        before = json.dumps(self.cases, sort_keys=True)

        def vandal(c):
            c['request']['amount'] = 1
            c['history'].clear()
            return 0, 3
        harness.evaluate(vandal, self.cases, n_boot=0)
        self.assertEqual(json.dumps(self.cases, sort_keys=True), before)

    def test_bad_offers_are_rejected(self):
        for bad in (-1, float('nan'), float('inf'), None):
            with self.assertRaises(ValueError):
                harness.evaluate(lambda c, b=bad: (b, 3), self.cases[:2], n_boot=0)
        with self.assertRaises(ValueError):
            harness.evaluate(lambda c: (1000, 0), self.cases[:2], n_boot=0)

    def test_loss_rate_arithmetic(self):
        # hand-made case: offer 10000, repays only 4000, accepts from 3000 -> accepted, defaulted, lose 5000
        case = {'case_id': 'T', 'profile': {'age_band': '25-34', 'city_tier': 3, 'months_on_app': 9,
                                            'declared_income': 20000},
                'history': [{'amount': 5000, 'tenure_months': 3, 'disbursed_on': '2026-01-01',
                             'closed_on': '2026-04-01', 'max_days_late': 0, 'status': 'closed'}],
                'request': {'amount': 10000, 'tenure_months': 3},
                'truth': {'repays_up_to': 4000, 'accepts_from': 3000}}
        m = harness.evaluate(lambda c: (10000, 3), [case], n_boot=0)
        self.assertEqual(m['profit'], -5000)
        self.assertAlmostEqual(m['loss_rate'], 0.5)
        self.assertEqual(m['default_rate'], 1.0)


class TestcaseFileTests(unittest.TestCase):
    def test_submitted_file_is_valid_and_distinct(self):
        path = os.path.join(ROOT, 'testcases', 'borrowers.jsonl')
        if not os.path.isfile(path):
            self.skipTest('testcases/borrowers.jsonl not generated yet')
        with open(path, encoding='utf-8') as f:
            cases = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(len(cases), 100)
        self.assertEqual(len({c['case_id'] for c in cases}), 100)
        self.assertEqual(len({body_key(c) for c in cases}), 100)
        for c in cases:
            self.assertEqual(case_errors(c), [], c['case_id'])


if __name__ == '__main__':
    unittest.main()
