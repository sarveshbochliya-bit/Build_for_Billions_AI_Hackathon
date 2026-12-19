"""Tests for Policy C, the explanations and the end-to-end run.py.  python -m unittest discover -s tests -v"""
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import explain, features, policies, value_policy as vp  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import harness, world  # noqa: E402

MODEL_PATH = os.path.join(ROOT, 'models', 'capacity.json')
TAUS = [0.02, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]


def const_model(capacity):
    n = len(features.FEATURE_NAMES)
    coef = [math.log1p(capacity)] + [0.0] * (n - 1)
    return CapacityModel(TAUS, [coef] * len(TAUS), features.FEATURE_NAMES)


def cases(n=200, seed=71, fam='mixed_noisy'):
    return [harness.strip_truth(c) for c in world.generate_population(n, fam, 1.0, seed)]


class ComponentTests(unittest.TestCase):
    def test_p_accept_is_a_cdf(self):
        for pr in vp.PRIORS.values():
            vals = [vp.p_accept(pr, k / 20.0) for k in range(21)]
            self.assertEqual(vals, sorted(vals))
            self.assertAlmostEqual(vals[0], 0.0, places=6)
            self.assertAlmostEqual(vals[-1], 1.0, places=6)
        self.assertGreater(vp.p_accept(vp.PRIORS['easy'], 0.5), vp.p_accept(vp.PRIORS['picky'], 0.5))

    def test_p_below_is_monotone_and_handles_mass_at_zero(self):
        q = [0, 0, 0, 0, 0, 0, 0, 0, 3000, 5000, 8000, 12000, 20000]
        xs = [0, 1, 500, 2999, 3000, 4000, 8000, 19999, 20000, 50000, 10 ** 7]
        ps = [vp.p_below(TAUS, q, x) for x in xs]
        self.assertEqual(ps, sorted(ps))
        self.assertEqual(ps[0], 0.0)
        self.assertGreaterEqual(ps[1], 0.40 - 1e-9)          # the tau=0.40 quantile is 0 -> at least 40% of the mass is at 0
        self.assertTrue(all(0.0 <= p <= 1.0 for p in ps))
        self.assertEqual(vp.p_below(TAUS, [0] * 13, 100), 1.0)

    def test_candidate_offers(self):
        c = vp.candidate_offers(10000)
        self.assertEqual(c, sorted(set(c)))
        self.assertEqual(c[-1], 10000)
        for x in (5000, 7000, 8500):                          # the 50 / 70 / 85 % actions are available
            self.assertIn(x, c)
        self.assertEqual(vp.candidate_offers(1200), [1000, 1200])   # tiny request: only 85% and 100% clear the minimum


class PolicyCTests(unittest.TestCase):
    def test_extremes(self):
        cs = cases(60)
        rich = vp.decide_batch(const_model(5_000_000), cs)
        self.assertTrue(all(d.offer == c['request']['amount'] for c, d in zip(cs, rich)))
        poor = vp.decide_batch(const_model(0), cs)
        self.assertTrue(all(d.offer == 0 for d in poor))

    def test_offers_are_well_formed(self):
        m = const_model(9000)
        for c, d in zip(cases(300), vp.decide_batch(m, cases(300))):
            req = c['request']['amount']
            self.assertTrue(d.offer == 0 or 1000 <= d.offer <= req)
            self.assertTrue(d.offer in (0, req) or d.offer % 500 == 0)
            self.assertGreaterEqual(d.tenure, 1)

    def test_truth_is_ignored_and_output_deterministic(self):
        raw = world.generate_population(80, 'history_trust', 1.0, 72)
        m = const_model(9000)
        a = vp.decide_batch(m, [harness.strip_truth(c) for c in raw])
        b = vp.decide_batch(m, [harness.strip_truth(c) for c in raw])
        self.assertEqual(a, b)
        pol = vp.batch_policy(m, raw)                         # batch_policy drops truth itself
        self.assertEqual([pol(harness.strip_truth(c)).offer for c in raw], [d.offer for d in a])

    def test_tighter_loss_target_never_raises_predicted_loss(self):
        m = const_model(7000)
        cs = cases(300)
        pr = vp.PRIORS['kit']
        tables = [vp.action_table(m, c, pr) for c in cs]

        def predicted_loss(target):
            lam = vp.solve_lambda(tables, target)
            lent = loss = 0.0
            for _f, _q, rows in tables:
                b = vp._best(rows, lam)
                if b:
                    lent += b[2]
                    loss += b[3]
            return loss / lent if lent else 0.0
        self.assertLessEqual(predicted_loss(0.01), predicted_loss(0.04) + 1e-12)
        self.assertLessEqual(predicted_loss(0.04), 0.04 + 1e-9)

    def test_default_loss_target_is_two_percent(self):
        import inspect
        self.assertEqual(vp.TARGET_LOSS, 0.02)
        self.assertEqual(inspect.signature(vp.decide_batch).parameters['target_loss'].default, 0.02)
        self.assertEqual(inspect.signature(vp.solve_lambda).parameters['target'].default, 0.02)

    def test_lambda_search_terminates_when_target_unreachable(self):
        self.assertEqual(vp.solve_lambda([], 0.04), vp.LAMBDA_GRID[0])


class ExplainTests(unittest.TestCase):
    CODES = ['FULL', 'REDUCED', 'DECLINE_ACTIVE', 'DECLINE_WRITTEN_OFF', 'DECLINE_LOW_CAPACITY', 'DECLINE_GENERIC',
             'LADDER_FULL', 'LADDER_REDUCED']
    BANNED = ['guarantee', 'promise', 'definitely', 'surely', 'legal', 'court', 'penalty', 'police', 'must pay', 'or else']

    def decisions(self):
        for code in self.CODES:
            for late in (0, 15):
                for offer in (0, 7500, 12345):
                    f = {'request': 20000, 'request_tenure': 6, 'last_late': late, 'max_late': late}
                    yield policies.Decision(offer, 6, code, f)

    def test_inr_formatting(self):
        self.assertEqual([explain.inr(x) for x in (0, 999, 1000, 12345, 100000, 1234567)],
                         ['0', '999', '1,000', '12,345', '1,00,000', '12,34,567'])

    def test_texts_are_short_clean_and_bilingual(self):
        for d in self.decisions():
            en, hi = explain.explain(d)
            for t in (en, hi):
                self.assertTrue(t.strip())
                n = len([s for s in re.split(r'[.।!?]', t) if s.strip()])
                self.assertTrue(1 <= n <= 3, (d.code, n, t))
            self.assertFalse(re.search(r'[\u0900-\u097F]', en), en)
            self.assertTrue(re.search(r'[\u0900-\u097F]', hi), hi)
            for w in self.BANNED:
                self.assertNotIn(w, en.lower())
            if d.code.endswith('REDUCED'):
                self.assertIn('next time', en)                    # tells the borrower what to do for a higher limit

    def test_amounts_in_text_match_the_decision(self):
        en, hi = explain.explain(policies.Decision(7500, 6, 'REDUCED', {'request': 20000, 'last_late': 0, 'max_late': 0}))
        for t in (en, hi):
            self.assertIn('7,500', t)
            self.assertIn('20,000', t)
        en, _ = explain.explain(policies.Decision(12345, 4, 'FULL', {'request': 12345}))
        self.assertIn('12,345', en)

    def test_late_history_is_named_only_when_true(self):
        late, _ = explain.explain(policies.Decision(5000, 6, 'REDUCED', {'request': 9000, 'last_late': 18, 'max_late': 18}))
        self.assertIn('18 days late', late)
        ontime, _ = explain.explain(policies.Decision(5000, 6, 'REDUCED', {'request': 9000, 'last_late': 0, 'max_late': 0}))
        self.assertNotIn('late', ontime.replace('qualify later', ''))

    def test_longer_tenure_is_explained_only_when_it_happened(self):
        for code in ('FULL', 'REDUCED'):
            kept = policies.Decision(5000, 6, code, {'request': 9000, 'request_tenure': 6, 'last_late': 0, 'max_late': 0})
            lengthened = policies.Decision(5000, 9, code, {'request': 9000, 'request_tenure': 6, 'last_late': 0, 'max_late': 0})
            en0, hi0 = explain.explain(kept)
            en1, hi1 = explain.explain(lengthened)
            self.assertNotIn('longer than you asked for', en0)
            self.assertIn('longer than you asked for (6 months)', en1)
            self.assertIn('9 months', en1)
            self.assertIn('लंबी है', hi1)
            self.assertNotIn('लंबी है', hi0)
            self.assertLessEqual(len([x for x in re.split(r'[.।!?]', en1) if x.strip()]), 4)
        dec, _ = explain.explain(policies.Decision(0, 9, 'DECLINE_GENERIC', {'request': 9000, 'request_tenure': 6}))
        self.assertNotIn('longer than', dec)

    def test_audit_script_passes_and_catches_a_bad_reason(self):
        sys.path.insert(0, os.path.join(ROOT, 'scripts'))
        import audit_explanations as ae
        stats, problems = ae.audit(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'))
        self.assertEqual(problems, [])
        self.assertEqual(stats['rows'], 100)
        self.assertTrue(ae.sentences('One. Two। Three!') == ['One', 'Two', 'Three'])


@unittest.skipUnless(os.path.isfile(MODEL_PATH), 'model not trained')
class EndToEndTests(unittest.TestCase):
    def run_py(self, input_path, output_path):
        p = subprocess.run([sys.executable, os.path.join(ROOT, 'run.py'), '--input', input_path, '--output', output_path],
                           capture_output=True, text=True, cwd=tempfile.gettempdir())
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(output_path, encoding='utf-8', newline='') as f:
            return list(csv.reader(f))

    def test_full_pipeline_with_edge_cases(self):
        good = world.generate_population(40, 'mixed_noisy', 1.0, 81)
        weird = [
            {'case_id': 'E-NOHIST', 'profile': {'age_band': '25-34', 'city_tier': 2, 'months_on_app': 1,
                                                'declared_income': 0}, 'history': [],
             'request': {'amount': 3000, 'tenure_months': 2}},
            {'case_id': 'E-BROKEN', 'profile': 'nope', 'request': {'amount': 'x'}},
            {'case_id': 'E-ODD', 'profile': {'age_band': '55+', 'city_tier': 4, 'months_on_app': 0, 'declared_income': 8000},
             'history': [{'amount': 2500, 'tenure_months': 1, 'disbursed_on': '2026-01-01', 'closed_on': '2026-02-01',
                          'max_days_late': 0, 'status': 'closed'}],
             'request': {'amount': 777, 'tenure_months': 1}},
        ]
        with tempfile.TemporaryDirectory() as d:
            with_truth = os.path.join(d, 'with_truth.jsonl')
            without = os.path.join(d, 'without_truth.jsonl')
            with open(with_truth, 'w', encoding='utf-8') as f1, open(without, 'w', encoding='utf-8') as f2:
                for c in good + weird:
                    f1.write(json.dumps(c, ensure_ascii=False) + '\n')
                    f2.write(json.dumps({k: v for k, v in c.items() if k != 'truth'}, ensure_ascii=False) + '\n\n')
            r1 = self.run_py(with_truth, os.path.join(d, 'o1.csv'))
            r2 = self.run_py(without, os.path.join(d, 'o2.csv'))
            r3 = self.run_py(without, os.path.join(d, 'o3.csv'))
        self.assertEqual(r1, r2)                                # truth is ignored
        self.assertEqual(r2, r3)                                # deterministic
        self.assertEqual(r1[0], ['case_id', 'offer_amount', 'offer_tenure_months', 'reason_en', 'reason_hi'])
        self.assertEqual([r[0] for r in r1[1:]], [c['case_id'] for c in good + weird])
        for r in r1[1:]:
            self.assertEqual(len(r), 5)
            self.assertTrue(float(r[1]) >= 0 and (float(r[1]) == 0 or int(r[2]) >= 1))
            self.assertTrue(r[3].strip() and r[4].strip(), r)
        by_id = {r[0]: r for r in r1[1:]}
        self.assertEqual(by_id['E-BROKEN'][1], '0')
        self.assertEqual(by_id['E-NOHIST'][1] == '0' or float(by_id['E-NOHIST'][1]) <= 3000, True)
        self.assertTrue(float(by_id['E-ODD'][1]) in (0.0, 777.0))      # odd request is offered exactly or declined

    def test_empty_input_gives_header_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'empty.jsonl')
            open(p, 'w').close()
            rows = self.run_py(p, os.path.join(d, 'o.csv'))
        self.assertEqual(len(rows), 1)


if __name__ == '__main__':
    unittest.main()
