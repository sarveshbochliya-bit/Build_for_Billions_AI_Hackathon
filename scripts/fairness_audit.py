#!/usr/bin/env python3
"""Fairness audit of the shipped policy (Policy C, exactly as run.py uses it). Standard library only.

    python scripts/fairness_audit.py [--n 2000]      # n borrowers per truth family; writes report/fairness/

Gender and region are generated separately (sim/fairness_world.py) and are NEVER given to the policy.
For every scenario we report group outcomes, then compare "similar" borrowers in three ways:
  S1 raw           no controls: the headline gap
  S2 lender view   same declared income, history, request: is the gap explained by what the lender can see?
  S3 true capacity same history and request and same TRUE repayment capacity (uses the hidden truth: evaluation only,
                   declared income deliberately left out): do equally able borrowers get equal offers?
A gap is flagged when p < 0.01 AND it is at least 2 percentage points; flags are screening signals, not verdicts.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import features, value_policy  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import fairness_world, harness, stats, world  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA, MIN_GAP = 0.01, 0.02
REF_REGION = 'west'
OTHER_REGIONS = [r for r in fairness_world.REGIONS if r != REF_REGION]
SPECS = ('S1 raw', 'S2 lender view', 'S3 true capacity')


# The two gender-gap scenarios use only the income-driven truth family: "capacity falls with income" (true_gap) and
# "income is under-recorded but capacity is not" (measurement_gap) are only coherent stories where capacity follows income.
SCENARIO_FAMILIES = {'null': world.FAMILIES, 'region_tier': world.FAMILIES,
                     'true_gap': ('income_capacity',), 'measurement_gap': ('income_capacity',)}


def collect(model, scenario, n, seed0):
    rows = []
    fams = SCENARIO_FAMILIES[scenario]
    for fi, fam in enumerate(fams):
        cases, attrs = fairness_world.build(n * len(world.FAMILIES) // len(fams), fam, scenario, seed0 + fi)
        stripped = [harness.strip_truth(c) for c in cases]
        assert all(set(c) == {'case_id', 'profile', 'history', 'request'} for c in stripped)   # no gender/region leak
        for c, s, d in zip(cases, stripped, value_policy.decide_batch(model, stripped)):
            tr, req = c['truth'], c['request']['amount']
            f = features.summarize(s)
            accepted = d.offer > 0 and d.offer >= tr['accepts_from']
            rows.append({
                'gender': attrs[c['case_id']]['gender'], 'region': attrs[c['case_id']]['region'],
                'offer': d.offer, 'request': req, 'ratio': d.offer / float(req), 'declined': 1.0 if d.offer <= 0 else 0.0,
                'gettable': tr['repays_up_to'] >= tr['accepts_from'], 'accepted': accepted,
                'defaulted': accepted and d.offer > tr['repays_up_to'], 'capacity': tr['repays_up_to'], 'f': f})
    return rows


def group_table(rows, key, order):
    out = []
    for g in order:
        r = [x for x in rows if x[key] == g]
        if not r:
            continue
        gett = [x for x in r if x['gettable']]
        acc = [x for x in r if x['accepted']]
        out.append({'group': g, 'n': len(r), 'share': len(r) / float(len(rows)),
                    'mean_offer': sum(x['offer'] for x in r) / len(r),
                    'offer_ratio': sum(x['ratio'] for x in r) / len(r),
                    'decline_rate': sum(x['declined'] for x in r) / len(r),
                    'served_if_gettable': (sum(x['accepted'] for x in gett) / len(gett)) if gett else float('nan'),
                    'default_rate': (sum(x['defaulted'] for x in acc) / len(acc)) if acc else float('nan'),
                    'mean_true_capacity': sum(x['capacity'] for x in r) / len(r)})
    return out


def design(rows, spec):
    """Control columns for the regression (intercept included)."""
    X = []
    for x in rows:
        f = x['f']
        v = features.vector(f) + [math.log(max(1.0, f['request_amount']))]
        if spec == 'S3 true capacity':
            v = [v[0]] + v[2:] + [math.log1p(x['capacity'])]       # drop log income, add true capacity
        X.append(v)
    return X


def gap_regression(rows, outcome, spec, dummies):
    """Coefficients (with 95% CI and p) on the group dummies, controlling for the spec's controls."""
    base = design(rows, spec) if spec != 'S1 raw' else [[1.0] for _ in rows]
    X = [b + d for b, d in zip(base, dummies(rows))]
    y = [x[outcome] for x in rows]
    coef, se = stats.ols(X, y)
    k = len(dummies(rows[:1])[0])
    res = []
    for i in range(k):
        c, s = coef[-k + i], se[-k + i]
        res.append({'coef': c, 'lo': c - 1.96 * s, 'hi': c + 1.96 * s, 'p': stats.p_value(c, s),
                    'flag': stats.p_value(c, s) < ALPHA and abs(c) >= MIN_GAP})
    return res


def gender_dummies(rows):
    return [[1.0 if x['gender'] == 'female' else 0.0] for x in rows]


def region_dummies(rows):
    return [[1.0 if x['region'] == r else 0.0 for r in OTHER_REGIONS] for x in rows]


def audit_scenario(model, scenario, n, seed0):
    rows = collect(model, scenario, n, seed0)
    res = {'n': len(rows), 'gender_table': group_table(rows, 'gender', fairness_world.GENDERS),
           'region_table': group_table(rows, 'region', fairness_world.REGIONS), 'gaps': {}}
    for outcome in ('ratio', 'declined'):
        for spec in SPECS:
            res['gaps']['%s|%s|female' % (outcome, spec)] = gap_regression(rows, outcome, spec, gender_dummies)[0]
            for r, g in zip(OTHER_REGIONS, gap_regression(rows, outcome, spec, region_dummies)):
                res['gaps']['%s|%s|%s' % (outcome, spec, r)] = g
    nd = {t['group']: 1 - t['decline_rate'] for t in res['gender_table']}
    res['four_fifths_gender'] = nd['female'] / nd['male'] if nd.get('male') else float('nan')
    nr = {t['group']: 1 - t['decline_rate'] for t in res['region_table']}
    res['four_fifths_region'] = min(nr.values()) / max(nr.values()) if max(nr.values()) else float('nan')
    return res


def fmt_gap(g):
    return '%+.3f [%+.3f, %+.3f]%s' % (g['coef'], g['lo'], g['hi'], ' FLAG' if g['flag'] else '')


def render(results, n):
    L = ['# Fairness audit (synthetic data)', '',
         'Policy audited: Policy C exactly as shipped in `run.py`. Gender and region are synthetic, generated separately, '
         'and never reach the policy. Each scenario uses %d borrowers per family across 3 truth families (the two gender-gap '
         'scenarios use only the income-driven family, with the same total of %d).' % (n, 3 * n), '']
    L += ['## Variables the production model may use', '',
          'Allowed (financial and behavioural only): declared income, size and tenure of the request, previous loan '
          'amounts, repayment delays, number of closed and on-time loans, active or written-off status. '
          'Features in the shipped model: `%s`.' % '`, `'.join(features.FEATURE_NAMES), '',
          'Not used: gender, religion, caste or any other prohibited attribute (not in the input schema); '
          'also not used, as a precaution: `age_band`, `city_tier`, `months_on_app`. `city_tier` and `age_band` can act '
          'as proxies for protected groups, so they are used only for auditing, pending organiser guidance.', '']
    for sc, r in results.items():
        L += ['## Scenario: %s' % sc, '']
        L += ['| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |',
              '|---|---|---|---|---|---|---|---|']
        for t in r['gender_table'] + r['region_table']:
            L.append('| %s | %d | %.0f | %.3f | %.3f | %.3f | %.3f | %.0f |' % (
                t['group'], t['n'], t['mean_offer'], t['offer_ratio'], t['decline_rate'], t['served_if_gettable'],
                t['default_rate'], t['mean_true_capacity']))
        L += ['', 'Four-fifths check on the share receiving any offer: female/male = %.2f; worst region / best region = %.2f '
                  '(below 0.80 is a warning sign).' % (r['four_fifths_gender'], r['four_fifths_region']), '']
        L += ['Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):', '',
              '| group | ' + ' | '.join(SPECS) + ' |', '|---|---|---|---|']
        for g in ['female'] + OTHER_REGIONS:
            L.append('| %s | ' % g + ' | '.join(fmt_gap(r['gaps']['ratio|%s|%s' % (s, g)]) for s in SPECS) + ' |')
        L += ['', 'Gap in decline rate:', '', '| group | ' + ' | '.join(SPECS) + ' |', '|---|---|---|---|']
        for g in ['female'] + OTHER_REGIONS:
            L.append('| %s | ' % g + ' | '.join(fmt_gap(r['gaps']['declined|%s|%s' % (s, g)]) for s in SPECS) + ' |')
        L.append('')
    L += ['## Flags raised (gaps with p < 0.01 and at least 2 points, out of 10 comparisons per specification: '
          '5 groups x 2 outcomes)', '', '| scenario | ' + ' | '.join(SPECS) + ' |', '|---|---|---|---|']
    for sc, r in results.items():
        cnt = [sum(1 for k, g in r['gaps'].items() if g['flag'] and ('|%s|' % s) in k) for s in SPECS]
        L.append('| %s | %s |' % (sc, ' | '.join(str(c) for c in cnt)))
    L += ['', '## Summary: female vs male gap in offer / request', '',
          '| scenario | S1 raw | S2 lender view | S3 true capacity | reading |', '|---|---|---|---|---|']
    reading = {'null': 'no gap expected',
               'region_tier': 'no gender effect built in',
               'true_gap': 'legitimate: capacity really is lower, so little is left after S3',
               'measurement_gap': 'unfair: equal capacity, understated declared income'}
    for sc, r in results.items():
        L.append('| %s | ' % sc + ' | '.join(fmt_gap(r['gaps']['ratio|%s|female' % s]) for s in SPECS)
                 + ' | %s |' % reading[sc])
    L += ['', '## How to read this', '',
          '* S1 raw gap but no S3 gap: the difference reflects real differences in repayment capacity.',
          '* S3 gap that S2 does not show: the lender looks fair to itself (equal treatment given declared income) '
          'but the input is a biased measure, so equally able people are treated unequally. Leaving gender out of the '
          'model does not fix this.',
          '* Flags use p < 0.01 and a gap of at least 2 percentage points. With many comparisons, a few flags in the '
          'null scenario would be chance; we expect and see few or none.', '',
          '## Limits', '',
          '* Everything here is synthetic. The scenarios are our own assumptions about how bias could enter; the audit '
          'shows what it would detect, not that the real system is fair.',
          '* S3 needs the hidden truth (true repayment capacity), which a real lender never observes; it is possible '
          'here only because we wrote the data.',
          '* Gender is binary in this audit and regions are a simplified five-way split.',
          '* Offer / request is a bounded ratio analysed with a linear model (robust standard errors), a screening '
          'tool rather than a precise model.',
          '* Possible mitigations (not applied here): verify or cross-check declared income against repayment history, '
          'down-weight declared income, and monitor group outcomes after launch.']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000, help='borrowers per truth family per scenario')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'report', 'fairness'))
    a = ap.parse_args()
    model = CapacityModel.load(os.path.join(ROOT, 'models', 'capacity.json'))
    results = {}
    for si, sc in enumerate(fairness_world.SCENARIOS):
        results[sc] = audit_scenario(model, sc, a.n, 21000 + 10 * si)
        print('scenario %-16s done' % sc, flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    md = render(results, a.n)
    with open(os.path.join(a.out_dir, 'fairness_report.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(md)
    with open(os.path.join(a.out_dir, 'fairness_results.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(results, f, indent=1, sort_keys=True, default=str)
        f.write('\n')
    print(md)


if __name__ == '__main__':
    main()
