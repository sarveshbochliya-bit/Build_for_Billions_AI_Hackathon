#!/usr/bin/env python3
"""Compare Policy A (ladder), "decline everything" and Policy B on simulated worlds and on the 100 submitted cases.

    python scripts/eval_policies.py [--extra path/to/sample/borrowers.jsonl]

Standard library only. IMPORTANT: these worlds use the same generators the model was trained on (different random
seeds), so they are optimistic. The honest robustness numbers are the leave-one-family-out ones printed by
scripts/train_capacity.py and saved in report/validation/capacity_model.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import policies  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import baseline_policies, harness, world  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_cases(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def row(name, m):
    return '  %-12s %s' % (name, harness.fmt(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(ROOT, 'models', 'capacity.json'))
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--extra', help='optional extra cases file (e.g. the kit sample) to evaluate and list per case')
    a = ap.parse_args()

    model = CapacityModel.load(a.model)
    tau = model.meta['selected_tau']
    pols = {'A ladder': baseline_policies.ladder, 'decline_all': baseline_policies.decline_all,
            'B risk(tau=%.2f)' % tau: policies.make_risk_based(model, tau)}
    print('Policy B aims at the %.0fth percentile of predicted repayment capacity (rule: %s)\n'
          % (tau * 100, model.meta.get('tau_rule', '?')))

    print('=== simulated worlds (fresh seeds, n=%d each; optimistic: same generators as training) ===' % a.n)
    for fi, fam in enumerate(world.FAMILIES):
        for si, sc in enumerate((0.7, 1.0, 1.3)):
            cases = world.generate_population(a.n, fam, sc, 9000 + 10 * fi + si)
            print('\n%s  scale=%.1f' % (fam, sc))
            for name, p in pols.items():
                print(row(name, harness.evaluate(p, cases, n_boot=0)))

    print('\n=== the 100 submitted test cases (bootstrap 95% interval on score) ===')
    cases = read_cases(os.path.join(ROOT, 'testcases', 'borrowers.jsonl'))
    for name, p in pols.items():
        print(row(name, harness.evaluate(p, cases)))

    if a.extra:
        extra = read_cases(a.extra)
        pb = pols['B risk(tau=%.2f)' % tau]
        print('\n=== %s (%d cases) ===' % (a.extra, len(extra)))
        for c in extra:
            d = pb(harness.strip_truth(c))
            tr = c['truth']
            print('  %s offer %6d request %6d | accepts_from %6d repays_up_to %6d | code %-22s capacity %.0f'
                  % (c['case_id'], d.offer, c['request']['amount'], tr['accepts_from'], tr['repays_up_to'], d.code,
                     d.facts['capacity']))
        for name, p in pols.items():
            print(row(name, harness.evaluate(p, extra, n_boot=0)))


if __name__ == '__main__':
    main()
