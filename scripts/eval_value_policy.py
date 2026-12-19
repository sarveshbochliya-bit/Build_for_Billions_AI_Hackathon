#!/usr/bin/env python3
"""Honest robustness test of Policy C (and B) against 'decline everything'. Standard library only.

Each truth family is tested with the capacity model that was trained WITHOUT it (report/validation/lofo/), in worlds
where borrowers repay 30% less/more than assumed AND accept less/more readily than assumed (27 worlds in all).
Policy C also gets a wrong guess about acceptance behaviour ('easy' and 'picky' priors) to show how much that matters.

    python scripts/eval_value_policy.py [--n 2000] [--detail]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import policies, value_policy  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import baseline_policies, harness, world  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALES = (0.7, 1.0, 1.3)
ACCEPT_SCALES = (0.8, 1.0, 1.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--detail', action='store_true')
    a = ap.parse_args()

    names = ['decline_all', 'B tau=.05', 'C kit', 'C kit, no loss limit', 'C easy', 'C picky']
    rows = {n: [] for n in names}
    for fi, fam in enumerate(world.FAMILIES):
        model = CapacityModel.load(os.path.join(ROOT, 'report', 'validation', 'lofo', 'held_%s.json' % fam))
        pol_b = policies.make_risk_based(model, 0.05)
        for si, sc in enumerate(SCALES):
            for ai, acs in enumerate(ACCEPT_SCALES):
                cases = world.generate_population(a.n, fam, sc, 11000 + 100 * fi + 10 * si + ai, accept_scale=acs)
                pols = {'decline_all': baseline_policies.decline_all, 'B tau=.05': pol_b,
                        'C kit': value_policy.batch_policy(model, cases, prior='kit'),
                        'C kit, no loss limit': value_policy.batch_policy(model, cases, prior='kit', lam=0.0),
                        'C easy': value_policy.batch_policy(model, cases, prior='easy'),
                        'C picky': value_policy.batch_policy(model, cases, prior='picky')}
                res = {n: harness.evaluate(p, cases, n_boot=0) for n, p in pols.items()}
                for n in names:
                    rows[n].append((fam, sc, acs, res[n]))
                if a.detail:
                    print('%-16s scale %.1f accept_scale %.2f' % (fam, sc, acs))
                    for n in names:
                        print('   %-22s %s' % (n, harness.fmt(res[n])))

    base = [r[3]['score'] for r in rows['decline_all']]
    print('\nSUMMARY over %d held-out worlds (n=%d each)' % (len(base), a.n))
    print('%-22s %9s %10s %10s %9s %9s %8s' % ('policy', 'mean score', 'mean gain', 'worst gain', 'loss mean', 'loss max', 'accept'))
    for n in names:
        sc = [r[3]['score'] for r in rows[n]]
        gain = [s - b for s, b in zip(sc, base)]
        loss = [r[3]['loss_rate'] for r in rows[n]]
        acc = [r[3]['accept_rate'] for r in rows[n]]
        print('%-22s %9.1f %+10.1f %+10.1f %9.3f %9.3f %8.2f' % (n, sum(sc) / len(sc), sum(gain) / len(gain), min(gain),
                                                              sum(loss) / len(loss), max(loss), sum(acc) / len(acc)))
    print('\nloss = realised  0.5 x (accepted offers not repaid) / amount lent.  Portfolio limit: %.2f.' % value_policy.TARGET_LOSS)
    if not a.detail:
        print('(use --detail for every world)')


if __name__ == '__main__':
    main()
