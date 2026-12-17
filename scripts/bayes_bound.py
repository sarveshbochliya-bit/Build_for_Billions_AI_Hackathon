#!/usr/bin/env python3
"""How good could ANY policy be in our worlds?  (offline diagnostic; standard library only)

For each case this policy is told the true truth family and scale, then samples many possible borrowers with the same
visible profile/history/request from the generator and offers the amount with the highest expected payoff. It still
cannot see this borrower's own noise, so its score is a realistic ceiling for our simulated worlds: no honest policy
should expect to beat it.

    python scripts/bayes_bound.py [--n 800] [--k 120]
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import baseline_policies, harness, scoring, world  # noqa: E402


def bayes_policy(family, scale, k=120, seed=99):
    rng = random.Random(seed)

    def policy(case):
        req, ten = case['request']['amount'], case['request']['tenure_months']
        last = scoring.last_closed_amount(case)
        caps = [world._repays_up_to(rng, case['profile'], case['history'], case['request'], family, scale)
                for _ in range(k)]
        accepts = [world._accepts_from(rng, 'x', case['request'], last) for _ in range(k)]
        best_ev, best_x, x = 0.0, 0, 500
        while x <= req:
            p_accept = sum(a <= x for a in accepts) / float(k)
            ev = p_accept * sum(0.05 * x if x <= r else -0.5 * x for r in caps) / k
            if ev > best_ev:
                best_ev, best_x = ev, x
            x += 500
        return min(best_x, req), ten
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=800)
    ap.add_argument('--k', type=int, default=120)
    a = ap.parse_args()
    print('%-16s %5s | %-11s | %-11s' % ('family', 'scale', 'bayes score', 'decline_all'))
    for fi, fam in enumerate(world.FAMILIES):
        for si, sc in enumerate((0.7, 1.0, 1.3)):
            cases = world.generate_population(a.n, fam, sc, 7100 + 10 * fi + si)
            b = harness.evaluate(bayes_policy(fam, sc, a.k), cases, n_boot=0)
            d = harness.evaluate(baseline_policies.decline_all, cases, n_boot=0)
            print('%-16s %5.1f | %11.1f | %11.1f   (bayes: accept %.2f, default %.3f, loss rate %.3f)'
                  % (fam, sc, b['score'], d['score'], b['accept_rate'], b['default_rate'], b['loss_rate']))


if __name__ == '__main__':
    main()
