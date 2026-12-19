#!/usr/bin/env python3
"""Phase 6 robustness tests for the shipped policy (C) and the risk-based policy (B).

A. NOISY OUTCOMES  - so far a borrower's repayment limit and acceptance floor were exact numbers. Here each is multiplied
   by a random factor exp(N(0, sigma)) (sigma 0, 0.2, 0.4), so even a perfect estimate of capacity is wrong sometimes.
   Policy C is run at three loss targets (4%, 2%, 1%) to show what a safer limit costs.
B. SELECTION BIAS  - a real lender only sees repayment for people it lent to. We mimic the extreme case: the capacity model is
   trained only on borrowers the old step-up ladder served successfully (accepted and repaid), then tested on everyone.
   Needs numpy + scikit-learn (offline only); skipped if missing.

Honest scoring: 'gain' = score minus the score of declining everyone in the same world. LOFO models are used, so a family is
never tested with a model that saw it.
    python scripts/stress_robustness.py [--n 1500] [--out report/robustness/robustness_report.md]
"""
import argparse
import copy
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine import policies, value_policy  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import baseline_policies, harness, scoring, world  # noqa: E402

SIGMAS = (0.0, 0.2, 0.4)
SCALES = (0.7, 1.0, 1.3)


def perturb(cases, sigma, seed):
    """Copy of the cases whose true limits are multiplied by random factors (policies still never see truth)."""
    rng = random.Random(seed)
    out = []
    for c in cases:
        c = copy.deepcopy(c)
        if sigma > 0:
            c['truth']['repays_up_to'] = c['truth']['repays_up_to'] * math.exp(rng.gauss(0, sigma))
            c['truth']['accepts_from'] = c['truth']['accepts_from'] * math.exp(rng.gauss(0, sigma))
        out.append(c)
    return out


def ladder_capped(policy, min_offer=1000):
    """Safety valve: never offer more than the official step-up ladder would (min(request, 2 x last closed loan))."""
    def capped(case):
        d = policy(case)
        cap = policies.ladder(case).offer
        offer = min(d[0], cap)
        offer = policies.floor500(offer) if offer < d[0] else offer
        if offer < min_offer:
            offer = 0
        return (offer, d[1])
    return capped


def lofo_model(fam):
    return CapacityModel.load(os.path.join(ROOT, 'report', 'validation', 'lofo', 'held_%s.json' % fam))


def summarise(rows):
    """rows: list of (gain, loss_rate, accept_rate). Returns dict of mean/worst gain, mean/max loss, worlds over 4%."""
    g = [r[0] for r in rows]
    l = [r[1] for r in rows]
    a = [r[2] for r in rows]
    return {'mean_gain': sum(g) / len(g), 'worst_gain': min(g), 'loss_mean': sum(l) / len(l), 'loss_max': max(l),
            'over_4pct': sum(1 for x in l if x > 0.04), 'worlds': len(rows), 'accept': sum(a) / len(a)}


def run_noise(n):
    names = ['B tau=.05', 'C 4%', 'C 4% + ladder cap', 'C 2%', 'C 1%']
    table = {}
    for sigma in SIGMAS:
        rows = {k: [] for k in names}
        for fi, fam in enumerate(world.FAMILIES):
            model = lofo_model(fam)
            for si, sc in enumerate(SCALES):
                base = world.generate_population(n, fam, sc, 31000 + 100 * fi + 10 * si)
                cases = perturb(base, sigma, 777 + fi * 10 + si)
                dec = harness.evaluate(baseline_policies.decline_all, cases, n_boot=0)['score']
                pols = {'B tau=.05': policies.make_risk_based(model, 0.05),
                        'C 4%': value_policy.batch_policy(model, cases, prior='kit', target_loss=0.04),
                        'C 2%': value_policy.batch_policy(model, cases, prior='kit', target_loss=0.02),
                        'C 1%': value_policy.batch_policy(model, cases, prior='kit', target_loss=0.01)}
                pols['C 4% + ladder cap'] = ladder_capped(pols['C 4%'])
                for k in names:
                    m = harness.evaluate(pols[k], cases, n_boot=0)
                    rows[k].append((m['score'] - dec, m['loss_rate'], m['accept_rate']))
        table[sigma] = {k: summarise(v) for k, v in rows.items()}
    return table


def run_selection(n):
    try:
        import numpy as np  # noqa: F401
        sys.path.insert(0, os.path.join(ROOT, 'scripts'))
        import train_capacity as tc
    except Exception as e:                                       # numpy / sklearn missing
        return None, 'skipped (%s)' % e
    out = {}
    for label, biased in (('trained on everyone', False), ('trained on ladder survivors only', True)):
        rows = {'B tau=.05': [], 'C 4%': [], 'C 4% + ladder cap': []}
        for fi, fam in enumerate(world.FAMILIES):
            train = tc.pool([f for f in world.FAMILIES if f != fam], SCALES, 700, 41000 + 100 * fi)
            if biased:
                train = [c for c in train if c['truth']['accepts_from'] <= scoring.ladder_offer(c) <= c['truth']['repays_up_to']]
            model = tc.fit(train, 'selection test')
            for si, sc in enumerate(SCALES):
                cases = world.generate_population(n, fam, sc, 51000 + 100 * fi + 10 * si)
                dec = harness.evaluate(baseline_policies.decline_all, cases, n_boot=0)['score']
                pols = {'B tau=.05': policies.make_risk_based(model, 0.05),
                        'C 4%': value_policy.batch_policy(model, cases, prior='kit', target_loss=0.04)}
                pols['C 4% + ladder cap'] = ladder_capped(pols['C 4%'])
                for k, p in pols.items():
                    m = harness.evaluate(p, cases, n_boot=0)
                    rows[k].append((m['score'] - dec, m['loss_rate'], m['accept_rate']))
            out.setdefault(label, {})['train_n_last'] = len(train)
        for k, v in rows.items():
            out[label][k] = summarise(v)
    return out, 'ok'


def md_noise(table):
    L = ['## A. Noisy outcomes (9 held-out worlds per row; gain = points over declining everyone)', '',
         '| noise sigma | policy | mean gain | worst gain | mean loss | max loss | worlds over 4% loss | accept rate |',
         '|---|---|---|---|---|---|---|---|']
    for s, d in table.items():
        for k, m in d.items():
            L.append('| %.1f | %s | %+.2f | %+.2f | %.3f | %.3f | %d/%d | %.2f |' % (
                s, k, m['mean_gain'], m['worst_gain'], m['loss_mean'], m['loss_max'], m['over_4pct'], m['worlds'], m['accept']))
    return L


def md_sel(sel, status):
    L = ['', '## B. Selection bias (model trained on ladder survivors only)', '']
    if sel is None:
        return L + ['Not run: ' + status]
    L += ['| training sample | policy | mean gain | worst gain | mean loss | max loss | worlds over 4% loss | accept rate |',
          '|---|---|---|---|---|---|---|---|']
    for lab, d in sel.items():
        for k, m in d.items():
            if k == 'train_n_last':
                continue
            L.append('| %s | %s | %+.2f | %+.2f | %.3f | %.3f | %d/%d | %.2f |' % (
                lab, k, m['mean_gain'], m['worst_gain'], m['loss_mean'], m['loss_max'], m['over_4pct'], m['worlds'], m['accept']))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1500)
    ap.add_argument('--out', default=os.path.join(ROOT, 'report', 'robustness', 'robustness_report.md'))
    a = ap.parse_args()
    noise = run_noise(a.n)
    sel, status = run_selection(a.n)
    lines = ['# Phase 6 robustness report (synthetic data only)', '',
             'n = %d borrowers per world. Every number is from simulated worlds and shows behaviour under stress, '
             'not real-world performance.' % a.n, ''] + md_noise(noise) + md_sel(sel, status)
    text = '\n'.join(lines) + '\n'
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write(text)
    with open(os.path.splitext(a.out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump({'noise': {str(k): v for k, v in noise.items()}, 'selection': sel, 'selection_status': status}, f, indent=1)
    print(text)


if __name__ == '__main__':
    main()
