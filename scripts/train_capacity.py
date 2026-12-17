#!/usr/bin/env python3
"""Train the quantile capacity model (OFFLINE ONLY: needs numpy and scikit-learn; run.py does not).

    python scripts/train_capacity.py            # validate, choose tau, train final model, write models/capacity.json

Training uses the hidden `truth` of synthetic borrowers (that is what training data is). The shipped policy never sees
truth; it only reads the coefficients written to models/capacity.json.

Validation (what the numbers mean):
  * leave-one-family-out: train on two truth families, test on the third. A model that only reverse-engineers one
    invented formula will do badly here.
  * scale shift: train at scale 1.0, test where borrowers repay 30% less or 30% more than we assumed.
  * tau (how low a percentile we aim for) is chosen against the trivial safe policy "decline everything":
    maximise the average improvement over it, subject to never being more than MAX_REGRET points worse than it in any
    held-out world. (Maximising the worst ABSOLUTE score was tried first and was wrong: it picked an aggressive tau
    because of one world where everything scores low, which cost up to 47 points in pessimistic worlds.)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.linear_model import QuantileRegressor  # noqa: E402

from engine import features, policies  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import baseline_policies, harness, world  # noqa: E402

TAUS = [0.02, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
TAU_GRID = [0.02, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30]
SCALES = (0.7, 1.0, 1.3)
MAX_REGRET = 2.0                            # points of score we accept losing to 'decline everything' in any world
TRAIN_SEED, TEST_SEED = 1000, 5000          # different seeds: test borrowers are never training borrowers


def pool(families, scales, n, seed0):
    cases = []
    for fi, fam in enumerate(world.FAMILIES):
        if fam not in families:
            continue
        for si, sc in enumerate(SCALES):
            if sc in scales:
                cases += world.generate_population(n, fam, sc, seed0 + 10 * fi + si)
    return cases


def fit(cases, note=''):
    X = np.array([features.case_vector(c) for c in cases])
    y = np.log1p(np.array([c['truth']['repays_up_to'] for c in cases], dtype=float))
    coefs = []
    for tau in TAUS:
        reg = QuantileRegressor(quantile=tau, alpha=0.0, fit_intercept=False, solver='highs').fit(X, y)
        coefs.append([float(v) for v in reg.coef_])
    return CapacityModel(TAUS, coefs, features.FEATURE_NAMES, {'note': note, 'n_train': len(cases)})


def score_grid(model, test_worlds):
    """{(family, scale): {tau: metrics}} for one model on held-out worlds."""
    out = {}
    for key, cases in test_worlds.items():
        out[key] = {tau: harness.evaluate(policies_adapter(policies.make_risk_based(model, tau)), cases, n_boot=0)
                    for tau in TAU_GRID}
    return out


def policies_adapter(p):
    return lambda case: p(case)


def pick_tau(held, decline):
    """held: list of ((family, scale), {tau: metrics}); decline: {(family, scale): score of decline-all}.

    Rule: among taus whose worst-case score (vs decline-all) is no worse than -MAX_REGRET, take the best average
    improvement; if no tau qualifies, take the one with the least bad worst case."""
    stats = {}
    for tau in TAU_GRID:
        d = [per[tau]['score'] - decline[key] for key, per in held]
        stats[tau] = (min(d), sum(d) / len(d))
    ok = [t for t in TAU_GRID if stats[t][0] >= -MAX_REGRET]
    tau = max(ok, key=lambda t: stats[t][1]) if ok else max(TAU_GRID, key=lambda t: stats[t][0])
    return tau, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-train', type=int, default=2500, help='training borrowers per (family, scale) world')
    ap.add_argument('--n-test', type=int, default=3000, help='test borrowers per world')
    ap.add_argument('--out', default='models/capacity.json')
    ap.add_argument('--report', default='report/validation/capacity_model.json')
    a = ap.parse_args()
    t0 = time.time()

    test_worlds = {}
    for fi, fam in enumerate(world.FAMILIES):
        for si, sc in enumerate(SCALES):
            test_worlds[(fam, sc)] = world.generate_population(a.n_test, fam, sc, TEST_SEED + 10 * fi + si)
    decline = {k: harness.evaluate(baseline_policies.decline_all, v, n_boot=0)['score'] for k, v in test_worlds.items()}

    print('1) leave-one-family-out')
    lofo, held_all = {}, []
    for held in world.FAMILIES:
        train_fams = [f for f in world.FAMILIES if f != held]
        model = fit(pool(train_fams, SCALES, a.n_train, TRAIN_SEED), 'LOFO held out ' + held)
        model.meta['held_out_family'] = held                 # kept so scripts/eval_value_policy.py can test honestly
        model.save(os.path.join(os.path.dirname(os.path.abspath(a.report)), 'lofo', 'held_%s.json' % held))
        res = score_grid(model, {k: v for k, v in test_worlds.items() if k[0] == held})
        for k, per_tau in res.items():
            held_all.append((k, per_tau))
            lofo['%s@%.1f' % k] = {'%.2f' % t: round(m['score'], 2) for t, m in per_tau.items()}
        print('   held out %-16s trained %.0fs' % (held, time.time() - t0))
    tau, stats = pick_tau(held_all, decline)

    print('2) scale shift (train at 1.0 only, test at 0.7 and 1.3)')
    shift_model = fit(pool(world.FAMILIES, (1.0,), a.n_train * 3, TRAIN_SEED + 500), 'scale 1.0 only')
    shift_res = score_grid(shift_model, {k: v for k, v in test_worlds.items() if k[1] != 1.0})
    shift = {'%s@%.1f' % k: {'%.2f' % t: round(m['score'], 2) for t, m in per.items()} for k, per in shift_res.items()}

    print('3) final model on all families and scales')
    final = fit(pool(world.FAMILIES, SCALES, a.n_train, TRAIN_SEED), 'all families, scales 0.7/1.0/1.3')
    final.meta.update({'selected_tau': tau, 'tau_rule': 'max mean gain over decline-all, worst-case >= -%.1f' % MAX_REGRET, 'taus': TAUS, 'tau_grid': TAU_GRID, 'n_per_world': a.n_train,
                       'sklearn': sklearn.__version__, 'numpy': np.__version__,
                       'train_seed': TRAIN_SEED, 'features': features.FEATURE_NAMES,
                       'caveat': 'trained on synthetic worlds that we wrote ourselves; not real borrower data'})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    final.save(a.out)

    print('\nOFFLINE VALIDATION  (official score; tau = percentile aimed at; decline-all shown for reference)')
    print('%-24s %s | decline_all' % ('held-out world', ' '.join('t=%.2f' % t for t in TAU_GRID)))
    for k in sorted(lofo):
        fam, sc = k.split('@')
        print('%-24s %s | %5.1f' % (k, ' '.join('%6.1f' % lofo[k]['%.2f' % t] for t in TAU_GRID), decline[(fam, float(sc))]))
    print('\nscale-shift worlds (trained only on scale 1.0):')
    for k in sorted(shift):
        fam, sc = k.split('@')
        print('%-24s %s | %5.1f' % (k, ' '.join('%6.1f' % shift[k]['%.2f' % t] for t in TAU_GRID), decline[(fam, float(sc))]))
    print('\ngain over decline-all by tau  (worst world / average):')
    for t in TAU_GRID:
        print('  tau %.2f   worst %+5.1f   mean %+5.1f' % (t, stats[t][0], stats[t][1]))
    print('selected tau = %.2f   total time %.0fs' % (tau, time.time() - t0))

    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'selected_tau': tau, 'tau_stats': {'%.2f' % t: {'worst_gain': round(v[0], 2), 'mean_gain': round(v[1], 2)} for t, v in stats.items()}, 'lofo_scores': lofo, 'scale_shift_scores': shift,
                   'decline_all_scores': {'%s@%.1f' % k: round(v, 2) for k, v in decline.items()},
                   'n_train_per_world': a.n_train, 'n_test_per_world': a.n_test}, f, indent=1, sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    main()
