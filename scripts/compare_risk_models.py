#!/usr/bin/env python3
"""Phase 4: compare risk classifiers (OFFLINE ONLY; needs numpy, scikit-learn, lightgbm, matplotlib).

    python scripts/compare_risk_models.py

Target: "default if offered the full request" = repays_up_to < request.amount (1 = would not repay it in full).
Features: only what a lender sees at decision time (the same ones as the shipped model, plus how big the request is
relative to income and to the last loan, because default risk depends on the amount asked).

Why not a time-based split: our synthetic borrowers have no real time drift, so a split by date would test nothing.
The honest analogue is a split by SHIFT: leave-one-family-out (train on two truth families, test on the third) and a
scale shift (borrowers repay 30% less or more than at training time). In-family numbers are shown only as the optimistic
reference. With real data (Home Credit) a split by decision time would be used.

Models: logistic regression, random forest, LightGBM, plus the shipped capacity model's own implied default chance.
Calibration: uncalibrated vs Platt scaling vs isotonic regression, fitted on a separate pool from the TRAINING families.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from engine import features, value_policy  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402
from sim import harness, world  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALES = (0.7, 1.0, 1.3)
BREAK_EVEN_PD = 0.05 / 0.55          # offer only if the chance of default is below ~9.1% (5% gain vs 50% loss)
TRAIN_SEED, CAL_SEED, TEST_SEED = 3000, 3500, 4000
FEATURE_NAMES = features.FEATURE_NAMES[1:] + ['log_request', 'log_request_to_income', 'log_request_to_last']


def vec(case):
    f = features.summarize(case)
    req = f['request_amount']
    return features.vector(f)[1:] + [math.log(max(req, 1.0)), math.log(max(req, 1.0) / (f['income'] + 1000.0)),
                                      math.log(max(req, 1.0) / max(f['last_amount'], 1.0))]


def xy(cases):
    X = np.array([vec(harness.strip_truth(c)) for c in cases])
    y = np.array([1 if c['truth']['repays_up_to'] < c['request']['amount'] else 0 for c in cases])
    return X, y


def pool(families, scales, n, seed0):
    cases = []
    for fi, fam in enumerate(world.FAMILIES):
        if fam in families:
            for si, sc in enumerate(SCALES):
                if sc in scales:
                    cases += world.generate_population(n, fam, sc, seed0 + 10 * fi + si)
    return cases


def make_models():
    return {
        'logistic_regression': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        'random_forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=25, max_features='sqrt',
                                                random_state=0, n_jobs=2),
        'lightgbm': lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0,
                                       n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True),
    }


def ece(y, p, bins=10):
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    tot = 0.0
    for idx in np.array_split(order, bins):
        if len(idx):
            tot += len(idx) / float(len(y)) * abs(p[idx].mean() - y[idx].mean())
    return tot


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    approve = p < BREAK_EVEN_PD
    safe = (y == 0)
    m = {'auc': roc_auc_score(y, p), 'pr_auc': average_precision_score(y, p), 'brier': brier_score_loss(y, p),
         'logloss': log_loss(y, p), 'ece': ece(y, p), 'prevalence': float(y.mean()),
         'approval_rate': float(approve.mean()),
         'default_rate_if_approved': float(y[approve].mean()) if approve.any() else float('nan'),
         'safe_recall': float((approve & safe).sum() / max(1, safe.sum()))}
    pred = p >= 0.5
    m['confusion_at_0.5'] = {'tn': int(((~pred) & (y == 0)).sum()), 'fp': int((pred & (y == 0)).sum()),
                             'fn': int(((~pred) & (y == 1)).sum()), 'tp': int((pred & (y == 1)).sum())}
    return m


def platt(p_cal, y_cal):
    lr = LogisticRegression(C=1e6, max_iter=1000)
    z = np.log(np.clip(p_cal, 1e-6, 1 - 1e-6) / (1 - np.clip(p_cal, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr.fit(z, y_cal)
    return lambda p: lr.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]


def isotonic(p_cal, y_cal):
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(p_cal, y_cal)
    return lambda p: iso.predict(p)


def capacity_pd(cap_model, cases):
    """Default chance implied by the shipped capacity model: P(capacity < request)."""
    out = []
    for c in cases:
        s = harness.strip_truth(c)
        q = cap_model.quantiles(features.case_vector(s))
        out.append(value_policy.p_below(cap_model.taus, q, float(s['request']['amount'])))
    return np.array(out)


def curve(y, p, bins=10):
    order = np.argsort(p)
    pts = []
    for idx in np.array_split(order, bins):
        if len(idx):
            pts.append((float(p[idx].mean()), float(y[idx].mean())))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-train', type=int, default=3000, help='borrowers per (family, scale) world')
    ap.add_argument('--n-test', type=int, default=3000)
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'report', 'validation'))
    a = ap.parse_args()

    results = {'lofo': {}, 'lofo_shifted': {}, 'in_family': {}, 'calibration': {}, 'curves': {}}
    names = list(make_models()) + ['capacity_model(shipped)']

    for fi, held in enumerate(world.FAMILIES):
        train_f = [f for f in world.FAMILIES if f != held]
        Xtr, ytr = xy(pool(train_f, SCALES, a.n_train, TRAIN_SEED))
        Xca, yca = xy(pool(train_f, SCALES, a.n_train // 2, CAL_SEED))
        test = world.generate_population(a.n_test, held, 1.0, TEST_SEED + fi)
        shifted = (world.generate_population(a.n_test, held, 0.7, TEST_SEED + 10 + fi)
                   + world.generate_population(a.n_test, held, 1.3, TEST_SEED + 20 + fi))
        Xte, yte = xy(test)
        Xsh, ysh = xy(shifted)
        cap = CapacityModel.load(os.path.join(ROOT, 'report', 'validation', 'lofo', 'held_%s.json' % held))
        results['lofo'][held], results['lofo_shifted'][held] = {}, {}
        results['calibration'][held], results['curves'][held] = {}, {}
        for name, model in make_models().items():
            model.fit(Xtr, ytr)
            p_te, p_sh, p_ca = (model.predict_proba(X)[:, 1] for X in (Xte, Xsh, Xca))
            results['lofo'][held][name] = metrics(yte, p_te)
            results['lofo_shifted'][held][name] = metrics(ysh, p_sh)
            results['curves'][held][name] = curve(yte, p_te)
            cal = {}
            for cname, fit in (('uncalibrated', None), ('platt', platt), ('isotonic', isotonic)):
                f = (lambda p: p) if fit is None else fit(p_ca, yca)
                cal[cname] = {'brier': brier_score_loss(yte, np.clip(f(p_te), 0, 1)),
                              'ece': ece(yte, np.clip(f(p_te), 0, 1)),
                              'brier_shifted': brier_score_loss(ysh, np.clip(f(p_sh), 0, 1))}
            results['calibration'][held][name] = cal
        p_te, p_sh = capacity_pd(cap, test), capacity_pd(cap, shifted)
        results['lofo'][held]['capacity_model(shipped)'] = metrics(yte, p_te)
        results['lofo_shifted'][held]['capacity_model(shipped)'] = metrics(ysh, p_sh)
        results['curves'][held]['capacity_model(shipped)'] = curve(yte, p_te)
        print('held out %-16s done' % held, flush=True)

    # in-family reference: trained on all families, tested on fresh data from the same families
    Xtr, ytr = xy(pool(world.FAMILIES, SCALES, a.n_train, TRAIN_SEED))
    Xte, yte = xy(pool(world.FAMILIES, (1.0,), a.n_test, TEST_SEED + 100))
    final = {}
    for name, model in make_models().items():
        model.fit(Xtr, ytr)
        final[name] = model
        results['in_family'][name] = metrics(yte, model.predict_proba(Xte)[:, 1])
    lr = final['logistic_regression']
    coefs = lr[-1].coef_[0] / lr[0].scale_
    results['logreg_coefficients_per_unit'] = {n: round(float(c), 4) for n, c in zip(FEATURE_NAMES, coefs)}

    avg = lambda key, sect: float(np.mean([results[sect][h][key_model][key] for h in world.FAMILIES]))
    summary = {}
    for key_model in names:
        summary[key_model] = {k: float(np.mean([results['lofo'][h][key_model][k] for h in world.FAMILIES]))
                              for k in ('auc', 'pr_auc', 'brier', 'ece', 'approval_rate', 'default_rate_if_approved', 'safe_recall')}
        summary[key_model]['brier_shifted'] = float(np.mean([results['lofo_shifted'][h][key_model]['brier']
                                                             for h in world.FAMILIES]))
        summary[key_model]['auc_shifted'] = float(np.mean([results['lofo_shifted'][h][key_model]['auc']
                                                           for h in world.FAMILIES]))
    results['summary_lofo'] = summary

    # ---- text report
    L = ['# Risk model comparison (synthetic data)', '',
         'Target: default if offered the full request (repays_up_to < request). Break-even default chance for an offer: '
         '%.1f%%. Held-out = a truth family the model never saw. Higher AUC / PR-AUC is better; lower Brier / ECE is '
         'better.' % (100 * BREAK_EVEN_PD), '',
         '## Average over the three held-out families (scale 1.0)', '',
         '| model | AUC | PR-AUC | Brier | ECE | AUC under scale shift | Brier under scale shift | approval rate at 9.1% | default rate among approved | safe recall |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for n in names:
        s = summary[n]
        L.append('| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |' % (
            n, s['auc'], s['pr_auc'], s['brier'], s['ece'], s['auc_shifted'], s['brier_shifted'], s['approval_rate'],
            s['default_rate_if_approved'], s['safe_recall']))
    L += ['', '## Each held-out family (scale 1.0)', '', '| held out | model | AUC | PR-AUC | Brier | ECE |', '|---|---|---|---|---|---|']
    for h in world.FAMILIES:
        for n in names:
            m = results['lofo'][h][n]
            L.append('| %s | %s | %.3f | %.3f | %.3f | %.3f |' % (h, n, m['auc'], m['pr_auc'], m['brier'], m['ece']))
    L += ['', '## In-family reference (optimistic: same truth families as training)', '',
          '| model | AUC | PR-AUC | Brier | ECE |', '|---|---|---|---|---|']
    for n, m in results['in_family'].items():
        L.append('| %s | %.3f | %.3f | %.3f | %.3f |' % (n, m['auc'], m['pr_auc'], m['brier'], m['ece']))
    L += ['', '## Calibration on held-out families (Brier score; lower is better)', '',
          'Calibrators are fitted on a separate pool from the training families, so they cannot see the held-out family.',
          '', '| held out | model | uncalibrated | Platt | isotonic | uncalibrated, scale-shifted | isotonic, scale-shifted |',
          '|---|---|---|---|---|---|---|']
    for h in world.FAMILIES:
        for n in make_models():
            c = results['calibration'][h][n]
            L.append('| %s | %s | %.4f | %.4f | %.4f | %.4f | %.4f |' % (
                h, n, c['uncalibrated']['brier'], c['platt']['brier'], c['isotonic']['brier'],
                c['uncalibrated']['brier_shifted'], c['isotonic']['brier_shifted']))
    L += ['', '## Confusion matrix at threshold 0.5 (held-out family, scale 1.0; positive = default)', '',
          '| held out | model | TN | FP | FN | TP |', '|---|---|---|---|---|---|']
    for h in world.FAMILIES:
        for n in names:
            c = results['lofo'][h][n]['confusion_at_0.5']
            L.append('| %s | %s | %d | %d | %d | %d |' % (h, n, c['tn'], c['fp'], c['fn'], c['tp']))
    L += ['', '## Logistic regression coefficients (per unit of each feature, in-family fit)', '',
          '`%s`' % json.dumps(results['logreg_coefficients_per_unit']), '']
    md = '\n'.join(L) + '\n'

    # ---- calibration plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
    for ax, h in zip(axes, world.FAMILIES):
        ax.plot([0, 1], [0, 1], color='grey', lw=1, ls='--', label='perfect')
        for n in names:
            pts = results['curves'][h][n]
            ax.plot([p for p, _ in pts], [o for _, o in pts], marker='o', ms=3, lw=1.4, label=n)
        ax.set_title('held out: %s' % h)
        ax.set_xlabel('predicted default chance')
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('observed default rate')
    axes[0].legend(fontsize=8, loc='upper left')
    fig.suptitle('Calibration on a truth family the model never saw (scale 1.0, ten equal-size bins)')
    fig.tight_layout()
    os.makedirs(a.out_dir, exist_ok=True)
    fig.savefig(os.path.join(a.out_dir, 'calibration_curves.png'), dpi=140)
    with open(os.path.join(a.out_dir, 'risk_model_comparison.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(md)
    with open(os.path.join(a.out_dir, 'risk_model_comparison.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(results, f, indent=1, sort_keys=True)
        f.write('\n')
    print(md)


if __name__ == '__main__':
    main()
