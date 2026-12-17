#!/usr/bin/env python3
"""PS-03 The Second Loan: decide an offer (amount + tenure) and explain it in English and Hindi.

    python run.py --input borrowers.jsonl --output offers.csv

Standard library only, CPU only, no network, deterministic (no random numbers; rows follow the input order).
The policy is chosen by POLICY below and never reads a `truth` block even if one is present.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from engine import explain, features, policies, value_policy  # noqa: E402
from engine.capacity_model import CapacityModel  # noqa: E402

POLICY = 'value'            # 'value' (Policy C), 'risk' (Policy B) or 'ladder' (Policy A)
MODEL_PATH = os.path.join(HERE, 'models', 'capacity.json')
HEADER = ['case_id', 'offer_amount', 'offer_tenure_months', 'reason_en', 'reason_hi']


def read_cases(path):
    cases = []
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                sys.stderr.write('run.py: line %d is not valid JSON, skipped\n' % n)
                continue
            if isinstance(obj, dict) and 'case_id' in obj:
                obj.pop('truth', None)                       # never let truth reach a policy, even if it is present
                cases.append(obj)
    return cases


def usable(case):
    """True if the features can be computed; anything else gets a safe decline instead of crashing the whole run."""
    try:
        features.vector(features.summarize(case))
        return True
    except Exception:
        return False


def generic_decline(case):
    req_t = 1
    try:
        req_t = max(1, int(case['request']['tenure_months']))
    except Exception:
        pass
    return policies.Decision(0, req_t, 'DECLINE_GENERIC', {})


def decide_all(cases):
    ok = [c for c in cases if usable(c)]
    model = None
    if POLICY in ('value', 'risk'):
        try:
            model = CapacityModel.load(MODEL_PATH)
        except Exception as e:                               # missing/corrupt model: fall back to the ladder
            sys.stderr.write('run.py: cannot load %s (%s); using the ladder\n' % (MODEL_PATH, e))
    if model is not None and POLICY == 'value':
        decided = dict(zip([c['case_id'] for c in ok], value_policy.decide_batch(model, ok)))
    elif model is not None:
        pol = policies.make_risk_based(model, model.meta.get('selected_tau', 0.05))
        decided = {c['case_id']: pol(c) for c in ok}
    else:
        decided = {c['case_id']: policies.ladder(c) for c in ok}
    return [decided.get(c['case_id']) if usable(c) else generic_decline(c) for c in cases]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    cases = read_cases(a.input)
    decisions = decide_all(cases)
    with open(a.output, 'w', newline='', encoding='utf-8') as out:
        w = csv.writer(out)
        w.writerow(HEADER)
        for c, d in zip(cases, decisions):
            en, hi = explain.explain(d)
            w.writerow([c['case_id'], int(d.offer) if float(d.offer).is_integer() else d.offer, int(d.tenure), en, hi])


if __name__ == '__main__':
    main()
