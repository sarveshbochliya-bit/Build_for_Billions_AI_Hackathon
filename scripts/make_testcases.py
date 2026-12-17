#!/usr/bin/env python3
"""Generate the 100 PS-03 test cases (testcases/borrowers.jsonl).

    python scripts/make_testcases.py --seed 20261217 --out testcases/borrowers.jsonl

8 borrower types x 12 cases = 96, plus 4 cases drawn from the population mix. Truth families rotate inside every
type, so each family explains about a third of the cases. Archetype/family labels are NOT written to the file.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import baseline_policies, harness, world  # noqa: E402
from sim.validate import body_key, case_errors  # noqa: E402


def build(seed, per_bucket=12, extras=4):
    rng = random.Random(seed)
    slots = []
    for arch in world.ARCHETYPES:
        for k in range(per_bucket):
            slots.append((arch, world.FAMILIES[k % 3]))
    pop_names = list(world.ARCHETYPES)
    pop_w = [world.POP_WEIGHTS[a] for a in pop_names]
    for k in range(extras):
        slots.append((world._wchoice(rng, pop_names, pop_w), world.FAMILIES[k % 3]))

    seen, cases, metas = set(), [], []
    for arch, fam in slots:
        for attempt in range(200):
            case, meta = world.generate_case(rng, arch, fam)
            if case_errors(case) or body_key(case) in seen:
                continue
            seen.add(body_key(case))
            cases.append(case)
            metas.append(meta)
            break
        else:
            raise RuntimeError('could not generate a valid distinct case for %s/%s' % (arch, fam))
    order = list(range(len(cases)))
    rng.shuffle(order)
    out = []
    for new_id, i in enumerate(order, 1):
        c = dict(cases[i])
        c['case_id'] = 'PS3-%03d' % new_id
        out.append((c, metas[i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261217)
    ap.add_argument('--out', default='testcases/borrowers.jsonl')
    a = ap.parse_args()
    built = build(a.seed)
    cases = [c for c, _ in built]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    print('wrote %d cases to %s' % (len(cases), a.out))
    print('archetypes:', dict(Counter(m['archetype'] for _, m in built)))
    print('families  :', dict(Counter(m['family'] for _, m in built)))
    n = len(cases)
    zero = sum(c['truth']['repays_up_to'] == 0 for c in cases)
    gettable = sum(c['truth']['repays_up_to'] >= c['truth']['accepts_from'] for c in cases)
    above = sum(c['truth']['repays_up_to'] > c['request']['amount'] for c in cases)
    print('repays_up_to = 0: %d | gettable (repays >= accepts): %d | repays > request: %d (of %d)'
          % (zero, gettable, above, n))
    m = harness.evaluate(baseline_policies.ladder, cases, n_boot=0)
    print('ladder profit %.0f | oracle profit %.0f | capped oracle %.0f'
          % (m['profit'], m['profit_oracle'], m['profit_oracle_capped']))


if __name__ == '__main__':
    main()
