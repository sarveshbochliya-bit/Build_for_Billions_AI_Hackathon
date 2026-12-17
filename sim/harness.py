"""Evaluation harness: run any policy on cases with hidden truth and report the official score plus portfolio metrics.

The policy only ever receives a COPY of the case with the truth block removed (strip_truth), exactly as the
organisers do before calling run.py. The truth is used here, by the evaluator, to score the policy's offer.

Run the demo grid with:  python -m sim.harness   (from the repo root)

Metric definitions (all over the cases evaluated):
  profit            sum of the official payoff (+5% repaid, -50% not repaid, 0 otherwise)
  score             official PS-03 score (oracle = checker's, which may offer MORE than the request)
  score_capped      same, but the perfect-knowledge benchmark is capped at the request (our working assumption)
  accept_rate       share of ALL cases where the borrower took the offer (offer >= accepts_from)
  repay_rate        share of ACCEPTED offers that were repaid in full (offer <= repays_up_to)
  default_rate      1 - repay_rate
  amount_lent       sum of accepted offers
  loss_rate         0.5 x (accepted offers that were not repaid) / amount_lent  -- compare with the 4% constraint
  decline_rate      share of cases where we offered 0
  leave_rate        share of cases where we offered something below accepts_from (borrower walked away)
  offer_ratio       mean offer / request over cases where we offered something
"""
import argparse
import copy
import math
import random

from sim import baseline_policies as bp
from sim import scoring
from sim import world


def strip_truth(case):
    """Deep copy without the truth block: the only form in which a policy may see a case."""
    return {k: copy.deepcopy(v) for k, v in case.items() if k != 'truth'}


def _check_decision(case, decision):
    offer, tenure = decision[0], decision[1]
    if not isinstance(offer, (int, float)) or isinstance(offer, bool) or not math.isfinite(offer) or offer < 0:
        raise ValueError('%s: offer_amount must be a finite number >= 0, got %r' % (case['case_id'], offer))
    if offer > 0 and (not isinstance(tenure, (int, float)) or tenure < 1):
        raise ValueError('%s: tenure must be >= 1 when there is an offer' % case['case_id'])
    return float(offer), tenure


def evaluate(policy, cases, n_boot=300, seed=0):
    """Score a policy on a list of cases (with truth). Returns a dict of metrics."""
    n = len(cases)
    pay, lad, orc, orc_cap = [], [], [], []
    offers, accepted, repaid, left, declined, over_request = [], 0, 0, 0, 0, 0
    lent = lost = ratio_sum = 0.0
    offered_n = 0
    for c in cases:
        offer, _ = _check_decision(c, policy(strip_truth(c)))
        tr = c['truth']
        pay.append(scoring.outcome(offer, tr))
        lad.append(scoring.outcome(scoring.ladder_offer(c), tr))
        orc.append(scoring.outcome(scoring.oracle_offer(c), tr))
        orc_cap.append(scoring.outcome(scoring.oracle_offer_capped(c), tr))
        offers.append(offer)
        if offer > c['request']['amount']:
            over_request += 1
        if offer <= 0:
            declined += 1
            continue
        offered_n += 1
        ratio_sum += offer / c['request']['amount']
        if offer < tr['accepts_from']:
            left += 1
            continue
        accepted += 1
        lent += offer
        if offer <= tr['repays_up_to']:
            repaid += 1
        else:
            lost += 0.5 * offer

    def scores(idx):
        py = sum(pay[i] for i in idx)
        pl = sum(lad[i] for i in idx)
        return (scoring.score_from_sums(py, pl, sum(orc[i] for i in idx)),
                scoring.score_from_sums(py, pl, sum(orc_cap[i] for i in idx)))

    full = list(range(n))
    score, score_capped = scores(full)
    rng = random.Random(seed)
    boots = sorted(scores([rng.randrange(n) for _ in range(n)])[0] for _ in range(n_boot)) if n_boot else []
    lo, hi = (boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]) if boots else (None, None)
    return {
        'n': n, 'profit': sum(pay), 'profit_ladder': sum(lad), 'profit_oracle': sum(orc),
        'profit_oracle_capped': sum(orc_cap), 'score': score, 'score_ci95': (lo, hi), 'score_capped': score_capped,
        'accept_rate': accepted / n, 'repay_rate': (repaid / accepted) if accepted else float('nan'),
        'default_rate': (1 - repaid / accepted) if accepted else float('nan'),
        'amount_lent': lent, 'loss_rate': (lost / lent) if lent else 0.0,
        'decline_rate': declined / n, 'leave_rate': left / n,
        'offer_ratio': (ratio_sum / offered_n) if offered_n else float('nan'),
        'offers_above_request': over_request,
    }


def fmt(m):
    ci = m['score_ci95']
    ci_txt = '' if ci[0] is None else ' [%.0f-%.0f]' % ci
    return ('score %5.1f%s | capped %5.1f | profit/case %7.1f | accept %.2f | default %.3f | loss_rate %.3f | '
            'decline %.2f | leave %.2f' % (m['score'], ci_txt, m['score_capped'], m['profit'] / m['n'],
                                           m['accept_rate'], m['default_rate'], m['loss_rate'],
                                           m['decline_rate'], m['leave_rate']))


POLICIES = {'ladder': bp.ladder, 'decline_all': bp.decline_all, 'full_request': bp.full_request,
            'toy_guard': bp.toy_guard}


def scenario_grid(policies, n=2000, seed=1, scales=(0.7, 1.0, 1.3)):
    """Evaluate policies on every (truth family x optimism scale) world. scale multiplies repays_up_to."""
    results = {}
    for fam in world.FAMILIES:
        for sc in scales:
            cases = world.generate_population(n, fam, sc, seed)
            for name, pol in policies.items():
                results[(fam, sc, name)] = evaluate(pol, cases, n_boot=0)
    return results


def main():
    ap = argparse.ArgumentParser(description='Run reference policies over the simulated worlds.')
    ap.add_argument('--n', type=int, default=2000, help='borrowers per world')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    res = scenario_grid(POLICIES, a.n, a.seed)
    for fam in world.FAMILIES:
        for sc in (0.7, 1.0, 1.3):
            print('\n== family=%s  scale=%.1f  (n=%d)' % (fam, sc, a.n))
            for name in POLICIES:
                print('  %-12s %s' % (name, fmt(res[(fam, sc, name)])))


if __name__ == '__main__':
    main()
