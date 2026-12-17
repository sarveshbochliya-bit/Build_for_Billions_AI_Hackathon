"""Reference policies used to sanity-check the harness. None of these is our Phase 5 policy.

A policy is a function: case (without truth) -> (offer_amount, offer_tenure_months).
"""
from sim.scoring import ladder_offer


def ladder(case):
    """Policy A: the official fixed step-up ladder."""
    return ladder_offer(case), case['request']['tenure_months']


def decline_all(case):
    return 0, case['request']['tenure_months']


def full_request(case):
    """Naive: always give what was asked."""
    return case['request']['amount'], case['request']['tenure_months']


def toy_guard(case):
    """Toy heuristic for harness sanity only: ladder, but decline if there is an active or written-off loan."""
    if any(l['status'] in ('active', 'written_off') for l in case['history']):
        return 0, case['request']['tenure_months']
    return ladder_offer(case), case['request']['tenure_months']
