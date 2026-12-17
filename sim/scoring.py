"""The official PS-03 payoff rule, copied from bfb_checker.py (kit v0.9).

tests/test_sim.py compares these functions with the checker's own, so they cannot silently drift apart.
"""


def outcome(offer, truth):
    """Money earned on one case.

    0 if declined or below accepts_from (borrower leaves); +5% of offer if repaid; -50% of offer if not repaid.
    """
    if offer <= 0 or offer < truth['accepts_from']:
        return 0.0
    if offer <= truth['repays_up_to']:
        return 0.05 * offer
    return -0.50 * offer


def last_closed_amount(case):
    closed = [l for l in case['history'] if l['status'] == 'closed']
    return max(closed, key=lambda l: l['disbursed_on'])['amount']


def ladder_offer(case):
    """Fixed step-up ladder: the smaller of the request and twice the last closed loan."""
    return min(case['request']['amount'], 2 * last_closed_amount(case))


def oracle_offer(case):
    """Perfect-knowledge offer, exactly as the checker defines it (NOT capped at the request)."""
    tr = case['truth']
    return tr['repays_up_to'] if tr['repays_up_to'] >= tr['accepts_from'] else 0


def oracle_offer_capped(case):
    """Perfect-knowledge offer if offers may never exceed the request (our working assumption)."""
    tr = case['truth']
    best = min(tr['repays_up_to'], case['request']['amount'])
    return best if best >= tr['accepts_from'] else 0


def score_from_sums(p_you, p_ladder, p_best):
    """100 x clamp((P_you - P_ladder) / (P_best - P_ladder), 0, 1), with the checker's edge-case rule."""
    if p_best - p_ladder <= 0:
        return 100.0 if p_you >= p_ladder else 0.0
    return 100 * min(1.0, max(0.0, (p_you - p_ladder) / (p_best - p_ladder)))
