"""Loan decision policies. A policy maps a case (WITHOUT truth) to a Decision.

Decision.code is a short reason code; Decision.facts carries the numbers behind it. The explanation module
(Phase 8) turns code + facts into English and Hindi, so the text always matches the real decision.
"""
import math
from collections import namedtuple

from engine import features

Decision = namedtuple('Decision', ['offer', 'tenure', 'code', 'facts'])


def _floor500(x):
    return int(math.floor(x / 500.0)) * 500


def ladder(case):
    """Policy A: the official fixed step-up ladder, min(request, 2 x last closed loan)."""
    f = features.summarize(case)
    req = case['request']['amount']
    offer = min(req, 2 * f['last_amount'])
    code = 'LADDER_FULL' if offer >= req else 'LADDER_REDUCED'
    return Decision(offer, case['request']['tenure_months'], code, {'last_amount': f['last_amount']})


def make_risk_based(model, tau=0.07, min_offer=1000, emi_share=0.40, max_tenure=12):
    """Policy B: offer a LOW quantile of what the model thinks the borrower can repay (capped at the request).

    Why a low quantile: an overshoot costs 50% of the offer, a correct offer earns only 5%, so the payoff-maximising
    offer sits near the bottom of the borrower's plausible repayment range, not at its middle.
    """
    def risk_based(case):
        f = features.summarize(case)
        x = features.vector(f)
        cap = model.at(x, tau)
        req = case['request']['amount']
        req_tenure = case['request']['tenure_months']

        if cap >= req:
            offer = req                                   # keep the exact requested amount, whatever its rounding
        else:
            offer = _floor500(cap)
        if offer < min_offer:
            offer = 0

        facts = {'capacity': cap, 'tau': tau, 'request': req, 'last_late': f['last_late'], 'max_late': f['max_late'],
                 'has_active': f['has_active'], 'has_written_off': f['has_written_off'], 'income': f['income']}
        if offer == 0:
            code = ('DECLINE_ACTIVE' if f['has_active'] else 'DECLINE_WRITTEN_OFF' if f['has_written_off']
                    else 'DECLINE_LOW_CAPACITY')
            return Decision(0, req_tenure, code, facts)

        tenure = req_tenure                               # lengthen only if the monthly instalment looks too heavy
        if f['income'] > 0 and offer / float(tenure) > emi_share * f['income']:
            tenure = min(max_tenure, max(tenure, int(math.ceil(offer / (emi_share * f['income'])))))
        code = 'FULL' if offer >= req else 'REDUCED'
        return Decision(offer, tenure, code, facts)
    return risk_based
