"""Turn one borrower case (profile + history + request) into numbers.

Only information that is available at decision time is used. `truth` is never touched. `age_band` is deliberately
NOT used (kept for the fairness audit only, pending organiser guidance).
"""
import math

FEATURE_NAMES = ['intercept', 'log_income', 'log_last_amount', 'log1p_last_late', 'log1p_mean_late',
                 'log1p_max_late', 'log_n_closed', 'ok_share', 'has_active', 'has_written_off', 'log_tenure']


def summarize(case):
    """Plain facts about the borrower (a dict). Also used later to write explanations."""
    hist = case.get('history') or []
    closed = sorted([l for l in hist if l.get('status') == 'closed'], key=lambda l: l['disbursed_on'])
    basis = closed or sorted(hist, key=lambda l: l['disbursed_on'])      # defensive: schema guarantees a closed loan
    last = basis[-1] if basis else {'amount': 0, 'max_days_late': 0}
    lates = [l['max_days_late'] for l in basis] or [0]
    req = case['request']
    return {
        'income': float(case['profile']['declared_income']),
        'last_amount': float(last['amount']),
        'last_late': int(last['max_days_late']),
        'mean_late': sum(lates) / float(len(lates)),
        'max_late': int(max(lates)),
        'n_closed': len(closed),
        'n_ok': sum(1 for l in basis if l['max_days_late'] <= 5),
        'has_active': any(l.get('status') == 'active' for l in hist),
        'has_written_off': any(l.get('status') == 'written_off' for l in hist),
        'request_amount': float(req['amount']),
        'request_tenure': int(req['tenure_months']),
    }


def vector(f):
    """Model input in FEATURE_NAMES order, from the dict returned by summarize()."""
    n = max(1, f['n_closed'])
    return [1.0,
            math.log(f['income'] + 1000.0),
            math.log(max(f['last_amount'], 1.0)),
            math.log1p(f['last_late']),
            math.log1p(f['mean_late']),
            math.log1p(f['max_late']),
            math.log(n),
            f['n_ok'] / float(n),
            1.0 if f['has_active'] else 0.0,
            1.0 if f['has_written_off'] else 0.0,
            math.log(max(1, f['request_tenure']))]


def case_vector(case):
    return vector(summarize(case))
