"""Synthetic borrower world for PS-03 (offline use only; run.py must never import this module).

A case has two halves:
  * what the policy may see:   profile, history, request
  * what only the evaluator sees ("truth"):  repays_up_to, accepts_from

Truth is generated from three DIFFERENT families of assumptions so that a policy is judged by how well it holds up
under all of them, not by how well it reverse-engineers one invented formula:

  income_capacity : repayable amount driven mainly by declared income (history matters through reliability only)
  history_trust   : repayable amount driven mainly by the size of the last closed loan and repayment record
  mixed_noisy     : a blend of both, with heavy noise and occasional unpredictable "life shocks"

All rules are deliberately simple, are anchored only loosely on the four usable kit samples (n = 4, so they are
sanity anchors, not evidence), and every random draw comes from a seeded random.Random, so output is reproducible.
"""
import datetime as dt
import math
import random

AS_OF = dt.date(2026, 10, 15)          # internal "today" used to lay out loan dates; NOT part of the PS-03 schema

AGE_BANDS = ['18-24', '25-34', '35-44', '45-54', '55+']
AGE_WEIGHTS = [0.20, 0.35, 0.22, 0.15, 0.08]
TIER_WEIGHTS = [0.15, 0.25, 0.35, 0.25]                 # city_tier 1..4
TIER_INCOME = {1: 24000, 2: 19000, 3: 15000, 4: 12000}  # median monthly income by tier (rupees)

ARCHETYPES = ['excellent', 'moderate_delays', 'multi_success', 'active_loan',
              'written_off', 'low_income', 'high_request', 'small_increase']
# Mix used when we simulate a large population (the 100 submitted cases use equal quotas instead).
POP_WEIGHTS = {'excellent': 0.25, 'moderate_delays': 0.12, 'multi_success': 0.18, 'active_loan': 0.06,
               'written_off': 0.03, 'low_income': 0.10, 'high_request': 0.10, 'small_increase': 0.16}
FAMILIES = ('income_capacity', 'history_trust', 'mixed_noisy')


# ----------------------------------------------------------------------------------------------- small helpers
def _round500(x):
    return int(round(x / 500.0)) * 500


def _floor500(x):
    return int(math.floor(x / 500.0)) * 500


def _ceil500(x):
    return int(math.ceil(x / 500.0)) * 500


def _lognormal(rng, sd):
    return math.exp(rng.gauss(0.0, sd))


def _wchoice(rng, items, weights):
    """Weighted choice using one uniform draw (stable across Python versions)."""
    u = rng.random() * sum(weights)
    acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if u < acc:
            return it
    return items[-1]


# ----------------------------------------------------------------------- observable features used by the truth
def closed_loans(history):
    return sorted([l for l in history if l['status'] == 'closed'], key=lambda l: l['disbursed_on'])


def late_score(history):
    """Reliability in [0, 1] from closed loans only: 1 = never late; ~0.22 = 18 days late; ~0.05 = 36 days."""
    closed = closed_loans(history)
    last = math.exp(-closed[-1]['max_days_late'] / 12.0)
    mean = sum(math.exp(-l['max_days_late'] / 12.0) for l in closed) / len(closed)
    return 0.6 * last + 0.4 * mean


# --------------------------------------------------------------------------------------------- history builder
def _lateness(rng, archetype, idx, n_closed, bad_idx):
    if archetype == 'excellent':
        return 0
    if archetype == 'moderate_delays':
        return rng.randint(5, 25) if idx == bad_idx else rng.randint(0, 10)
    if archetype == 'multi_success':
        return rng.randint(0, 3)
    if archetype == 'active_loan':
        return rng.randint(0, 8)
    if archetype == 'written_off':
        return rng.randint(0, 30)
    if archetype == 'low_income':
        return rng.randint(0, 12)
    if archetype == 'high_request':
        return rng.randint(0, 6)
    return rng.randint(0, 2)                       # small_increase


_N_CLOSED = {'excellent': (1, 3), 'moderate_delays': (1, 3), 'multi_success': (3, 4), 'active_loan': (1, 2),
             'written_off': (1, 2), 'low_income': (1, 2), 'high_request': (1, 2), 'small_increase': (1, 3)}


def _build_history(rng, archetype, income):
    """Closed loans in time order, optionally followed by one active or written-off loan. Dates are built backwards
    from AS_OF so that loans never overlap and nothing closes in the future."""
    n = rng.randint(*_N_CLOSED[archetype])
    bad_idx = rng.randrange(n)
    lates = [_lateness(rng, archetype, i, n, bad_idx) for i in range(n)]

    cap = max(1000, _floor500(0.45 * income))          # loans stay in proportion to what the person earns
    amounts = [min(rng.randint(4, 20) * 500, max(1000, _floor500(0.3 * income)))]   # first loan: up to Rs 10,000
    for i in range(1, n):
        factor = rng.uniform(1.0, 2.2) if lates[i - 1] <= 7 else rng.uniform(0.8, 1.3)
        amounts.append(min(40000, cap, max(1000, _round500(amounts[-1] * factor))))
    tenures = [rng.choice([1, 2, 3, 3, 4, 6])] + [rng.choice([3, 4, 6, 6, 9]) for _ in range(n - 1)]

    extra = None
    if archetype == 'active_loan':
        t_x = rng.choice([3, 4, 6])
        d_x = AS_OF - dt.timedelta(days=rng.randint(5, t_x * 30 - 7))     # still running today
        extra = {'amount': max(1000, _round500(amounts[-1] * rng.uniform(1.0, 2.0))), 'tenure_months': t_x,
                 'disbursed_on': d_x.isoformat(), 'closed_on': None, 'max_days_late': rng.randint(0, 10),
                 'status': 'active'}
        last_close = d_x - dt.timedelta(days=rng.randint(5, 60))
    elif archetype == 'written_off':
        t_x = rng.choice([3, 4, 6])
        d_x = AS_OF - dt.timedelta(days=rng.randint(150, 450))
        extra = {'amount': max(1000, _round500(amounts[-1] * rng.uniform(1.0, 1.8))), 'tenure_months': t_x,
                 'disbursed_on': d_x.isoformat(), 'closed_on': None, 'max_days_late': rng.randint(60, 150),
                 'status': 'written_off'}
        last_close = d_x - dt.timedelta(days=rng.randint(5, 60))
    else:
        last_close = AS_OF - dt.timedelta(days=rng.randint(5, 240))

    loans = [None] * n
    close = last_close
    for i in range(n - 1, -1, -1):
        dur = max(7, tenures[i] * 30 + lates[i] + rng.randint(-5, 5))
        disb = close - dt.timedelta(days=dur)
        loans[i] = {'amount': amounts[i], 'tenure_months': tenures[i], 'disbursed_on': disb.isoformat(),
                    'closed_on': close.isoformat(), 'max_days_late': lates[i], 'status': 'closed'}
        close = disb - dt.timedelta(days=rng.randint(10, 90))
    if extra:
        loans.append(extra)
    return loans


# ------------------------------------------------------------------------------------------ profile and request
def _draw_income(rng, low_income, income_mult=1.0):
    """Tier and monthly income (rupees), drawn first because loan sizes are kept in proportion to income."""
    tier = _wchoice(rng, [1, 2, 3, 4], TIER_WEIGHTS)
    if low_income:
        income = rng.randint(6, 11) * 1000
    else:
        income = TIER_INCOME[tier] * _lognormal(rng, 0.45)
        income = int(min(120000, max(5000, round(income / 1000.0) * 1000)))
    if income_mult != 1.0:                    # used by the fairness audit to build a coherent group income gap
        income = max(1000, int(round(income * income_mult / 1000.0)) * 1000)
    return tier, int(income)


def _build_profile(rng, history, tier, income):
    first = min(dt.date.fromisoformat(l['disbursed_on']) for l in history)
    months = (AS_OF - first).days // 30 + rng.randint(0, 6)
    return {'age_band': _wchoice(rng, AGE_BANDS, AGE_WEIGHTS), 'city_tier': tier,
            'months_on_app': int(months), 'declared_income': income}


def _build_request(rng, archetype, income, last_amount):
    """Requests are kept within a plausible range of income (about 0.3x to 1.4x monthly income; up to 2x for the
    deliberately aggressive 'high_request' type), as in the kit samples."""
    if archetype == 'small_increase':
        amount = _round500(last_amount * rng.uniform(1.0, 1.5))
        tenure = rng.choice([2, 3, 3, 4])
    else:
        if archetype == 'high_request':
            mult, hi = rng.uniform(3.5, 7.0), 2.0 * income
        elif archetype == 'low_income':
            mult, hi = max(1.5, income * rng.uniform(0.7, 2.0) / last_amount), 2.0 * income
        else:
            mult, hi = rng.uniform(1.5, 4.0), 1.4 * income
        amount = _round500(min(max(last_amount * mult, 0.3 * income), hi))
        tenure = rng.choice([3, 4, 6, 6, 9, 12])
    amount = int(min(100000, max(500, amount)))
    return {'amount': amount, 'tenure_months': tenure}


# ------------------------------------------------------------------------------------------------------ truth
def _capacity_baselines(profile, history, request):
    """Noise-free capacity under the two basic stories (rupees)."""
    ls = late_score(history)
    last_amount = closed_loans(history)[-1]['amount']
    n_ok = sum(1 for l in closed_loans(history) if l['max_days_late'] <= 5)
    income = profile['declared_income']
    r_income = income * (0.20 + 0.55 * ls) * (request['tenure_months'] / 6.0) ** 0.15
    r_trust = min(1.5 * income, last_amount * (1.1 + 1.4 * ls + 0.12 * min(max(n_ok - 1, 0), 3)))
    return r_income, r_trust


def _repays_up_to(rng, profile, history, request, family, scale):
    r_income, r_trust = _capacity_baselines(profile, history, request)
    if family == 'income_capacity':
        r = r_income * _lognormal(rng, 0.25)
    elif family == 'history_trust':
        r = r_trust * _lognormal(rng, 0.25)
    elif family == 'mixed_noisy':
        r = math.sqrt(r_income * r_trust) * _lognormal(rng, 0.35)
        if rng.random() < 0.10:                       # unpredictable life shock
            r *= rng.uniform(0.2, 0.6)
    else:
        raise ValueError('unknown family %r' % family)

    statuses = {l['status'] for l in history}
    if 'active' in statuses:                          # kit sample S03-004: an active loan means 0
        if rng.random() < (0.80 if family == 'mixed_noisy' else 0.90):
            r = 0.0
        else:
            r *= 0.5
    if 'written_off' in statuses:
        if rng.random() < 0.60:
            r = 0.0
        else:
            r *= 0.3
    return max(0, _floor500(r * scale))


def _accepts_from(rng, archetype, request, last_amount, accept_scale=1.0):
    ratio = request['amount'] / float(last_amount)
    if ratio <= 1.5:                                  # asked for little: wants nearly all of it (sample S03-005)
        phi = rng.uniform(0.75, 1.0)
    elif archetype == 'high_request' or ratio >= 3.5:
        phi = 0.1 + 0.9 * rng.betavariate(1.8, 3.0)
    else:
        phi = 0.1 + 0.9 * rng.betavariate(2.0, 2.2)
    phi = min(1.0, max(0.05, phi * accept_scale))     # accept_scale > 1: borrowers demand more of what they asked for
    return int(min(request['amount'], max(500, _ceil500(phi * request['amount']))))


# ------------------------------------------------------------------------------------------------ public API
def generate_case(rng, archetype, family, scale=1.0, accept_scale=1.0, income_mult=1.0):
    """One synthetic borrower. Returns (case, meta); case follows the official schema (with truth), meta holds
    the archetype/family labels, which are never written into the submission file."""
    tier, income = _draw_income(rng, archetype == 'low_income', income_mult)
    history = _build_history(rng, archetype, income)
    profile = _build_profile(rng, history, tier, income)
    last_amount = closed_loans(history)[-1]['amount']
    request = _build_request(rng, archetype, profile['declared_income'], last_amount)
    truth = {'repays_up_to': _repays_up_to(rng, profile, history, request, family, scale),
             'accepts_from': _accepts_from(rng, archetype, request, last_amount, accept_scale)}
    case = {'case_id': 'X', 'profile': profile, 'history': history, 'request': request, 'truth': truth}
    return case, {'archetype': archetype, 'family': family, 'scale': scale, 'accept_scale': accept_scale}


def generate_population(n, family, scale=1.0, seed=0, weights=None, accept_scale=1.0):
    """n borrowers drawn with the population archetype mix, for policy evaluation at scale."""
    weights = weights or POP_WEIGHTS
    rng = random.Random(seed)
    names = list(ARCHETYPES)
    w = [weights[a] for a in names]
    cases = []
    for i in range(n):
        case, _ = generate_case(rng, _wchoice(rng, names, w), family, scale, accept_scale)
        case['case_id'] = 'POP-%05d' % (i + 1)
        cases.append(case)
    return cases
