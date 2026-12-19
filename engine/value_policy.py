"""Policy C: pick, for each borrower, the offer with the best EXPECTED VALUE, then keep the whole batch inside a
portfolio loss limit.  Standard library only.

For an offer x on a request of size `req`:
    p_accept(x)  chance the borrower takes it                      (assumption: a prior on accepts_from / request)
    S(x)         chance they would repay it in full, P(repays_up_to >= x)   (from the capacity model's quantiles)
    expected profit  = p_accept * x * (0.05 * S - 0.50 * (1 - S))
    expected lent    = p_accept * x
    expected loss    = p_accept * x * 0.50 * (1 - S)
We choose the x (or 0 = decline) that maximises   profit - lam * loss.
lam >= 0 is a price on risk. It is raised just enough that  sum(expected loss) / sum(expected lent) <= TARGET_LOSS (2%) over the
batch being decided (the portfolio constraint). No truth is ever read.

Why this is a "value-based policy" and not a contextual bandit: a bandit LEARNS which action is best from logged
feedback (it must try actions and wait for repayment outcomes). We have no logged offers or outcomes, so there is
nothing to learn from; instead we optimise a model of the outcomes directly.
"""
import math
from bisect import bisect_right

from engine import features
from engine.policies import build_decision, floor500

PRIORS = {                       # (a, b) of a Beta distribution for accepts_from / request
    'kit': (1.7, 1.14),          # mean 0.60, sd 0.25: matched to the four usable kit samples (0.53, 0.30, 0.80, 0.50, 1.0)
    'easy': (1.1, 1.65),         # borrowers take small offers (mean 0.40)
    'picky': (1.86, 0.33),       # borrowers want almost all of what they asked for (mean 0.85)
}
TARGET_LOSS = 0.02    # portfolio expected-loss limit. Chosen over 4% after the Phase 6 noise tests (report/robustness/)
LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 50.0]
FRACTIONS = [round(0.25 + 0.05 * k, 2) for k in range(16)]          # 0.25 ... 1.00 of the request (includes 50/70/85/100%)


# ----------------------------------------------------------------------------------- acceptance prior (Beta CDF)
_BETA_CDF = {}


def _beta_table(a, b, n=2000):
    key = (a, b)
    if key not in _BETA_CDF:
        lg = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        step = 1.0 / n
        cdf, acc = [0.0], 0.0
        for i in range(n):
            x0, x1 = i * step, (i + 1) * step
            xm = 0.5 * (x0 + x1)
            f = lambda x: math.exp(lg + (a - 1) * math.log(max(x, 1e-12)) + (b - 1) * math.log(max(1 - x, 1e-12)))
            acc += step * (f(max(x0, 1e-9)) + 4 * f(xm) + f(min(x1, 1 - 1e-9))) / 6.0
            cdf.append(acc)
        tot = cdf[-1]
        _BETA_CDF[key] = [c / tot for c in cdf]
    return _BETA_CDF[key]


def p_accept(prior, fraction):
    """P(accepts_from / request <= fraction) under the Beta prior."""
    t = _beta_table(*prior)
    n = len(t) - 1
    u = min(1.0, max(0.0, fraction)) * n
    i = min(n - 1, int(u))
    return t[i] + (u - i) * (t[i + 1] - t[i])


# ------------------------------------------------------------------------------- repayment chance from quantiles
def p_below(taus, q, x):
    """P(capacity < x), a piecewise-linear CDF through the model's (quantile, tau) points. Ties at 0 give a mass at 0."""
    if x <= 0:
        return 0.0
    i = bisect_right(q, x) - 1                     # last quantile that is <= x
    if i < 0:                                      # below the lowest quantile (which is then > 0)
        return taus[0] * x / q[0]
    if i == len(q) - 1:                            # at or above the highest quantile: thin tail up to 0.999
        if q[-1] <= 0:
            return 1.0
        return min(0.999, taus[-1] + (1.0 - taus[-1]) * min(1.0, (x - q[-1]) / q[-1]))
    return taus[i] + (taus[i + 1] - taus[i]) * (x - q[i]) / (q[i + 1] - q[i])


# --------------------------------------------------------------------------------------------- the policy itself
def candidate_offers(req, min_offer=1000):
    out = set()
    for fr in FRACTIONS:
        x = req if fr >= 1.0 else floor500(fr * req)
        if x >= min_offer:
            out.add(x)
    return sorted(out)


def action_table(model, case, prior, min_offer=1000):
    """For one case: (features, capacity quantiles, [(offer, profit, lent, loss), ...])."""
    f = features.summarize(case)
    q = model.quantiles(features.vector(f))
    req = float(case['request']['amount'])
    rows = []
    for x in candidate_offers(req, min_offer):
        pa = p_accept(prior, x / req)
        s = 1.0 - p_below(model.taus, q, x)            # repays in full if capacity >= x
        lent = pa * x
        rows.append((x, lent * (0.05 * s - 0.50 * (1.0 - s)), lent, lent * 0.50 * (1.0 - s)))
    return f, q, rows


def _best(rows, lam):
    best, best_v = None, 0.0                           # declining is worth 0
    for r in rows:
        v = r[1] - lam * r[3]
        if v > best_v + 1e-9:
            best, best_v = r, v
    return best


def solve_lambda(tables, target=TARGET_LOSS):
    """Smallest lam on LAMBDA_GRID whose chosen offers keep expected loss / expected lent <= target for the batch."""
    for lam in LAMBDA_GRID:
        lent = loss = 0.0
        for _f, _q, rows in tables:
            b = _best(rows, lam)
            if b:
                lent += b[2]
                loss += b[3]
        if lent <= 0 or loss / lent <= target:
            return lam
    return LAMBDA_GRID[-1]


def decide_batch(model, cases, prior='kit', target_loss=TARGET_LOSS, min_offer=1000, lam=None):
    """Decisions for a whole batch (list aligned with `cases`). lam=None solves it from the TARGET_LOSS portfolio limit."""
    pr = PRIORS[prior] if isinstance(prior, str) else prior
    tables = [action_table(model, c, pr, min_offer) for c in cases]
    use = solve_lambda(tables, target_loss) if lam is None else lam
    decisions = []
    for c, (f, q, rows) in zip(cases, tables):
        b = _best(rows, use)
        offer = b[0] if b else 0
        extra = {'capacity': q[2], 'lambda': use}
        decisions.append(build_decision(c, f, offer, extra))
    return decisions


def batch_policy(model, cases, **kw):
    """Adapter for the per-case harness: decide the batch up front (from features only), then look cases up by id."""
    clean = [{k: v for k, v in c.items() if k != 'truth'} for c in cases]      # defence in depth: never pass truth on
    ds = {c['case_id']: d for c, d in zip(clean, decide_batch(model, clean, **kw))}
    return lambda case: ds[case['case_id']]
