"""Schema validation for PS-03 cases, mirroring bfb_checker.validate_ps03 (kit v0.9)."""
import datetime as dt
import json
import math
import re

AGE_BANDS = {'18-24', '25-34', '35-44', '45-54', '55+'}
LOAN_STATUS = {'closed', 'active', 'written_off'}
CASE_ID = re.compile(r'^[A-Za-z0-9_-]{1,40}$')


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _iso(s):
    try:
        return dt.date.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def case_errors(c, with_truth=True):
    """Return a list of problems with one case (empty list = valid)."""
    errs = []
    if not isinstance(c.get('case_id'), str) or not CASE_ID.match(c['case_id']):
        errs.append('bad case_id')
    p = c.get('profile')
    if (not isinstance(p, dict) or p.get('age_band') not in AGE_BANDS or p.get('city_tier') not in (1, 2, 3, 4)
            or not isinstance(p.get('months_on_app'), int) or p['months_on_app'] < 0
            or not _is_num(p.get('declared_income')) or p['declared_income'] < 0):
        errs.append('bad profile')
    h = c.get('history')
    closed = 0
    if not isinstance(h, list) or not h:
        errs.append('empty history')
        h = []
    for l in h:
        ok = (isinstance(l, dict) and _is_num(l.get('amount')) and l['amount'] > 0
              and isinstance(l.get('tenure_months'), int) and l['tenure_months'] >= 1
              and _iso(l.get('disbursed_on')) is not None and isinstance(l.get('max_days_late'), int)
              and l['max_days_late'] >= 0 and l.get('status') in LOAN_STATUS)
        if ok and l['status'] == 'closed' and _iso(l.get('closed_on')) is None:
            ok = False
        if ok and l['status'] != 'closed' and l.get('closed_on') is not None:
            ok = False
        if ok and l['status'] == 'closed' and _iso(l['closed_on']) < _iso(l['disbursed_on']):
            ok = False
        if not ok:
            errs.append('bad history entry')
            break
        closed += l['status'] == 'closed'
    if h and not closed:
        errs.append('no closed loan')
    q = c.get('request')
    if (not isinstance(q, dict) or not _is_num(q.get('amount')) or q['amount'] <= 0
            or not isinstance(q.get('tenure_months'), int) or q['tenure_months'] < 1):
        errs.append('bad request')
        return errs
    if with_truth:
        tr = c.get('truth')
        if not isinstance(tr, dict) or not _is_num(tr.get('repays_up_to')) or not _is_num(tr.get('accepts_from')):
            errs.append('bad truth')
            return errs
        if tr['repays_up_to'] < 0:
            errs.append('repays_up_to < 0')
        if not 0 < tr['accepts_from'] <= q['amount']:
            errs.append('accepts_from not in (0, request]')
    return errs


def body_key(c):
    """Identity of a case for the 'no two cases with same profile, history and request' rule."""
    return json.dumps({k: c.get(k) for k in ('profile', 'history', 'request')}, sort_keys=True)
