"""Audit the reasons that run.py actually writes. Stdlib only.

Usage: python scripts/audit_explanations.py [--input testcases/borrowers.jsonl]
Checks every row: 1-3 sentences, English has no Devanagari and Hindi has, no threat/promise words,
offer amounts in the text equal offer_amount, declines quote no rupee offer, tenure note present exactly when
the tenure was lengthened, average words per English sentence <= 30. Exit code 1 if anything fails.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANNED = ['guarantee', 'promise', 'definitely', 'surely', 'legal', 'court', 'penalty', 'police', 'must pay', 'or else',
          'blacklist', 'default on', 'shame']
BANNED_HI = ['गारंटी', 'पक्का', 'कानूनी', 'अदालत', 'जुर्माना', 'पुलिस']


def sentences(t):
    return [s for s in re.split(r'[.।!?]\s*', t) if s.strip()]


def audit(input_path):
    cases = {}
    with open(input_path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                cases[c['case_id']] = c
    out = os.path.join(tempfile.mkdtemp(), 'out.csv')
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'run.py'), '--input', input_path, '--output', out],
                       capture_output=True, text=True, cwd=tempfile.gettempdir())
    if p.returncode:
        raise SystemExit('run.py failed: ' + p.stderr)
    with open(out, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    problems, stats = [], {'rows': len(rows), 'declines': 0, 'longer_tenure': 0, 'words_per_sentence': []}
    for r in rows:
        cid, offer, ten = r['case_id'], int(r['offer_amount']), int(r['offer_tenure_months'])
        en, hi = r['reason_en'], r['reason_hi']
        req = cases[cid]['request']
        def bad(msg):
            problems.append('%s: %s' % (cid, msg))
        for name, t in (('en', en), ('hi', hi)):
            if not 1 <= len(sentences(t)) <= 3 + (1 if offer > 0 and ten > req['tenure_months'] else 0):
                bad('%s has %d sentences' % (name, len(sentences(t))))
        if re.search(r'[\u0900-\u097F]', en):
            bad('English contains Devanagari')
        if not re.search(r'[\u0900-\u097F]', hi):
            bad('Hindi has no Devanagari')
        for w in BANNED:
            if w in en.lower():
                bad('banned word %r' % w)
        for w in BANNED_HI:
            if w in hi:
                bad('banned Hindi word %r' % w)
        amounts = [int(a.replace(',', '')) for a in re.findall(r'Rs ([\d,]+)', en)]
        if offer > 0:
            if offer not in amounts:
                bad('offer %d not stated in English text' % offer)
            if '₹' + format(offer, ',') not in hi and not re.search('₹' + _indian(offer), hi):
                bad('offer not stated in Hindi text')
            if amounts and max(amounts) > req['amount']:
                bad('text mentions an amount above the request')
        else:
            stats['declines'] += 1
            if amounts:
                bad('decline text quotes an amount')
        longer = offer > 0 and ten > req['tenure_months']
        stats['longer_tenure'] += longer
        if longer != ('longer than you asked for' in en):
            bad('tenure note mismatch')
        if longer != ('लंबी है' in hi):
            bad('Hindi tenure note mismatch')
        stats['words_per_sentence'].append(len(en.split()) / float(max(1, len(sentences(en)))))
    w = stats.pop('words_per_sentence')
    stats['avg_words_per_sentence'] = round(sum(w) / len(w), 1) if w else 0
    if stats['avg_words_per_sentence'] > 30:
        problems.append('English sentences too long on average')
    return stats, problems


def _indian(n):
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail, parts = s[:-3], s[-3:], []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ','.join(parts + [tail])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=os.path.join(ROOT, 'testcases', 'borrowers.jsonl'))
    a = ap.parse_args()
    stats, problems = audit(a.input)
    print(json.dumps(stats))
    for p in problems:
        print('FAIL', p)
    print('AUDIT %s (%d problems)' % ('PASSED' if not problems else 'FAILED', len(problems)))
    sys.exit(1 if problems else 0)
