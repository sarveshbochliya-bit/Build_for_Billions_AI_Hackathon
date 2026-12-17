#!/usr/bin/env python3
"""PS-03 The Second Loan: BASELINE entry from the starter kit.

This is the fixed step-up ladder that scores are measured against (next amount = the smaller of the request and
twice the last closed loan), so it scores 0 by definition. It only shows the input and output format. Replace it
with your own risk model and policy.

    python run.py --input borrowers.jsonl --output offers.csv
"""
import argparse
import csv
import json


def decide(b):
    closed = [l for l in b['history'] if l['status'] == 'closed']
    last = max(closed, key=lambda l: l['disbursed_on'])
    amount = min(b['request']['amount'], 2 * last['amount'])
    tenure = b['request']['tenure_months']
    if amount < b['request']['amount']:
        en = ('We can offer Rs %d now, less than the Rs %d you asked for, because your limit grows step by step. '
              'Repaying this loan on time is the surest way to a higher limit next time.') % (amount, b['request']['amount'])
        hi = ('अभी हम आपको ₹%d दे सकते हैं, जो आपके माँगे ₹%d से कम है, क्योंकि आपकी सीमा धीरे-धीरे बढ़ती है। '
              'इस लोन को समय पर चुकाना अगली बार ज़्यादा सीमा पाने का सबसे पक्का तरीका है।') % (amount, b['request']['amount'])
    else:
        en = 'You can have the full Rs %d you asked for. Keep repaying on time to keep your limit growing.' % amount
        hi = 'आपको माँगी गई पूरी राशि ₹%d मिल सकती है। समय पर चुकाते रहें ताकि आपकी सीमा बढ़ती रहे।' % amount
    return amount, tenure, en, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    with open(a.input, encoding='utf-8') as f, open(a.output, 'w', newline='', encoding='utf-8') as out:
        w = csv.writer(out)
        w.writerow(['case_id', 'offer_amount', 'offer_tenure_months', 'reason_en', 'reason_hi'])
        for line in f:
            if line.strip():
                b = json.loads(line)
                w.writerow([b['case_id']] + list(decide(b)))


if __name__ == '__main__':
    main()
