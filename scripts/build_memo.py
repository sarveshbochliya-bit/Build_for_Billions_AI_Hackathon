#!/usr/bin/env python3
"""Builds report/memo.pdf. Offline tool (needs reportlab). Every number below is copied from a report in report/ and
labelled with its source; re-run after the reports change.   python scripts/build_memo.py"""
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'report', 'memo.pdf')

ss = getSampleStyleSheet()
BODY = ParagraphStyle('b', parent=ss['BodyText'], fontName='Helvetica', fontSize=9.5, leading=13, spaceAfter=4)
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontName='Helvetica-Bold', fontSize=15, leading=18, spaceAfter=2)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='Helvetica-Bold', fontSize=11, leading=14, spaceBefore=8, spaceAfter=3,
                    textColor=colors.HexColor('#1f3a5f'))
SMALL = ParagraphStyle('s', parent=BODY, fontSize=8, leading=10, textColor=colors.HexColor('#444444'))
BUL = ParagraphStyle('bl', parent=BODY, leftIndent=11, bulletIndent=2, spaceAfter=2)


def P(t, st=BODY):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, BUL, bulletText='\u2022') for t in items]


def table(rows, widths, head=True):
    t = Table([[Paragraph(str(c), SMALL if i else ParagraphStyle('th', parent=SMALL, fontName='Helvetica-Bold'))
                for c in r] for i, r in enumerate(rows)], colWidths=[w * mm for w in widths], repeatRows=1)
    st = [('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#bbbbbb')), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
          ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]
    if head:
        st.append(('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef6')))
    t.setStyle(TableStyle(st))
    return t


def footer(c, d):
    c.saveState()
    c.setFont('Helvetica', 7.5)
    c.setFillColor(colors.HexColor('#666666'))
    c.drawString(18 * mm, 10 * mm, 'PS-03 The Second Loan - memo. All results are from synthetic data.')
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, 'Page %d' % d.page)
    c.restoreState()


def main():
    s = []
    s += [P('PS-03 The Second Loan: memo', H1),
          P('Returning-borrower decision system: offer amount, tenure, and English and Hindi reasons. '
            'Team name and ID: see README.', SMALL)]

    s += [P('1. The short version', H2)]
    s += bullets([
        '<b>What it does.</b> For each returning borrower it picks an offer amount and tenure, or declines, and writes a plain-language '
        'reason in English and Hindi. It runs offline on the Python 3.11 standard library; 5,000 borrowers take under a second.',
        '<b>What it achieves, honestly.</b> On our simulated worlds it is far better than the official step-up ladder (on our 100 test cases the ladder '
        'loses 155,350 while our policy makes 3,625), but it beats <i>declining everyone</i> by only about 1 point of the 0-100 score on average. '
        'Declining everyone is a strong baseline because the scoring rule loses 50% of an offer when a borrower defaults and gains only 5% when '
        'they repay.',
        '<b>What it does not show.</b> All data is synthetic, written by us. The results show the design is sound inside our assumptions; '
        'they are not evidence of real-world performance.'])

    s += [P('2. How it works', H2)]
    s += bullets([
        '<b>Capacity model.</b> Quantile regression on 11 features from past loans and declared income (lateness, share of loans closed on time, '
        'loan sizes, active or written-off loans). It predicts how much a borrower can repay at 13 confidence levels. The model is a 4 KB JSON file.',
        '<b>Offer policy (the one shipped).</b> For each candidate offer from 25% to 100% of the request, it estimates the chance the borrower '
        'accepts and the chance they repay, and chooses the offer with the best expected profit. A risk price is raised until the batch\'s expected '
        'loss is at most 2% of money lent. This is a one-shot value rule, not a bandit, because there are no logged past offers to learn from. '
        'Borrowers with an unpaid active loan or a written-off loan are declined. A simpler risk-based policy is kept for comparison.',
        '<b>Reasons.</b> Each reason is built from the decision\'s own code and numbers, so it cannot disagree with the decision. It names a real cause '
        '(for example a past loan repaid 18 days late), tells the borrower what can help next time, and uses no threats or promises. A script checks '
        'every output row.',
        '<b>Not used as inputs.</b> No gender, religion or caste. Also left out as possible proxies: age band, city tier and months on app.'])
    s += [P('Example reason (English): "We can offer Rs 12,000 over 9 months, less than the Rs 20,000 you asked for, because, based on your income '
            'and repayment record, this amount should be easier for you to repay. Repaying this loan on time can help you qualify for a larger amount '
            'next time."', SMALL)]

    s += [P('3. Evidence', H2)]
    s += [P('<b>Official checker.</b> The kit sample scores 64.6, identical to declining everyone (all four of our offers fall below what those borrowers '
            'would accept). On our own 100 synthetic test cases it scores 85.7 (profit 3,625 vs ladder -155,350 vs oracle 30,125). The 100 cases are '
            'ours, so this is a sanity check, not a result.')]
    s += [P('<b>Stress test: 27 unseen worlds</b> (3 truth families x 3 repayment-optimism levels x 3 acceptance levels, 2,000 borrowers each; the model '
            'is always trained <i>without</i> the family it is tested on). Score = 100 x (profit - ladder) / (best - ladder).')]
    s += [table([['policy', 'mean score', 'mean gain vs decline-all', 'worst gain', 'realised loss, mean / max'],
                 ['decline everyone', '71.1', '0', '0', '0 / 0'],
                 ['risk-based (B)', '72.7', '+1.5', '-1.6', '2.3% / 7.2%'],
                 ['value-based (C), shipped', '72.3', '+1.2', '-0.6', '2.0% / 6.8%']], [42, 22, 44, 22, 40]),
          Spacer(1, 3)]
    s += [P('Policy C gives up about 0.3 points of average gain against B in exchange for a smaller worst case, and it is the only one with an explicit loss limit.')]
    s += [P('<b>Risk-model comparison</b> (held-out families; synthetic, default rate 61-71%):', BODY)]
    s += [table([['model', 'AUC', 'Brier', 'calibration error'],
                 ['logistic regression', '0.902', '0.123', '0.058'], ['random forest', '0.897', '0.125', '0.060'],
                 ['LightGBM', '0.900', '0.125', '0.062'], ['shipped capacity model', '0.901', '0.124', '0.063']], [55, 25, 25, 40]),
          Spacer(1, 3)]
    s += [P('A boosted model gives no gain, so we kept the simple one. All models are poorly calibrated on a truth family they have not seen; '
            'Platt and isotonic scaling did not fix this.')]
    s += [P('<b>Robustness</b> (9 worlds; gain over declining everyone, 2% policy):')]
    s += [table([['random noise on borrower limits', 'mean gain', 'worst gain', 'mean / max realised loss'],
                 ['none', '+1.00', '-0.64', '2.1% / 6.7%'], ['sigma 0.2', '+0.50', '-1.58', '3.6% / 9.5%'],
                 ['sigma 0.4', '-0.10', '-4.05', '5.2% / 14.4%']], [58, 25, 25, 45]),
          Spacer(1, 3)]
    s += [P('The 2% limit is a target on the model\'s own estimate, not a guarantee: with noisy borrowers, realised loss goes well above it. '
            'We chose 2% over 4% because it costs 0.17 points in clean worlds and does better when noise is high (-0.10 vs -0.30 at sigma 0.4).')]

    s += [P('4. Fairness', H2)]
    s += [P('Gender and region are generated in a separate table and never reach the model. We audited the shipped policy on four scenarios, '
            'comparing groups three ways: raw (S1), given the same visible factors (S2), and given the same <i>true</i> capacity (S3, possible only in a simulation).')]
    s += [table([['scenario', 'flags: raw / same visible factors / same true capacity'],
                 ['no bias built in', '0 / 0 / 0'], ['regions with different incomes', '0 / 0 / 1 (borderline)'],
                 ['women genuinely have lower income', '0 / 0 / 0'], ['women\'s declared income understated 15%', '0 / 0 / 2']], [75, 85]),
          Spacer(1, 3)]
    s += bullets([
        '<b>Measurement bias is the real risk.</b> If declared income understates one group, the lender looks fair to itself (S2 shows no gap) but women with '
        'equal true capacity get about 2 points less offer/request and are declined about 3 points more often. Leaving gender out of the model does not fix this.',
        '<b>Region (borderline).</b> North-east borrowers get 2.1 points less offer/request than west at equal true capacity; all regions lean the same way '
        '(-0.8 to -2.1). We suspect declared income acts as a proxy, but have not verified it.',
        'Possible mitigations, not applied: cross-check declared income against repayment history, down-weight declared income, and monitor group outcomes after launch.'])

    s += [P('5. Limits and what we did not do', H2)]
    s += bullets([
        '<b>No real data.</b> We did not use Home Credit or Lending Club data. The model is trained on our own simulator, so it inherits our assumptions.',
        '<b>Selection bias would break retraining.</b> A model trained only on borrowers an old ladder served well lost about 31 points against declining everyone '
        'in our test (realised loss about 18%; measured at the earlier 4% setting). The shipped model avoids this because it learns from full synthetic truth. '
        'Retraining on real lender data would need reject inference, for example with the Lending Club rejected-applications file.',
        '<b>Acceptance is a guess.</b> The acceptance prior comes from four usable kit samples. Wrong guesses cost little in our tests, but they are still guesses.',
        '<b>Not done:</b> the regulator\'s digital-lending rules have not been read, so disclosure compliance is unchecked; the Hindi text has not been reviewed '
        'by a fluent speaker; tenure is only lightly handled (it is lengthened when the instalment looks heavy) and is not scored.',
        '<b>Honest verdict.</b> Judged against declining everyone, the added value in our simulation is small. The main value of this work is a safe, '
        'explainable, auditable decision system and tests that show where it fails.'])

    s += [P('6. Reproducing this', H2)]
    s += [P('<font face="Courier" size="8">python run.py --input borrowers.jsonl --output offers.csv</font> (deterministic, CPU only, no network). '
            'Tests: <font face="Courier" size="8">python -m unittest discover -s tests</font>. Reports are in report/validation, report/fairness and '
            'report/robustness; AI assistance (Claude) was used for design, code and testing.')]

    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                            title='PS-03 The Second Loan - memo', author='PS-03 team')
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
