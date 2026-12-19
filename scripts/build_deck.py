#!/usr/bin/env python3
"""Builds report/deck.pdf (8 slides, 16:9). Offline tool: needs reportlab and matplotlib. Numbers are copied from the reports in
report/ (same as the memo).   python scripts/build_deck.py"""
import os
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'report', 'deck.pdf')
W, H = 1280, 720
INK, MUTED, ACCENT = colors.HexColor('#1b2733'), colors.HexColor('#5b6b7b'), colors.HexColor('#1f5fa8')
BG, CARD, WARN = colors.HexColor('#f7f9fb'), colors.HexColor('#e6edf5'), colors.HexColor('#b5481f')
TOTAL = 8


def wrap(c, text, font, size, width):
    lines, cur = [], ''
    for w in text.split():
        t = (cur + ' ' + w).strip()
        if c.stringWidth(t, font, size) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def page(c, n, title, kicker=None):
    c.setFillColor(BG)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(ACCENT)
    c.rect(0, H - 10, W, 10, fill=1, stroke=0)
    if kicker:
        c.setFillColor(ACCENT)
        c.setFont('Helvetica-Bold', 15)
        c.drawString(70, H - 62, kicker.upper())
    c.setFillColor(INK)
    c.setFont('Helvetica-Bold', 38)
    c.drawString(70, H - 108, title)
    c.setFillColor(MUTED)
    c.setFont('Helvetica', 13)
    c.drawString(70, 28, 'PS-03 The Second Loan  |  all results are from synthetic data')
    c.drawRightString(W - 70, 28, '%d / %d' % (n, TOTAL))


def bullets(c, items, x, y, width, size=24, gap=18):
    for head, body in items:
        c.setFillColor(ACCENT)
        c.circle(x + 6, y + size * 0.33, 4.5, fill=1, stroke=0)
        yy = y
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', size)
        c.drawString(x + 24, yy, head)
        if body:
            c.setFont('Helvetica', size - 4)
            c.setFillColor(MUTED)
            for ln in wrap(c, body, 'Helvetica', size - 4, width - 24):
                yy -= size + 2
                c.drawString(x + 24, yy, ln)
        y = yy - size - gap


def stat(c, x, y, w, big, label, color=ACCENT):
    c.setFillColor(CARD)
    c.roundRect(x, y, w, 150, 12, fill=1, stroke=0)
    c.setFillColor(color)
    c.setFont('Helvetica-Bold', 54)
    c.drawString(x + 22, y + 82, big)
    c.setFillColor(MUTED)
    c.setFont('Helvetica', 15)
    for i, ln in enumerate(wrap(c, label, 'Helvetica', 15, w - 44)):
        c.drawString(x + 22, y + 56 - 19 * i, ln)


def chart(path):
    labels = ['no noise', 'noise 0.2', 'noise 0.4']
    data = {'4% loss target': [1.17, 0.46, -0.30], '2% (shipped)': [1.00, 0.50, -0.10], '1% loss target': [0.40, 0.25, 0.06]}
    cols = ['#9aa9b8', '#1f5fa8', '#5aa17f']
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=170)
    wid = 0.26
    for i, (k, v) in enumerate(data.items()):
        xs = [j + (i - 1) * wid for j in range(3)]
        bars = ax.bar(xs, v, wid * 0.92, label=k, color=cols[i])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + (0.05 if val >= 0 else -0.14), '%+.2f' % val, ha='center', fontsize=8.5, color='#1b2733')
    ax.axhline(0, color='#1b2733', lw=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('points gained over declining everyone', fontsize=10)
    ax.set_ylim(-0.6, 1.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc='upper right')
    fig.patch.set_facecolor('#f7f9fb')
    ax.set_facecolor('#f7f9fb')
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    c = canvas.Canvas(OUT, pagesize=(W, H))
    c.setTitle('PS-03 The Second Loan - deck')

    # 1 title
    c.setFillColor(INK)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(colors.HexColor('#7fb2ea'))
    c.setFont('Helvetica-Bold', 16)
    c.drawString(80, 470, 'PS-03  |  IIT GUWAHATI AI HACKATHON')
    c.setFillColor(colors.white)
    c.setFont('Helvetica-Bold', 66)
    c.drawString(80, 385, 'The Second Loan')
    c.setFont('Helvetica', 28)
    c.setFillColor(colors.HexColor('#d5dee8'))
    c.drawString(80, 332, 'How much, how long, and why: for returning borrowers')
    c.setFont('Helvetica', 18)
    c.setFillColor(colors.HexColor('#9fb1c3'))
    c.drawString(80, 150, 'Team name and ID: see README   |   synthetic data only')
    c.showPage()

    # 2 problem
    page(c, 2, 'The scoring rule favours caution', 'The problem')
    stat(c, 70, 380, 360, '+5%', 'of the offer if the borrower repays')
    stat(c, 460, 380, 360, '-50%', 'of the offer if the borrower defaults', WARN)
    stat(c, 850, 380, 360, '91%', 'repayment chance needed just to break even')
    bullets(c, [('Declining everyone is a strong baseline', 'It scored 64.6 on the starter-kit sample, the same as our system. About 71 in our 27 simulated worlds.'),
                ('So the room above it is small', 'The real test is whether we beat "no" safely, and explain every decision.')], 70, 300, 1100)
    c.showPage()

    # 3 what we built
    page(c, 3, 'What we built', 'Overview')
    steps = [('1', 'Capacity model', 'How much can this person repay? Quantile regression, 11 features, a 4 KB file.'),
             ('2', 'Offer policy', 'Pick the offer with the best expected profit, within a 2% expected-loss target.'),
             ('3', 'Reasons', 'English and Hindi text built from the decision itself, so it cannot disagree.'),
             ('4', 'Simulator + audits', 'Synthetic worlds for stress tests and a separate fairness audit.')]
    for i, (n, h, b) in enumerate(steps):
        x = 70 + i * 295
        c.setFillColor(CARD)
        c.roundRect(x, 270, 275, 270, 12, fill=1, stroke=0)
        c.setFillColor(ACCENT)
        c.setFont('Helvetica-Bold', 44)
        c.drawString(x + 22, 490, n)
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', 23)
        c.drawString(x + 22, 440, h)
        c.setFillColor(MUTED)
        c.setFont('Helvetica', 17)
        for j, ln in enumerate(wrap(c, b, 'Helvetica', 17, 232)):
            c.drawString(x + 22, 405 - 23 * j, ln)
    c.setFillColor(MUTED)
    c.setFont('Helvetica', 19)
    c.drawString(70, 215, 'Runs offline on the Python standard library. 5,000 borrowers in under a second. Deterministic.')
    c.showPage()

    # 4 policy
    page(c, 4, 'How an offer is chosen', 'The policy')
    bullets(c, [('Try offers from 25% to 100% of the request', None),
                ('For each, estimate two chances', 'Will they accept? Will they repay? (from the capacity model)'),
                ('Pick the best expected profit', 'Expected profit = chance accepted x amount x (5% if repaid, -50% if not).'),
                ('Raise a risk price until expected loss is at most 2%', 'A target on the model\'s own estimate, not a guarantee.'),
                ('Decline if unpaid or written-off loan, or the offer is under Rs 1,000', None)], 70, 560, 1130, size=25, gap=14)
    c.setFillColor(MUTED)
    c.setFont('Helvetica-Oblique', 16)
    c.drawString(70, 80, 'Not a bandit: with no logged past offers, there is nothing for a bandit to learn from.')
    c.showPage()

    # 5 reasons
    page(c, 5, 'Reasons a borrower can act on', 'Explanations')
    c.setFillColor(CARD)
    c.roundRect(70, 330, 1140, 190, 12, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont('Helvetica', 20)
    q = ('"We can offer Rs 12,000 over 9 months, less than the Rs 20,000 you asked for, because, based on your income and '
         'repayment record, this amount should be easier for you to repay. Repaying this loan on time can help you qualify for a larger amount next time."')
    for i, ln in enumerate(wrap(c, q, 'Helvetica', 20, 1090)):
        c.drawString(95, 480 - 29 * i, ln)
    bullets(c, [('Built from the decision\'s own code and numbers', None), ('Names a real cause, such as a past loan repaid 18 days late', None),
                ('Says what can help next time. No threats, no promises.', None),
                ('Every output row is checked by a script. Hindi versions are in the repo.', None)], 70, 285, 1130, size=22, gap=6)
    c.showPage()

    # 6 results chart
    page(c, 6, 'Small gain, and it fades under noise', 'Results')
    tmp = os.path.join(tempfile.mkdtemp(), 'chart.png')
    chart(tmp)
    c.drawImage(ImageReader(tmp), 60, 90, width=760, height=427, mask='auto')
    c.setFillColor(MUTED)
    c.setFont('Helvetica', 13)
    c.drawString(70, 72, 'Chart: 9 held-out worlds with random noise added to borrower limits. Side text: the 27-world test.')
    bullets(c, [('+1.2 on average', 'in 27 unseen worlds, vs declining everyone. Worst case -0.6.'),
                ('Noise erodes it', 'When borrowers are less predictable, the gain goes to zero.'),
                ('We chose 2%', 'It costs 0.2 points in clean worlds and holds up better under noise.')], 850, 520, 370, size=21, gap=10)
    c.showPage()

    # 7 fairness
    page(c, 7, 'Fairness: measurement is the risk', 'Audit')
    bullets(c, [('Gender and region never reach the model', 'They live in a separate synthetic table used only for auditing.'),
                ('If declared income understates one group, the lender looks fair to itself', 'Women with equal true capacity got about 2 points less offer/request and were declined about 3 points more. Dropping gender from the model does not fix it.'),
                ('Region: borderline', 'North-east is 2.1 points lower than west at equal capacity. Suspected income proxy, not verified.'),
                ('Not applied yet', 'Cross-check declared income against repayment history; monitor group outcomes after launch.')],
            70, 560, 1130, size=24, gap=12)
    c.showPage()

    # 8 limits
    page(c, 8, 'What this does not show', 'Honest limits')
    bullets(c, [('All data is synthetic', 'The results show a sound design inside our assumptions, not real-world performance.'),
                ('Retraining on real lender data would break it', 'A model trained only on borrowers an old ladder served well lost about 31 points in our test. It would need reject inference.'),
                ('Not done', 'Regulator disclosure rules unread. Hindi not reviewed by a fluent speaker. No Home Credit or Lending Club data used.'),
                ('Value', 'A safe, explainable, auditable system, and tests that show where it fails.')], 70, 560, 1130, size=24, gap=14)
    c.showPage()
    c.save()
    print('wrote', OUT, os.path.getsize(OUT) // 1024, 'KB')


if __name__ == '__main__':
    main()
