"""Deterministic English and Hindi explanations (version 1).

Every text is built from the reason code and facts of the actual Decision, so it cannot disagree with the decision.
Rules followed: 1-3 short sentences, plain words, say what the borrower can do next, no threats, no promises
("can help", never "will get"). The Hindi texts should be checked by a fluent speaker before submission.
"""

LATE_DAYS = 7          # a past loan paid more than this many days late is named as a reason


def inr(n):
    """Rupee amount with Indian digit grouping: 1234567 -> '12,34,567'."""
    n = int(round(n))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ','.join(parts + [tail])
    return ('-' if n < 0 else '') + s


def _late(facts):
    return max(facts.get('last_late', 0), facts.get('max_late', 0)) > LATE_DAYS


def explain(decision):
    """Return (reason_en, reason_hi) for a policies.Decision."""
    d, f = decision, decision.facts
    code = d.code
    offer, req, ten = inr(d.offer), inr(f.get('request', d.offer)), d.tenure
    days = max(f.get('last_late', 0), f.get('max_late', 0))

    longer = d.offer > 0 and ten > f.get('request_tenure', ten)      # tenure was lengthened to keep instalments easier
    if code in ('FULL', 'LADDER_FULL'):
        en = ('You can have the full Rs %s you asked for, to be repaid over %d months. '
              'Repaying on time can help you get a higher limit in future.') % (offer, ten)
        hi = ('आपको माँगी गई पूरी राशि ₹%s मिल सकती है, जिसे %d महीनों में चुकाना है। '
              'समय पर चुकाने से भविष्य में ज़्यादा सीमा मिलने में मदद मिल सकती है।') % (offer, ten)
    elif code in ('REDUCED', 'LADDER_REDUCED'):
        if _late(f):
            en = ('We can offer Rs %s over %d months, less than the Rs %s you asked for, because a past loan was '
                  'repaid %d days late. Paying every instalment on time can help you qualify for a larger amount '
                  'next time.') % (offer, ten, req, days)
            hi = ('हम आपको %d महीनों के लिए ₹%s दे सकते हैं, जो आपके माँगे ₹%s से कम है, क्योंकि एक पिछला लोन '
                  '%d दिन देरी से चुकाया गया था। हर किस्त समय पर चुकाने से अगली बार ज़्यादा राशि मिलने में '
                  'मदद मिल सकती है।') % (ten, offer, req, days)
        else:
            en = ('We can offer Rs %s over %d months, less than the Rs %s you asked for, because, based on your '
                  'income and repayment record, this amount should be easier for you to repay. Repaying this loan '
                  'on time can help you qualify for a larger amount next time.') % (offer, ten, req)
            hi = ('हम आपको %d महीनों के लिए ₹%s दे सकते हैं, जो आपके माँगे ₹%s से कम है, क्योंकि आपकी आय और चुकाने के '
                  'रिकॉर्ड के आधार पर इतनी राशि चुकाना आपके लिए ज़्यादा आसान हो सकता है। इस लोन को समय पर '
                  'चुकाने से अगली बार ज़्यादा राशि मिलने में मदद मिल सकती है।') % (ten, offer, req)
    elif code == 'DECLINE_ACTIVE':
        en = ('We cannot offer a new loan right now because you still have a loan that is not fully repaid. '
              'After you repay it on time, you can apply again.')
        hi = ('अभी हम नया लोन नहीं दे सकते, क्योंकि आपका एक पिछला लोन अभी पूरी तरह चुकाया नहीं गया है। '
              'उसे समय पर चुकाने के बाद आप दोबारा आवेदन कर सकते हैं।')
    elif code == 'DECLINE_WRITTEN_OFF':
        en = ('We cannot offer a new loan right now because an earlier loan was closed as unpaid (written off). '
              'Repaying what is still owed and paying on time after that can help you become eligible later.')
        hi = ('अभी हम नया लोन नहीं दे सकते, क्योंकि एक पुराना लोन न चुकाए जाने के कारण बंद (राइट-ऑफ़) करना पड़ा था। '
              'जो बकाया है उसे चुकाने और उसके बाद समय पर भुगतान करने से आगे पात्र बनने में मदद मिल सकती है।')
    elif code == 'DECLINE_LOW_CAPACITY':
        if _late(f):
            en = ('We cannot offer a loan for this request right now, because a past loan was repaid %d days late '
                  'and the amount asked for is high for your current income. Paying on time and asking for a '
                  'smaller amount can help you qualify later.') % days
            hi = ('अभी हम इस माँग पर लोन नहीं दे सकते, क्योंकि एक पिछला लोन %d दिन देरी से चुकाया गया था और माँगी गई '
                  'राशि आपकी मौजूदा आय के हिसाब से ज़्यादा है। समय पर चुकाने और कम राशि माँगने से आगे पात्र बनने '
                  'में मदद मिल सकती है।') % days
        else:
            en = ('We cannot offer a loan for this request right now, because the amount asked for is high for your '
                  'current income and repayment record. Paying on time and asking for a smaller amount can help '
                  'you qualify later.')
            hi = ('अभी हम इस माँग पर लोन नहीं दे सकते, क्योंकि माँगी गई राशि आपकी मौजूदा आय और चुकाने के रिकॉर्ड के '
                  'हिसाब से ज़्यादा है। समय पर चुकाने और कम राशि माँगने से आगे पात्र बनने में मदद मिल सकती है।')
    else:                                                  # DECLINE_GENERIC and anything unexpected
        en = ('We cannot offer a loan for this request right now. Repaying your loans on time and asking for a '
              'smaller amount can help you qualify later.')
        hi = ('अभी हम इस माँग पर लोन नहीं दे सकते। अपने लोन समय पर चुकाने और कम राशि माँगने से आगे पात्र बनने में '
              'मदद मिल सकती है।')
    if longer and code in ('FULL', 'LADDER_FULL', 'REDUCED', 'LADDER_REDUCED'):
        en += ' The repayment period is longer than you asked for (%d months) so each instalment stays smaller.' % f['request_tenure']
        hi += (' चुकाने की अवधि आपके माँगे %d महीनों से लंबी है, ताकि हर किस्त छोटी रहे।') % f['request_tenure']
    return en, hi
