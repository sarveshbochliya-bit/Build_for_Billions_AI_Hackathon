# How we built our test cases

The 100 cases come from a seeded generator (`scripts/make_testcases.py`, seed 20261217, uses only the Python standard library). Eight borrower types, about twelve cases each, plus four drawn at random: excellent record, moderate delays, several repaid loans, an active loan, a written-off loan, low declared income, a very high request, and a request only slightly above the last loan.

Each history is built backwards from a fixed date, so loans never overlap and nothing closes in the future. Every case has at least one closed loan. Loan sizes, requests and `accepts_from` stay in proportion to declared income, as in the kit's five samples. `accepts_from` is above 0 and at most the request. `repays_up_to` is 0 or more and may exceed the request.

The hidden `truth` comes from three different families of rules, each used for about a third of the cases:
1. income capacity: repayable amount follows income, shaded by repayment record;
2. history trust: it follows the last closed loan and repayment record;
3. mixed and noisy: a blend, plus heavy noise and occasional sudden shocks.

An active loan usually means `repays_up_to` = 0, as in kit sample S03-004; a written-off loan often does too. Several families are used so that no entry can win by reverse-engineering one formula.

All cases are distinct and validated against the published schema and the official checker. Amounts are multiples of Rs 500.

Limits: the rules are our own assumptions, anchored only loosely on four usable kit samples, not on real lending data. Scores on these cases show that an entry runs and is robust across assumptions, not that it will earn money on real borrowers.
