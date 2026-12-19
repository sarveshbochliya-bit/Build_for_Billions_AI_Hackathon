# Team name (TO FILL) · PS-03 The Second Loan

Team ID: TB-___ (TO FILL)

## How to run

```bash
pip install -r requirements.txt        # installs nothing: run.py uses only the Python 3.11 standard library
python run.py --input borrowers.jsonl --output offers.csv
```

Deterministic, CPU only, no network, no model download. The shipped model is a 4 KB JSON file (`models/capacity.json`).
A 5,000-borrower input runs in under a second. Output columns: `case_id, offer_amount, offer_tenure_months, reason_en, reason_hi`.

## What we built

For each returning borrower we decide an offer amount and tenure, and write the reason in English and Hindi.

1. **Capacity model.** Quantile regression on 11 features from the borrower's past loans and declared income. It predicts how much
   the borrower can repay at several confidence levels (`engine/capacity_model.py`, `engine/features.py`).
2. **Loan-limit policy (the one `run.py` uses).** For each possible offer we estimate the chance the borrower accepts and the
   chance they repay, and choose the offer with the best expected profit. A penalty is tuned per batch so expected loss stays at
   or under 2% of money lent (a target on the model's own estimate, not a guarantee) (`engine/value_policy.py`). Borrowers with an unpaid active loan or a written-off loan are declined.
   A simpler risk-based policy (`engine/policies.py`) is kept for comparison.
3. **Explanations.** Each reason is built from the decision's own code and numbers, so it cannot contradict the decision. It uses
   no threats or promises (`engine/explain.py`, checked by `scripts/audit_explanations.py`).
4. **Simulator and fairness audit.** `sim/` generates synthetic borrowers whose true repayment limits we control. We use it to
   train, to stress-test on unseen "worlds", and to audit gender and region gaps in a separate table that is never fed to the model
   (`scripts/fairness_audit.py`, `report/fairness/`).

Reports: `report/validation/` (model comparison, policy stress tests) and `report/fairness/`.

## Limits (please read)

- All training and testing data is **synthetic**. Results show the design is sound inside our simulated worlds; they do not prove
  real-world performance. The best simple baseline, declining everyone, scores about as well as our policy in many worlds.
- Probabilities are miscalibrated when the borrower population differs from the training data; the loss limit and conservative
  settings are there to contain this.
- `age_band`, `city_tier` and `months_on_app` are not used by the model (possible proxies for protected traits).
- The Hindi texts have not yet been reviewed by a fluent speaker.

## Data, models and tools used

| Item | Use | Licence |
|---|---|---|
| Hackathon starter kit (`bfb_checker.py`, sample data) | official checker and scoring rule | organiser-provided |
| Our own synthetic generator (`sim/`) | all training and test data | ours |
| Python 3.11 standard library | the whole runtime | PSF |
| numpy, scikit-learn, matplotlib (offline only, `requirements-dev.txt`) | training the capacity model and the model comparison | BSD-3 / PSF-style |
| LightGBM (offline only, comparison only) | not shipped | MIT |
| Claude (Anthropic) | AI assistant used for design, code and testing | n/a |

No pretrained models. **No Kaggle / Home Credit / Lending Club data was used.** Nothing from any customer data source is in this repo.
