# NimbusPay Fraud Detection Assignment

NimbusPay is a digital payments company. Fraud losses increased during the last quarter, and the fraud operations team believes some of the Python code used to score and summarize risk is flawed.

## Quick start

```bash
pip install -r requirements.txt
python src/analyze_fraud.py
pytest
```

## Output

Each run prints the risk report and saves the items that need a person to
check to `output/review_queue.csv` (rebuilt on every run; headers only when
nothing needs review). Each row has a `review_type`, the `transaction_id`,
plain-English `details`, and empty `decision` and `notes` columns for the
reviewer to fill in.

Reviewers' decisions and notes are kept on the next run for every item that
is still flagged. Items that are no longer flagged drop off the list, and an
item whose details change is treated as new and needs a fresh review. Copy
the file elsewhere if you need a permanent record of past decisions.

Review types:

- **blank risk fields**: missing data that could raise the transaction's risk label
- **possible duplicate chargeback**: same transaction and amount, no way to tell
  whether it is one chargeback or two
