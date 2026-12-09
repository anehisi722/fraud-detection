"""Run the real pipeline on the real data files and check the business results.

These tests catch regressions that unit tests on single rules can miss, such as
a rule change that quietly drops a known fraud case out of the high-risk group.
If the data files change on purpose, update the expected values here.
"""

import pytest

from analyze_fraud import load_inputs, main, score_transactions, summarize_results


@pytest.fixture(scope="module")
def pipeline():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    summary = summarize_results(scored, chargebacks)
    return transactions, chargebacks, scored, summary


def _row(summary, label):
    return summary.set_index("risk_label").loc[label]


def test_every_transaction_is_scored_once(pipeline):
    transactions, _, scored, _ = pipeline
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"high", "medium", "low"}


def test_every_known_fraud_case_is_high_risk(pipeline):
    _, chargebacks, scored, _ = pipeline
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    missed = fraud.loc[fraud["risk_label"] != "high", "transaction_id"].tolist()
    assert missed == [], f"Known fraud not labelled high: {missed}"


def test_no_legitimate_transaction_is_high_risk(pipeline):
    _, chargebacks, scored, _ = pipeline
    legit = scored[~scored["transaction_id"].isin(chargebacks["transaction_id"])]
    false_alarms = legit.loc[legit["risk_label"] == "high", "transaction_id"].tolist()
    assert false_alarms == [], f"Legitimate transactions labelled high: {false_alarms}"


def test_trusted_customer_large_purchases_are_low_risk(pipeline):
    _, _, scored, _ = pipeline
    labels = scored.set_index("transaction_id")["risk_label"]
    assert labels[50005] == "low"
    assert labels[50018] == "low"


def test_summary_matches_expected_business_results(pipeline):
    _, chargebacks, _, summary = pipeline
    high = _row(summary, "high")

    assert high["chargebacks"] == 8
    assert high["fraud_loss_usd"] == pytest.approx(4854.98)
    assert high["chargeback_rate"] == 1.0
    assert high["share_of_fraud_caught"] == 1.0
    assert high["share_of_fraud_loss_usd"] == 1.0
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_report_runs_and_prints_both_sections(capsys):
    main()
    output = capsys.readouterr().out
    assert "Top 10 scored transactions" in output
    assert "Risk summary" in output
    assert "$4,854.98" in output
