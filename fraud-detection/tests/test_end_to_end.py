"""Run the full pipeline on the frozen sample data and check the business results.

These tests catch regressions that unit tests on single rules can miss, such as
a rule change that quietly drops a known fraud case out of the high-risk group.
They read tests/fixtures/sample_data, never data/, so replacing data/ with real
files does not break them. Checks that must hold for any data live in
test_data_invariants.py.
"""

from pathlib import Path

import pytest

from analyze_fraud import build_review_queue, load_inputs, main, score_transactions, summarize_results

SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "fixtures" / "sample_data"


@pytest.fixture(scope="module")
def pipeline():
    accounts, transactions, chargebacks = load_inputs(SAMPLE_DATA_DIR)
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
    assert labels["50005"] == "low"
    assert labels["50018"] == "low"


def test_summary_matches_expected_business_results(pipeline):
    _, chargebacks, _, summary = pipeline
    high = _row(summary, "high")

    assert high["chargebacks"] == 8
    assert high["fraud_loss_usd"] == pytest.approx(4854.98)
    assert high["chargeback_rate"] == 1.0
    assert high["share_of_fraud_caught"] == 1.0
    assert high["share_of_fraud_loss_usd"] == 1.0
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_sample_data_loads_without_data_quality_warnings():
    # filterwarnings = error in pytest.ini turns any warning into a failure.
    load_inputs(SAMPLE_DATA_DIR)


def test_report_runs_and_prints_both_sections(capsys, tmp_path):
    main(SAMPLE_DATA_DIR, tmp_path)
    output = capsys.readouterr().out
    assert "Top 10 scored transactions" in output
    assert "Risk summary" in output
    assert "$4,854.98" in output
    assert "Needs human review" in output
    assert "None: no blank risk fields" in output


def test_sample_data_needs_no_human_review(pipeline):
    _, chargebacks, scored, _ = pipeline
    assert (scored["review_status"] == "ok").all()
    assert build_review_queue(scored, chargebacks).empty
