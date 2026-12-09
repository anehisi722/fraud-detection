"""Checks that must hold for ANY data in data/, sample or real.

Unlike test_end_to_end.py these never assume particular results (how many fraud
cases, which transactions are high risk). They only check that the report is
internally consistent: every transaction scored once, and totals that add up.

Data quality warnings are allowed here: they are reported to the user when the
report runs, and do not mean the metrics are wrong.
"""

import pytest

from analyze_fraud import RISK_LABEL_ORDER, load_inputs, score_transactions, summarize_results
from data_checks import normalize_id

pytestmark = pytest.mark.filterwarnings("ignore::data_checks.DataQualityWarning")


@pytest.fixture(scope="module")
def pipeline():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    summary = summarize_results(scored, chargebacks)
    return transactions, chargebacks, scored, summary


def test_every_transaction_is_scored_exactly_once(pipeline):
    transactions, _, scored, _ = pipeline
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique


def test_scores_and_labels_are_valid(pipeline):
    _, _, scored, _ = pipeline
    assert scored["risk_score"].notna().all()
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= set(RISK_LABEL_ORDER)


def test_summary_has_every_label_in_order(pipeline):
    _, _, _, summary = pipeline
    assert list(summary["risk_label"]) == RISK_LABEL_ORDER


def test_transaction_totals_reconcile(pipeline):
    _, _, scored, summary = pipeline
    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())


def test_chargeback_totals_reconcile(pipeline):
    _, chargebacks, scored, summary = pipeline
    fraud_ids = set(normalize_id(chargebacks["transaction_id"])) & set(scored["transaction_id"])
    assert summary["chargebacks"].sum() == len(fraud_ids)


def test_fraud_loss_is_never_negative_or_above_purchases(pipeline):
    _, _, _, summary = pipeline
    assert (summary["fraud_loss_usd"] >= 0).all()
    assert (summary["fraud_loss_usd"] <= summary["total_amount_usd"] + 0.005).all()


def test_rates_and_shares_are_valid(pipeline):
    _, _, _, summary = pipeline
    for column in ["chargeback_rate", "share_of_fraud_caught", "share_of_fraud_loss_usd"]:
        assert summary[column].between(0, 1).all(), column
    if summary["chargebacks"].sum() > 0:
        assert summary["share_of_fraud_caught"].sum() == pytest.approx(1.0)
    if summary["fraud_loss_usd"].sum() > 0:
        assert summary["share_of_fraud_loss_usd"].sum() == pytest.approx(1.0)


def test_blank_field_review_is_consistent(pipeline):
    _, _, scored, _ = pipeline
    assert set(scored["review_status"]) <= {"ok", "blank_no_impact", "needs_review"}
    assert (scored["worst_case_score"] >= scored["risk_score"]).all()
    # "ok" exactly when nothing is blank
    assert ((scored["blank_risk_fields"] == "") == (scored["review_status"] == "ok")).all()
