import pandas as pd
import pytest

from analyze_fraud import format_summary, summarize_results


def _scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "amount_usd": [1000.0, 200.0, 50.0, 20.0, 10.0],
            "risk_label": ["high", "high", "medium", "low", "low"],
        }
    )


def _chargebacks():
    # Transactions 1 and 4 were fraud. Transaction 1 was a partial loss
    # ($800 of a $1,000 purchase), so loss and purchase amount differ.
    return pd.DataFrame(
        {"transaction_id": [1, 4], "loss_amount_usd": [800.0, 20.0]}
    )


def _row(summary, label):
    return summary.set_index("risk_label").loc[label]


# --- Structure -------------------------------------------------------------

def test_labels_are_ordered_by_severity():
    summary = summarize_results(_scored(), _chargebacks())
    assert list(summary["risk_label"]) == ["high", "medium", "low"]


def test_empty_label_shows_as_zero_instead_of_disappearing():
    scored = _scored()
    scored = scored[scored["risk_label"] != "high"]
    summary = summarize_results(scored, _chargebacks())

    assert list(summary["risk_label"]) == ["high", "medium", "low"]
    high = _row(summary, "high")
    assert high["transactions"] == 0
    assert high["total_amount_usd"] == 0
    assert high["avg_amount_usd"] == 0
    assert high["chargebacks"] == 0
    assert high["fraud_loss_usd"] == 0
    assert high["chargeback_rate"] == 0
    assert high["share_of_fraud_caught"] == 0


def test_inputs_are_not_modified():
    scored, chargebacks = _scored(), _chargebacks()
    scored_before, chargebacks_before = scored.copy(), chargebacks.copy()
    summarize_results(scored, chargebacks)
    pd.testing.assert_frame_equal(scored, scored_before)
    pd.testing.assert_frame_equal(chargebacks, chargebacks_before)


# --- Each metric, checked against hand-calculated values -------------------

def test_transaction_volume_metrics():
    summary = summarize_results(_scored(), _chargebacks())
    high = _row(summary, "high")
    low = _row(summary, "low")

    assert high["transactions"] == 2
    assert high["total_amount_usd"] == 1200.0
    assert high["avg_amount_usd"] == 600.0
    assert low["transactions"] == 2
    assert low["total_amount_usd"] == 30.0
    assert low["avg_amount_usd"] == 15.0


def test_fraud_loss_uses_loss_amount_not_purchase_amount():
    summary = summarize_results(_scored(), _chargebacks())
    # $800 loss, not the $1,000 purchase amount.
    assert _row(summary, "high")["fraud_loss_usd"] == 800.0
    assert _row(summary, "medium")["fraud_loss_usd"] == 0.0
    assert _row(summary, "low")["fraud_loss_usd"] == 20.0


def test_chargeback_rate_is_fraud_share_within_each_label():
    summary = summarize_results(_scored(), _chargebacks())
    assert _row(summary, "high")["chargeback_rate"] == 0.5    # 1 of 2
    assert _row(summary, "medium")["chargeback_rate"] == 0.0  # 0 of 1
    assert _row(summary, "low")["chargeback_rate"] == 0.5     # 1 of 2


def test_share_of_fraud_caught_by_count_and_dollars():
    summary = summarize_results(_scored(), _chargebacks())
    high = _row(summary, "high")
    low = _row(summary, "low")

    assert high["share_of_fraud_caught"] == 0.5
    assert low["share_of_fraud_caught"] == 0.5
    assert high["share_of_fraud_loss_usd"] == pytest.approx(800 / 820)
    assert low["share_of_fraud_loss_usd"] == pytest.approx(20 / 820)


# --- Totals must reconcile with the inputs ---------------------------------

def test_totals_reconcile_with_inputs():
    scored, chargebacks = _scored(), _chargebacks()
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud_caught"].sum() == pytest.approx(1.0)
    assert summary["share_of_fraud_loss_usd"].sum() == pytest.approx(1.0)


def test_chargebacks_never_exceed_transactions():
    summary = summarize_results(_scored(), _chargebacks())
    assert (summary["chargebacks"] <= summary["transactions"]).all()
    assert summary["chargeback_rate"].between(0, 1).all()


# --- Messy chargeback data -------------------------------------------------

def test_duplicate_chargeback_rows_are_not_double_counted():
    chargebacks = pd.concat([_chargebacks(), _chargebacks().iloc[[0]]])
    summary = summarize_results(_scored(), chargebacks)

    high = _row(summary, "high")
    assert high["transactions"] == 2
    assert high["chargebacks"] == 1
    assert high["chargeback_rate"] == 0.5
    # The loss must not double from $800 to $1,600.
    assert high["fraud_loss_usd"] == 800.0
    assert summary["chargebacks"].sum() == 2
    assert summary["fraud_loss_usd"].sum() == 820.0


def test_two_separate_chargebacks_on_one_transaction_add_up():
    # A partial chargeback followed by a second one for the rest is two real
    # losses, not a duplicate: both amounts count, but it is still one
    # fraudulent transaction.
    chargebacks = pd.DataFrame(
        {"transaction_id": [1, 1], "loss_amount_usd": [800.0, 200.0]}
    )
    summary = summarize_results(_scored(), chargebacks)
    high = _row(summary, "high")
    assert high["chargebacks"] == 1
    assert high["fraud_loss_usd"] == 1000.0


def test_chargeback_for_unscored_transaction_is_ignored():
    chargebacks = pd.concat(
        [_chargebacks(), pd.DataFrame({"transaction_id": [999], "loss_amount_usd": [5000.0]})]
    )
    summary = summarize_results(_scored(), chargebacks)
    assert summary["chargebacks"].sum() == 2
    assert summary["fraud_loss_usd"].sum() == 820.0


def test_no_chargebacks_does_not_crash():
    empty = pd.DataFrame({"transaction_id": [], "loss_amount_usd": []})
    summary = summarize_results(_scored(), empty)
    assert summary["chargebacks"].sum() == 0
    assert summary["fraud_loss_usd"].sum() == 0
    assert summary["share_of_fraud_caught"].sum() == 0
    assert summary["share_of_fraud_loss_usd"].sum() == 0


# --- Display formatting ----------------------------------------------------

def test_format_summary_shows_dollars_and_percentages():
    display = format_summary(summarize_results(_scored(), _chargebacks()))
    high = _row(display, "high")
    assert high["total_amount_usd"] == "$1,200.00"
    assert high["avg_amount_usd"] == "$600.00"
    assert high["fraud_loss_usd"] == "$800.00"
    assert high["chargeback_rate"] == "50%"
    assert high["share_of_fraud_caught"] == "50%"
    assert high["share_of_fraud_loss_usd"] == "98%"


def test_format_summary_does_not_change_underlying_numbers():
    summary = summarize_results(_scored(), _chargebacks())
    before = summary.copy()
    format_summary(summary)
    pd.testing.assert_frame_equal(summary, before)
