import pandas as pd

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
    # Transactions 1 and 4 were fraud.
    return pd.DataFrame(
        {"transaction_id": [1, 4], "loss_amount_usd": [1000.0, 20.0]}
    )


def _row(summary, label):
    return summary.set_index("risk_label").loc[label]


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
    assert high["chargebacks"] == 0
    assert high["fraud_loss_usd"] == 0
    assert high["chargeback_rate"] == 0


def test_duplicate_chargeback_rows_are_not_double_counted():
    chargebacks = pd.concat([_chargebacks(), _chargebacks().iloc[[0]]])
    summary = summarize_results(_scored(), chargebacks)

    high = _row(summary, "high")
    assert high["transactions"] == 2
    assert high["chargebacks"] == 1
    assert high["chargeback_rate"] == 0.5
    assert summary["chargebacks"].sum() == 2


def test_fraud_loss_dollars_by_label():
    summary = summarize_results(_scored(), _chargebacks())
    assert _row(summary, "high")["fraud_loss_usd"] == 1000.0
    assert _row(summary, "medium")["fraud_loss_usd"] == 0.0
    assert _row(summary, "low")["fraud_loss_usd"] == 20.0


def test_share_of_fraud_caught_by_count_and_dollars():
    summary = summarize_results(_scored(), _chargebacks())
    high = _row(summary, "high")
    low = _row(summary, "low")

    assert high["share_of_fraud_caught"] == 0.5
    assert low["share_of_fraud_caught"] == 0.5
    assert round(high["share_of_fraud_loss_usd"], 4) == round(1000 / 1020, 4)
    assert summary["share_of_fraud_caught"].sum() == 1.0


def test_no_chargebacks_does_not_crash():
    empty = pd.DataFrame({"transaction_id": [], "loss_amount_usd": []})
    summary = summarize_results(_scored(), empty)
    assert summary["chargebacks"].sum() == 0
    assert summary["share_of_fraud_caught"].sum() == 0


def test_format_summary_shows_dollars_and_percentages():
    display = format_summary(summarize_results(_scored(), _chargebacks()))
    high = _row(display, "high")
    assert high["fraud_loss_usd"] == "$1,000.00"
    assert high["chargeback_rate"] == "50%"
