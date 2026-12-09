"""Chargebacks with the same transaction and amount: duplicate or separate?"""

import pandas as pd
import pytest

from analyze_fraud import build_review_queue, summarize_results
from data_checks import DataQualityWarning, classify_chargeback_duplicates


def _cb(rows):
    return pd.DataFrame(rows)


def _statuses(chargebacks):
    return list(classify_chargeback_duplicates(chargebacks)["duplicate_status"])


def _scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2],
            "amount_usd": [1000.0, 100.0],
            "risk_label": ["high", "low"],
            "review_status": ["ok", "ok"],
        }
    )


def _high_loss(chargebacks):
    summary = summarize_results(_scored(), chargebacks)
    return summary.set_index("risk_label").loc["high", "fraud_loss_usd"]


# --- Classification rules ---------------------------------------------------

def test_different_amounts_are_always_separate():
    cb = _cb([
        {"transaction_id": 1, "loss_amount_usd": 300.0},
        {"transaction_id": 1, "loss_amount_usd": 200.0},
    ])
    assert _statuses(cb) == ["unique", "unique"]


def test_same_amount_on_different_transactions_is_not_a_duplicate():
    cb = _cb([
        {"transaction_id": 1, "loss_amount_usd": 100.0},
        {"transaction_id": 2, "loss_amount_usd": 100.0},
    ])
    assert _statuses(cb) == ["unique", "unique"]


def test_exact_copy_is_a_duplicate():
    row = {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0}
    assert _statuses(_cb([row, row])) == ["unique", "duplicate"]


def test_resent_with_new_date_is_a_duplicate():
    cb = _cb([
        {"transaction_id": 1, "chargeback_date": "2026-03-15", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_date": "2026-03-20", "loss_amount_usd": 300.0},
    ])
    assert _statuses(cb) == ["unique", "duplicate"]


def test_same_reason_is_a_duplicate():
    cb = _cb([
        {"transaction_id": 1, "chargeback_date": "2026-03-15", "chargeback_reason": "fraud_claim",
         "loss_amount_usd": 300.0, "note": "first notice"},
        {"transaction_id": 1, "chargeback_date": "2026-03-20", "chargeback_reason": "fraud_claim",
         "loss_amount_usd": 300.0, "note": "reminder"},
    ])
    assert _statuses(cb) == ["unique", "duplicate"]


def test_different_reason_without_id_is_a_possible_duplicate():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "card_not_present", "loss_amount_usd": 300.0},
    ])
    assert _statuses(cb) == ["unique", "possible_duplicate"]


def test_different_chargeback_ids_are_separate():
    cb = _cb([
        {"transaction_id": 1, "chargeback_id": "CB-1", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_id": "CB-2", "loss_amount_usd": 300.0},
    ])
    assert _statuses(cb) == ["unique", "unique"]


def test_same_chargeback_id_is_a_duplicate_even_if_reason_differs():
    cb = _cb([
        {"transaction_id": 1, "chargeback_id": "CB-1", "chargeback_reason": "fraud_claim",
         "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_id": "CB-1", "chargeback_reason": "card_not_present",
         "loss_amount_usd": 300.0},
    ])
    assert _statuses(cb) == ["unique", "duplicate"]


def test_three_rows_mixed():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "card_not_present", "loss_amount_usd": 300.0},
    ])
    assert _statuses(cb) == ["unique", "duplicate", "possible_duplicate"]


def test_ids_in_different_formats_are_compared_as_the_same_transaction():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": "1", "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
    ])
    assert _statuses(cb) == ["unique", "duplicate"]


def test_repeated_row_numbers_do_not_corrupt_classification():
    # Combining two files can repeat row numbers; marking one row must never
    # change another that shares its number.
    row = {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0}
    cb = pd.concat([_cb([row]), _cb([row])])          # both rows have index 0
    assert _statuses(cb) == ["unique", "duplicate"]
    assert _high_loss(cb) == 300.0


def test_classification_does_not_modify_input():
    cb = _cb([{"transaction_id": 1, "loss_amount_usd": 300.0}])
    before = cb.copy()
    classify_chargeback_duplicates(cb)
    pd.testing.assert_frame_equal(cb, before)


# --- Effect on fraud loss dollars -------------------------------------------

def test_duplicate_is_counted_once():
    row = {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0}
    assert _high_loss(_cb([row, row])) == 300.0


def test_separate_chargebacks_with_ids_add_up():
    cb = _cb([
        {"transaction_id": 1, "chargeback_id": "CB-1", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_id": "CB-2", "loss_amount_usd": 300.0},
    ])
    assert _high_loss(cb) == 600.0


def test_separate_chargebacks_are_still_capped_at_purchase_amount():
    cb = _cb([
        {"transaction_id": 1, "chargeback_id": "CB-1", "loss_amount_usd": 600.0},
        {"transaction_id": 1, "chargeback_id": "CB-2", "loss_amount_usd": 600.0},
    ])
    with pytest.warns(DataQualityWarning, match="above the purchase amount"):
        assert _high_loss(cb) == 1000.0


def test_possible_duplicate_is_counted_once_and_warned():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "card_not_present", "loss_amount_usd": 300.0},
    ])
    with pytest.warns(DataQualityWarning, match=r"may be duplicates.*'1'"):
        assert _high_loss(cb) == 300.0


# --- Human review queue -----------------------------------------------------

def test_possible_duplicate_goes_to_review_queue():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "card_not_present", "loss_amount_usd": 300.0},
    ])
    queue = build_review_queue(_scored(), cb)
    assert len(queue) == 1
    item = queue.iloc[0]
    assert item["review_type"] == "possible duplicate chargeback"
    assert item["transaction_id"] == "1"
    assert "2 chargebacks of $300.00" in item["details"]
    assert "card_not_present, fraud_claim" in item["details"]


def test_confirmed_duplicates_and_separate_chargebacks_are_not_queued():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 2, "chargeback_id": "CB-1", "loss_amount_usd": 50.0},
        {"transaction_id": 2, "chargeback_id": "CB-2", "loss_amount_usd": 50.0},
    ])
    assert build_review_queue(_scored(), cb).empty


def test_possible_duplicate_for_unscored_transaction_is_not_queued():
    cb = _cb([
        {"transaction_id": 999, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 999, "chargeback_reason": "card_not_present", "loss_amount_usd": 300.0},
    ])
    assert build_review_queue(_scored(), cb).empty


def test_several_possible_duplicates_of_one_chargeback_are_queued_once():
    cb = _cb([
        {"transaction_id": 1, "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "card_not_present", "loss_amount_usd": 300.0},
        {"transaction_id": 1, "chargeback_reason": "friendly_fraud", "loss_amount_usd": 300.0},
    ])
    queue = build_review_queue(_scored(), cb)
    assert len(queue) == 1
    assert "3 chargebacks of $300.00" in queue.iloc[0]["details"]
