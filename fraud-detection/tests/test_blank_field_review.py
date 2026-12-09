"""Blank risk fields: which ones could be hiding risk and need a person to check?

Each transaction is re-scored with every blank risk field set to its riskiest
value. If that could raise its label, it goes on the human review list.
"""

from pathlib import Path

import pandas as pd
import pytest

from analyze_fraud import build_review_queue, main, score_transactions
from data_checks import DataQualityWarning
from risk_rules import WORST_CASE_VALUES

SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "fixtures" / "sample_data"

NAN = float("nan")


def _tx(**overrides):
    """One clean transaction scoring 0 (low), with optional blanks/overrides."""
    tx = {
        "transaction_id": 1,
        "account_id": 1001,
        "amount_usd": 50.0,
        "merchant_category": "grocery",
        "device_risk_score": 10.0,
        "is_international": 0.0,
        "velocity_24h": 1.0,
        "failed_logins_24h": 0.0,
    }
    tx.update(overrides)
    return tx


def _accounts(**overrides):
    account = {"account_id": 1001, "kyc_level": "basic", "account_age_days": 100, "prior_chargebacks": 0.0}
    account.update(overrides)
    return pd.DataFrame([account])


def _score(*transactions, accounts=None):
    return score_transactions(pd.DataFrame(list(transactions)), _accounts() if accounts is None else accounts)


def _one(**overrides):
    return _score(_tx(**overrides)).iloc[0]


# --- Classification ---------------------------------------------------------

def test_no_blanks_is_ok():
    row = _one()
    assert row["review_status"] == "ok"
    assert row["blank_risk_fields"] == ""
    assert row["worst_case_score"] == row["risk_score"]


def test_blank_that_could_raise_label_needs_review():
    # Like transaction 50010: device 58 (+10) and $750 (+10) and velocity 3 (+5)
    # = 25, low. A blank device could be 70+ (+25), giving 40: medium.
    row = _one(device_risk_score=NAN, amount_usd=750.0, velocity_24h=3.0)
    assert row["risk_label"] == "low"
    assert row["worst_case_score"] == 40
    assert row["worst_case_label"] == "medium"
    assert row["review_status"] == "needs_review"
    assert row["blank_risk_fields"] == "device_risk_score"


def test_blank_that_cannot_change_label_has_no_impact():
    # A blank device on an otherwise clean transaction adds at most 25: still low.
    row = _one(device_risk_score=NAN)
    assert row["worst_case_score"] == 25
    assert row["worst_case_label"] == "low"
    assert row["review_status"] == "blank_no_impact"


def test_blank_on_high_risk_transaction_has_no_impact():
    row = _one(
        device_risk_score=85.0, is_international=1.0, velocity_24h=NAN,
        failed_logins_24h=6.0, amount_usd=1200.0,
    )
    assert row["risk_label"] == "high"
    assert row["review_status"] == "blank_no_impact"


def test_medium_that_could_become_high_needs_review():
    # Device 85 (+25) + international (+15) = 40, medium. Blank velocity
    # could add 20: 60, high.
    row = _one(device_risk_score=85.0, is_international=1.0, velocity_24h=NAN)
    assert row["risk_label"] == "medium"
    assert row["worst_case_label"] == "high"
    assert row["review_status"] == "needs_review"


def test_several_blanks_combine():
    # Each blank alone could only reach 25 or less; together they reach 40.
    row = _one(device_risk_score=NAN, is_international=NAN)
    assert row["blank_risk_fields"] == "device_risk_score, is_international"
    assert row["worst_case_score"] == 40
    assert row["review_status"] == "needs_review"


@pytest.mark.parametrize(
    "field, worst_case_points",
    [
        ("device_risk_score", 25),
        ("is_international", 15),
        ("amount_usd", 25),
        ("velocity_24h", 20),
        ("failed_logins_24h", 20),
        ("merchant_category", 10),
    ],
)
def test_each_blank_field_uses_its_riskiest_value(field, worst_case_points):
    row = _one(**{field: NAN})
    assert row["blank_risk_fields"] == field
    assert row["worst_case_score"] == worst_case_points


def test_blank_prior_chargebacks_from_account_is_classified():
    # Unknown or blank account history could hide a chargeback record (+20).
    row = _score(
        _tx(amount_usd=600.0, device_risk_score=50.0),  # +10 +10 = 20, low
        accounts=_accounts(prior_chargebacks=NAN),
    ).iloc[0]
    assert row["blank_risk_fields"] == "prior_chargebacks"
    assert row["worst_case_score"] == 40
    assert row["review_status"] == "needs_review"


def test_worst_case_values_cover_every_scored_field():
    # If a new scoring field is added, it needs a worst-case value too.
    assert set(WORST_CASE_VALUES) == {
        "device_risk_score", "is_international", "amount_usd", "velocity_24h",
        "failed_logins_24h", "prior_chargebacks", "merchant_category",
    }


def test_worst_case_is_never_below_actual_score():
    scored = _score(
        _tx(transaction_id=1),
        _tx(transaction_id=2, device_risk_score=NAN),
        _tx(transaction_id=3, velocity_24h=NAN, is_international=1.0, device_risk_score=80.0),
        _tx(transaction_id=4, merchant_category=NAN, amount_usd=NAN),
    )
    assert (scored["worst_case_score"] >= scored["risk_score"]).all()
    assert ((scored["blank_risk_fields"] == "") == (scored["review_status"] == "ok")).all()


def test_blanks_do_not_change_the_actual_score():
    # The worst case is for review only; the reported score is unchanged.
    assert _one(device_risk_score=NAN)["risk_score"] == 0


def test_no_transactions():
    scored = score_transactions(pd.DataFrame([_tx()]).iloc[0:0], _accounts())
    assert len(scored) == 0
    assert "review_status" in scored.columns


# --- Human review queue -----------------------------------------------------

def _no_chargebacks():
    return pd.DataFrame({"transaction_id": [], "loss_amount_usd": []})


def test_only_needs_review_transactions_are_queued():
    scored = _score(
        _tx(transaction_id=1),                                               # ok
        _tx(transaction_id=2, device_risk_score=NAN),                        # no impact
        _tx(transaction_id=3, device_risk_score=NAN, amount_usd=750.0, velocity_24h=3.0),  # review
    )
    queue = build_review_queue(scored, _no_chargebacks())
    assert list(queue["transaction_id"]) == [3]
    assert queue.iloc[0]["review_type"] == "blank risk fields"
    assert queue.iloc[0]["details"] == (
        "Blank: device_risk_score. Labelled low, but could be medium if filled in."
    )


def test_review_section_is_printed_in_report(tmp_path, capsys):
    transactions = pd.read_csv(SAMPLE_DATA_DIR / "transactions.csv").astype({"device_risk_score": "object"})
    transactions.loc[transactions["transaction_id"] == 50010, "device_risk_score"] = None
    transactions.to_csv(tmp_path / "transactions.csv", index=False)
    for name in ["accounts", "chargebacks"]:
        pd.read_csv(SAMPLE_DATA_DIR / f"{name}.csv").to_csv(tmp_path / f"{name}.csv", index=False)

    with pytest.warns(DataQualityWarning, match="blank values found"):
        main(tmp_path, tmp_path / "output")
    review_section = capsys.readouterr().out.split("Needs human review")[1]
    assert "50010" in review_section
    assert "could be medium if filled in" in review_section
