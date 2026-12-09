import pytest

from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def _baseline_tx(**overrides):
    """A low-risk transaction that triggers no rules; override one field at a time."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_baseline_transaction_scores_zero():
    assert score_transaction(_baseline_tx()) == 0


def test_high_risk_device_adds_risk():
    assert score_transaction(_baseline_tx(device_risk_score=85)) == 25
    # A high-risk device must score above a medium-risk device.
    assert score_transaction(_baseline_tx(device_risk_score=85)) > score_transaction(
        _baseline_tx(device_risk_score=50)
    )


def test_international_adds_risk():
    assert score_transaction(_baseline_tx(is_international=1)) == 15


def test_high_velocity_adds_risk():
    assert score_transaction(_baseline_tx(velocity_24h=8)) == 20
    # High velocity must score above moderate velocity.
    assert score_transaction(_baseline_tx(velocity_24h=8)) > score_transaction(
        _baseline_tx(velocity_24h=4)
    )


def test_prior_chargebacks_add_risk():
    assert score_transaction(_baseline_tx(prior_chargebacks=1)) == 5
    assert score_transaction(_baseline_tx(prior_chargebacks=3)) == 20


def test_known_fraud_pattern_is_high_risk():
    # Mirrors transaction 50003: $1,250 gift card, risky device, international,
    # high velocity, many failed logins. It previously scored 0 ("low").
    tx = _baseline_tx(
        device_risk_score=81,
        is_international=1,
        amount_usd=1250,
        velocity_24h=6,
        failed_logins_24h=5,
    )
    score = score_transaction(tx)
    assert score == 100
    assert label_risk(score) == "high"


def test_high_risk_merchant_category_adds_risk():
    assert score_transaction(_baseline_tx(merchant_category="gift_cards")) == 10
    assert score_transaction(_baseline_tx(merchant_category="crypto")) == 10
    assert score_transaction(_baseline_tx(merchant_category="grocery")) == 0


def test_missed_fraud_case_50008_is_now_high_risk():
    # $620 gift card, device risk 68, international, 5 purchases, 3 failed
    # logins, 31-day basic account. Previously scored 50 ("medium").
    tx = _baseline_tx(
        device_risk_score=68,
        is_international=1,
        amount_usd=620,
        velocity_24h=5,
        failed_logins_24h=3,
        merchant_category="gift_cards",
        kyc_level="basic",
        account_age_days=31,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_established_verified_account_reduces_risk():
    trusted = _baseline_tx(amount_usd=1200, kyc_level="full", account_age_days=900)
    new_account = _baseline_tx(amount_usd=1200, kyc_level="full", account_age_days=60)
    basic_kyc = _baseline_tx(amount_usd=1200, kyc_level="basic", account_age_days=900)
    assert score_transaction(trusted) == 15
    assert score_transaction(new_account) == 25
    assert score_transaction(basic_kyc) == 25


def test_large_purchase_by_trusted_customer_is_low_risk():
    # Mirrors transactions 50005/50018: $2,400 domestic travel purchase by a
    # 900-day, fully verified account. Previously scored 35 ("medium").
    tx = _baseline_tx(
        amount_usd=2400,
        device_risk_score=55,
        merchant_category="travel",
        kyc_level="full",
        account_age_days=900,
    )
    assert label_risk(score_transaction(tx)) == "low"


def test_trusted_account_with_strong_warning_signs_is_still_high_risk():
    # An account takeover on a trusted account must not be waved through.
    tx = _baseline_tx(
        device_risk_score=81,
        is_international=1,
        velocity_24h=6,
        failed_logins_24h=5,
        kyc_level="full",
        account_age_days=900,
    )
    assert label_risk(score_transaction(tx)) == "high"


# Every rule band, tested on both sides of each cut-off. Each row changes one
# field on the zero-scoring baseline, so the score equals that rule's points.
@pytest.mark.parametrize(
    "field, value, expected_points",
    [
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        ("is_international", 0, 0),
        ("is_international", 1, 15),
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        ("prior_chargebacks", 0, 0),
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
        ("merchant_category", "travel", 0),
        ("merchant_category", "gift_cards", 10),
        ("merchant_category", "crypto", 10),
    ],
)
def test_each_rule_band_and_cutoff(field, value, expected_points):
    assert score_transaction(_baseline_tx(**{field: value})) == expected_points


@pytest.mark.parametrize(
    "kyc_level, account_age_days, expected",
    [
        ("full", 364, 25),   # one day short of established: no reduction
        ("full", 365, 15),   # established and verified: -10
        ("basic", 365, 25),  # old but not fully verified: no reduction
    ],
)
def test_trusted_account_cutoff(kyc_level, account_age_days, expected):
    tx = _baseline_tx(amount_usd=1000, kyc_level=kyc_level, account_age_days=account_age_days)
    assert score_transaction(tx) == expected


def test_missing_account_fields_get_no_trust_reduction():
    # Callers that do not supply account details must not be given a discount.
    assert score_transaction(_baseline_tx(amount_usd=1000)) == 25


def test_score_is_capped_at_100():
    tx = _baseline_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=5000,
        velocity_24h=10,
        failed_logins_24h=10,
        prior_chargebacks=5,
        merchant_category="crypto",
    )
    assert score_transaction(tx) == 100


def test_score_never_goes_below_zero():
    tx = _baseline_tx(kyc_level="full", account_age_days=1000)
    assert score_transaction(tx) == 0


@pytest.mark.parametrize(
    "score, expected_label",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_risk_boundaries(score, expected_label):
    assert label_risk(score) == expected_label
