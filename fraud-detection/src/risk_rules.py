from __future__ import annotations

from typing import Dict

HIGH_RISK_MERCHANT_CATEGORIES = {"gift_cards", "crypto"}

# The riskiest possible value of each field that can add risk points. Used to
# ask "if this blank field were filled in, how high could the score go?"
# (Blank account age or KYC level already gets no trusted-account discount.)
WORST_CASE_VALUES = {
    "device_risk_score": 100,
    "is_international": 1,
    "amount_usd": 1_000_000,
    "velocity_24h": 1_000,
    "failed_logins_24h": 1_000,
    "prior_chargebacks": 1_000,
    "merchant_category": "gift_cards",
}

LABEL_RANK = {"low": 0, "medium": 1, "high": 2}


def score_transaction(tx: Dict) -> int:
    """Return a simple fraud risk score from 0 to 100."""
    score = 0

    # Risky devices are a strong fraud signal.
    if tx["device_risk_score"] >= 70:
        score += 25
    elif tx["device_risk_score"] >= 40:
        score += 10

    # International transactions carry extra risk.
    if tx["is_international"] == 1:
        score += 15

    # High purchase amounts should matter.
    if tx["amount_usd"] >= 1000:
        score += 25
    elif tx["amount_usd"] >= 500:
        score += 10

    # Many transactions in 24 hours can signal card testing or account takeover.
    if tx["velocity_24h"] >= 6:
        score += 20
    elif tx["velocity_24h"] >= 3:
        score += 5

    # Prior login failures can signal account takeover.
    if tx["failed_logins_24h"] >= 5:
        score += 20
    elif tx["failed_logins_24h"] >= 2:
        score += 10

    # A history of chargebacks increases risk.
    if tx["prior_chargebacks"] >= 2:
        score += 20
    elif tx["prior_chargebacks"] == 1:
        score += 5

    # Gift cards and crypto are common ways to cash out stolen cards.
    if tx.get("merchant_category") in HIGH_RISK_MERCHANT_CATEGORIES:
        score += 10

    # Established, fully verified accounts are less likely to be fraudulent.
    # The reduction is small, so a trusted account showing several strong
    # warning signs (e.g. a takeover) still scores high.
    if tx.get("kyc_level") == "full" and tx.get("account_age_days", 0) >= 365:
        score -= 10

    return max(0, min(score, 100))


def label_risk(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 30:
        return "medium"
    return "low"
