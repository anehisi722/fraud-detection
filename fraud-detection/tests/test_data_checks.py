"""Messy real-world input files: each is cleaned, stopped, or flagged.

Each test writes CSV files to a temporary folder and loads them through
load_inputs, exactly as the report does.
"""

from pathlib import Path

import pandas as pd
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results
from data_checks import DataQualityWarning

SAMPLE_DATA_DIR = Path(__file__).resolve().parent / "fixtures" / "sample_data"


def _sample(name):
    return pd.read_csv(SAMPLE_DATA_DIR / f"{name}.csv")


def _write(folder, accounts=None, transactions=None, chargebacks=None):
    (_sample("accounts") if accounts is None else accounts).to_csv(folder / "accounts.csv", index=False)
    (_sample("transactions") if transactions is None else transactions).to_csv(
        folder / "transactions.csv", index=False
    )
    (_sample("chargebacks") if chargebacks is None else chargebacks).to_csv(
        folder / "chargebacks.csv", index=False
    )
    return folder


def _run(folder):
    accounts, transactions, chargebacks = load_inputs(folder)
    scored = score_transactions(transactions, accounts)
    return scored, summarize_results(scored, chargebacks)


def _high(summary):
    return summary.set_index("risk_label").loc["high"]


def _labels(scored):
    return scored.set_index("transaction_id")["risk_label"]


# --- Formats that are cleaned automatically, giving the same results ---------

def test_amounts_written_as_currency_text(tmp_path):
    t = _sample("transactions")
    t["amount_usd"] = t["amount_usd"].map("${:,.2f}".format)
    c = _sample("chargebacks")
    c["loss_amount_usd"] = c["loss_amount_usd"].map("${:,.2f}".format)

    scored, summary = _run(_write(tmp_path, transactions=t, chargebacks=c))
    assert scored.set_index("transaction_id").loc["50003", "amount_usd"] == 1250.0
    assert _high(summary)["fraud_loss_usd"] == pytest.approx(4854.98)


@pytest.mark.parametrize("yes, no", [("Y", "N"), ("yes", "no"), ("TRUE", "FALSE"), ("true", "false")])
def test_international_written_as_yes_no(tmp_path, yes, no):
    t = _sample("transactions")
    t["is_international"] = t["is_international"].map({1: yes, 0: no})
    scored, summary = _run(_write(tmp_path, transactions=t))
    assert set(scored["is_international"]) == {0.0, 1.0}
    assert _high(summary)["chargebacks"] == 8


@pytest.mark.parametrize("variant", ["GIFT_CARDS", "Gift Cards", " gift-cards "])
def test_merchant_category_spelling_variants(tmp_path, variant):
    t = _sample("transactions")
    t.loc[t["merchant_category"] == "gift_cards", "merchant_category"] = variant
    scored, _ = _run(_write(tmp_path, transactions=t))
    # 50008 only reaches high through the gift card rule.
    assert _labels(scored)["50008"] == "high"


def test_kyc_level_capitalised(tmp_path):
    a = _sample("accounts")
    a["kyc_level"] = a["kyc_level"].str.upper()
    scored, _ = _run(_write(tmp_path, accounts=a))
    # The trusted customer discount still applies to account 1005.
    assert _labels(scored)["50005"] == "low"


def test_ids_stored_with_decimals_or_spaces(tmp_path):
    a = _sample("accounts")
    a["account_id"] = a["account_id"].astype(float)          # 1001.0
    c = _sample("chargebacks")
    c["transaction_id"] = " " + c["transaction_id"].astype(str) + " "
    scored, summary = _run(_write(tmp_path, accounts=a, chargebacks=c))
    assert scored["prior_chargebacks"].notna().all()
    assert _high(summary)["chargebacks"] == 8


def test_account_ids_as_text_and_numbers_do_not_crash():
    # Direct callers may pass frames with different ID types.
    t = _sample("transactions")
    a = _sample("accounts")
    a["account_id"] = a["account_id"].astype(str)
    scored = score_transactions(t, a)
    assert scored["prior_chargebacks"].notna().all()


# --- Problems that stop the run with a clear message ------------------------

def test_duplicate_account_stops_the_run(tmp_path):
    a = pd.concat([_sample("accounts"), _sample("accounts").iloc[[2]]])
    with pytest.raises(ValueError, match=r"account_id must be unique.*'1003'"):
        load_inputs(_write(tmp_path, accounts=a))


def test_duplicate_transaction_stops_the_run(tmp_path):
    t = pd.concat([_sample("transactions"), _sample("transactions").iloc[[2]]])
    with pytest.raises(ValueError, match=r"transaction_id must be unique.*'50003'"):
        load_inputs(_write(tmp_path, transactions=t))


def test_blank_transaction_id_stops_the_run(tmp_path):
    t = _sample("transactions").astype({"transaction_id": "object"})
    t.loc[0, "transaction_id"] = None
    with pytest.raises(ValueError, match="blank transaction_id"):
        load_inputs(_write(tmp_path, transactions=t))


@pytest.mark.parametrize(
    "table, column",
    [
        ("transactions", "merchant_category"),
        ("transactions", "device_risk_score"),
        ("accounts", "prior_chargebacks"),
        ("chargebacks", "loss_amount_usd"),
    ],
)
def test_missing_required_column_stops_the_run(tmp_path, table, column):
    frame = _sample(table).drop(columns=[column])
    with pytest.raises(ValueError, match=rf"{table} file is missing required column.*{column}"):
        load_inputs(_write(tmp_path, **{table: frame}))


def test_unreadable_amount_stops_the_run(tmp_path):
    t = _sample("transactions").astype({"amount_usd": "object"})
    t.loc[0, "amount_usd"] = "abc"
    with pytest.raises(ValueError, match=r"amount_usd has values that are not numbers.*abc"):
        load_inputs(_write(tmp_path, transactions=t))


def test_unreadable_international_flag_stops_the_run(tmp_path):
    t = _sample("transactions").astype({"is_international": "object"})
    t.loc[0, "is_international"] = "maybe"
    with pytest.raises(ValueError, match="is_international must be yes/no"):
        load_inputs(_write(tmp_path, transactions=t))


# --- Problems that are handled and flagged with a warning -------------------

@pytest.mark.parametrize("column", ["device_risk_score", "velocity_24h", "failed_logins_24h", "is_international"])
def test_blank_risk_field_is_flagged_and_scored_without_crashing(tmp_path, column):
    t = _sample("transactions").astype({column: "object"})
    t.loc[t["transaction_id"] == 50003, column] = None
    with pytest.warns(DataQualityWarning, match=rf"blank values found.*{column}"):
        scored, _ = _run(_write(tmp_path, transactions=t))
    assert scored["risk_score"].between(0, 100).all()


def test_blank_prior_chargebacks_is_flagged(tmp_path):
    a = _sample("accounts").astype({"prior_chargebacks": "object"})
    a.loc[0, "prior_chargebacks"] = None
    with pytest.warns(DataQualityWarning, match="prior_chargebacks"):
        scored, _ = _run(_write(tmp_path, accounts=a))
    assert scored["risk_score"].notna().all()


def test_unknown_account_is_flagged(tmp_path):
    t = _sample("transactions")
    t.loc[0, "account_id"] = 9999
    with pytest.warns(DataQualityWarning, match=r"no matching account.*'50001'"):
        scored, _ = _run(_write(tmp_path, transactions=t))
    assert len(scored) == len(t)


def test_chargeback_id_format_mismatch_is_flagged(tmp_path):
    c = _sample("chargebacks")
    c["transaction_id"] = "TX" + c["transaction_id"].astype(str)
    with pytest.warns(DataQualityWarning, match="None of the 8 chargeback"):
        _, summary = _run(_write(tmp_path, chargebacks=c))
    assert summary["chargebacks"].sum() == 0


def test_blank_loss_amount_uses_purchase_amount(tmp_path):
    c = _sample("chargebacks").astype({"loss_amount_usd": "object"})
    c.loc[c["transaction_id"] == 50003, "loss_amount_usd"] = None
    with pytest.warns(DataQualityWarning, match=r"blank loss amount.*'50003'"):
        _, summary = _run(_write(tmp_path, chargebacks=c))
    # 50003's purchase amount is $1,250, so the total is unchanged.
    assert summary["fraud_loss_usd"].sum() == pytest.approx(4854.98)


# --- Edge cases that need no warning ----------------------------------------

def test_day_with_no_transactions(tmp_path):
    t = _sample("transactions").iloc[0:0]
    scored, summary = _run(_write(tmp_path, transactions=t))
    assert len(scored) == 0
    assert list(summary["transactions"]) == [0, 0, 0]
    assert summary["fraud_loss_usd"].sum() == 0
