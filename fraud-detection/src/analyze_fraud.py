from __future__ import annotations

from pathlib import Path

import pandas as pd

import warnings

from data_checks import (
    DataQualityWarning,
    clean_accounts,
    clean_chargebacks,
    clean_transactions,
    normalize_id,
)
from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_inputs(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Read everything as text and let the data checks convert it, so pandas
    # never guesses a different type for the same ID in different files.
    accounts = clean_accounts(pd.read_csv(data_dir / "accounts.csv", dtype=str))
    transactions = clean_transactions(pd.read_csv(data_dir / "transactions.csv", dtype=str))
    chargebacks = clean_chargebacks(pd.read_csv(data_dir / "chargebacks.csv", dtype=str))
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


RISK_LABEL_ORDER = ["high", "medium", "low"]


def _fraud_loss_by_transaction(frame: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.Series:
    """Fraud loss in dollars for each row of frame (0 when no chargeback).

    - A chargeback re-sent with the same transaction and amount counts once,
      even if other details (such as the date) changed.
    - A blank loss amount is assumed to be the full purchase amount.
    - The loss on a transaction is never more than its purchase amount.
    """
    cb = chargebacks.assign(_key=normalize_id(chargebacks["transaction_id"]))
    cb = cb.drop_duplicates(subset=["_key", "loss_amount_usd"])

    matched = cb["_key"].isin(frame["_key"])
    if len(cb) and len(frame) and not matched.any():
        warnings.warn(
            f"None of the {len(cb)} chargeback(s) match a scored transaction. "
            f"Check that transaction IDs use the same format in both files.",
            DataQualityWarning,
        )
    cb = cb[matched]

    amount_by_key = frame.groupby("_key")["amount_usd"].first()
    blank = cb["loss_amount_usd"].isna()
    if blank.any():
        warnings.warn(
            f"{int(blank.sum())} chargeback(s) have a blank loss amount; using the "
            f"purchase amount instead: {sorted(cb.loc[blank, '_key'].tolist())}",
            DataQualityWarning,
        )
    loss = cb["loss_amount_usd"].fillna(cb["_key"].map(amount_by_key))

    loss_by_key = loss.groupby(cb["_key"]).sum()
    over = loss_by_key > amount_by_key.reindex(loss_by_key.index)
    if over.any():
        warnings.warn(
            f"{int(over.sum())} transaction(s) have chargeback losses above the "
            f"purchase amount; capping at the purchase amount: "
            f"{sorted(loss_by_key.index[over].tolist())}",
            DataQualityWarning,
        )
        loss_by_key[over] = amount_by_key.reindex(loss_by_key.index)[over]

    return frame["_key"].map(loss_by_key).fillna(0.0).astype(float)


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """Summarize each risk label: volume, fraud caught, and fraud loss dollars.

    Always returns one row per label (high, medium, low), in that order,
    so an empty label shows as zeros instead of disappearing.
    """
    frame = scored.copy()
    frame["_key"] = normalize_id(frame["transaction_id"])
    frame["fraud_loss_usd"] = _fraud_loss_by_transaction(frame, chargebacks)
    frame["is_chargeback"] = frame["_key"].isin(normalize_id(chargebacks["transaction_id"])).astype(int)

    summary = (
        frame.groupby("risk_label")
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
            chargebacks=("is_chargeback", "sum"),
            fraud_loss_usd=("fraud_loss_usd", "sum"),
        )
        .reindex(RISK_LABEL_ORDER)
    )

    count_columns = ["transactions", "total_amount_usd", "chargebacks", "fraud_loss_usd"]
    summary[count_columns] = summary[count_columns].fillna(0)
    summary[["transactions", "chargebacks"]] = summary[["transactions", "chargebacks"]].astype(int)
    summary["avg_amount_usd"] = summary["avg_amount_usd"].fillna(0.0)

    # Of the transactions in this label, what share turned out to be fraud?
    summary["chargeback_rate"] = (
        summary["chargebacks"] / summary["transactions"].where(summary["transactions"] > 0)
    ).fillna(0.0)

    # Of all fraud, what share did this label catch (by count and by dollars)?
    total_chargebacks = summary["chargebacks"].sum()
    total_loss = summary["fraud_loss_usd"].sum()
    summary["share_of_fraud_caught"] = (
        summary["chargebacks"] / total_chargebacks if total_chargebacks else 0.0
    )
    summary["share_of_fraud_loss_usd"] = (
        summary["fraud_loss_usd"] / total_loss if total_loss else 0.0
    )

    return summary.rename_axis("risk_label").reset_index()


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Format the summary for business readers: dollars and percentages."""
    display = summary.copy()
    for column in ["total_amount_usd", "avg_amount_usd", "fraud_loss_usd"]:
        display[column] = display[column].map("${:,.2f}".format)
    for column in ["chargeback_rate", "share_of_fraud_caught", "share_of_fraud_loss_usd"]:
        display[column] = display[column].map("{:.0%}".format)
    return display


def main(data_dir: Path = DATA_DIR) -> None:
    accounts, transactions, chargebacks = load_inputs(data_dir)
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary\n")
    print(format_summary(summarize_results(scored, chargebacks)).to_string(index=False))


if __name__ == "__main__":
    main()
