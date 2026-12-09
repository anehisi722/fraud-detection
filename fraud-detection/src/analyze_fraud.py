from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


RISK_LABEL_ORDER = ["high", "medium", "low"]


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """Summarize each risk label: volume, fraud caught, and fraud loss dollars.

    Always returns one row per label (high, medium, low), in that order,
    so an empty label shows as zeros instead of disappearing.
    """
    frame = scored.copy()

    # Drop exact duplicate chargeback rows first so a repeated row never
    # doubles the loss; separate chargebacks on one transaction still add up.
    loss_by_tx = chargebacks.drop_duplicates().groupby("transaction_id")["loss_amount_usd"].sum()
    frame["is_chargeback"] = frame["transaction_id"].isin(loss_by_tx.index).astype(int)
    frame["fraud_loss_usd"] = frame["transaction_id"].map(loss_by_tx).fillna(0.0)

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


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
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
