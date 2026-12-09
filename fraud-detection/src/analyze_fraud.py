from __future__ import annotations

from pathlib import Path

import pandas as pd

import warnings

from data_checks import (
    POSSIBLE_DUPLICATE,
    UNIQUE,
    DataQualityWarning,
    classify_chargeback_duplicates,
    clean_accounts,
    clean_chargebacks,
    clean_transactions,
    normalize_id,
)
from features import build_model_frame
from risk_rules import LABEL_RANK, WORST_CASE_VALUES, label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
REVIEW_QUEUE_FILE = "review_queue.csv"
QUEUE_COLUMNS = ["review_type", "transaction_id", "details"]
REVIEWER_COLUMNS = ["decision", "notes"]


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
    return _classify_blank_risk_fields(model_frame)


# review_status values for blank risk fields
REVIEW_OK = "ok"                            # no blank risk fields
REVIEW_NO_IMPACT = "blank_no_impact"        # blanks cannot change the label
REVIEW_NEEDED = "needs_review"              # blanks could be hiding risk


def _classify_blank_risk_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag transactions whose blank risk fields could be hiding risk.

    Each transaction is re-scored with every blank risk field set to its
    riskiest possible value. If that worst-case label is higher than the
    actual label, a person should fill in the missing data.
    """
    fields = [f for f in WORST_CASE_VALUES if f in frame.columns]
    records = frame.to_dict("records")
    blanks = [[f for f in fields if pd.isna(r[f])] for r in records]
    worst_scores = [
        score_transaction({**r, **{f: WORST_CASE_VALUES[f] for f in b}})
        for r, b in zip(records, blanks)
    ]
    worst_labels = [label_risk(score) for score in worst_scores]

    statuses = []
    for b, label, worst in zip(blanks, frame["risk_label"], worst_labels):
        if not b:
            statuses.append(REVIEW_OK)
        elif LABEL_RANK[worst] > LABEL_RANK[label]:
            statuses.append(REVIEW_NEEDED)
        else:
            statuses.append(REVIEW_NO_IMPACT)

    frame["blank_risk_fields"] = [", ".join(b) for b in blanks]
    frame["worst_case_score"] = pd.Series(worst_scores, index=frame.index, dtype=int)
    frame["worst_case_label"] = pd.Series(worst_labels, index=frame.index, dtype=object)
    frame["review_status"] = pd.Series(statuses, index=frame.index, dtype=object)
    return frame


def build_review_queue(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """List everything a person should check, with a plain-English reason."""
    rows = []

    needs_review = scored[scored["review_status"] == REVIEW_NEEDED]
    for _, tx in needs_review.iterrows():
        rows.append(
            {
                "review_type": "blank risk fields",
                "transaction_id": tx["transaction_id"],
                "details": (
                    f"Blank: {tx['blank_risk_fields']}. Labelled {tx['risk_label']}, "
                    f"but could be {tx['worst_case_label']} if filled in."
                ),
            }
        )

    cb = classify_chargeback_duplicates(chargebacks)
    cb["_key"] = normalize_id(cb["transaction_id"])
    scored_ids = set(normalize_id(scored["transaction_id"]))
    possible = cb[(cb["duplicate_status"] == POSSIBLE_DUPLICATE) & cb["_key"].isin(scored_ids)]
    for _, row in possible.iterrows():
        same = cb[(cb["_key"] == row["_key"]) & (cb["loss_amount_usd"] == row["loss_amount_usd"])]
        reasons = sorted(same.get("chargeback_reason", pd.Series(dtype=str)).dropna().unique())
        rows.append(
            {
                "review_type": "possible duplicate chargeback",
                "transaction_id": row["_key"],
                "details": (
                    f"{len(same)} chargebacks of ${row['loss_amount_usd']:,.2f} with no "
                    f"chargeback ID to tell them apart"
                    + (f" (reasons: {', '.join(reasons)})" if reasons else "")
                    + ". Counted once; confirm whether they are separate."
                ),
            }
        )

    # Several possible duplicates of one chargeback produce identical items;
    # list each only once.
    return pd.DataFrame(rows, columns=QUEUE_COLUMNS).drop_duplicates(ignore_index=True)


RISK_LABEL_ORDER = ["high", "medium", "low"]


def _fraud_loss_by_transaction(frame: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.Series:
    """Fraud loss in dollars for each row of frame (0 when no chargeback).

    - Duplicate chargebacks count once (see classify_chargeback_duplicates).
      Possible duplicates are not counted and are flagged for human review.
    - A blank loss amount is assumed to be the full purchase amount.
    - The loss on a transaction is never more than its purchase amount.
    """
    cb = classify_chargeback_duplicates(chargebacks)
    cb["_key"] = normalize_id(cb["transaction_id"])
    possible = cb["duplicate_status"] == POSSIBLE_DUPLICATE
    if possible.any():
        warnings.warn(
            f"{int(possible.sum())} chargeback(s) may be duplicates (same transaction "
            f"and amount, no way to tell them apart); counted once, please review: "
            f"{sorted(cb.loc[possible, '_key'].tolist())}",
            DataQualityWarning,
        )
    cb = cb[cb["duplicate_status"] == UNIQUE]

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


def save_review_queue(queue: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> Path:
    """Save the review queue as a CSV, with decision and notes columns for reviewers.

    The file is rebuilt on every run, so items that are no longer flagged
    drop off. Reviewers' decisions and notes are carried over for any item
    still in the queue (same review type, transaction and details); if the
    details change, the item is treated as new and needs a fresh review.
    The file is written even when the queue is empty (headers only), so a
    stale list from an earlier run is never mistaken for the current one.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / REVIEW_QUEUE_FILE

    queue = queue[QUEUE_COLUMNS].astype(str)
    previous = _previous_decisions(path)
    queue = queue.merge(previous, on=QUEUE_COLUMNS, how="left")
    queue[REVIEWER_COLUMNS] = queue[REVIEWER_COLUMNS].fillna("")

    queue.to_csv(path, index=False)
    return path


def _previous_decisions(path: Path) -> pd.DataFrame:
    """Decisions and notes reviewers entered in the last saved file, if any."""
    empty = pd.DataFrame(columns=QUEUE_COLUMNS + REVIEWER_COLUMNS, dtype=str)
    if not path.exists():
        return empty
    previous = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(QUEUE_COLUMNS) <= set(previous.columns):
        return empty
    for column in REVIEWER_COLUMNS:
        if column not in previous.columns:
            previous[column] = ""
    previous = previous[QUEUE_COLUMNS + REVIEWER_COLUMNS]
    # Only keep rows where a reviewer actually wrote something.
    entered = (previous["decision"].str.strip() != "") | (previous["notes"].str.strip() != "")
    return previous[entered].drop_duplicates(subset=QUEUE_COLUMNS, keep="last")


def main(data_dir: Path = DATA_DIR, output_dir: Path = OUTPUT_DIR) -> None:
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

    print("\nNeeds human review\n")
    queue = build_review_queue(scored, chargebacks)
    if queue.empty:
        print("None: no blank risk fields that could change a label, and no possible duplicate chargebacks.")
    else:
        print(queue.to_string(index=False))

    path = save_review_queue(queue, output_dir)
    print(f"\nReview queue saved to {path} ({len(queue)} item(s))")


if __name__ == "__main__":
    main()
